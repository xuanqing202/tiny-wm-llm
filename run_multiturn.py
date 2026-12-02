"""多轮修复：失败后带着新诊断重试，最多 T 轮。

对照：单轮（T=1）vs 多轮（T=3）。
指标：成功率、平均 LLM 调用数、平均轮数。

用法：python run_multiturn.py
"""
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from run_complement2 import RAW as N_TASKS

OUT = os.path.join(BASE, "out", "multiturn.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](*arg) if isinstance(arg, tuple) else ns[name](arg)


def check(src, correct, name, inputs):
    try:
        exp = [run_src(correct, name, a) for a in inputs]
        got = [run_src(src, name, a) for a in inputs]
        return got == exp
    except Exception:
        return False


def diagnose(src, correct, name, inputs):
    exp = [run_src(correct, name, a) for a in inputs]
    try:
        got = [run_src(src, name, a) for a in inputs]
    except Exception as e:
        return "%s: %s" % (type(e).__name__, str(e)[:80])
    for a, g, e in zip(inputs, got, exp):
        if g != e:
            return "输入 %r 时输出 %r，但期望 %r" % (a, g, e)
    return "无异常"


def llm(model, tok, prompt):
    import torch
    ids = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    tasks = []
    for i, (buggy, correct, inputs) in enumerate(N_TASKS[:12]):
        name = re.search(r"def (\w+)\(", buggy).group(1)
        tasks.append({"src": buggy, "correct": correct, "name": name, "inputs": inputs})
    rng = __import__("random").Random(0)
    for seed in range(120, 128):
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = C.BUGS[seed % len(C.BUGS)]
        tasks.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs})

    res = {}
    for T in (1, 3):
        wins = calls = rounds = 0
        for t in tasks:
            src = t["src"]
            ok = False
            for r in range(T):
                diag = diagnose(src, t["correct"], t["name"], t["inputs"])
                exp = [run_src(t["correct"], t["name"], a) for a in t["inputs"]]
                ex = "\n".join("%s(%r) == %r" % (t["name"], a, e) for a, e in zip(t["inputs"], exp))
                prompt = ("下面的函数有 bug。运行诊断：%s\n请输出修复后的完整函数，只输出代码。\n"
                          "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (diag, src, ex))
                calls += 1
                cand = llm(model, tok, prompt)
                if check(cand, t["correct"], t["name"], t["inputs"]):
                    ok = True
                    rounds += r + 1
                    break
                src = cand  # 以失败补丁为下一轮起点
            if not ok:
                rounds += T
            wins += int(ok)
        res["T=%d" % T] = {"success": round(wins / len(tasks), 3),
                           "llm_calls": calls,
                           "mean_rounds": round(rounds / len(tasks), 2)}
        print(res["T=%d" % T], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
