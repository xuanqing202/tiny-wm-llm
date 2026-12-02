"""深嵌合之一：世界模型把「预测/诊断」喂给 LLM，而不是各干各的。

对照两种提示：
  A 裸提示：坏代码 + 测试
  B 带诊断：坏代码 + 测试 + **可观测的失败信息**（异常类型/首条测试的期望 vs 实际）

判据：B 的成功率是否显著高于 A；若成立，说明「WM 的预测」能作为 LLM 的条件输入，
      这就是嵌合（而非串联兜底）。

用法：python run_llm_context.py
"""
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from run_complement2 import RAW as N_TASKS

OUT = os.path.join(BASE, "out", "llm_context.json")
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


def diagnose(buggy, name, inputs, expected):
    """可观测的失败信息：异常类型，或首条测试的期望/实际。"""
    try:
        got = [run_src(buggy, name, a) for a in inputs]
    except Exception as e:
        return "%s: %s" % (type(e).__name__, str(e)[:80])
    for a, g, e in zip(inputs, got, expected):
        if g != e:
            return "输入 %r 时输出 %r，但期望 %r" % (a, g, e)
    return "无异常（可能逻辑仍错）"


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
    for i, (buggy, correct, inputs) in enumerate(N_TASKS):
        name = re.search(r"def (\w+)\(", buggy).group(1)
        tasks.append({"src": buggy, "correct": correct, "name": name, "inputs": inputs, "g": "N"})
    rng = __import__("random").Random(0)
    for seed in range(120, 130):
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = C.BUGS[seed % len(C.BUGS)]
        tasks.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs, "g": "S"})

    res = {}
    for mode in ("A_bare", "B_diag"):
        wins = {"N": 0, "S": 0}
        for t in tasks:
            exp = [run_src(t["correct"], t["name"], a) for a in t["inputs"]]
            ex = "\n".join("%s(%r) == %r" % (t["name"], a, e) for a, e in zip(t["inputs"], exp))
            diag = diagnose(t["src"], t["name"], t["inputs"], exp)
            if mode == "A_bare":
                prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
                          "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (t["src"], ex))
            else:
                prompt = ("下面的函数有 bug。运行诊断：%s\n请输出修复后的完整函数，只输出代码。\n"
                          "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (diag, t["src"], ex))
            code = llm(model, tok, prompt)
            if check(code, t["correct"], t["name"], t["inputs"]):
                wins[t["g"]] += 1
        nN = sum(1 for t in tasks if t["g"] == "N")
        nS = len(tasks) - nN
        res[mode] = {"overall": round((wins["N"] + wins["S"]) / len(tasks), 3),
                     "N": round(wins["N"] / nN, 3), "S": round(wins["S"] / nS, 3)}
        print(mode, res[mode], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
