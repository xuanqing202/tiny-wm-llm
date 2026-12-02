"""换更大模型（带诊断条件化）：0.5B / 1.5B / 3B 在同一批任务上的表现。

与 §38 相同的设置（坏代码 + 可观测诊断 + 测试），只换模型。
指标：总体成功率、N/S 分组。

用法：python run_scale_diag.py --model 0.5b|1.5b|3b
"""
import argparse
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from run_complement2 import RAW as N_TASKS
from run_llm_context import diagnose

OUTDIR = os.path.join(BASE, "out")
MODELS = {
    "0.5b": r"D:/models/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master",
    "1.5b": r"D:/models/models/Qwen--Qwen2.5-1.5B-Instruct",
    "3b": r"D:/models/models/Qwen--Qwen2.5-3B-Instruct",
}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    tasks = []
    for buggy, correct, inputs in N_TASKS[:10]:
        tasks.append({"src": buggy, "correct": correct,
                      "name": re.search(r"def (\w+)\(", buggy).group(1),
                      "inputs": inputs, "g": "N"})
    rng = __import__("random").Random(0)
    for seed in range(120, 128):
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = C.BUGS[seed % len(C.BUGS)]
        tasks.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs, "g": "S"})

    wins = {"N": 0, "S": 0}
    for t in tasks:
        exp = [run_src(t["correct"], t["name"], a) for a in t["inputs"]]
        ex = "\n".join("%s(%r) == %r" % (t["name"], a, e) for a, e in zip(t["inputs"], exp))
        diag = diagnose(t["src"], t["correct"], t["name"], t["inputs"])
        prompt = ("下面的函数有 bug。运行诊断：%s\n请输出修复后的完整函数，只输出代码。\n"
                  "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (diag, t["src"], ex))
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=96, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
        code = code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]
        if check(code, t["correct"], t["name"], t["inputs"]):
            wins[t["g"]] += 1

    nN = sum(1 for t in tasks if t["g"] == "N")
    nS = len(tasks) - nN
    res = {"model": args.model,
           "overall": round((wins["N"] + wins["S"]) / len(tasks), 3),
           "N": round(wins["N"] / nN, 3), "S": round(wins["S"] / nS, 3)}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "scale_diag_%s.json" % args.model), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", os.path.join(OUTDIR, "scale_diag_%s.json" % args.model))


if __name__ == "__main__":
    main()
