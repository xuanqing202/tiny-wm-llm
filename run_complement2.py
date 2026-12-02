"""补足：把「WM 覆盖不了、LLM 能修」的 N 组扩到 20 题，并统计失败集合重叠。

S 组：C/D 族结构缺陷（WM 覆盖），20 题。
N 组：代码级缺陷 20 题（拼写、缺冒号、= vs ==、索引、调用、缩进、return 变量等）。

指标：各组成功率、combined 相对 max 的增益、两边都失败的任务数（重叠）。

用法：python run_complement2.py
"""
import json
import os
import random
import re
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "complement2.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"
BUDGET = 3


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


# ---------- N 组：20 个代码级缺陷 ----------
RAW = [
    # (buggy, correct, inputs)
    ("def f0(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return ou\n",
     "def f0(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f1(xs)\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     "def f1(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f2(x, y):\n    if x = y:\n        return 1\n    return 0\n",
     "def f2(x, y):\n    if x == y:\n        return 1\n    return 0\n",
     [(2, 2), (1, 3)]),
    ("def f3(xs):\n    out = []\n    for x in xs:\n        out.append(xs[0])\n    return out\n",
     "def f3(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n",
     [[1, 2, 3], [4, 5]]),
    ("def f4(xs):\n    out = []\n    for x in xs:\n        out.append(x\n    return out\n",
     "def f4(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n",
     [[1, 2], [3, 4]]),
    ("def f5(xs):\n    out = []\n    for x in xs:\n        out.appendd(x)\n    return out\n",
     "def f5(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n",
     [[1, 2], [3, 4]]),
    ("def f6(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return []\n",
     "def f6(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f7(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n        out.append(x)\n    return out\n",
     "def f7(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f8(xs):\n    out = []\n    for x in xs:\n        if x % 3 == 0:\n            out.append(x)\n    return out\n",
     "def f8(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f9(xs):\n    out = []\n    for x in xs:\n        if x < 0:\n            out.append(x)\n    return out\n",
     "def f9(xs):\n    out = []\n    for x in xs:\n        if x > 0:\n            out.append(x)\n    return out\n",
     [[1, 2, -3], [3, 4]]),
    ("def f10(xs):\n    return sum(x for x in xs if x > 0\n",
     "def f10(xs):\n    return sum(x for x in xs if x > 0)\n",
     [[1, -2, 3], [4, -5]]),
    ("def f11(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return tot\n",
     "def f11(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total\n",
     [[1, 2], [3, 4]]),
    ("def f12(xs):\n    return max(x for x in xs if x > 0\n",
     "def f12(xs):\n    return max(x for x in xs if x > 0)\n",
     [[1, -2, 3], [4]]),
    ("def f13(xs):\n    return xs[::-1\n",
     "def f13(xs):\n    return xs[::-1]\n",
     [[1, 2, 3], [4, 5]]),
    ("def f14(s):\n    return s.upperr()\n",
     "def f14(s):\n    return s.upper()\n",
     ["ab", "xy"]),
    ("def f15(s):\n    return len(s\n",
     "def f15(s):\n    return len(s)\n",
     ["ab", "abcd"]),
    ("def f16(xs):\n    return sorted(xs)\n\ndef g16(xs):\n    return f16(xs)[0]]\n",
     "def f16(xs):\n    return sorted(xs)\n\ndef g16(xs):\n    return f16(xs)[0]\n",
     [[3, 1, 2]]),
    ("def f17(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x + 1)\n    return out\n",
     "def f17(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out\n",
     [[1, 2, 3, 4], [2, 4]]),
    ("def f18(a, b):\n    return a * b\n",
     "def f18(a, b):\n    return a + b\n",
     [(2, 3), (4, 5)]),
    ("def f19(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n",
     "def f19(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n",
     [[1, 2], [3]]),
]


def build_S(module, seeds):
    rng = random.Random(0)
    out = []
    for seed in seeds:
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        out.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs, "mod": module})
    return out


def build_N():
    out = []
    for i, (buggy, correct, inputs) in enumerate(RAW):
        out.append({"src": buggy, "correct": correct,
                    "name": re.search(r"def (\w+)\(", buggy).group(1),
                    "inputs": inputs, "mod": None})
    return out


def wm_try(task):
    mod = task["mod"]
    if mod is None:
        return False
    for ei in range(min(BUDGET + 1, len(mod.EDITS))):
        cand = mod.EDITS[ei][1](task["src"])
        if check(cand, task["correct"], task["name"], task["inputs"]):
            return True
    return False


def llm_patch(model, tok, task):
    exp = [run_src(task["correct"], task["name"], a) for a in task["inputs"]]
    ex = "\n".join("%s(%r) == %r" % (task["name"], a, e) for a, e in zip(task["inputs"], exp))
    prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
              "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (task["src"], ex))
    import torch
    ids = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]
    return code


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    tasks = build_S(C, range(120, 130)) + build_S(D, range(120, 130)) + build_N()
    results = {}
    per_task = {}
    for name in ("wm_only", "llm_only", "combined"):
        t0 = time.perf_counter()
        wins = {"S": 0, "N": 0}
        llm_calls = 0
        flags = {}
        for i, t in enumerate(tasks):
            group = "N" if t["mod"] is None else "S"
            ok = False
            if name in ("wm_only", "combined"):
                ok = wm_try(t)
            if not ok and name in ("llm_only", "combined"):
                llm_calls += 1
                code = llm_patch(model, tok, t)
                ok = check(code, t["correct"], t["name"], t["inputs"])
            wins[group] += int(ok)
            flags[i] = ok
        per_task[name] = flags
        nS = sum(1 for t in tasks if t["mod"] is not None)
        nN = len(tasks) - nS
        results[name] = {"overall": round((wins["S"] + wins["N"]) / len(tasks), 3),
                         "S": round(wins["S"] / nS, 3), "N": round(wins["N"] / nN, 3),
                         "llm_calls": llm_calls,
                         "seconds": round(time.perf_counter() - t0, 1)}
        print(name, results[name], flush=True)

    both_fail = sum(1 for i in per_task["wm_only"]
                    if not per_task["wm_only"][i] and not per_task["llm_only"][i])
    results["overlap_both_fail"] = both_fail
    results["n_tasks"] = len(tasks)
    print(json.dumps(results, ensure_ascii=False, indent=1), flush=True)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
