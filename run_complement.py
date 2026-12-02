"""补足关键空白：构造「WM 覆盖不了、LLM 可能行」的任务，检验结合是否真的更强。

任务集（24 题，各 12）：
  S 组：结构缺陷（C/D 族，WM 的签名表覆盖）
  N 组：代码级缺陷（变量名写错、缺冒号、= 当 ==、索引写错）——不在 WM 的编辑库里

三条流水线：
  · wm_only      签名查表 → 试编辑 → 验证器
  · llm_only     3B 写补丁 → 验证器
  · combined     先 WM；WM 失败再问 LLM

判据：combined 的总体成功率 > max(wm_only, llm_only)，且两组各有贡献。

用法：python run_complement.py
"""
import importlib.util as iu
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

OUT = os.path.join(BASE, "out", "complement.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"
BUDGET = 3

# ---------- N 组：代码级缺陷（WM 编辑库之外） ----------
NOVEL = [
    # (buggy, correct, inputs)
    ("def f@@(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
     "            out.append(x)\n    return ou\n",
     "def f@@(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
     "            out.append(x)\n    return out\n", [[1, 2, 3, 4], [2, 4]]),
    ("def f@@(xs)\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
     "            out.append(x)\n    return out\n",
     "def f@@(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
     "            out.append(x)\n    return out\n", [[1, 2, 3, 4], [2, 4]]),
    ("def f@@(x, y):\n    if x = y:\n        return 1\n    return 0\n",
     "def f@@(x, y):\n    if x == y:\n        return 1\n    return 0\n", [(2, 2), (1, 3)]),
    ("def f@@(xs):\n    out = []\n    for x in xs:\n        out.append(xs[0])\n    return out\n",
     "def f@@(xs):\n    out = []\n    for x in xs:\n        out.append(x)\n    return out\n", [[1, 2, 3], [4, 5]]),
]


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


def build_structural(module, seeds):
    rng = random.Random(0)
    out = []
    for seed in seeds:
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        out.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs,
                    "edit": module.BUG_EDIT[bname], "mod": module})
    return out


def build_novel():
    out = []
    for i, (buggy, correct, inputs) in enumerate(NOVEL):
        out.append({"src": buggy.replace("@@", str(i)), "correct": correct.replace("@@", str(i)),
                    "name": "f%d" % i,
                    "inputs": inputs, "edit": None, "mod": None})
    return out


def wm_try(task, budget=BUDGET):
    mod = task["mod"]
    if mod is None:
        return False
    sig = tuple(mod.defect_bits(task["src"]))
    for ei in range(len(mod.EDITS)):
        cand = mod.EDITS[ei][1](task["src"])
        if check(cand, task["correct"], task["name"], task["inputs"]):
            return True
        if ei >= budget:
            break
    return False


def llm_patch(model, tok, task):
    exp = [run_src(task["correct"], task["name"], a) for a in task["inputs"]]
    ex = "\n".join("%s(%r) == %r" % (task["name"], a, e) for a, e in zip(task["inputs"], exp))
    prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
              "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (task["src"], ex))
    ids = tok(prompt, return_tensors="pt").to("cuda")
    import torch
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

    tasks = build_structural(C, range(120, 126)) + build_structural(D, range(120, 126)) + build_novel()
    res = {}
    for name in ("wm_only", "llm_only", "combined"):
        t0 = time.perf_counter()
        wins = {"S": 0, "N": 0}
        llm_calls = 0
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
        nS = sum(1 for t in tasks if t["mod"] is not None)
        nN = len(tasks) - nS
        res[name] = {"overall": round((wins["S"] + wins["N"]) / len(tasks), 3),
                     "S_structural": round(wins["S"] / nS, 3),
                     "N_novel": round(wins["N"] / nN, 3),
                     "llm_calls": llm_calls,
                     "seconds": round(time.perf_counter() - t0, 1)}
        print(name, res[name], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
