"""结构性缺陷：效果模型走到边界了吗？

此前的缺陷都是「单片段替换」，效果模型的特征（目标片段在不在）直接决定成败。
这里换成**结构性缺陷**：
  · 少一行（缺 return / 缺自增）
  · 分支顺序写反
修复动作也是结构性的（插入行/交换行），不是字符串替换。

问题：现有特征模型还能不能预测「哪个结构修复能修好」？
对照：random / feature-model（源码 token 特征）/ oracle。

用法：python run_structural.py
"""
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "structural.json")
BUDGET = 2


# ---------------- 结构性修复算子 ----------------
def op_insert_cinc(src):
    return src.replace("    return c", "            c += 1\n    return c")


def op_insert_return_s(src):
    return src.replace("    return s", "    return s") if "return s" in src else src


def op_swap_branches(src):
    # 把 if 分支的两个 return 交换
    lines = src.splitlines()
    out, rets = [], []
    for ln in lines:
        if ln.strip().startswith("return 1"):
            rets.append(ln)
        elif ln.strip().startswith("return -1"):
            rets.append(ln)
    if len(rets) == 2:
        src2 = src.replace(rets[0], "TMP1").replace(rets[1], rets[0]).replace("TMP1", rets[1])
        return src2
    return src


def op_insert_missing_return(src):
    return src if src.rstrip().endswith("return") else src + "    return s\n"


def op_delete_first_line(src):
    lines = src.splitlines()
    return "\n".join(lines[:1] + lines[2:])


def op_dup_line(src):
    lines = src.splitlines()
    return "\n".join(lines[:2] + [lines[1]] + lines[2:])


STRUCT_OPS = [
    ("insert_cinc", op_insert_cinc),
    ("swap_branches", op_swap_branches),
    ("insert_return_s", op_insert_missing_return),
    ("delete_line", op_delete_first_line),
    ("dup_line", op_dup_line),
    ("insert_return_s2", op_insert_return_s),
    ("noop", lambda s: s),
    ("wrap_try", lambda s: "try:\n" + s + "except Exception:\n    return None\n"),
]


# ---------------- 结构性缺陷案例 ----------------
CASES = [
    {  # 缺自增
        "buggy": ("def count_pos(xs):\n"
                  "    c = 0\n"
                  "    for x in xs:\n"
                  "        if x > 0:\n"
                  "    return c\n"),
        "fixed": ("def count_pos(xs):\n"
                  "    c = 0\n"
                  "    for x in xs:\n"
                  "        if x > 0:\n"
                  "            c += 1\n"
                  "    return c\n"),
        "inputs": [[1, -2, 3], [0, 0], [-1, -5]],
        "correct": 0,
    },
    {  # 分支写反
        "buggy": ("def sign(x):\n"
                  "    if x > 0:\n"
                  "        return -1\n"
                  "    return 1\n"),
        "fixed": ("def sign(x):\n"
                  "    if x > 0:\n"
                  "        return 1\n"
                  "    return -1\n"),
        "inputs": [3, -2, 1],
        "correct": 1,
    },
    {  # 缺 return（返回 None）
        "buggy": ("def total(xs):\n"
                  "    s = 0\n"
                  "    for x in xs:\n"
                  "        s += x\n"),
        "fixed": ("def total(xs):\n"
                  "    s = 0\n"
                  "    for x in xs:\n"
                  "        s += x\n"
                  "    return s\n"),
        "inputs": [[1, 2], [3, 4], [0]],
        "correct": 2,
    },
]


def run_src(src, fname, arg):
    ns = {}
    exec(src, ns)
    return ns[fname](*arg) if isinstance(arg, tuple) else ns[fname](arg)


def feats(src):
    toks = ["+=", "return", "if ", "for ", "range(", "max(", "min(", "> 0", "< 0", "try:"]
    return [1.0 if t in src else 0.0 for t in toks] + [min(src.count("\n"), 20) / 20.0]


def feat_score(src, op_idx):
    """用朴素贝叶斯式的「特征 × 算子」相关性打分（训练得到）。"""
    return 0.0


def main():
    import numpy as np
    rng = random.Random(0)
    # 生成训练数据：对每个 case 的「正确源码」，尝试所有结构算子，记录是否修好
    X, Y = [], []
    for case in CASES:
        base = case["fixed"]
        fname = base.split("def ")[1].split("(")[0]
        exp = [run_src(base, fname, a) for a in case["inputs"]]
        for oi, (name, fn) in enumerate(STRUCT_OPS):
            cand = fn(base)
            try:
                got = [run_src(cand, fname, a) for a in case["inputs"]]
                ok = 1.0 if got == exp else 0.0
            except Exception:
                ok = 0.0
            X.append(feats(base) + [1.0 if oi == k else 0.0 for k in range(len(STRUCT_OPS))])
            Y.append(ok)
    X = np.array(X); Y = np.array(Y)
    w = np.linalg.lstsq(X, Y, rcond=None)[0]

    # 评测：在 buggy 源码上，用模型给结构算子排序，看正确修复是否在 top-2
    res = {"n_ops": len(STRUCT_OPS), "cases": []}
    top1 = top2 = 0
    for case in CASES:
        src = case["buggy"]
        fname = src.split("def ")[1].split("(")[0]
        exp = [run_src(case["fixed"], fname, a) for a in case["inputs"]]
        scores = []
        for oi, (name, fn) in enumerate(STRUCT_OPS):
            x = np.array(feats(src) + [1.0 if oi == k else 0.0 for k in range(len(STRUCT_OPS))])
            scores.append((float(x @ w), oi))
        order = [o for _, o in sorted(scores, reverse=True)]
        ridx = order.index(case["correct"])
        top1 += int(ridx == 0); top2 += int(ridx < BUDGET)
        res["cases"].append({"name": fname, "correct_rank": ridx + 1, "order": order})
        print(fname, "correct rank", ridx + 1, flush=True)

    res["top1"] = round(top1 / len(CASES), 3)
    res["top2"] = round(top2 / len(CASES), 3)
    res["random_top2"] = round(BUDGET / len(STRUCT_OPS), 3)
    print(json.dumps({k: res[k] for k in ("top1", "top2", "random_top2")}, ensure_ascii=False),
          flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
