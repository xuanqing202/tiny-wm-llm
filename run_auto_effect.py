"""让语义可学习：用「编辑对 AST 的自动差分」代替手工标签。

做法：
  · 每个编辑作用在一个探针程序上，比较前后 AST 的节点计数变化，得到 16 维自动签名；
  · 缺陷位仍用通用检测（8 位）；
  · 特征 = 缺陷位 + 编辑自动签名 + 外积（8×16）；
  · 在 A 族训练、B 族测试，看能否超过手工标签版的 .614。

判据：自动签名版平衡准确率若 ≥ 手工标签版，说明「标签」不是瓶颈；
      若更低，说明手工语义仍有价值。

用法：python run_auto_effect.py
"""
import ast
import json
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus2 as A
from core import corpus_b as Bc
from run_semantic import defect_bits, TAGS_A, TAGS_B

OUT = os.path.join(BASE, "out", "auto_effect.json")

NODE_TYPES = ["Return", "Assign", "AugAssign", "For", "If", "Compare", "Gt", "Lt", "GtE",
              "BoolOp", "And", "Or", "Name", "Constant", "Sub", "Slice"]


def node_counts(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return np.zeros(len(NODE_TYPES))
    cnt = {n: 0 for n in NODE_TYPES}
    for node in ast.walk(t):
        nm = type(node).__name__
        if nm in cnt:
            cnt[nm] += 1
    return np.array([cnt[n] for n in NODE_TYPES], dtype=np.float64)


PROBE = ("def probe(xs):\n    total = 0\n    for x in xs:\n        total += x\n"
         "    if total > 10:\n        total = 10\n    else:\n        total = total\n"
         "    return total\n")


def edit_signature(edits, ei):
    before = node_counts(PROBE)
    try:
        after = node_counts(edits[ei][1](PROBE))
    except Exception:
        after = before
    return after - before


def feats(src, edit_sig):
    d = defect_bits(src)
    outer = np.outer(d, edit_sig).ravel()
    return np.concatenate([d, edit_sig, outer])


def build_A():
    rows = []
    rng = random.Random(0)
    sigs = [edit_signature(A.EDITS, ei) for ei in range(len(A.EDITS))]
    for seed in range(240):
        src, inputs = A.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(A.BUGS)
        bname, bfn = A.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(A.EDITS)):
            rows.append((feats(buggy, sigs[ei]), A.fixes(buggy, src, name, inputs, ei)))
    return rows


def build_B():
    rows = []
    rng = random.Random(0)
    sigs = [edit_signature(Bc.EDITS, ei) for ei in range(len(Bc.EDITS))]
    for seed in range(240):
        src, inputs = Bc.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(Bc.BUGS)
        bname, bfn = Bc.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(Bc.EDITS)):
            rows.append((feats(buggy, sigs[ei]), Bc.fixes(buggy, src, name, inputs, ei)))
    return rows


def main():
    A_rows = build_A(); B_rows = build_B()
    XA = np.array([r[0] for r in A_rows]); YA = np.array([r[1] for r in A_rows])
    XB = np.array([r[0] for r in B_rows]); YB = np.array([r[1] for r in B_rows])
    w = np.zeros(XA.shape[1]); b = 0.0
    for _ in range(4000):
        p = 1 / (1 + np.exp(-np.clip(XA @ w + b, -30, 30)))
        w -= 0.1 * (XA.T @ (p - YA) / len(YA))
        b -= 0.1 * float((p - YA).mean())
    pred = ((XB @ w + b) > 0).astype(float)
    pos = YB > 0.5
    tpr = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((pred[~pos] == 0).mean()) if (~pos).any() else 0.0
    res = {"A_n": len(YA), "B_n": len(YB),
           "B_acc": round(float((pred == YB).mean()), 3),
           "B_balanced": round((tpr + tnr) / 2, 3),
           "B_tpr": round(tpr, 3), "B_tnr": round(tnr, 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
