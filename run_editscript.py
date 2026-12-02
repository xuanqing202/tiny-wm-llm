"""阶段 1：编辑脚本表示（自动、比「节点计数」更细）。

表示：
  · 编辑脚本 = 作用前后 AST 的（节点类型, 父节点类型）多重集之差（新增/删除各一份）；
  · 编码成 2×24 维向量；
  · 缺陷 = 通用结构位（8 位）；
  · 特征 = 缺陷 + 脚本 + 外积。
训练 A+B，测试 C（C 从未参与训练）。

对照：手工语义（C 上 .560）、节点计数差分（.500）。

用法：python run_editscript.py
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
from core import corpus_c as C
from run_semantic import TAGS_A, TAGS_B, defect_bits as bits_AB, feats as feats_sem

OUT = os.path.join(BASE, "out", "editscript.json")

PAIRS = []
for nt in ["Return", "Assign", "AugAssign", "For", "If", "Compare", "Call", "Expr",
           "Name", "Constant", "BinOp", "List", "Attribute", "BoolOp", "Slice"]:
    for pt in ["FunctionDef", "For", "If", "Expr", "Return", "Module"]:
        PAIRS.append((nt, pt))
PAIR_IDX = {p: i for i, p in enumerate(PAIRS)}


def node_pairs(tree):
    out = {}
    def walk(node, parent):
        key = (type(node).__name__, type(parent).__name__ if parent else "Module")
        out[key] = out.get(key, 0) + 1
        for child in ast.iter_child_nodes(node):
            walk(child, node)
    walk(tree, None)
    return out


def edit_script(edits, ei):
    before = node_pairs(ast.parse(PROBE))
    try:
        after = node_pairs(ast.parse(edits[ei][1](PROBE)))
    except Exception:
        after = before
    vec = np.zeros(2 * len(PAIRS))
    for p in PAIRS:
        d = after.get(p, 0) - before.get(p, 0)
        i = PAIR_IDX[p]
        if d > 0:
            vec[2 * i] = min(d, 3) / 3.0
        elif d < 0:
            vec[2 * i + 1] = min(-d, 3) / 3.0
    return vec


PROBE = ("def probe(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
         "            out.append(x)\n    return out\n")


def feats(src, script, bits_fn):
    d = np.array(bits_fn(src), dtype=np.float64)
    outer = np.outer(d, script).ravel()
    return np.concatenate([d, script, outer])


def rows_for(corpus, bits_fn, tags=None, script_mode=True):
    out = []
    rng = random.Random(0)
    scripts = [edit_script(corpus.EDITS, ei) for ei in range(len(corpus.EDITS))]
    for seed in range(240):
        src, inputs = corpus.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(corpus.BUGS)
        bname, bfn = corpus.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(corpus.EDITS)):
            x = feats(buggy, scripts[ei], bits_fn)
            out.append((x, corpus.fixes(buggy, src, name, inputs, ei)))
    return out


def fit(X, Y):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(4000):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= 0.1 * (X.T @ (p - Y) / len(Y))
        b -= 0.1 * float((p - Y).mean())
    return w, b


def report(name, X, Y, w, b):
    pred = ((X @ w + b) > 0).astype(float)
    pos = Y > 0.5
    tpr = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((pred[~pos] == 0).mean()) if (~pos).any() else 0.0
    return {"name": name, "acc": round(float((pred == Y).mean()), 3),
            "balanced": round((tpr + tnr) / 2, 3), "tpr": round(tpr, 3), "tnr": round(tnr, 3)}


def main():
    RA = rows_for(A, bits_AB)
    RB = rows_for(Bc, bits_AB)
    RC = rows_for(C, C.defect_bits)
    Xtr = np.array([r[0] for r in RA + RB]); Ytr = np.array([r[1] for r in RA + RB])
    Xc = np.array([r[0] for r in RC]); Yc = np.array([r[1] for r in RC])
    w, b = fit(Xtr, Ytr)
    res = report("C_editscript", Xc, Yc, w, b)
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump({"rows": [res], "n_train": len(Ytr), "n_test": len(Yc)},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
