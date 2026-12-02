"""C 族基线：用 A+B 学到的语义表示，直接在 C 族上测（C 从未参与训练）。

两个表示：
  · 手工语义标签（A/B 的 8 通道 + C 的 8 通道，语义对齐）
  · 自动差分签名（节点计数变化）
对照：随机（多数类）。

用法：python run_c_baseline.py
"""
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
from run_semantic import TAGS_A, TAGS_B, feats as feats_sem
from run_auto_effect import edit_signature, feats as feats_auto

OUT = os.path.join(BASE, "out", "c_baseline.json")


def rows_A():
    out = []
    rng = random.Random(0)
    for seed in range(240):
        src, inputs = A.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(A.BUGS)
        bname, bfn = A.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(A.EDITS)):
            out.append((feats_sem(buggy, ei, TAGS_A), A.fixes(buggy, src, name, inputs, ei)))
    return out


def rows_B():
    out = []
    rng = random.Random(0)
    for seed in range(240):
        src, inputs = Bc.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(Bc.BUGS)
        bname, bfn = Bc.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(Bc.EDITS)):
            out.append((feats_sem(buggy, ei, TAGS_B), Bc.fixes(buggy, src, name, inputs, ei)))
    return out


def rows_C(tag_mode="hand"):
    out = []
    rng = random.Random(0)
    sigs = [edit_signature(C.EDITS, ei) for ei in range(len(C.EDITS))]
    for seed in range(240):
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(C.BUGS)
        bname, bfn = C.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(C.EDITS)):
            if tag_mode == "hand":
                x = feats_sem_C(buggy, ei)
            else:
                x = feats_auto_C(buggy, sigs[ei])
            out.append((x, C.fixes(buggy, src, name, inputs, ei)))
    return out


def feats_sem_C(src, ei):
    d = np.array(C.defect_bits(src), dtype=np.float64)
    t = np.array(C.TAGS.get(ei, [0] * 8), dtype=np.float64)
    return np.concatenate([d, t, np.outer(d, t).ravel()])


def feats_auto_C(src, sig):
    d = np.array(C.defect_bits(src), dtype=np.float64)
    return np.concatenate([d, sig, np.outer(d, sig).ravel()])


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
            "balanced": round((tpr + tnr) / 2, 3),
            "tpr": round(tpr, 3), "tnr": round(tnr, 3),
            "pos_rate": round(float(Y.mean()), 3)}


def main():
    RA = rows_A(); RB = rows_B()
    Xtr = np.array([r[0] for r in RA + RB]); Ytr = np.array([r[1] for r in RA + RB])
    w, b = fit(Xtr, Ytr)

    res = []
    for mode in ("hand", "auto"):
        RC = rows_C(mode)
        Xc = np.array([r[0] for r in RC[:1200]])       # auto 的维度与 hand 不同，分开评
        Yc = np.array([r[1] for r in RC[:1200]])
        try:
            res.append(report("C_" + mode, Xc, Yc, w, b))
        except ValueError:
            # 维度不同：auto 需要单独训练
            w2, b2 = fit(np.array([r[0] for r in rows_A_auto() + rows_B_auto()]),
                         np.array([r[1] for r in rows_A_auto() + rows_B_auto()]))
            res.append(report("C_" + mode, Xc, Yc, w2, b2))
        print(res[-1], flush=True)

    base = max(float(Yc.mean()), 1 - float(Yc.mean()))
    res.append({"name": "C_majority", "balanced": 0.5, "acc": round(base, 3)})
    json.dump({"rows": res, "n_train": len(Ytr), "n_test": len(Yc)},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


def rows_A_auto():
    out = []
    rng = random.Random(0)
    sigs = [edit_signature(A.EDITS, ei) for ei in range(len(A.EDITS))]
    for seed in range(240):
        src, inputs = A.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = A.BUGS[seed % len(A.BUGS)]
        buggy = bfn(src)
        for ei in range(len(A.EDITS)):
            out.append((feats_auto(buggy, sigs[ei]), A.fixes(buggy, src, name, inputs, ei)))
    return out


def rows_B_auto():
    out = []
    rng = random.Random(0)
    sigs = [edit_signature(Bc.EDITS, ei) for ei in range(len(Bc.EDITS))]
    for seed in range(240):
        src, inputs = Bc.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = Bc.BUGS[seed % len(Bc.BUGS)]
        buggy = bfn(src)
        for ei in range(len(Bc.EDITS)):
            out.append((feats_auto(buggy, sigs[ei]), Bc.fixes(buggy, src, name, inputs, ei)))
    return out


if __name__ == "__main__":
    main()
