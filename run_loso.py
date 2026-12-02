"""加族之后：留一族评测，看「训练族数」对跨族迁移的影响。

对照两种训练集：
  · 2 族（A+B）→ 测 C / D
  · 3 族（A+B+另一族）→ 测 C / D
表示：手工语义（8 通道 + 编辑标签 + 外积）。

用法：python run_loso.py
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
from core import corpus_d as D
from run_semantic import TAGS_A, TAGS_B, defect_bits as bits_AB, feats as feats_sem

OUT = os.path.join(BASE, "out", "loso.json")


def rows(module, bits_fn, tags):
    out = []
    rng = random.Random(0)
    for seed in range(160):
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        buggy = bfn(src)
        for ei in range(len(module.EDITS)):
            d = np.array(bits_fn(buggy), dtype=np.float64)
            t = np.array(tags.get(ei, [0] * 8), dtype=np.float64)
            x = np.concatenate([d, t, np.outer(d, t).ravel()])
            out.append((x, module.fixes(buggy, src, name, inputs, ei)))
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
    return {"name": name, "balanced": round((tpr + tnr) / 2, 3),
            "tpr": round(tpr, 3), "tnr": round(tnr, 3), "acc": round(float((pred == Y).mean()), 3)}


def main():
    RA = rows(A, bits_AB, TAGS_A)
    RB = rows(Bc, bits_AB, TAGS_B)
    RC = rows(C, C.defect_bits, C.TAGS)
    RD = rows(D, D.defect_bits, D.TAGS)

    def stack(rs):
        return np.array([r[0] for r in rs]), np.array([r[1] for r in rs])

    res = []
    for test_name, test_rows, train_sets in (
            ("C_train2", RC, [RA, RB]),
            ("C_train3", RC, [RA, RB, RD]),
            ("D_train2", RD, [RA, RB]),
            ("D_train3", RD, [RA, RB, RC])):
        Xtr, Ytr = stack([r for s in train_sets for r in s])
        Xte, Yte = stack(test_rows)
        w, b = fit(Xtr, Ytr)
        res.append(report(test_name, Xte, Yte, w, b))
        print(res[-1], flush=True)

    json.dump({"rows": res}, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
