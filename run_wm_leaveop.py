"""世界模型 vs 记忆：留一算子测试（修正版）。

构造：
  · 对每个函数、每个「注入算子 i」，先注入 bug（b_i→a_i），再生成 10 个变体（改名/注释）；
  · 对每个「候选修复算子 j」，执行 a_j→b_j，跑测试，记录是否修好；
  · 标签矩阵的对角线（j==i）应为 1，其余多为 0。

留一算子：用 9 个注入算子训练逻辑回归，预测第 10 个注入算子上的候选修复是否有效。

判据：若留出算子上准确率显著高于多数类，说明模型能用「算子结构」（目标片段是否在源码里）
泛化到没见过的算子——这才是世界模型；否则只是记忆。

用法：python run_wm_leaveop.py
"""
import json
import os
import random
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "wm_leaveop.json")
sys.path.insert(0, BASE)
from core import harness as H

VARIANTS = 10


def inject(src, op):
    a, b = H.OPS[op]
    if b not in src:
        return None
    return src.replace(b, a)


def make_variant(src, idx):
    s = src.replace("def ", "def v%d_" % idx, 1)
    return s.replace("\n", "\n    # v%d\n" % idx, 1)


def feats(src, op):
    a, b = H.OPS[op]
    f = [1.0 if b in src else 0.0,
         1.0 if a in src else 0.0,
         min(src.count("\n"), 30) / 30.0]
    toks = ["max(", "min(", "x > ", "x < ", "== goal", "!= goal", "ord(c)",
            "d + 1", "d + 2", "len(s)", "max(c", "min(c"]
    f += [1.0 if t in src else 0.0 for t in toks]
    return np.array(f, dtype=np.float64)


def run_label(buggy, fn, op):
    a, b = H.OPS[op]
    if a not in buggy:
        return 0.0
    cand = buggy.replace(a, b)
    fname = re.search(r"def (\w+)\(", buggy).group(1)
    try:
        inputs = H.FUNCS[fn]["inputs"]
        exp = [H.run_src(H.FUNCS[fn]["src"], fn, x) for x in inputs]
        got = [H.run_src(cand, fname, x) for x in inputs]
        return 1.0 if got == exp else 0.0
    except Exception:
        return 0.0


def main():
    rows = []
    for fn in H.FUNCS:
        correct = H.FUNCS[fn]["src"]
        for inj in range(len(H.OPS)):
            buggy = inject(correct, inj)
            if buggy is None:
                continue
            for vi in range(VARIANTS):
                vs = make_variant(buggy, vi)
                for cand in range(len(H.OPS)):
                    rows.append((fn, inj, vs, cand, run_label(vs, fn, cand)))
    print("samples", len(rows), "positive", int(sum(r[4] for r in rows)), flush=True)

    X = np.array([feats(r[2], r[3]) for r in rows])
    Y = np.array([r[4] for r in rows])
    res = {"n": len(rows), "positive": int(Y.sum()), "held_out": []}
    for held in range(len(H.OPS)):
        tr = [i for i, r in enumerate(rows) if r[1] != held]
        te = [i for i, r in enumerate(rows) if r[1] == held]
        if not te:
            continue
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(800):
            p = 1 / (1 + np.exp(-np.clip(X[tr] @ w + b, -30, 30)))
            w -= 0.1 * (X[tr].T @ (p - Y[tr]) / len(tr))
            b -= 0.1 * float((p - Y[tr]).mean())
        pred = (X[te] @ w + b) > 0
        acc = float((pred == (Y[te] > 0.5)).mean())
        tp = float(((pred == 1) & (Y[te] > 0.5)).sum())
        fp = float(((pred == 1) & (Y[te] <= 0.5)).sum())
        fn = float(((pred == 0) & (Y[te] > 0.5)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        pos = float((Y[te] > 0.5).mean())
        base = max(pos, 1 - pos)
        res["held_out"].append({"held_op": held, "acc": round(acc, 3),
                                "majority": round(base, 3), "n_test": len(te),
                                "precision": round(prec, 3), "recall": round(rec, 3),
                                "f1": round(f1, 3)})
        print("held", held, "acc", round(acc, 3), "majority", round(base, 3), flush=True)

    accs = [r["acc"] for r in res["held_out"]]
    bases = [r["majority"] for r in res["held_out"]]
    res["mean_acc"] = round(float(np.mean(accs)), 3)
    res["mean_majority"] = round(float(np.mean(bases)), 3)
    res["mean_f1"] = round(float(np.mean([r["f1"] for r in res["held_out"]])), 3)
    res["mean_precision"] = round(float(np.mean([r["precision"] for r in res["held_out"]])), 3)
    res["mean_recall"] = round(float(np.mean([r["recall"] for r in res["held_out"]])), 3)
    print("MEAN acc", res["mean_acc"], "f1", res["mean_f1"],
          "prec", res["mean_precision"], "rec", res["mean_recall"], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
