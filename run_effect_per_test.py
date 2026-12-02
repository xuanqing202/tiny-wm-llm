"""步骤 B：把「效果模型」从二值扩展到「每个测试是否通过」。

训练数据：对每个（已知函数变体, 注入算子, 候选算子），真实执行后记录**每个测试**的通过与否。
模型：逻辑回归，特征 = 目标/来源片段是否在源码里 + 源码 token + 测试序号。
评测：留出函数（median / mode），看它对**没见过的函数**上每个测试的预测准确率。
用途：在 harness 里按「预测全部通过的概率」给候选排序，减少验证器调用。
"""
import itertools
import json
import os
import random
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "effect_per_test.json")
sys.path.insert(0, BASE)
from core import harness as H

KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NEW = ["median", "mode"]
BUDGET = 4


def inject(src, op):
    a, b = H.OPS[op]
    return src.replace(b, a) if b in src else None


def feats(src, op, test_idx):
    a, b = H.OPS[op]
    f = [1.0 if b in src else 0.0, 1.0 if a in src else 0.0,
         min(src.count("\n"), 30) / 30.0]
    toks = ["max(", "min(", "x > ", "x < ", "== goal", "!= goal", "ord(c)",
            "d + 1", "d + 2", "len(s)", "max(c", "min(c"]
    f += [1.0 if t in src else 0.0 for t in toks]
    f += [1.0 if i == test_idx else 0.0 for i in range(4)]
    return np.array(f, dtype=np.float64)


def per_test_labels(src, fn, op):
    """返回每个测试是否通过的向量；不可执行算全 0。"""
    a, b = H.OPS[op]
    inputs = H.FUNCS[fn]["inputs"]
    n = len(inputs)
    out = [0.0] * n
    if a not in src:
        return out
    cand = src.replace(a, b)
    fname = re.search(r"def (\w+)\(", src).group(1)
    try:
        exp = [H.run_src(H.FUNCS[fn]["src"], fn, x) for x in inputs]
        got = [H.run_src(cand, fname, x) for x in inputs]
        return [1.0 if g == e else 0.0 for g, e in zip(got, exp)]
    except Exception:
        return out


def train(rows):
    X = np.array([feats(s, o, t) for s, o, t, _ in rows])
    Y = np.array([y for _, _, _, y in rows])
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(1500):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= 0.2 * (X.T @ (p - Y) / len(Y))
        b -= 0.2 * float((p - Y).mean())
    return (w, b)


def pred_all_pass(model, src, op, n_tests):
    w, b = model
    prob = 1.0
    for t in range(n_tests):
        x = feats(src, op, t)
        p = 1 / (1 + np.exp(-float(x @ w + b)))
        prob *= p
    return prob


def main():
    rng = random.Random(0)
    rows = []
    for fn in KNOWN:
        correct = H.FUNCS[fn]["src"]
        for inj in range(len(H.OPS)):
            buggy = inject(correct, inj)
            if buggy is None:
                continue
            for vi in range(6):
                vs = buggy.replace("def ", "def v%d_" % vi, 1).replace("\n", "\n    # v%d\n" % vi, 1)
                for cand in range(len(H.OPS)):
                    labs = per_test_labels(vs, fn, cand)
                    for t, y in enumerate(labs):
                        rows.append((vs, cand, t, y))
    print("train rows", len(rows), flush=True)

    # 留出函数评测：在 median / mode 上逐测试预测
    model = train(rows)
    w, b = model
    accs, ys = [], []
    for fn in NEW:
        for inj in range(len(H.OPS)):
            buggy = inject(H.FUNCS[fn]["src"], inj)
            if buggy is None:
                continue
            for cand in range(len(H.OPS)):
                labs = per_test_labels(buggy, fn, cand)
                for t, y in enumerate(labs):
                    p = 1 / (1 + np.exp(-float(feats(buggy, cand, t) @ w + b)))
                    accs.append(int((p > 0.5) == (y > 0.5)))
                    ys.append(y)
    ys = np.array(ys)
    acc_arr = np.array(accs)
    pos = ys > 0.5
    tpr = float(acc_arr[pos].mean()) if pos.any() else 0.0
    tnr = float(acc_arr[~pos].mean()) if (~pos).any() else 0.0
    res = {"n_train_rows": len(rows),
           "unseen_per_test_acc": round(float(acc_arr.mean()), 3),
           "unseen_majority": round(float(max(ys.mean(), 1 - ys.mean())), 3),
           "unseen_balanced_acc": round((tpr + tnr) / 2, 3),
           "unseen_tpr": round(tpr, 3), "unseen_tnr": round(tnr, 3),
           "pos_rate": round(float(ys.mean()), 3)}
    print(res, flush=True)

    # harness：用「预测全部通过的概率」排序
    memory = H.Memory()
    for _ in range(2):
        for _ in range(60):
            fns = rng.sample(KNOWN, rng.choice([1, 2]))
            H.run_task(H.build_task(fns, rng, [True] * len(fns)), "decompose", memory, learn=True)

    def run_effect(task):
        fail = []
        for idx, (fname, inputs, exp) in enumerate(task["checks"]):
            try:
                got = [H.run_src(task["src"], fname, a) for a in inputs]
                if got != exp:
                    fail.append(idx)
            except Exception:
                fail.append(idx)
        parts = H.parts_of(task["src"])
        ranks = []
        for i in fail:
            n = len(task["checks"][i][1])
            scores = [(pred_all_pass(model, parts[i], o, n), o) for o in range(len(H.OPS))]
            ranks.append([o for _, o in sorted(scores, reverse=True)][:2])
        order, pos = [], {}
        for combo in itertools.product(*[range(2) for _ in fail]):
            key = tuple(sorted(ranks[i][combo[i]] for i in range(len(fail))))
            pos[key] = sum(combo); order.append(key)
        order = sorted(set(order), key=lambda k: pos.get(k, 99))
        calls = 0
        for ops in order[:BUDGET]:
            calls += 1
            if H.try_ops(task, ops):
                return True, calls
        return False, calls

    stats = {}
    for label, funcs in (("seen", KNOWN), ("unseen", NEW)):
        wins, calls = 0, 0
        for _ in range(80):
            k = rng.choice([1, 2])
            t = H.build_task(rng.sample(funcs, k), rng, [True] * k)
            ok, c = run_effect(t)
            wins += int(ok); calls += c
        stats[label] = {"success": round(wins / 80, 3), "calls": round(calls / 80, 2)}
        print(label, stats[label], flush=True)
    res["harness"] = stats
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
