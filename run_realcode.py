"""更接近真实代码：多语句、带循环/条件的函数，检验效果模型是否仍然成立。

新增 4 个函数（比原 4 个更长、有循环/条件）：
  count_pos / first_neg / dist_ok / steps
训练：原 4 个 + 其中 2 个新函数；留出：另外 2 个新函数。
判据：
  · 逐测试平衡准确率是否仍接近 1；
  · harness 在留出函数上的 success@4 与验证器调用数。
"""
import itertools
import json
import os
import random
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import harness as H

OUT = os.path.join(BASE, "out", "realcode.json")
BUDGET = 4

NEW = {
    "count_pos": {
        "src": ("def count_pos(xs):\n"
                "    c = 0\n"
                "    for x in xs:\n"
                "        if x > 0:\n"
                "            c += 1\n"
                "    return c\n"),
        "inputs": [[1, -2, 3], [0, 0], [-1, -5], [4, 4, -1]],
        "bugs": [4],          # 正确片段 "x > 0" → 注入 "x < 0"
    },
    "first_neg": {
        "src": ("def first_neg(xs):\n"
                "    for i, x in enumerate(xs):\n"
                "        if x < 0:\n"
                "            return i\n"
                "    return -1\n"),
        "inputs": [[1, -2, 3], [1, 2], [-1], [0, -3, 4]],
        "bugs": [5],          # 正确片段 "x < 0" → 注入 "x > 0"
    },
    "dist_ok": {
        "src": ("def dist_ok(p, goal):\n"
                "    d = abs(p[0] - goal[0]) + abs(p[1] - goal[1])\n"
                "    return d == 0 or p == goal\n"),
        "inputs": [((1, 1), (1, 1)), ((0, 0), (3, 4)), ((2, 2), (2, 2))],
        "bugs": [2],          # 正确片段 "p == goal" → 注入 "p != goal"
    },
    "steps": {
        "src": ("def steps(n):\n"
                "    d = 0\n"
                "    while n > 0:\n"
                "        n -= 1\n"
                "        d += 1\n"
                "    return d + 1\n"),
        "inputs": [3, 5, 0],
        "bugs": [7],          # 正确片段 "d + 1" → 注入 "d + 2"
    },
}


def add_funcs():
    for k, v in NEW.items():
        H.FUNCS[k] = v


def feats(src, op, test_idx=0):
    a, b = H.OPS[op]
    f = [1.0 if b in src else 0.0, 1.0 if a in src else 0.0,
         min(src.count("\n"), 40) / 40.0]
    toks = ["max(", "min(", "x > ", "x < ", "== goal", "!= goal", "ord(c)",
            "d + 1", "d + 2", "len(s)", "max(c", "min(c", "for ", "while ", "if "]
    f += [1.0 if t in src else 0.0 for t in toks]
    return np.array(f, dtype=np.float64)


def labels(src, fn, op):
    a, b = H.OPS[op]
    ins = H.FUNCS[fn]["inputs"]
    out = [0.0] * len(ins)
    if a not in src:
        return out
    cand = src.replace(a, b)
    fname = re.search(r"def (\w+)\(", src).group(1)
    try:
        exp = [H.run_src(H.FUNCS[fn]["src"], fn, x) for x in ins]
        got = [H.run_src(cand, fname, x) for x in ins]
        return [1.0 if g == e else 0.0 for g, e in zip(got, exp)]
    except Exception:
        return out


def build_rows(funcs):
    rows = []
    for fn in funcs:
        correct = H.FUNCS[fn]["src"]
        for inj in H.FUNCS[fn]["bugs"]:
            a, b = H.OPS[inj]
            buggy = correct.replace(b, a)
            for vi in range(6):
                vs = buggy.replace("def ", "def v%d_" % vi, 1).replace("\n", "\n    # v%d\n" % vi, 1)
                for cand in range(len(H.OPS)):
                    for t, y in enumerate(labels(vs, fn, cand)):
                        rows.append((vs, cand, t, y))
    return rows


def fit(rows):
    X = np.array([feats(s, o, t) for s, o, t, _ in rows])
    Y = np.array([y for _, _, _, y in rows])
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(1500):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= 0.2 * (X.T @ (p - Y) / len(Y))
        b -= 0.2 * float((p - Y).mean())
    return w, b


def main():
    add_funcs()
    rng = random.Random(0)
    train_fn = ["count_pos", "dist_ok"]                    # 新函数里选两个训练
    held_fn = ["first_neg", "steps"]                       # 两个留出
    rows = build_rows(["wilson", "bfs_dist", "total", "shift"] + train_fn)
    w, b = fit(rows)
    print("train rows", len(rows), "train funcs", 6, "held funcs", held_fn, flush=True)

    # 留出函数：逐测试
    accs, ys = [], []
    for fn in held_fn:
        for inj in H.FUNCS[fn]["bugs"]:
            a, bb = H.OPS[inj]
            buggy = H.FUNCS[fn]["src"].replace(bb, a)
            for cand in range(len(H.OPS)):
                for t, y in enumerate(labels(buggy, fn, cand)):
                    p = 1 / (1 + np.exp(-float(feats(buggy, cand, t) @ w + b)))
                    accs.append(int((p > 0.5) == (y > 0.5)))
                    ys.append(y)
    acc = np.array(accs); ys = np.array(ys)
    pos = ys > 0.5
    tpr = float(acc[pos].mean()) if pos.any() else 0.0
    tnr = float(acc[~pos].mean()) if (~pos).any() else 0.0
    res = {"n_train_rows": len(rows),
           "held_acc": round(float(acc.mean()), 3),
           "held_majority": round(float(max(ys.mean(), 1 - ys.mean())), 3),
           "held_balanced_acc": round((tpr + tnr) / 2, 3),
           "pos_rate": round(float(ys.mean()), 3)}
    print(res, flush=True)

    # harness：在留出函数上
    def run_effect(task):
        fail = []
        for idx, (fname, inputs, exp) in enumerate(task["checks"]):
            try:
                got = [H.run_src(task["src"], fname, x) for x in inputs]
                if got != exp:
                    fail.append(idx)
            except Exception:
                fail.append(idx)
        parts = H.parts_of(task["src"])
        ranks = []
        for i in fail:
            scores = []
            for o in range(len(H.OPS)):
                prob = 1.0
                for t in range(len(task["checks"][i][1])):
                    prob *= 1 / (1 + np.exp(-float(feats(parts[i], o, t) @ w + b)))
                scores.append((prob, o))
            ranks.append([o for _, o in sorted(scores, reverse=True)][:2])
        order, pos_ = [], {}
        for combo in itertools.product(*[range(2) for _ in fail]):
            key = tuple(sorted(ranks[i][combo[i]] for i in range(len(fail))))
            pos_[key] = sum(combo); order.append(key)
        order = sorted(set(order), key=lambda k: pos_.get(k, 99))
        calls = 0
        for ops in order[:BUDGET]:
            calls += 1
            if H.try_ops(task, ops):
                return True, calls
        return False, calls

    wins, calls = 0, 0
    N = 80
    for _ in range(N):
        k = rng.choice([1, 2])
        fns = rng.sample(held_fn, min(k, len(held_fn)))
        t = H.build_task(fns, rng, [True] * len(fns))
        ok, c = run_effect(t)
        wins += int(ok); calls += c
    res["harness_held"] = {"success": round(wins / N, 3), "calls": round(calls / N, 2)}
    print("harness held", res["harness_held"], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
