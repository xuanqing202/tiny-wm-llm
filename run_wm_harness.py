"""把世界模型接进 harness：用「前向预测」给候选排序，减少验证器调用。

世界模型（WM）：逻辑回归，输入「半边的源码特征 + 候选算子」，输出 P(这个算子能修好这一半)。
训练数据：在已知函数上枚举「半边 × 算子」，跑一次测试得到标签（这是唯一一次「真实执行」的成本）。
用法：
  · 用 WM 给每个失败半边的算子排序（top-2 → 笛卡尔积）；
  · 验证器只负责确认，不再负责搜索。
对照：
  · random      随机序
  · memory      签名记忆（现有机制）
  · wm          只用世界模型
  · wm+memory   两者取平均分

指标：success@4，以及「搜索阶段」的验证器调用次数。

用法：python run_wm_harness.py
"""
import itertools
import json
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "wm_harness.json")
BUDGET = 4
KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NEW = ["median", "mode"]

sys.path.insert(0, BASE)
from core import harness as H


# ---------------- 特征 ----------------
def part_feats(src, op_id):
    toks = ["max(0.0", "min(1.0", "min(0.0", "max(1.0", "x > 0", "x < 0",
            "p == goal", "p != goal", "ord(c)", "d + 1", "d + 2", "len(s)",
            "max(c, key", "min(c, key", "return", "sorted", "sum("]
    f = [1.0 if t in src else 0.0 for t in toks]
    f += [1.0 if i == op_id else 0.0 for i in range(len(H.OPS))]
    f.append(min(src.count("\n"), 20) / 20.0)
    return np.array(f, dtype=np.float64)


class WM:
    def __init__(self, dim):
        self.w = np.zeros(dim)
        self.b = 0.0

    def p(self, x):
        z = float(x @ self.w + self.b)
        return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))

    def fit(self, X, Y, steps=500, lr=0.2):
        for _ in range(steps):
            P = 1.0 / (1.0 + np.exp(-np.clip(X @ self.w + self.b, -30, 30)))
            g = X.T @ (P - Y) / len(Y)
            self.w -= lr * g
            self.b -= lr * float((P - Y).mean())


def collect(model=None):
    """枚举「已知函数的每一半 × 每个算子」，记录是否修好。"""
    X, Y = [], []
    rng = random.Random(0)
    for fn in KNOWN:
        src = H.FUNCS[fn]["src"]
        for op in range(len(H.OPS)):
            task = H.build_task([fn], rng, [True])
            # 直接测：这个算子能否修好该函数
            fixed = task["src"]
            a, b = H.OPS[op]
            cand = fixed.replace(a, b)
            ok = False
            try:
                got = [H.run_src(cand, task["checks"][0][0], arg) for arg in task["checks"][0][1]]
                ok = got == task["checks"][0][2]
            except Exception:
                ok = False
            X.append(part_feats(src, op))
            Y.append(1.0 if ok else 0.0)
    return np.array(X), np.array(Y)


def rank_wm(wm, src):
    scores = [(wm.p(part_feats(src, o)), o) for o in range(len(H.OPS))]
    return [o for _, o in sorted(scores, reverse=True)]


def run_task(task, strategy, wm=None, memory=None):
    fail_idx, parts = [], []
    for idx, (fname, inputs, exp) in enumerate(task["checks"]):
        parts.append(H.parts_of(task["src"])[idx])
        try:
            got = [H.run_src(task["src"], fname, a) for a in inputs]
            if got != exp:
                fail_idx.append(idx)
        except Exception:
            fail_idx.append(idx)
    if strategy == "random":
        ranks = [random.sample(range(len(H.OPS)), len(H.OPS)) for _ in fail_idx]
    elif strategy == "memory":
        ranks = [memory.rank_single(H.signature(parts[i])) for i in fail_idx]
    elif strategy == "wm":
        ranks = [rank_wm(wm, parts[i]) for i in fail_idx]
    else:
        ranks = []
        for i in fail_idx:
            sig = H.signature(parts[i])
            m = memory.rank_single(sig)
            w = rank_wm(wm, parts[i])
            score = {o: 0.0 for o in range(len(H.OPS))}
            for pos, o in enumerate(w):
                score[o] += (len(w) - pos) / len(w)
            for pos, o in enumerate(m):
                score[o] += (len(m) - pos) / len(m)
            ranks.append(sorted(range(len(H.OPS)), key=lambda o: -score[o]))
    order = []
    pos = {}
    for combo in itertools.product(*[range(2) for _ in fail_idx]):
        key = tuple(sorted(ranks[i][combo[i]] for i in range(len(fail_idx))))
        pos[key] = sum(combo); order.append(key)
    order = sorted(set(order), key=lambda k: pos.get(k, 99))
    calls = 0
    for ops in order[:BUDGET]:
        calls += 1
        if H.try_ops(task, ops):
            return True, calls
    return False, calls


def main():
    rng = random.Random(0)
    X, Y = collect()
    wm = WM(X.shape[1]); wm.fit(X, Y)
    acc = float(((wm.p(X.reshape(-1, X.shape[1])) > 0.5) if False else
                 ((X @ wm.w + wm.b) > 0)).mean() * 0 + 0.0)
    pred = (X @ wm.w + wm.b) > 0
    print("WM train acc", round(float((pred == (Y > 0.5)).mean()), 3), flush=True)

    memory = H.Memory()
    for _ in range(3):
        for _ in range(90):
            fns = rng.sample(KNOWN, rng.choice([1, 2]))
            t = H.build_task(fns, rng, [True] * len(fns))
            H.run_task(t, "decompose", memory, learn=True)

    def eval_tasks(seen):
        tasks = []
        for _ in range(80):
            pool = KNOWN if seen else NEW
            k = rng.choice([1, 2])
            fns = rng.sample(pool, k)
            tasks.append(H.build_task(fns, rng, [True] * k))
        return tasks

    res = {}
    for seen in (True, False):
        tasks = eval_tasks(seen)
        for name in ("random", "memory", "wm", "wm+memory"):
            wins, calls = 0, 0
            for t in tasks:
                ok, c = run_task(t, name, wm, memory)
                wins += int(ok); calls += c
            res[("%s" % ("seen" if seen else "unseen")) + "_" + name] = {
                "success": round(wins / len(tasks), 3),
                "calls_per_task": round(calls / len(tasks), 2)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
