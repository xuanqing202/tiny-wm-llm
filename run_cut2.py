"""第二刀：同一个循环里，两种「What/How」的同预算对比。

A 规则写：结构签名 → 编辑顺序（离散表，零梯度）
B 参数写：小 MLP 给 (缺陷位, 编辑) 打分，用梯度训练 K 步

两者用同一训练集、同一留出集、同一预算（每题 3 次编辑尝试）。
指标：留出集 success@3、训练/写入耗时。

用法：python run_cut2.py
"""
import json
import os
import random
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "cut2.json")
BUDGET = 3


def build(module, seeds):
    rng = random.Random(0)
    out = []
    for seed in seeds:
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        buggy = bfn(src)
        out.append({"src": buggy, "correct": src, "name": name, "inputs": inputs,
                    "sig": np.array(module.defect_bits(buggy), dtype=np.float32)})
    return out


def label(module, task, ei):
    return 1.0 if module.fixes(task["src"], task["correct"], task["name"], task["inputs"], ei) else 0.0


def rule_table(module, train):
    from collections import defaultdict
    hits = defaultdict(lambda: defaultdict(int))
    for t in train:
        sig = tuple(int(x) for x in t["sig"])
        for ei in range(len(module.EDITS)):
            hits[sig][ei] += int(label(module, t, ei))
    return {sig: sorted(c, key=lambda e: -c[e]) + [e for e in range(len(module.EDITS)) if e not in c]
            for sig, c in hits.items()}


def eval_rules(module, rules, tasks):
    wins = 0
    for t in tasks:
        order = rules.get(tuple(int(x) for x in t["sig"]), list(range(len(module.EDITS))))
        for ei in order[:BUDGET]:
            if module.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return wins / len(tasks)


class MLP:
    def __init__(self, nin, hidden=32):
        self.W1 = np.random.randn(nin, hidden) * 0.1
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, 1) * 0.1
        self.b2 = np.zeros(1)

    def forward(self, X):
        h = np.tanh(X @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).ravel(), h

    def step(self, X, y, lr=0.05):
        p, h = self.forward(X)
        p = 1 / (1 + np.exp(-np.clip(p, -30, 30)))
        d = (p - y) / len(y)
        gW2 = h.T @ d[:, None]; gb2 = d.sum()
        dh = np.outer(d, self.W2.ravel()) * (1 - h ** 2)
        gW1 = X.T @ dh; gb1 = dh.sum(0)
        self.W1 -= lr * gW1; self.b1 -= lr * gb1
        self.W2 -= lr * gW2; self.b2 -= lr * gb2


def feats(sig, ei, n_edits):
    oh = np.zeros(n_edits, dtype=np.float32); oh[ei] = 1.0
    return np.concatenate([sig, oh])


def train_mlp(module, train, steps=400, batch=64):
    rng = random.Random(0)
    rows = []
    for t in train:
        for ei in range(len(module.EDITS)):
            rows.append((feats(t["sig"], ei, len(module.EDITS)), label(module, t, ei)))
    X = np.array([r[0] for r in rows]); Y = np.array([r[1] for r in rows])
    m = MLP(X.shape[1])
    for _ in range(steps):
        idx = [rng.randrange(len(rows)) for _ in range(batch)]
        m.step(X[idx], Y[idx])
    return m


def eval_mlp(module, m, tasks):
    wins = 0
    n = len(module.EDITS)
    for t in tasks:
        scores = []
        for ei in range(n):
            s, _ = m.forward(feats(t["sig"], ei, n)[None, :])
            scores.append((float(s[0]), ei))
        order = [ei for _, ei in sorted(scores, reverse=True)]
        for ei in order[:BUDGET]:
            if module.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return wins / len(tasks)


def main():
    res = {}
    for name, module in (("C", C), ("D", D)):
        train = build(module, range(0, 120))
        val = build(module, range(120, 160))

        t0 = time.perf_counter()
        rules = rule_table(module, train)
        t_rules = time.perf_counter() - t0
        s_rules = eval_rules(module, rules, val)

        t0 = time.perf_counter()
        mlp = train_mlp(module, train)
        t_mlp = time.perf_counter() - t0
        s_mlp = eval_mlp(module, mlp, val)

        res[name] = {"rule_write": {"success": round(s_rules, 3), "train_s": round(t_rules, 3)},
                     "param_write": {"success": round(s_mlp, 3), "train_s": round(t_mlp, 3)}}
        print(name, res[name], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
