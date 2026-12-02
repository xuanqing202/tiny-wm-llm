"""步骤 A：把「算子效果模型」接进 harness，替代签名记忆做预测器。

训练：4 个已知函数 × 10 个注入算子 × 10 个变体 × 10 个候选算子（800 样本），
      特征是「候选算子的目标片段/来源片段是否在源码里」等结构特征。
评测：
  · seen：已知函数上的任务；
  · unseen：median / mode（训练时从未出现）；
对照：random / memory（签名记忆）/ effect（效果模型）/ effect+memory。

用法：python run_effect_harness.py
"""
import itertools
import json
import os
import random
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "effect_harness.json")
sys.path.insert(0, BASE)
from core import harness as H

KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NEW = ["median", "mode"]
BUDGET = 4


def inject(src, op):
    a, b = H.OPS[op]
    return src.replace(b, a) if b in src else None


def make_variant(src, idx):
    s = src.replace("def ", "def v%d_" % idx, 1)
    return s.replace("\n", "\n    # v%d\n" % idx, 1)


def feats(src, op):
    a, b = H.OPS[op]
    f = [1.0 if b in src else 0.0, 1.0 if a in src else 0.0,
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


def train_effect_model():
    rows = []
    for fn in KNOWN:
        correct = H.FUNCS[fn]["src"]
        for inj in range(len(H.OPS)):
            buggy = inject(correct, inj)
            if buggy is None:
                continue
            for vi in range(10):
                vs = make_variant(buggy, vi)
                for cand in range(len(H.OPS)):
                    rows.append((vs, cand, run_label(vs, fn, cand)))
    X = np.array([feats(s, o) for s, o, _ in rows])
    Y = np.array([y for _, _, y in rows])
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(1500):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= 0.2 * (X.T @ (p - Y) / len(Y))
        b -= 0.2 * float((p - Y).mean())
    acc = float((((X @ w + b) > 0) == (Y > 0.5)).mean())
    return (w, b), round(acc, 3), len(Y)


def effect_rank(model, src):
    w, b = model
    scores = []
    for o in range(len(H.OPS)):
        x = feats(src, o)
        scores.append((float(x @ w + b), o))
    return [o for _, o in sorted(scores, reverse=True)]


def make_tasks(rng, n, funcs):
    out = []
    for _ in range(n):
        k = rng.choice([1, 2])
        chosen = rng.sample(funcs, min(k, len(funcs)))
        out.append(H.build_task(chosen, rng, [True] * len(chosen)))
    return out


def run_effect(task, model, memory, use_memory):
    fail, parts = [], H.parts_of(task["src"])
    for idx, (fname, inputs, exp) in enumerate(task["checks"]):
        try:
            got = [H.run_src(task["src"], fname, a) for a in inputs]
            if got != exp:
                fail.append(idx)
        except Exception:
            fail.append(idx)
    ranks = []
    for i in fail:
        r = effect_rank(model, parts[i])
        if use_memory:
            m = memory.rank_single(H.signature(parts[i]))
            score = {o: 0.0 for o in range(len(H.OPS))}
            for pos, o in enumerate(r):
                score[o] += (len(r) - pos) / len(r)
            for pos, o in enumerate(m):
                score[o] += (len(m) - pos) / len(m)
            r = sorted(range(len(H.OPS)), key=lambda o: -score[o])
        ranks.append(r[:2])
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


def run_simple(task, strategy, memory):
    order = H.rank_random(task) if strategy == "random" else H.rank_decompose(task, memory)
    calls = 0
    for ops in order[:H.BUDGET]:
        calls += 1
        if H.try_ops(task, ops):
            return True, calls
    return False, calls


def main():
    rng = random.Random(0)
    model, train_acc, n_train = train_effect_model()
    print("effect model train acc", train_acc, "samples", n_train, flush=True)

    memory = H.Memory()
    for _ in range(3):
        for _ in range(90):
            fns = rng.sample(KNOWN, rng.choice([1, 2]))
            H.run_task(H.build_task(fns, rng, [True] * len(fns)), "decompose", memory, learn=True)

    res = {"effect_train_acc": train_acc, "n_train": n_train}
    for label, funcs in (("seen", KNOWN), ("unseen", NEW)):
        tasks = make_tasks(rng, 80, funcs)
        stats = {}
        for name in ("random", "memory", "effect", "effect+memory"):
            wins, calls = 0, 0
            for t in tasks:
                if name == "random":
                    ok, c = run_simple(t, "random", None)
                elif name == "memory":
                    ok, c = run_simple(t, "decompose", memory)
                elif name == "effect":
                    ok, c = run_effect(t, model, memory, use_memory=False)
                else:
                    ok, c = run_effect(t, model, memory, use_memory=True)
                wins += int(ok); calls += c
            stats[name] = {"success": round(wins / len(tasks), 3),
                           "calls": round(calls / len(tasks), 2)}
        res[label] = stats
        print(label, stats, flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
