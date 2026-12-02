"""R0 + R1：先复现基线（random/flat/decompose），再加记忆。

R0：三种策略都不学习，混合形状（1–3 个函数，全部有 bug）。
R1：加签名记忆，逐轮训练，每轮末在留出题（冻结）上评测。

用法：python run_r0_r1.py
"""
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import harness as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "r0_r1.json")
NAMES = list(H.FUNCS)
SHAPES = [1, 2, 3]


def make_tasks(rng, n):
    out = []
    for _ in range(n):
        k = rng.choice(SHAPES)
        fns = rng.sample(NAMES, min(k, len(NAMES)))
        out.append(H.build_task(fns, rng, [True] * len(fns)))
    return out


def evaluate(tasks, strategy, memory=None):
    wins = 0
    by = {}
    for t in tasks:
        ok = H.run_task(t, strategy, memory, learn=False)
        wins += int(ok)
        by.setdefault(len(t["ops"]), []).append(int(ok))
    return {"success": round(wins / len(tasks), 3),
            "by_shape": {k: round(st.mean(v), 3) for k, v in sorted(by.items())}}


def main():
    rng = random.Random(0)
    res = {}

    # ---- R0：冻结评测，与训练无关 ----
    eval_tasks = make_tasks(rng, 120)
    for strat in ("random", "flat", "decompose"):
        res["R0_" + strat] = evaluate(eval_tasks, strat)
        print("R0", strat, res["R0_" + strat], flush=True)

    # ---- R1：逐轮学习 ----
    memory = H.Memory()
    rows = []
    for r in range(3):
        train = make_tasks(rng, 90)
        for t in train:
            H.run_task(t, "decompose", memory, learn=True)
        held = make_tasks(rng, 60)
        row = evaluate(held, "decompose", memory)
        row["round"] = r + 1
        rows.append(row)
        print("R1 round", row, flush=True)
    res["R1_decompose_memory"] = rows

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
