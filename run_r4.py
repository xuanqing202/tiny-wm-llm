"""R4：跨函数族的迁移测试——签名记忆能不能迁移到「没见过的函数」？

训练：4 个已知函数（wilson / bfs_dist / total / shift）。
留出：2 个没见过的函数（median / mode），它们与训练函数**共享算子库**，但签名不同。
对照：
  · 无记忆（random）
  · 记忆（无新颖性）——旧先验套到新函数
  · 记忆 + 新颖性——签名没见过就退回探索

判据：如果记忆能跨函数迁移，记忆组应显著高于 random。

用法：python run_r4.py
"""
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import harness as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "r4.json")
KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NEW = ["median", "mode"]


def make_tasks(rng, n, funcs):
    out = []
    for _ in range(n):
        k = rng.choice([1, 2])
        chosen = rng.sample(funcs, min(k, len(funcs)))
        out.append(H.build_task(chosen, rng, [True] * len(chosen)))
    return out


def evaluate(tasks, memory, novelty):
    wins = 0
    for t in tasks:
        ok = H.run_task(t, "decompose", memory, learn=False, novelty=novelty)
        wins += int(ok)
    return round(wins / len(tasks), 3)


def main():
    rng = random.Random(0)
    memory = H.Memory()
    for _ in range(3):
        for t in make_tasks(rng, 90, KNOWN):
            H.run_task(t, "decompose", memory, learn=True, novelty=False)

    held = make_tasks(rng, 80, NEW)
    res = {
        "random": evaluate(held, None, novelty=False),
        "memory_no_novelty": evaluate(held, memory, novelty=False),
        "memory_with_novelty": evaluate(held, memory, novelty=True),
        "n_held": len(held),
    }
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
