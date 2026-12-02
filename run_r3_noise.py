"""R3'：在有噪声的验收下测保留闸门。

设置：
  · 训练时 15% 的尝试会被「测试抖动」判成假阳性（memory 会学错）；
  · 验证集是**干净**的固定 150 题；
  · 对照：ungated（每轮都提交）vs gated（干净验证集变好才提交）。

预期：噪声让 ungated 的记忆被污染、干净验证集成绩下降；gated 能挡住。

用法：python run_r3_noise.py
"""
import copy
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import harness as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "r3_noise.json")
KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NOISE = 0.05


def make_tasks(rng, n, funcs, max_k=3):
    out = []
    for _ in range(n):
        k = rng.choice(list(range(1, max_k + 1)))
        chosen = rng.sample(funcs, min(k, len(funcs)))
        out.append(H.build_task(chosen, rng, [True] * len(chosen)))
    return out


def evaluate_clean(tasks, memory):
    wins = 0
    for t in tasks:
        ok = H.run_task(t, "decompose", memory, learn=False, novelty=False, noise=0.0)
        wins += int(ok)
    return round(wins / len(tasks), 3)


def train_round(rng, memory, n=90, NOISE=0.05):
    for t in make_tasks(rng, n, KNOWN):
        H.run_task(t, "decompose", memory, learn=True, novelty=False, noise=NOISE)


def main():
    rng = random.Random(0)
    val = make_tasks(rng, 150, KNOWN)
    res = {}
    for NOISE in (0.05, 0.10):
        res[str(NOISE)] = run_case(rng, val, NOISE)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


def run_case(rng, val, NOISE):
    res = {}
    for gated in (False, True):
        mem = H.Memory()
        best = -1.0
        rows = []
        for r in range(5):
            snap = copy.deepcopy(mem) if gated else None
            train_round(rng, mem, NOISE=NOISE)
            ev = evaluate_clean(val, mem)
            if gated:
                if ev >= best + 0.005:
                    best = ev
                else:
                    mem = snap
                    ev = evaluate_clean(val, mem)
            rows.append({"round": r + 1, "clean_val": ev})
            print("R3'", "gated" if gated else "ungated", rows[-1], flush=True)
        res["gated" if gated else "ungated"] = rows
    return res


if __name__ == "__main__":
    main()
