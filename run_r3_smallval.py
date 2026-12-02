"""R3''：闸门在「更小、更偏的验证集」和「假阴性」下的表现。

因素：
  · 噪声类型：假阳性 5% / 假阴性 5% / 两者各 5%；
  · 验证集大小：150（大）vs 30（小）；
  · 对照：ungated vs gated。

预期：小验证集时闸门会被噪声带偏（把噪声当成改进接受），成绩反而不如大验证集。

用法：python run_r3_smallval.py
"""
import copy
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import harness as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "r3_smallval.json")
KNOWN = ["wilson", "bfs_dist", "total", "shift"]


def make_tasks(rng, n, funcs):
    out = []
    for _ in range(n):
        k = rng.choice([1, 2, 3])
        chosen = rng.sample(funcs, min(k, len(funcs)))
        out.append(H.build_task(chosen, rng, [True] * len(chosen)))
    return out


def evaluate_clean(tasks, memory):
    wins = sum(int(H.run_task(t, "decompose", memory, learn=False, noise=0.0, fn_rate=0.0))
               for t in tasks)
    return round(wins / len(tasks), 3)


def run_case(rng, val_size, fp, fn):
    val = make_tasks(rng, val_size, KNOWN)
    out = {}
    for gated in (False, True):
        mem = H.Memory()
        best = -1.0
        rows = []
        for r in range(4):
            snap = copy.deepcopy(mem) if gated else None
            for t in make_tasks(rng, 90, KNOWN):
                H.run_task(t, "decompose", mem, learn=True, noise=fp, fn_rate=fn)
            ev = evaluate_clean(val, mem)
            if gated:
                if ev >= best + 0.005:
                    best = ev
                else:
                    mem = snap
                    ev = evaluate_clean(val, mem)
            rows.append(ev)
        out["gated" if gated else "ungated"] = rows
    return out


def main():
    rng = random.Random(0)
    res = {}
    for val_size in (150, 30):
        for name, (fp, fn) in {"fp5": (0.05, 0.0), "fn5": (0.0, 0.05), "both5": (0.05, 0.05)}.items():
            key = "val%d_%s" % (val_size, name)
            res[key] = run_case(rng, val_size, fp, fn)
            print(key, res[key], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
