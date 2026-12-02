"""R2 + R3：新颖性检测 + 保留闸门。

R2：训练只用 4 个已知函数，评测里加入「从未见过」的 median；
    比较「记忆（无新颖性）」与「记忆 + 新颖性（签名没见过就退回探索）」。
R3：保留闸门——每轮训练后先评测，只有变好才提交记忆更新。

用法：python run_r2_r3.py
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
OUT = os.path.join(BASE, "out", "r2_r3.json")
KNOWN = ["wilson", "bfs_dist", "total", "shift"]
NOVEL = "median"


def make_tasks(rng, n, funcs):
    out = []
    for _ in range(n):
        k = rng.choice([1, 2, 3])
        chosen = rng.sample(funcs, min(k, len(funcs)))
        out.append(H.build_task(chosen, rng, [True] * len(chosen)))
    return out


def evaluate(tasks, memory, novelty):
    wins = 0
    by = {}
    for t in tasks:
        ok = H.run_task(t, "decompose", memory, learn=False, novelty=novelty)
        wins += int(ok)
        by.setdefault(len(t["ops"]), []).append(int(ok))
    return {"success": round(wins / len(tasks), 3),
            "by_shape": {k: round(st.mean(v), 3) for k, v in sorted(by.items())}}


def train_round(rng, memory, n=90):
    for t in make_tasks(rng, n, KNOWN):
        H.run_task(t, "decompose", memory, learn=True, novelty=False)


def main():
    rng = random.Random(0)
    res = {}

    # ---------- R2：先训练到熟练，再看新函数 ----------
    memory = H.Memory()
    for _ in range(3):
        train_round(rng, memory)

    novel_tasks = make_tasks(rng, 60, KNOWN + [NOVEL])
    novel_only = [t for t in novel_tasks if any(NOVEL in t["src"] for _ in [0])]
    # 只保留包含 median 的任务
    novel_only = []
    for t in novel_tasks:
        if "median" in t["src"]:
            novel_only.append(t)
    if len(novel_only) < 10:
        novel_only = make_tasks(rng, 40, [NOVEL])

    res["R2_no_novelty"] = evaluate(novel_only, memory, novelty=False)
    res["R2_with_novelty"] = evaluate(novel_only, memory, novelty=True)
    res["R2_random"] = evaluate(novel_only, None, novelty=False)
    print("R2", {k: res[k]["success"] for k in ("R2_no_novelty", "R2_with_novelty", "R2_random")},
          flush=True)

    # ---------- R3：保留闸门（固定验证集） ----------
    val_fixed = make_tasks(rng, 100, KNOWN)
    for gated in (False, True):
        mem = H.Memory()
        best = -1.0
        rows = []
        for r in range(4):
            snap = copy.deepcopy(mem) if gated else None
            train_round(rng, mem)
            ev = evaluate(val_fixed, mem, novelty=False)
            if gated:
                if ev["success"] >= best:
                    best = ev["success"]
                else:
                    mem = snap          # 回滚
                    ev = evaluate(val_fixed, mem, novelty=False)
            rows.append({"round": r + 1, **ev})
            print("R3", "gated" if gated else "ungated", rows[-1], flush=True)
        res["R3_gated" if gated else "R3_ungated"] = rows

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
