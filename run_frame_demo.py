"""归一框架 demo：用 C/D 族任务跑一次完整循环。

Artifact  = 规则表（结构签名 → 编辑顺序）
Detector  = 分数低于阈值（或规则为空）
Proposer  = 从训练任务统计签名→编辑
Writer    = 写规则表
Guard     = 留出集分数严格变好

用法：python run_frame_demo.py
"""
import json
import os
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D
from frame.loop import (DictArtifact, EmptyRuleDetector, Loop, BetterGuard, Proposer, Writer)

OUT = os.path.join(BASE, "out", "frame_demo.json")
BUDGET = 3


def build(module, seeds):
    import random
    rng = random.Random(0)
    out = []
    for seed in seeds:
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        out.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs,
                    "sig": tuple(module.defect_bits(bfn(src)))})
    return out


def score(artifact, tasks, module):
    """按规则表排序编辑，预算 3 次，返回成功率。"""
    rules = artifact.read()
    wins = 0
    for t in tasks:
        order = rules.get(t["sig"], list(range(len(module.EDITS))))
        for ei in order[:BUDGET]:
            if module.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return {"score": wins / len(tasks)}


class SigProposer(Proposer):
    def __init__(self, train, module):
        self.train = train
        self.module = module

    def propose(self, state, artifact):
        hits = defaultdict(lambda: defaultdict(int))
        for t in self.train:
            for ei in range(len(self.module.EDITS)):
                if self.module.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                    hits[t["sig"]][ei] += 1
        rules = {sig: sorted(c, key=lambda e: -c[e]) + [e for e in range(len(self.module.EDITS))
                                                       if e not in c]
                 for sig, c in hits.items()}
        return [rules]


def main():
    res = {}
    for name, module in (("C", C), ("D", D)):
        train = build(module, range(0, 120))
        val = build(module, range(120, 160))
        empty = DictArtifact({})
        ev = lambda art: score(art, val, module)
        state = ev(empty)
        loop = Loop(empty, EmptyRuleDetector(), SigProposer(train, module), Writer(), BetterGuard())
        rec = loop.step({"score": state["score"]}, ev)
        res[name] = {"before": round(state["score"], 3),
                     "after": round(rec["score"], 3),
                     "modified": rec["modified"],
                     "rules": len(empty.read())}
        print(name, res[name], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
