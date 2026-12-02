"""验证器的深度：它的判别力决定系统上限。

实验：用「少量测试」当可见验证器，选出一个一致的编辑，再用**全部测试**检验。
  · 可见测试数 k = 1/2/3/4
  · 指标：在全测试集上的通过率（= 真成功率）

预测：k 越小，越容易「假通过」（对可见测试过拟合），真成功率越低。

用法：python run_verifier_depth.py
"""
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "verifier_depth.json")


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](*arg) if isinstance(arg, tuple) else ns[name](arg)


def main():
    rng = random.Random(0)
    stats = {}
    for k in (1, 2, 3, 4):
        wins = accepts = 0
        for module in (C, D):
            for seed in range(120, 220):
                src, inputs = module.gen_program(seed, rng)
                name = "f%d" % seed
                bname, bfn = module.BUGS[seed % len(module.BUGS)]
                buggy = bfn(src)
                exp = [run_src(src, name, a) for a in inputs]
                vis = list(zip(inputs[:k], exp[:k]))
                chosen = None
                for ei in range(len(module.EDITS)):
                    cand = module.EDITS[ei][1](buggy)
                    try:
                        if all(run_src(cand, name, a) == e for a, e in vis):
                            chosen = cand
                            break
                    except Exception:
                        continue
                if chosen is None:
                    continue
                accepts += 1
                try:
                    got = [run_src(chosen, name, a) for a in inputs]
                    wins += int(got == exp)
                except Exception:
                    pass
        stats["k=%d" % k] = {"accepts": accepts,
                             "true_success_rate": round(wins / accepts, 3) if accepts else 0.0}
        print(stats["k=%d" % k], flush=True)

    json.dump(stats, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
