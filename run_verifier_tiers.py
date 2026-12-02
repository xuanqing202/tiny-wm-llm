"""验证器分级：便宜的检查先做（编译 → 单条测试 → 全测试），看能否省执行次数。

做法：对每个候选编辑，按层级逐级验证，任何一级失败就否决。
  第 0 级：compile（零成本）
  第 1..k 级：逐条测试
对照：
  · flat：每个候选都跑全部测试
  · tiered：逐级短路

指标：每题测试执行次数、成功率（以全部测试为准）。

用法：python run_verifier_tiers.py
"""
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "verifier_tiers.json")


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](*arg) if isinstance(arg, tuple) else ns[name](arg)


def compiles(src):
    try:
        compile(src, "<x>", "exec")
        return True
    except SyntaxError:
        return False


def main():
    rng = random.Random(0)
    res = {}
    for mode in ("flat", "tiered"):
        wins = execs = 0
        for module in (C, D):
            for seed in range(120, 220):
                src, inputs = module.gen_program(seed, rng)
                name = "f%d" % seed
                bname, bfn = module.BUGS[seed % len(module.BUGS)]
                buggy = bfn(src)
                exp = [run_src(src, name, a) for a in inputs]
                solved = False
                for ei in range(len(module.EDITS)):
                    cand = module.EDITS[ei][1](buggy)
                    ok = True
                    if mode == "tiered" and not compiles(cand):
                        execs += 0
                        ok = False
                    if ok:
                        for a, e in zip(inputs, exp):
                            execs += 1
                            try:
                                good = run_src(cand, name, a) == e
                            except Exception:
                                good = False
                            if not good:
                                ok = False
                                if mode == "tiered":
                                    break
                    if ok:
                        solved = True
                        break
                wins += int(solved)
        res[mode] = {"success": round(wins / 200, 3),
                     "test_execs_per_task": round(execs / 200, 2)}
        print(mode, res[mode], flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
