"""扩展实验：8 类缺陷下，跨代累积能走多少代。

每一代只接触一类缺陷；评测集是 8 类混合（固定 240 题），预算 4。
每代结束：合并经验 → 重写 selfmod/strategy.py → 评测。

用法：python run_expand.py
"""
import importlib
import json
import os
import random
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus2 as C

OUT = os.path.join(BASE, "out", "expand.json")
STRAT = os.path.join(BASE, "selfmod", "strategy.py")
BUDGET = 4
N_EDITS = len(C.EDITS)


def make(seed_lo, seed_hi, types=None):
    rng = random.Random(0)
    out = []
    for seed in range(seed_lo, seed_hi):
        bi = seed % len(C.BUGS)
        if types is not None and bi not in types:
            continue
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = C.BUGS[bi]
        buggy = bfn(src)
        out.append({"seed": seed, "src": buggy, "correct": src, "name": name,
                    "inputs": inputs, "edit": C.BUG_EDIT[bname]})
    return out


def evaluate(tasks, order_fn):
    wins = calls = 0
    for t in tasks:
        sig = C.signature(t["src"])
        for ei in order_fn(sig)[:BUDGET]:
            calls += 1
            if C.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return round(wins / len(tasks), 3), round(calls / len(tasks), 2)


def write_strategy(rules):
    lines = ['"""自修改策略文件 —— 由 harness 生成/改写，不要手改。"""', "", "RULES = {"]
    for k, v in sorted(rules.items()):
        lines.append("    %r: %r," % (tuple(int(x) for x in k), list(v)))
    lines += ["}", "DEFAULT = list(range(%d))" % N_EDITS, "BUDGET = %d" % BUDGET, "", "",
              "def order(sig):",
              "    key = tuple(int(x) for x in sig)",
              "    out = list(RULES[key]) if key in RULES else list(DEFAULT)",
              "    for e in DEFAULT:",
              "        if e not in out:",
              "            out.append(e)",
              "    return out", ""]
    open(STRAT, "w", encoding="utf-8").write("\n".join(lines))


def main():
    import sys as _sys
    shift = int(_sys.argv[1]) if len(_sys.argv) > 1 else 9000
    rng = random.Random(1)
    eval_tasks = make(shift, shift + 240)

    write_strategy({})
    importlib.invalidate_caches()
    mod = importlib.import_module("selfmod.strategy"); importlib.reload(mod)
    base = evaluate(eval_tasks, mod.order)
    rows = [{"gen": 0, "type": "-", "success": base[0], "calls": base[1], "rules": 0}]
    print("gen0", rows[-1], flush=True)

    hits = defaultdict(lambda: defaultdict(int))
    for gi in range(len(C.BUGS)):
        lo, hi = gi * 160, (gi + 1) * 160
        train = make(lo, hi, {gi})
        for t in train:
            sig = C.signature(t["src"])
            for ei in range(N_EDITS):
                if C.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                    hits[sig][ei] += 1
        rules = {sig: sorted(cnts, key=lambda e: -cnts[e]) +
                 [e for e in range(N_EDITS) if e not in cnts]
                 for sig, cnts in hits.items()}
        write_strategy(rules)
        importlib.invalidate_caches()
        mod = importlib.import_module("selfmod.strategy"); importlib.reload(mod)
        succ, calls = evaluate(eval_tasks, mod.order)
        rows.append({"gen": gi + 1, "type": C.BUGS[gi][0], "success": succ,
                     "calls": calls, "rules": len(rules)})
        print("gen%d" % (gi + 1), rows[-1], flush=True)

    json.dump({"rows": rows, "eval_size": len(eval_tasks)},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
