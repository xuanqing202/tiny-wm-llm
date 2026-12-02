"""跨族迁移：A 族学到的规则，能不能用在 B 族（完全不同的缺陷与签名）？

流程：
  1. 载入 A 族的策略文件（含 A 的 RULES）；
  2. 在 B 族任务上评测：A 规则 vs 默认顺序；
  3. 再用 B 族经验训练 → 重写策略 → 在 B 上评测。
判据：若 A 规则在 B 上不优于默认，说明签名为族私有、不能跨族迁移。

用法：python run_cross.py
"""
import importlib
import json
import os
import random
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_b as B

OUT = os.path.join(BASE, "out", "cross.json")
STRAT = os.path.join(BASE, "selfmod", "strategy.py")
BUDGET = 4
N = len(B.EDITS)


def make(lo, hi, types=None):
    rng = random.Random(0)
    out = []
    for seed in range(lo, hi):
        bi = seed % len(B.BUGS)
        if types is not None and bi not in types:
            continue
        src, inputs = B.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = B.BUGS[bi]
        out.append({"src": bfn(src), "correct": src, "name": name,
                    "inputs": inputs, "edit": B.BUG_EDIT[bname]})
    return out


def evaluate(tasks, order_fn):
    wins = calls = 0
    for t in tasks:
        sig = B.signature(t["src"])
        for ei in order_fn(sig)[:BUDGET]:
            calls += 1
            if B.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return round(wins / len(tasks), 3), round(calls / len(tasks), 2)


def write_strategy(rules):
    lines = ['"""自修改策略文件 —— 由 harness 生成/改写，不要手改。"""', "", "RULES = {"]
    for k, v in sorted(rules.items()):
        lines.append("    %r: %r," % (tuple(int(x) for x in k), list(v)))
    lines += ["}", "DEFAULT = list(range(%d))" % N, "BUDGET = %d" % BUDGET, "", "",
              "def order(sig):",
              "    key = tuple(int(x) for x in sig)",
              "    out = list(RULES[key]) if key in RULES else list(DEFAULT)",
              "    for e in DEFAULT:",
              "        if e not in out:",
              "            out.append(e)",
              "    return out", ""]
    open(STRAT, "w", encoding="utf-8").write("\n".join(lines))


def main():
    rng = random.Random(3)
    eval_b = make(7000, 7240)

    # 1) A 族规则（当前 strategy.py 里是 A 的 8 位签名）
    importlib.invalidate_caches()
    mod = importlib.import_module("selfmod.strategy"); importlib.reload(mod)
    a_rule = evaluate(eval_b, mod.order)
    default = evaluate(eval_b, lambda sig: list(range(N)))
    print("A-rules on B", a_rule, "| default on B", default, flush=True)

    # 2) 用 B 族经验重训（每类一轮，共 6 轮）
    hits = defaultdict(lambda: defaultdict(int))
    rows = [{"stage": "A-rules", "success": a_rule[0], "calls": a_rule[1]},
            {"stage": "default", "success": default[0], "calls": default[1]}]
    write_strategy({})
    for gi in range(len(B.BUGS)):
        lo, hi = gi * 120, (gi + 1) * 120
        for t in make(lo, hi, {gi}):
            sig = B.signature(t["src"])
            for ei in range(N):
                if B.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                    hits[sig][ei] += 1
        rules = {sig: sorted(c, key=lambda e: -c[e]) + [e for e in range(N) if e not in c]
                 for sig, c in hits.items()}
        write_strategy(rules)
        importlib.invalidate_caches()
        mod = importlib.import_module("selfmod.strategy"); importlib.reload(mod)
        succ, calls = evaluate(eval_b, mod.order)
        rows.append({"stage": "B-gen%d" % (gi + 1), "success": succ, "calls": calls})
        print(rows[-1], flush=True)

    json.dump({"rows": rows}, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
