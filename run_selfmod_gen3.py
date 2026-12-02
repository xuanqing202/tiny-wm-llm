"""跨代累积：每一代只接触**一部分缺陷类型**，看策略在完整评测集上是否逐代提升。

训练流：
  gen1  只给 bug 类型 {缺 return, 缺累加}
  gen2  只给 {初值错}
  gen3  只给 {分支写反}
评测集：四类缺陷混合（固定 200 题），预算 3。
每一代结束后：合并经验 → 重写 selfmod/strategy.py → 评测。

判据：若成功率逐代上升，说明「改自身」可以累积；否则只是单代收益。

用法：python run_selfmod_gen3.py
"""
import importlib
import importlib.util as iu
import json
import os
import random
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
OUT = os.path.join(BASE, "out", "selfmod_gen3.json")
STRAT_PATH = os.path.join(BASE, "selfmod", "strategy.py")

ah = iu.spec_from_file_location("ah", os.path.join(BASE, "run_ast_harness.py"))
AH = iu.module_from_spec(ah); ah.loader.exec_module(AH)
BUDGET = 3


def make_tasks(seed_lo, seed_hi, types=None, rng=None):
    rng = rng or random.Random(0)
    out = []
    for seed in range(seed_lo, seed_hi):
        bi = seed % len(AH.BUGS)
        if types is not None and bi not in types:
            continue
        src, inputs = AH.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = AH.BUGS[bi]
        buggy = bfn(src)
        ce = {"missing_return": 0, "missing_aug": 1, "init_one": 2, "swap_branches": 3}[bname]
        out.append({"seed": seed, "src": buggy, "correct": src, "name": name,
                    "inputs": inputs, "correct_edit": ce})
    return out


def eval_with(tasks, order_fn):
    wins = calls = 0
    for t in tasks:
        sig = AH.ast_feats(t["src"])[:4]
        for ei in order_fn(sig)[:BUDGET]:
            calls += 1
            if AH.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return round(wins / len(tasks), 3), round(calls / len(tasks), 2)


def write_strategy(rules):
    lines = ['"""自修改策略文件 —— 由 harness 生成/改写，不要手改。"""', "", "RULES = {"]
    for k, v in sorted(rules.items()):
        lines.append("    %r: %r," % (tuple(int(x) for x in k), list(v)))
    lines += ["}", "DEFAULT = [0, 1, 2, 3, 4, 5, 6, 7]", "BUDGET = 3", "", "",
              "def order(sig):",
              "    key = tuple(int(x) for x in sig[:4])",
              "    if key in RULES:",
              "        out = list(RULES[key])",
              "    else:",
              "        out = list(DEFAULT)",
              "    for e in DEFAULT:",
              "        if e not in out:",
              "            out.append(e)",
              "    return out", ""]
    open(STRAT_PATH, "w", encoding="utf-8").write("\n".join(lines))


def main():
    rng = random.Random(0)
    eval_tasks = make_tasks(5000, 5200, None, rng)
    hits = defaultdict(lambda: defaultdict(int))
    results = []

    # 基线：空规则
    write_strategy({})
    importlib.invalidate_caches()
    mod = importlib.import_module("selfmod.strategy")
    importlib.reload(mod)
    base = eval_with(eval_tasks, mod.order)
    results.append({"gen": 0, "success": base[0], "calls": base[1], "rules": 0})
    print("gen0", base, flush=True)

    stream_specs = [({0, 1}, (0, 160)), ({2}, (160, 320)), ({3}, (320, 480))]
    for gi, (types, (lo, hi)) in enumerate(stream_specs, start=1):
        train = make_tasks(lo, hi, types, rng)
        for t in train:
            sig = tuple(int(x) for x in AH.ast_feats(t["src"])[:4])
            for ei in range(8):
                if AH.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                    hits[sig][ei] += 1
        rules = {}
        for sig, cnts in hits.items():
            rules[sig] = sorted(cnts, key=lambda e: -cnts[e]) + \
                         [e for e in range(8) if e not in cnts]
        write_strategy(rules)
        importlib.invalidate_caches()
        mod = importlib.import_module("selfmod.strategy")
        importlib.reload(mod)
        succ, calls = eval_with(eval_tasks, mod.order)
        results.append({"gen": gi, "success": succ, "calls": calls, "rules": len(rules)})
        print("gen%d" % gi, results[-1], flush=True)

    res = {"results": results, "eval_size": len(eval_tasks)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
