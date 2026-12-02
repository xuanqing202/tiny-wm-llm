"""自修改循环：让 harness 改写自己的策略文件，再在新任务上验证。

世代定义：
  gen0（基线）  固定顺序 [0..7]，预算 3
  gen1（经验）  在任务流 A 上跑基线，统计「每个结构签名 → 哪个编辑能修好」
  写回          把学到的规则写进 selfmod/strategy.py（真实代码，含 RULES 表）
  gen2（验证）  重新导入被改写的 strategy.py，在**新任务流 B** 上评测
判据：同一批 B 任务、同一预算下，gen2 > gen0。

用法：python run_selfmod.py
"""
import importlib
import importlib.util as iu
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
OUT = os.path.join(BASE, "out", "selfmod.json")
STRAT_PATH = os.path.join(BASE, "selfmod", "strategy.py")

ah = iu.spec_from_file_location("ah", os.path.join(BASE, "run_ast_harness.py"))
AH = iu.module_from_spec(ah); ah.loader.exec_module(AH)

BUDGET = 3


def make_tasks(seeds, rng):
    out = []
    for seed in seeds:
        src, inputs = AH.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(AH.BUGS)
        bname, bfn = AH.BUGS[bi]
        buggy = bfn(src)
        correct_edit = {"missing_return": 0, "missing_aug": 1, "init_one": 2,
                        "swap_branches": 3}[bname]
        out.append({"seed": seed, "src": buggy, "correct": src, "name": name,
                    "inputs": inputs, "correct_edit": correct_edit})
    return out


def evaluate(tasks, order_fn):
    wins, calls = 0, 0
    for t in tasks:
        sig = AH.ast_feats(t["src"])[:4]
        order = order_fn(sig)
        for ei in order[:BUDGET]:
            calls += 1
            if AH.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                wins += 1
                break
    return wins / len(tasks), calls / len(tasks)


def write_strategy(rules):
    lines = ['"""自修改策略文件 —— 由 harness 生成/改写，不要手改。"""', "",
             "RULES = {"]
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
    default_order = lambda sig: list(range(8))

    # gen0：在任务流 A 上跑基线，收集经验
    train_tasks = make_tasks(range(0, 160), rng)
    wins0, calls0 = evaluate(train_tasks, default_order)
    print("gen0(train) success %.3f calls %.2f" % (wins0, calls0), flush=True)

    # 统计每个签名下哪个编辑能修好
    from collections import defaultdict
    hits = defaultdict(lambda: defaultdict(int))
    for t in train_tasks:
        sig = tuple(int(x) for x in AH.ast_feats(t["src"])[:4])
        for ei in range(8):
            if AH.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                hits[sig][ei] += 1
    rules = {}
    for sig, cnts in hits.items():
        rules[sig] = sorted(cnts, key=lambda e: -cnts[e]) + \
                     [e for e in range(8) if e not in cnts]
    print("learned rules:", len(rules), flush=True)

    # 写回自己的策略文件
    write_strategy(rules)
    print("strategy.py rewritten", flush=True)

    # 重新导入
    importlib.invalidate_caches()
    import selfmod.strategy as st
    importlib.reload(st)

    # gen2：在**新任务流 B** 上验证
    test_tasks = make_tasks(range(1000, 1120), rng)
    wins_base, calls_base = evaluate(test_tasks, default_order)
    wins_new, calls_new = evaluate(test_tasks, st.order)
    res = {"gen0_train_success": round(wins0, 3),
           "baseline_on_B": round(wins_base, 3),
           "gen2_on_B": round(wins_new, 3),
           "calls_base": round(calls_base, 2),
           "calls_gen2": round(calls_new, 2),
           "rules_learned": len(rules)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
