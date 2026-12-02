"""D：LLM + 世界模型 + 验证器的端到端流水线，带成本核算。

任务：C 族与 D 族混合的结构缺陷（各 60 题，测试集）。
三条流水线：
  · llm_only      3B 直接写修复后的函数 → 验证器
  · wm_only       结构签名查表排序编辑 → 逐个试 → 验证器
  · llm_then_wm   先 LLM；失败再走 WM 兜底
指标：成功率、每题 LLM 调用、验证器调用、耗时。

用法：python run_pipeline.py
"""
import importlib.util as iu
import json
import os
import random
import re
import sys
import time
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "pipeline.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"
BUDGET = 3


def load(name, path):
    s = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(s); s.loader.exec_module(m)
    return m


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](arg)


def check(src, correct, name, inputs):
    try:
        exp = [run_src(correct, name, a) for a in inputs]
        got = [run_src(src, name, a) for a in inputs]
        return got == exp
    except Exception:
        return False


def build_tasks(module, seeds):
    rng = random.Random(0)
    out = []
    for seed in seeds:
        src, inputs = module.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = module.BUGS[seed % len(module.BUGS)]
        out.append({"src": bfn(src), "correct": src, "name": name,
                    "inputs": inputs, "bug": bname,
                    "edit": module.BUG_EDIT[bname]})
    return out


def wm_table(module, tasks):
    from collections import defaultdict
    tab = defaultdict(lambda: defaultdict(int))
    for t in tasks:
        sig = tuple(module.defect_bits(t["src"]))
        for ei in range(len(module.EDITS)):
            if module.fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                tab[sig][ei] += 1
    return tab


def wm_order(module, tab, task):
    sig = tuple(module.defect_bits(task["src"]))
    cnt = tab.get(sig, {})
    return sorted(range(len(module.EDITS)), key=lambda e: -cnt.get(e, 0))


def llm_patch(model, tok, task):
    exp = [run_src(task["correct"], task["name"], a) for a in task["inputs"]]
    ex = "\n".join("%s(%r) == %r" % (task["name"], a, e) for a, e in zip(task["inputs"], exp))
    prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
              "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (task["src"], ex))
    ids = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]
    return code


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    tasks = []
    for mod in (C, D):
        train = build_tasks(mod, range(0, 120))
        test = build_tasks(mod, range(120, 132))
        tab = wm_table(mod, train)
        for t in test:
            t["_mod"] = mod
            t["_tab"] = tab
        tasks += test

    res = {}
    for name in ("llm_only", "wm_only", "llm_then_wm"):
        t0 = time.perf_counter()
        wins = llm_calls = ver_calls = 0
        for t in tasks:
            mod, tab = t["_mod"], t["_tab"]
            ok = False
            if name in ("llm_only", "llm_then_wm"):
                llm_calls += 1
                code = llm_patch(model, tok, t)
                ver_calls += 1
                ok = check(code, t["correct"], t["name"], t["inputs"])
            if not ok and name in ("wm_only", "llm_then_wm"):
                for ei in wm_order(mod, tab, t)[:BUDGET]:
                    ver_calls += 1
                    cand = mod.EDITS[ei][1](t["src"])
                    if check(cand, t["correct"], t["name"], t["inputs"]):
                        ok = True
                        break
            wins += int(ok)
        dt = time.perf_counter() - t0
        res[name] = {"success": round(wins / len(tasks), 3),
                     "llm_calls_per_task": round(llm_calls / len(tasks), 2),
                     "verifier_calls_per_task": round(ver_calls / len(tasks), 2),
                     "seconds": round(dt, 1)}
        print(name, res[name], flush=True)

    res["n_tasks"] = len(tasks)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
