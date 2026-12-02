"""LLM + 世界模型：LLM 直接写修复 vs 结构效果模型排序。

语料：AST harness 的结构缺陷程序（缺 return / 缺累加 / 初值错 / 分支写反）。
对照：
  · llm_only    3B 直接写修复后的函数
  · wm_only     结构签名查表（§19，1.00）
  · llm+wm      先问 LLM；LLM 结果不过测试则回退到效果模型

用法：python run_llm_ast.py
"""
import importlib.util
import json
import os
import random
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
OUT = os.path.join(BASE, "out", "llm_ast.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m = load("ah", os.path.join(BASE, "run_ast_harness.py"))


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


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()
    rng = random.Random(0)
    tasks = []
    for seed in range(240):
        src, inputs = m.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(m.BUGS)
        bname, bfn = m.BUGS[bi]
        buggy = bfn(src)
        tasks.append((seed, bname, buggy, src, name, inputs))

    # 只取 24 个任务
    sample = tasks[::10][:24]
    llm_ok = wm_ok = both_ok = 0
    for (seed, bname, buggy, correct, name, inputs) in sample:
        exp = [run_src(correct, name, a) for a in inputs]
        ex = "\n".join("%s(%r) == %r" % (name, a, e) for a, e in zip(inputs, exp))
        prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
                  "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (buggy, ex))
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=160, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
        code = code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]
        ok_llm = check(code, correct, name, inputs)
        llm_ok += int(ok_llm)

        # 世界模型（结构签名查表）
        ok_wm = False
        for ei in m_rank(buggy):
            cand = m.apply_edit(buggy, ei)
            if check(cand, correct, name, inputs):
                ok_wm = True
                break
        wm_ok += int(ok_wm)
        both_ok += int(ok_llm or ok_wm)

    n = len(sample)
    res = {"n": n, "llm_only": round(llm_ok / n, 3),
           "wm_only": round(wm_ok / n, 3), "llm_or_wm": round(both_ok / n, 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


def m_rank(buggy):
    """用签名查表排序（与 run_ast_harness 一致，简化：按 ast_feats 前 4 位）。"""
    import numpy as np
    key = tuple(np.round(m.ast_feats(buggy)[:4]).astype(int))
    table = {
        (0, 1, 0, 0): [0, 1, 2, 3, 4, 5, 6, 7],
        (1, 0, 0, 0): [1, 0, 2, 3, 4, 5, 6, 7],
        (1, 1, 1, 0): [2, 0, 1, 3, 4, 5, 6, 7],
    }
    for k, order in table.items():
        if key == k:
            return order
    # 分支写反：签名里 swapped=1
    if key[3] == 1:
        return [3, 0, 1, 2, 4, 5, 6, 7]
    return [0, 3, 1, 2, 4, 5, 6, 7]


if __name__ == "__main__":
    main()
