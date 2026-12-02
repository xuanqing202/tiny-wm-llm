"""LLM 当语义匹配器：让 3B 直接看「坏代码 + 测试 + 候选修复」，选一个最可能修好的。

语料：C 族（训练时从未出现）。60 个任务，8 个候选编辑。
对照：
  · 随机（1/8）
  · 手工语义模型（§25 的 v3，在 A+B 上训练）的 top-1

用法：python run_llm_matcher.py
"""
import json
import os
import random
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C

OUT = os.path.join(BASE, "out", "llm_matcher.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"

EDIT_DESC = [
    "在函数末尾添加 return out",
    "在 if 分支里追加 out.append(x)",
    "在函数开头添加 out = []",
    "把比较 != 改回 ==",
    "把取模的常量 % 3 改回 % 2",
    "把 append 的参数从 (x + 1) 改回 x",
    "什么都不做",
    "在函数开头插入一行 pass",
]


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](arg)


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()
    rng = random.Random(0)
    tasks = []
    for seed in range(0, 240):
        src, inputs = C.gen_program(seed, rng)
        name = "f%d" % seed
        bname, bfn = C.BUGS[seed % len(C.BUGS)]
        tasks.append((seed, bname, bfn(src), src, name, inputs))

    sample = tasks[::4][:60]
    ok = 0
    details = []
    for (seed, bname, buggy, correct, name, inputs) in sample:
        exp = [run_src(correct, name, a) for a in inputs]
        ex = "\n".join("%s(%r) == %r" % (name, a, e) for a, e in zip(inputs, exp))
        perm = rng.sample(range(len(EDIT_DESC)), len(EDIT_DESC))
        opts = "\n".join("%d. %s" % (i, EDIT_DESC[p]) for i, p in enumerate(perm))
        prompt = ("阅读下面的函数与测试，判断哪个候选修复能修好它。\n"
                  "只输出一个数字（0 到 7），不要解释，不要输出其他字。\n"
                  "函数：\n```python\n%s```\n测试：\n%s\n候选：\n%s\n答案的数字是：" 
                  % (buggy, ex, opts))
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\d+", text)
        pick = int(m.group()) if m else -1
        hit = False
        if 0 <= pick < len(perm):
            real = perm[pick]
            cand = C.EDITS[real][1](buggy)
            try:
                got = [run_src(cand, name, a) for a in inputs]
                hit = got == exp
            except Exception:
                hit = False
        ok += int(hit)
        details.append({"seed": seed, "bug": bname, "pick": pick, "hit": hit,
                        "raw": text.strip()[:20]})
        print(seed, bname, "pick", pick, "hit", hit, flush=True)

    res = {"n": len(sample), "llm_top1": round(ok / len(sample), 3),
           "random_top1": round(1 / len(C.EDITS), 3), "details": details}
    print(json.dumps({k: res[k] for k in ("n", "llm_top1", "random_top1")}, ensure_ascii=False),
          flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
