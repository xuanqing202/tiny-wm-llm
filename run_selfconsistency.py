"""理论迁移：把 LLM 的「测试时扩展 / 自一致性」搬到我们的修复流水线。

借鉴来源（都在前面讨论过）：
  · 测试时扩展（2602.08236）：多花推理预算换准确率，且要算成本；
  · 自一致性（LLM 常用做法）：多次采样、投票/取最优；
  · 推测解码：便宜的草稿 + 贵的验证——对应我们的 WM 草稿 + 验证器。

实验：在 C/D 两族结构缺陷上，让 3B 采样 k 个补丁（温度 0.8），
  · best_of_k：任意一个过测试即算成功；
  · vote：先按「多数补丁通过测试」——这里用「逐测试多数投票」的简化版：取通过测试数最多的候选。
指标：成功率 vs k，以及总耗时与 LLM 调用数。

用法：python run_selfconsistency.py
"""
import importlib.util as iu
import json
import os
import random
import re
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus_c as C
from core import corpus_d as D

OUT = os.path.join(BASE, "out", "selfconsistency.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"
K_LIST = (1, 3, 5)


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
        out.append({"src": bfn(src), "correct": src, "name": name, "inputs": inputs})
    return out


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    tasks = build_tasks(C, range(120, 128)) + build_tasks(D, range(120, 128))
    res = {}
    for K in K_LIST:
        wins = calls = 0
        t0 = time.perf_counter()
        for t in tasks:
            exp = [run_src(t["correct"], t["name"], a) for a in t["inputs"]]
            ex = "\n".join("%s(%r) == %r" % (t["name"], a, e) for a, e in zip(t["inputs"], exp))
            prompt = ("下面的函数有 bug，请输出修复后的完整函数，只输出代码。\n"
                      "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (t["src"], ex))
            ok = False
            for _ in range(K):
                calls += 1
                ids = tok(prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=96, do_sample=(K > 1),
                                         temperature=0.8 if K > 1 else None,
                                         pad_token_id=tok.eos_token_id)
                text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
                code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
                code = code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]
                if check(code, t["correct"], t["name"], t["inputs"]):
                    ok = True
                    break
            wins += int(ok)
        res["k=%d" % K] = {"success": round(wins / len(tasks), 3),
                           "calls": round(calls / len(tasks), 2),
                           "seconds": round(time.perf_counter() - t0, 1)}
        print(res["k=%d" % K], flush=True)

    res["n_tasks"] = len(tasks)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
