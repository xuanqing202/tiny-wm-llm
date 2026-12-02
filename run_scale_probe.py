"""参数缩放探针：0.5B / 1.5B / 3B 在两条通道上的表现。

任务 A：描述 → 原语（10 选 1），看准确率。
任务 B：给有 bug 的函数 + 3 个例子，写修复后的函数；看可执行率与测试通过率。

用法：python run_scale_probe.py --model 0.5b|1.5b|3b
"""
import argparse
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "scale_probe.json")
MODELS = {
    "0.5b": r"D:/models/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master",
    "1.5b": r"D:/models/models/Qwen--Qwen2.5-1.5B-Instruct",
    "3b": r"D:/models/models/Qwen--Qwen2.5-3B-Instruct",
}

DESCS = {
    "map1": "把每个字符向后移动一位（a变b）",
    "map2": "把每个字符向后移动两位",
    "map3": "把每个字符向后移动三位",
    "rev": "把字符串反转",
    "rot1": "把字符串向左旋转一位",
    "rot2": "把字符串向左旋转两位",
    "rot3": "把字符串向左旋转三位",
    "dup": "把字符串重复一遍拼在后面",
    "neg": "把每个字符换成它对侧位置的字符（a变d）",
    "id": "保持不变",
}

BUGS = [
    ("def f(n):\n    return sum(range(n))\n", "def f(n):\n    return sum(range(n + 1))\n", [(3,), (5,), (7,)]),
    ("def f(a, b):\n    return a - b\n", "def f(a, b):\n    return a + b\n", [(3, 4), (10, 2), (1, 1)]),
    ("def f(xs):\n    return min(xs)\n", "def f(xs):\n    return max(xs)\n", [([3, 1, 2],), ([5, 5, 1],), ([9, 2, 7],)]),
    ("def f(s):\n    return s.upper()\n", "def f(s):\n    return s.lower()\n", [("ABC",), ("xYz",), ("Q",)]),
    ("def f(xs):\n    return sorted(xs)\n", "def f(xs):\n    return sorted(xs, reverse=True)\n",
     [([3, 1, 2],), ([5, 5, 1],), ([9, 2, 7],)]),
    ("def f(xs):\n    return len(xs)\n", "def f(xs):\n    return len(xs) + 1\n", [([1],), ([1, 2],), ([1, 2, 3],)]),
]


def run_fn(src, fname, args):
    ns = {}
    exec(src, ns)
    return ns[fname](*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    path = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    # ---- A：描述 → 原语 ----
    options = "、".join(DESCS)
    a_ok = 0
    a_samples = []
    for name, desc in DESCS.items():
        prompt = ("下面描述的是对字符串的一种操作。\n描述：%s\n选项：%s\n只回答一个选项词："
                  % (desc, options))
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        pred_tok = re.split(r"[\s、，,。\n]", text.strip())[0] if text.strip() else ""
        hit = (pred_tok == name)
        a_ok += int(hit)
        a_samples.append({"name": name, "pred": (pred_tok or text[:12]), "ok": hit})
    a_acc = round(a_ok / len(DESCS), 3)

    # ---- B：代码修复 ----
    b_exec, b_pass = 0, 0
    b_samples = []
    for buggy, fixed, inputs in BUGS:
        fname = re.search(r"def (\w+)\(", buggy).group(1)
        exp = [run_fn(fixed, fname, a) for a in inputs]
        ex = "\n".join("f(%r) == %r" % (a[0] if len(a) == 1 else a, e)
                       for a, e in zip(inputs, exp))
        prompt = ("下面这个函数有 bug，请输出修复后的完整函数定义，只输出代码。\n"
                  "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (buggy, ex))
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=120, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
        code = code[0] if code else text
        code = code.split("```")[0]
        code = re.split(r"[\u4e00-\u9fff]", code)[0].strip()
        ok_exec = ok_pass = False
        if code:
            try:
                got = [run_fn(code, fname, a) for a in inputs]
                ok_exec = True
                ok_pass = got == exp
            except Exception:
                pass
        b_exec += int(ok_exec); b_pass += int(ok_pass)
        b_samples.append({"case": fname, "exec": ok_exec, "pass": ok_pass})

    res = {"model": args.model,
           "desc_acc": a_acc, "desc_samples": a_samples,
           "code_exec_rate": round(b_exec / len(BUGS), 3),
           "code_pass_rate": round(b_pass / len(BUGS), 3),
           "code_samples": b_samples}
    print(json.dumps({k: res[k] for k in ("model", "desc_acc", "code_exec_rate", "code_pass_rate")},
                     ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(BASE, "out", "scale_%s.json" % args.model), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", os.path.join(BASE, "out", "scale_%s.json" % args.model))


if __name__ == "__main__":
    main()
