"""共演化：把 LLM 修好的案例蒸馏成通用规则，下一轮先试规则、失败再调 LLM。

两轮任务（不同函数、同类缺陷）：
  round1: 10 题，LLM 修复；成功后尝试用「通用规则」解释这次修复，能解释就存进规则库
  round2: 10 题，先按「症状 → 规则」查库并套用，命中且通过则 0 次 LLM；否则调 LLM

判据：round2 的 LLM 调用明显少于 round1，成功率不降。

用法：python run_coevolve.py
"""
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from run_complement2 import RAW as N_TASKS

OUT = os.path.join(BASE, "out", "coevolve.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-3B-Instruct"


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](*arg) if isinstance(arg, tuple) else ns[name](arg)


def check(src, correct, name, inputs):
    try:
        exp = [run_src(correct, name, a) for a in inputs]
        got = [run_src(src, name, a) for a in inputs]
        return got == exp
    except Exception:
        return False


def symptom(src, name, inputs):
    """可观测症状（不看正确答案）。"""
    try:
        compile(src, "<x>", "exec")
    except SyntaxError as e:
        msg = str(e)
        if "expected ':'" in msg:
            return "syntax_colon"
        if "was never closed" in msg or "unexpected EOF" in msg:
            return "syntax_paren"
        return "syntax_other"
    try:
        ns = {}
        exec(src, ns)
        return "wrong_output"
    except NameError:
        return "name_error"
    except Exception:
        return "runtime_other"


# ---------- 通用规则 ----------
def r_colon(src):
    lines = src.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("def ") or ln.strip().startswith("if "):
            s = ln.rstrip()
            if not s.endswith(":"):
                lines[i] = s + ":"
                return "\n".join(lines) + "\n"
    return src


def r_paren(src):
    for i in range(len(src.splitlines()) - 1, -1, -1):
        lines = src.splitlines()
        if lines[i].count("(") > lines[i].count(")"):
            lines[i] = lines[i] + ")"
            return "\n".join(lines) + "\n"
    return src


def r_eqeq(src):
    out = []
    for ln in src.splitlines():
        if " if " in ln and re.search(r"(?<![=!<>])=(?!=)", ln):
            ln = re.sub(r"(?<![=!<>])=(?!=)", "==", ln)
        out.append(ln)
    return "\n".join(out) + "\n"


RULES = {"colon": r_colon, "paren": r_paren, "eqeq": r_eqeq}


def distill(buggy, correct, name, inputs):
    """看哪条通用规则能解释这次修复。"""
    for rname, fn in RULES.items():
        try:
            cand = fn(buggy)
        except Exception:
            continue
        if cand != buggy and check(cand, correct, name, inputs):
            return rname
    return None


def llm(model, tok, prompt):
    import torch
    ids = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    code = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return code[0] if code else re.split(r"[\u4e00-\u9fff]", text)[0]


def solve_with_llm(model, tok, task):
    src = task["src"]
    exp = [run_src(task["correct"], task["name"], a) for a in task["inputs"]]
    ex = "\n".join("%s(%r) == %r" % (task["name"], a, e) for a, e in zip(task["inputs"], exp))
    try:
        run_src(src, task["name"], task["inputs"][0])
        diag = "输出不符"
    except Exception as e:
        diag = "%s: %s" % (type(e).__name__, str(e)[:60])
    prompt = ("下面的函数有 bug。运行诊断：%s\n请输出修复后的完整函数，只输出代码。\n"
              "```python\n%s```\n测试要求：\n%s\n修复后：\n" % (diag, src, ex))
    cand = llm(model, tok, prompt)
    return cand


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()

    def mk(raw):
        buggy, correct, inputs = raw
        return {"src": buggy, "correct": correct,
                "name": re.search(r"def (\w+)\(", buggy).group(1), "inputs": inputs}

    round1 = [mk(r) for r in N_TASKS[:10]]
    round2 = [mk(r) for r in N_TASKS[10:20]]

    memory = {}
    r1_wins = r1_calls = 0
    for t in round1:
        cat = symptom(t["src"], t["name"], t["inputs"])
        cand = solve_with_llm(model, tok, t)
        r1_calls += 1
        ok = check(cand, t["correct"], t["name"], t["inputs"])
        r1_wins += int(ok)
        if ok:
            rule = distill(t["src"], t["correct"], t["name"], t["inputs"])
            if rule:
                memory[cat] = rule
    print("round1", {"success": round(r1_wins / len(round1), 3), "llm_calls": r1_calls,
                     "memory": memory}, flush=True)

    r2_wins = r2_calls = r2_hits = 0
    for t in round2:
        cat = symptom(t["src"], t["name"], t["inputs"])
        ok = False
        if cat in memory:
            cand = RULES[memory[cat]](t["src"])
            if check(cand, t["correct"], t["name"], t["inputs"]):
                ok = True
                r2_hits += 1
        if not ok:
            cand = solve_with_llm(model, tok, t)
            r2_calls += 1
            ok = check(cand, t["correct"], t["name"], t["inputs"])
        r2_wins += int(ok)
    print("round2", {"success": round(r2_wins / len(round2), 3), "llm_calls": r2_calls,
                     "rule_hits": r2_hits}, flush=True)

    res = {"round1": {"success": round(r1_wins / len(round1), 3), "llm_calls": r1_calls},
           "round2": {"success": round(r2_wins / len(round2), 3), "llm_calls": r2_calls,
                      "rule_hits": r2_hits},
           "memory": memory}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
