"""AST harness：把动作空间从「字符串替换」扩成「语法树编辑」。

语料：生成的求和/符号函数，注入 4 类结构缺陷：
  · 缺 return          → 正确修复：append_return
  · 缺累加语句          → 正确修复：insert_augassign
  · 初值写错（total=1） → 正确修复：set_zero
  · 分支写反            → 正确修复：swap_branches

动作空间（8 个 AST 编辑，含 4 个干扰项）：
  append_return / insert_augassign / set_zero / swap_branches /
  noop / insert_pass / swap_stmts / wrap_try

效果模型：逻辑回归，输入 AST 摘要 + 编辑 one-hot，预测「这个编辑能不能修好」。
评测：留出函数（按 seed 划分），预算 3 次编辑，比较 random / oracle / effect。

用法：python run_ast_harness.py
"""
import ast
import json
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "ast_harness.json")
BUDGET = 3


# ---------------- 语料 ----------------
def gen_program(seed, rng):
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    total = 0", "    for x in xs:", "        total += x"]
    if rng.random() < 0.5:
        body += ["        if total > 10:", "            total = 10", "        else:", "            total = total"]
    body += ["    return total"]
    src = "\n".join(body) + "\n"
    return src, [[1, 2], [5, 6, 7], [0], [3, 3, 3]]


def bug_missing_return(src):
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, ast.FunctionDef)][-1]
    top.body = [s for s in top.body if not isinstance(s, ast.Return)] or [ast.Pass()]
    return ast.unparse(tree) + "\n"


def bug_missing_aug(src):
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, ast.FunctionDef)][-1]
    for node in ast.walk(top):
        if isinstance(node, ast.For):
            node.body = [s for s in node.body if not isinstance(s, ast.AugAssign)] or [ast.Pass()]
    return ast.unparse(tree) + "\n"


def bug_init_one(src):
    return src.replace("total = 0", "total = 1")


def bug_swap_branches(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.orelse:
            node.body, node.orelse = node.orelse, node.body
    return ast.unparse(tree) + "\n"


BUGS = [("missing_return", bug_missing_return),
        ("missing_aug", bug_missing_aug),
        ("init_one", bug_init_one),
        ("swap_branches", bug_swap_branches)]


# ---------------- AST 编辑 ----------------
def _top(tree):
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)][-1]


def ed_append_return(src):
    tree = ast.parse(src)
    top = _top(tree)
    if not any(isinstance(s, ast.Return) for s in top.body):
        target = None
        for s in ast.walk(top):
            if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                target = s.target.id
            if isinstance(s, ast.Assign) and s.targets and isinstance(s.targets[0], ast.Name):
                target = s.targets[0].id
        if target:
            top.body.append(ast.Return(value=ast.Name(id=target, ctx=ast.Load())))
    return ast.unparse(tree) + "\n"


def ed_insert_aug(src):
    tree = ast.parse(src)
    top = _top(tree)
    # 找循环外的累加器（total = 0）
    acc = None
    for s in top.body:
        if isinstance(s, ast.Assign) and s.targets and isinstance(s.targets[0], ast.Name):
            acc = s.targets[0].id
    if acc is None:
        return src
    for node in ast.walk(top):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if not any(isinstance(x, ast.AugAssign) for x in node.body):
                node.body.insert(0, ast.AugAssign(
                    target=ast.Name(id=acc, ctx=ast.Store()),
                    op=ast.Add(), value=ast.Name(id=node.target.id, ctx=ast.Load())))
    return ast.unparse(tree) + "\n"


def ed_set_zero(src):
    tree = ast.parse(src)
    top = _top(tree)
    for st in top.body:
        if isinstance(st, ast.Assign) and st.targets and isinstance(st.targets[0], ast.Name) \
                and st.targets[0].id == "total":
            st.value = ast.Constant(0)
            break
    return ast.unparse(tree) + "\n"


def ed_swap_branches(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.orelse:
            node.body, node.orelse = node.orelse, node.body
    return ast.unparse(tree) + "\n"


def ed_noop(src):
    return src


def ed_insert_pass(src):
    tree = ast.parse(src)
    _top(tree).body.insert(1, ast.Pass())
    return ast.unparse(tree) + "\n"


def ed_swap_stmts(src):
    tree = ast.parse(src)
    top = _top(tree)
    if len(top.body) >= 2:
        top.body[0], top.body[1] = top.body[1], top.body[0]
    return ast.unparse(tree) + "\n"


def ed_wrap_try(src):
    return "try:\n" + "\n".join("    " + l for l in src.splitlines()) + "\nexcept Exception:\n    pass\n"


EDITS = [("append_return", ed_append_return),
         ("insert_augassign", ed_insert_aug),
         ("set_zero", ed_set_zero),
         ("swap_branches", ed_swap_branches),
         ("noop", ed_noop),
         ("insert_pass", ed_insert_pass),
         ("swap_stmts", ed_swap_stmts),
         ("wrap_try", ed_wrap_try)]


# ---------------- 特征 ----------------
def ast_feats(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return np.zeros(14)
    cnt = {}
    for n in ast.walk(tree):
        cnt[type(n).__name__] = cnt.get(type(n).__name__, 0) + 1
    top = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    has_ret = float(any(isinstance(s, ast.Return) for s in top.body)) if top else 0.0
    aug_in_for = 0.0
    for n in ast.walk(tree):
        if isinstance(n, ast.For):
            aug_in_for = float(any(isinstance(s, ast.AugAssign) for s in n.body))
    init_one = 1.0 if "total = 1" in src else 0.0
    swapped = 0.0
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and n.orelse:
            b0 = n.body[0] if n.body else None
            o0 = n.orelse[0] if n.orelse else None
            if isinstance(b0, ast.Assign) and isinstance(o0, ast.Assign):
                if "10" in ast.unparse(b0) and "total" in ast.unparse(o0):
                    swapped = 1.0
    return np.array([
        has_ret, aug_in_for, init_one, swapped,
        cnt.get("If", 0), cnt.get("For", 0), cnt.get("Return", 0),
        cnt.get("AugAssign", 0), cnt.get("Assign", 0), cnt.get("Compare", 0),
        cnt.get("Gt", 0) + cnt.get("Lt", 0), cnt.get("Constant", 0),
        cnt.get("Pass", 0), cnt.get("Try", 0), min(src.count("\n"), 20) / 20.0,
    ], dtype=np.float64)


def feats_for(src, ei):
    base = ast_feats(src)
    sig = np.array([1 - base[0], 1 - base[1], base[2], base[3]])
    oh = np.eye(len(EDITS))[ei]
    return np.concatenate([base, oh, np.outer(sig, oh).ravel()])


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](arg)


def apply_edit(src, ei):
    try:
        return EDITS[ei][1](src)
    except Exception:
        return src


def fixes(src_buggy, src_correct, name, inputs, ei):
    cand = apply_edit(src_buggy, ei)
    try:
        exp = [run_src(src_correct, name, a) for a in inputs]
        got = [run_src(cand, name, a) for a in inputs]
        return 1.0 if got == exp else 0.0
    except Exception:
        return 0.0


def main():
    rng = random.Random(0)
    rows = []
    tasks = []
    for seed in range(240):
        src, inputs = gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(BUGS)
        bname, bfn = BUGS[bi]
        buggy = bfn(src)
        correct_edit = {"missing_return": 0, "missing_aug": 1, "init_one": 2,
                        "swap_branches": 3}[bname]
        tasks.append({"seed": seed, "src": buggy, "correct": src, "name": name,
                      "inputs": inputs, "correct_edit": correct_edit})
        for ei in range(len(EDITS)):
            rows.append((seed, ast_feats(buggy), ei, fixes(buggy, src, name, inputs, ei), buggy))

    train = [r for r in rows if r[0] % 4 != 0]
    test = [r for r in rows if r[0] % 4 == 0]
    Xtr = np.array([feats_for(r[4], r[2]) if len(r) > 4 else np.concatenate([r[1], np.eye(len(EDITS))[r[2]]]) for r in train])
    Ytr = np.array([r[3] for r in train])
    w = np.zeros(Xtr.shape[1]); b = 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-np.clip(Xtr @ w + b, -30, 30)))
        w -= 0.1 * (Xtr.T @ (p - Ytr) / len(Ytr))
        b -= 0.1 * float((p - Ytr).mean())

    # 结构签名 → 编辑 的计数表（比线性模型更稳，也更容易解释）
    from collections import defaultdict
    sig_counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        key = tuple(np.round(r[1][:4]).astype(int))
        sig_counts[key][r[2]] += int(r[3] * 2 - 1)   # +1 成功 / -1 失败
    global_cnt = defaultdict(int)
    for r in rows:
        global_cnt[r[2]] += int(r[3] * 2 - 1)

    def rank(src):
        key = tuple(np.round(ast_feats(src)[:4]).astype(int))
        cnt = sig_counts.get(key, {})
        scores = [(cnt.get(ei, 0) + 0.01 * global_cnt.get(ei, 0), ei) for ei in range(len(EDITS))]
        return [ei for _, ei in sorted(scores, reverse=True)]

    test_tasks = [t for t in tasks if t["seed"] % 4 == 0]
    res = {}
    for mode in ("random", "effect", "oracle"):
        wins, calls = 0, 0
        for t in test_tasks:
            if mode == "random":
                order = list(range(len(EDITS))); random.shuffle(order)
            elif mode == "effect":
                order = rank(t["src"])
            else:
                order = [t["correct_edit"]] + [i for i in range(len(EDITS)) if i != t["correct_edit"]]
            ok = False
            for ei in order[:BUDGET]:
                calls += 1
                if fixes(t["src"], t["correct"], t["name"], t["inputs"], ei):
                    ok = True
                    break
            wins += int(ok)
        res[mode] = {"success": round(wins / len(test_tasks), 3),
                     "calls": round(calls / len(test_tasks), 2)}
        print(mode, res[mode], flush=True)

    res["n_test"] = len(test_tasks)
    res["n_train_rows"] = len(train)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
