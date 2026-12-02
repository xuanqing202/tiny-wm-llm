"""从词法升级到结构：AST 级的效果模型。

任务：结构缺陷（缺 return / 分支写反 / 缺累加），修复动作是 AST 变换。
特征：AST 摘要（是否有 Return、语句数、是否含 if/for、比较节点数、嵌套深度）+ 编辑算子 one-hot。
对照：词法特征（源码 token）用同一训练/测试划分。

判据：在**没见过的函数**上，AST 特征能否显著高于词法特征与随机。

用法：python run_ast_effect.py
"""
import ast
import json
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "ast_effect.json")


# ---------------- 程序生成 ----------------
def gen_program(rng, seed):
    """生成一个简单函数：求和 + 可选的 if 分支。"""
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    total = 0", "    for x in xs:", "        total += x"]
    if rng.random() < 0.6:
        body += ["        if total > 10:", "            total = 10"]
    body += ["    return total"]
    src = "\n".join(body) + "\n"
    if rng.random() < 0.5:
        src = "def helper(v):\n    return v\n\n" + src
    inputs = [[1, 2], [5, 6, 7], [0], [3, 3, 3]]
    return src, inputs


# ---------------- 结构缺陷注入 ----------------
def bug_missing_return(src):
    tree = ast.parse(src)
    tops = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not tops:
        return src
    top = tops[-1]
    top.body = [s for s in top.body if not isinstance(s, ast.Return)]
    if not top.body:
        top.body = [ast.Pass()]
    return ast.unparse(tree) + "\n"


def bug_swap_branches(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.orelse:
            node.body, node.orelse = node.orelse, node.body
    return ast.unparse(tree) + "\n"


# ---------------- 结构修复算子 ----------------
def fix_append_return(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if not any(isinstance(s, ast.Return) for s in node.body):
                # 找最后一个赋值的变量名
                target = None
                for s in ast.walk(node):
                    if isinstance(s, ast.Assign) and s.targets:
                        t = s.targets[0]
                        if isinstance(t, ast.Name):
                            target = t.id
                    if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                        target = s.target.id
                if target:
                    node.body.append(ast.Return(value=ast.Name(id=target, ctx=ast.Load())))
    return ast.unparse(tree) + "\n"


def fix_swap_branches(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.orelse:
            node.body, node.orelse = node.orelse, node.body
    return ast.unparse(tree) + "\n"


def fix_noop(src):
    return src


FIXES = [("append_return", fix_append_return),
         ("swap_branches", fix_swap_branches),
         ("noop", fix_noop)]


# ---------------- 特征 ----------------
def ast_feats(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return np.zeros(12)
    counts = {}
    depth = 0
    for node in ast.walk(tree):
        counts[type(node).__name__] = counts.get(type(node).__name__, 0) + 1
        depth = max(depth, getattr(node, "col_offset", 0))
    top = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    has_return = 0.0
    if top is not None:
        has_return = 1.0 if any(isinstance(s, ast.Return) for s in top.body) else 0.0
    return np.array([
        has_return,
        counts.get("FunctionDef", 0), counts.get("For", 0), counts.get("If", 0),
        counts.get("Assign", 0), counts.get("AugAssign", 0), counts.get("Return", 0),
        counts.get("Compare", 0), counts.get("Gt", 0) + counts.get("Lt", 0),
        counts.get("Constant", 0), counts.get("BinOp", 0), depth / 20.0,
    ], dtype=np.float64)


def lex_feats(src):
    toks = ["return", "for ", "if ", "total", "+= ", "> 0", "= 0", "def "]
    return np.array([1.0 if t in src else 0.0 for t in toks] + [min(src.count("\n"), 20) / 20.0])


def run_src(src, fname, arg):
    ns = {}
    exec(src, ns)
    return ns[fname](arg)


def label_on(src_buggy, src_correct, names, inputs):
    """应用修复后跑测试，返回是否修好。"""
    try:
        exp = [run_src(src_correct, names, a) for a in inputs]
        got = [run_src(src_buggy, names, a) for a in inputs]
        return 1.0 if got == exp else 0.0
    except Exception:
        return 0.0


def main():
    rng = random.Random(0)
    rows = []          # (fn_seed, feats, label)
    for seed in range(200):
        src, inputs = gen_program(rng, seed)
        name = "f%d" % seed
        # 注入一种结构缺陷
        bug = bug_missing_return if seed % 2 == 0 else bug_swap_branches
        buggy = bug(src)
        for fi, (fname, fn) in enumerate(FIXES):
            fixed = fn(buggy)
            lab = label_on(fixed, src, name, inputs)
            rows.append((seed, ast_feats(buggy), lex_feats(buggy), fi, lab))

    train = [r for r in rows if r[0] % 5 != 0]
    test = [r for r in rows if r[0] % 5 == 0]

    def fit(rows_, key):
        X = np.array([np.concatenate([r[key], np.eye(len(FIXES))[r[3]]]) for r in rows_])
        Y = np.array([r[4] for r in rows_])
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(2000):
            p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
            w -= 0.1 * (X.T @ (p - Y) / len(Y))
            b -= 0.1 * float((p - Y).mean())
        return w, b

    def evaluate(rows_, w, b, key):
        X = np.array([np.concatenate([r[key], np.eye(len(FIXES))[r[3]]]) for r in rows_])
        Y = np.array([r[4] for r in rows_])
        pred = ((X @ w + b) > 0).astype(float)
        pos = Y > 0.5
        acc = float((pred == Y).mean())
        tpr = float((pred[pos] == 1).mean()) if pos.any() else 0.0
        tnr = float((pred[~pos] == 0).mean()) if (~pos).any() else 0.0
        return round(acc, 3), round((tpr + tnr) / 2, 3), round(float(Y.mean()), 3)

    res = {}
    for name, key in (("ast", 1), ("lex", 2)):
        w, b = fit(train, key)
        acc, bal, pos = evaluate(test, w, b, key)
        res[name] = {"acc": acc, "balanced": bal, "pos_rate": pos}
        print(name, res[name], flush=True)

    print("samples", len(rows), "train", len(train), "test", len(test), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
