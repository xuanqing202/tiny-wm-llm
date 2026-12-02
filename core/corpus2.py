"""扩展语料：8 类结构缺陷 + 8 个 AST 修复算子。

缺陷：缺 return / 缺累加 / 初值错 / 分支写反 / 比较符错 / 缺初始化 / 多余 return / 累加符号错。
每类对应一个结构修复；另有 4 个干扰算子。
"""
import ast

TESTS = [[1, 2], [5, 5], [10, 10], [0], [3, 3, 3]]


def gen_program(seed, rng):
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    total = 0", "    for x in xs:", "        total += x"]
    if seed % 2 == 0:
        body += ["    if total > 10:", "        total = 10", "    else:", "        total = total"]
    body += ["    return total"]
    return "\n".join(body) + "\n", TESTS


def _unparse(tree):
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"



def _top(tree):
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)][-1]


def bug_missing_return(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not isinstance(s, ast.Return)] or [ast.Pass()]
    return _unparse(t)


def bug_missing_aug(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.For):
            n.body = [s for s in n.body if not isinstance(s, ast.AugAssign)] or [ast.Pass()]
    return _unparse(t)


def bug_init_one(src):
    return src.replace("total = 0", "total = 1")


def bug_swap_branches(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.If) and n.orelse:
            n.body, n.orelse = n.orelse, n.body
    return _unparse(t)


def bug_wrong_compare(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Gt):
            n.ops[0] = ast.GtE()
    return _unparse(t)


def bug_missing_init(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not (isinstance(s, ast.Assign) and "total" in ast.unparse(s))]
    return _unparse(t)


def bug_extra_return(src):
    t = ast.parse(src); top = _top(t)
    for i, s in enumerate(top.body):
        if isinstance(s, ast.For):
            top.body.insert(i + 1, ast.Return(value=ast.Name(id="total", ctx=ast.Load())))
            break
    return _unparse(t)


def bug_wrong_aug_op(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add):
            n.op = ast.Sub()
    return _unparse(t)


BUGS = [("missing_return", bug_missing_return),
        ("missing_aug", bug_missing_aug),
        ("init_one", bug_init_one),
        ("swap_branches", bug_swap_branches),
        ("wrong_compare", bug_wrong_compare),
        ("missing_init", bug_missing_init),
        ("extra_return", bug_extra_return),
        ("wrong_aug_op", bug_wrong_aug_op)]


# ---------------- 修复算子 ----------------
def ed_append_return(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Return) for s in top.body):
        top.body.append(ast.Return(value=ast.Name(id="total", ctx=ast.Load())))
    return _unparse(t)


def ed_insert_aug(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name):
            if not any(isinstance(s, ast.AugAssign) for s in n.body):
                n.body.insert(0, ast.AugAssign(target=ast.Name(id="total", ctx=ast.Store()),
                                               op=ast.Add(),
                                               value=ast.Name(id=n.target.id, ctx=ast.Load())))
    return _unparse(t)


def ed_set_zero(src):
    t = ast.parse(src); top = _top(t)
    for s in top.body:
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "total":
            s.value = ast.Constant(0)
    return _unparse(t)


def ed_swap_branches(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.If) and n.orelse:
            n.body, n.orelse = n.orelse, n.body
    return _unparse(t)


def ed_fix_compare(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.GtE):
            n.ops[0] = ast.Gt()
    return _unparse(t)


def ed_insert_init(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Assign) and "total" in ast.unparse(s) for s in top.body):
        top.body.insert(0, ast.Assign(targets=[ast.Name(id="total", ctx=ast.Store())],
                                      value=ast.Constant(0)))
    return _unparse(t)


def ed_delete_extra_return(src):
    t = ast.parse(src); top = _top(t)
    rets = [i for i, s in enumerate(top.body) if isinstance(s, ast.Return)]
    if len(rets) > 1:
        del top.body[rets[0]]
    return _unparse(t)


def ed_fix_aug_op(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Sub):
            n.op = ast.Add()
    return _unparse(t)


def ed_noop(src):
    return src


def ed_insert_pass(src):
    t = ast.parse(src); _top(t).body.insert(1, ast.Pass())
    return _unparse(t)


def ed_swap_stmts(src):
    t = ast.parse(src); top = _top(t)
    if len(top.body) >= 2:
        top.body[0], top.body[1] = top.body[1], top.body[0]
    return _unparse(t)


EDITS = [("append_return", ed_append_return),
         ("insert_aug", ed_insert_aug),
         ("set_zero", ed_set_zero),
         ("swap_branches", ed_swap_branches),
         ("fix_compare", ed_fix_compare),
         ("insert_init", ed_insert_init),
         ("delete_extra_return", ed_delete_extra_return),
         ("fix_aug_op", ed_fix_aug_op),
         ("noop", ed_noop),
         ("insert_pass", ed_insert_pass),
         ("swap_stmts", ed_swap_stmts),
         ("fix_nothing", ed_noop)]

# 每类缺陷的正确修复（索引对应 EDITS）
BUG_EDIT = {"missing_return": 0, "missing_aug": 1, "init_one": 2, "swap_branches": 3,
            "wrong_compare": 4, "missing_init": 5, "extra_return": 6, "wrong_aug_op": 7}


def signature(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return (0,) * 8
    top = next((n for n in t.body if isinstance(n, ast.FunctionDef)), None)
    if top is None:
        return (0,) * 8
    has_ret = any(isinstance(s, ast.Return) for s in top.body)
    n_ret = sum(isinstance(s, ast.Return) for s in top.body)
    has_aug = aug_add = aug_sub = False
    for n in ast.walk(top):
        if isinstance(n, ast.AugAssign):
            has_aug = True
            aug_add |= isinstance(n.op, ast.Add)
            aug_sub |= isinstance(n.op, ast.Sub)
    init_one = "total = 1" in src
    has_init = any(isinstance(s, ast.Assign) and "total" in ast.unparse(s) for s in top.body)
    swapped = False
    gt = gt_e = False
    for n in ast.walk(top):
        if isinstance(n, ast.If) and n.orelse:
            swapped = isinstance(n.body[0], ast.Assign) and "10" in ast.unparse(n.body[0])
        if isinstance(n, ast.Compare) and n.ops:
            gt |= isinstance(n.ops[0], ast.Gt)
            gt_e |= isinstance(n.ops[0], ast.GtE)
    return (int(has_ret), int(has_aug), int(init_one), int(swapped),
            int(gt_e), int(not has_init), int(n_ret > 1), int(aug_sub))


def run_src(src, name, arg):
    ns = {}
    exec(src, ns)
    return ns[name](arg)


def fixes(src_buggy, src_correct, name, inputs, ei):
    cand = EDITS[ei][1](src_buggy)
    try:
        exp = [run_src(src_correct, name, a) for a in inputs]
        got = [run_src(cand, name, a) for a in inputs]
        return 1.0 if got == exp else 0.0
    except Exception:
        return 0.0
