"""第四族语料 D：把值夹到 [0, 10] 的函数（与 A/B/C 的模板都不同）。

模板：
    def fK(xs):
        out = []
        for x in xs:
            v = x
            if v < 0:
                v = 0
            if v > 10:
                v = 10
            out.append(v)
        return out

6 类缺陷：缺 return / 缺 append / 缺下界夹取 / 缺上界夹取 / 比较反向 / 边界常量错（10→100）。
"""
import ast
import random

TESTS = [[-5, 3, 15], [0], [10, 20], [-1, -2]]


def gen_program(seed, rng):
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    out = []", "    for x in xs:", "        v = x",
            "        if v < 0:", "            v = 0", "        if v > 10:", "            v = 10",
            "        out.append(v)", "    return out"]
    return "\n".join(body) + "\n", TESTS


def _top(t):
    return [n for n in t.body if isinstance(n, ast.FunctionDef)][-1]


def _unparse(t):
    ast.fix_missing_locations(t)
    return ast.unparse(t) + "\n"


def bug_missing_return(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not isinstance(s, ast.Return)] or [ast.Pass()]
    return _unparse(t)


def bug_missing_append(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not (isinstance(s, ast.Expr))] or [ast.Pass()]
    return _unparse(t)


def bug_missing_lower(src):
    t = ast.parse(src); top = _top(t)
    ifs = [s for s in top.body if isinstance(s, ast.If)]
    if ifs:
        top.body.remove(ifs[0])
    return _unparse(t)


def bug_missing_upper(src):
    t = ast.parse(src); top = _top(t)
    ifs = [s for s in top.body if isinstance(s, ast.If)]
    if len(ifs) > 1:
        top.body.remove(ifs[-1])
    return _unparse(t)


def bug_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Lt):
            n.ops[0] = ast.Gt()
    return _unparse(t)


def bug_bound_100(src):
    return src.replace("10", "100")


BUGS = [("missing_return", bug_missing_return), ("missing_append", bug_missing_append),
        ("missing_lower", bug_missing_lower), ("missing_upper", bug_missing_upper),
        ("invert_cmp", bug_invert_cmp), ("bound_100", bug_bound_100)]


def ed_append_return(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Return) for s in top.body):
        top.body.append(ast.Return(value=ast.Name(id="out", ctx=ast.Load())))
    return _unparse(t)


def ed_insert_append(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Expr) for s in top.body):
        top.body.insert(len(top.body) - 1, ast.Expr(value=ast.Call(
            func=ast.Attribute(value=ast.Name(id="out", ctx=ast.Load()), attr="append",
                               ctx=ast.Load()),
            args=[ast.Name(id="v", ctx=ast.Load())], keywords=[])))
    return _unparse(t)


def ed_insert_lower(src):
    t = ast.parse(src); top = _top(t)
    has_lower = any(isinstance(s, ast.If) and "<" in ast.unparse(s) for s in top.body)
    if not has_lower:
        node = ast.parse("if v < 0:\n    v = 0\n").body[0]
        top.body.insert(3, node)
    return _unparse(t)


def ed_insert_upper(src):
    t = ast.parse(src); top = _top(t)
    has_upper = any(isinstance(s, ast.If) and ">" in ast.unparse(s) for s in top.body)
    if not has_upper:
        node = ast.parse("if v > 10:\n    v = 10\n").body[0]
        top.body.insert(4, node)
    return _unparse(t)


def ed_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Gt):
            n.ops[0] = ast.Lt()
    return _unparse(t)


def ed_fix_bound(src):
    return src.replace("100", "10")


def ed_noop(src):
    return src


def ed_pass(src):
    t = ast.parse(src); _top(t).body.insert(1, ast.Pass())
    return _unparse(t)


EDITS = [("append_return", ed_append_return), ("insert_append", ed_insert_append),
         ("insert_lower", ed_insert_lower), ("insert_upper", ed_insert_upper),
         ("invert_cmp", ed_invert_cmp), ("fix_bound", ed_fix_bound),
         ("noop", ed_noop), ("pass", ed_pass)]

BUG_EDIT = {"missing_return": 0, "missing_append": 1, "missing_lower": 2,
            "missing_upper": 3, "invert_cmp": 4, "bound_100": 5}

TAGS = {
    0: [1, 0, 0, 0, 0, 0, 0, 0],   # append_return
    1: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_append
    2: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_lower（补循环缺的分支）
    3: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_upper
    4: [0, 0, 0, 1, 0, 0, 0, 0],   # invert_cmp
    5: [0, 0, 0, 0, 0, 0, 1, 0],   # fix_bound（常量错）
    6: [0] * 8, 7: [0] * 8,
}


def defect_bits(src):
    t = ast.parse(src)
    top = _top(t)
    has_ret = any(isinstance(s, ast.Return) for s in top.body)
    has_append = any(isinstance(s, ast.Expr) and "append" in ast.unparse(s) for s in top.body)
    has_lower = any(isinstance(s, ast.If) and "<" in ast.unparse(s) for s in top.body)
    has_upper = any(isinstance(s, ast.If) and ">" in ast.unparse(s) for s in top.body)
    gt = any(isinstance(n, ast.Compare) and any(isinstance(o, ast.Gt) for o in n.ops)
             for n in ast.walk(top))
    bound = "100" in src
    return [int(not has_ret), int(not has_append), int(not has_lower), int(gt),
            0, 0, int(bound), 0]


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
