"""第二族语料：求最大值的函数，6 类不同缺陷（与 A 族不同模板、不同签名）。

缺陷：比较方向写反 / 初值写错 / 缺 return / and 写成 or / 循环体缺赋值 / 切片跳过首元素。
"""
import ast

TESTS = [[3, 1, 2], [5], [9, 9, 2], [-1, -5], [0, 7]]


def gen_program(seed, rng):
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    best = None",
            "    for x in xs:", "        if best is None or x > best:", "            best = x",
            "    return best"]
    return "\n".join(body) + "\n", TESTS


def _top(t):
    return [n for n in t.body if isinstance(n, ast.FunctionDef)][-1]


def _unparse(t):
    ast.fix_missing_locations(t)
    return ast.unparse(t) + "\n"


def bug_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[-1], ast.Gt):
            n.ops[-1] = ast.Lt()
    return _unparse(t)


def bug_init_zero(src):
    return src.replace("best = None", "best = 0")


def bug_missing_return(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not isinstance(s, ast.Return)] or [ast.Pass()]
    return _unparse(t)


def bug_and_to_or(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or):
            n.op = ast.And()
    return _unparse(t)


def bug_missing_assign(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.If):
            n.body = [s for s in n.body if not isinstance(s, ast.Assign)] or [ast.Pass()]
    return _unparse(t)


def bug_slice_skip(src):
    return src.replace("for x in xs:", "for x in xs[1:]:")


BUGS = [("invert_cmp", bug_invert_cmp), ("init_zero", bug_init_zero),
        ("missing_return", bug_missing_return), ("and_to_or", bug_and_to_or),
        ("missing_assign", bug_missing_assign), ("slice_skip", bug_slice_skip)]


def ed_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[-1], ast.Lt):
            n.ops[-1] = ast.Gt()
    return _unparse(t)


def ed_set_none(src):
    t = ast.parse(src); top = _top(t)
    for s in top.body:
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "best":
            s.value = ast.Constant(None)
    return _unparse(t)


def ed_append_return(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Return) for s in top.body):
        top.body.append(ast.Return(value=ast.Name(id="best", ctx=ast.Load())))
    return _unparse(t)


def ed_or_to_and(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            n.op = ast.Or()
    return _unparse(t)


def ed_insert_assign(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.If) and not any(isinstance(s, ast.Assign) for s in n.body):
            n.body.insert(0, ast.Assign(targets=[ast.Name(id="best", ctx=ast.Store())],
                                        value=ast.Name(id=ast.unparse(n.test).split()[-1],
                                                       ctx=ast.Load())))
    return _unparse(t)


def ed_fix_slice(src):
    return src.replace("for x in xs[1:]:", "for x in xs:")


def ed_noop(src):
    return src


def ed_pass(src):
    t = ast.parse(src); _top(t).body.insert(1, ast.Pass())
    return _unparse(t)


EDITS = [("invert_cmp", ed_invert_cmp), ("set_none", ed_set_none),
         ("append_return", ed_append_return), ("or_to_and", ed_or_to_and),
         ("insert_assign", ed_insert_assign), ("fix_slice", ed_fix_slice),
         ("noop", ed_noop), ("pass", ed_pass)]

BUG_EDIT = {"invert_cmp": 0, "init_zero": 1, "missing_return": 2,
            "and_to_or": 3, "missing_assign": 4, "slice_skip": 5}


def signature(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return (0,) * 6
    top = next((n for n in t.body if isinstance(n, ast.FunctionDef)), None)
    if top is None:
        return (0,) * 6
    has_ret = int(any(isinstance(s, ast.Return) for s in top.body))
    init_none = int("best = None" in src)
    gt = lt = 0
    bool_and = bool_or = 0
    assign_in_if = 0
    for n in ast.walk(top):
        if isinstance(n, ast.Compare) and n.ops:
            gt |= int(isinstance(n.ops[-1], ast.Gt))
            lt |= int(isinstance(n.ops[-1], ast.Lt))
        if isinstance(n, ast.BoolOp):
            bool_and |= int(isinstance(n.op, ast.And))
            bool_or |= int(isinstance(n.op, ast.Or))
        if isinstance(n, ast.If):
            assign_in_if = int(any(isinstance(s, ast.Assign) for s in n.body))
    slice_skip = int("[1:]" in src)
    return (has_ret, init_none, gt, lt, bool_and, bool_or, assign_in_if, slice_skip)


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
