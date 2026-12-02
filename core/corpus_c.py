"""第三族语料 C：过滤/收集类函数（与 A、B 的模板都不同）。

模板：
    def fK(xs):
        out = []
        for x in xs:
            if x % 2 == 0:
                out.append(x)
        return out

缺陷（6 类）：
  b0 缺 return            b1 循环体缺操作（append）
  b2 缺初始化（out=[]）    b3 比较反向（== → !=）
  b4 常量错（%2 → %3）     b5 参数多算（x → x+1）

语义通道（与 A/B 对齐的 8 位）：
  0 缺 return / 1 缺循环操作 / 2 缺初始化 / 3 比较反向 /
  4 保留 / 5 多余 return / 6 常量或运算符错 / 7 参数多算
"""
import ast
import random

TESTS = [[1, 2, 3, 4], [2, 4], [5], [0, 7]]


def gen_program(seed, rng):
    name = "f%d" % seed
    body = ["def %s(xs):" % name, "    out = []", "    for x in xs:",
            "        if x % 2 == 0:", "            out.append(x)", "    return out"]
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
    for n in ast.walk(top):
        if isinstance(n, ast.If):
            n.body = [s for s in n.body if not isinstance(s, ast.Expr)] or [ast.Pass()]
    return _unparse(t)


def bug_missing_init(src):
    t = ast.parse(src); top = _top(t)
    top.body = [s for s in top.body if not (isinstance(s, ast.Assign)
                                            and "out" in ast.unparse(s))] or [ast.Pass()]
    return _unparse(t)


def bug_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Eq):
            n.ops[0] = ast.NotEq()
    return _unparse(t)


def bug_wrong_mod(src):
    return src.replace("% 2", "% 3")


def bug_extra_arg(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.Call) and n.args:
            n.args[0] = ast.BinOp(left=n.args[0], op=ast.Add(), right=ast.Constant(1))
    return _unparse(t)


BUGS = [("missing_return", bug_missing_return), ("missing_append", bug_missing_append),
        ("missing_init", bug_missing_init), ("invert_cmp", bug_invert_cmp),
        ("wrong_mod", bug_wrong_mod), ("extra_arg", bug_extra_arg)]


def ed_append_return(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Return) for s in top.body):
        top.body.append(ast.Return(value=ast.Name(id="out", ctx=ast.Load())))
    return _unparse(t)


def ed_insert_append(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.If) and not any(isinstance(s, ast.Expr) for s in n.body):
            n.body.insert(0, ast.Expr(value=ast.Call(
                func=ast.Attribute(value=ast.Name(id="out", ctx=ast.Load()),
                                   attr="append", ctx=ast.Load()),
                args=[ast.Name(id="x", ctx=ast.Load())], keywords=[])))
    return _unparse(t)


def ed_insert_init(src):
    t = ast.parse(src); top = _top(t)
    if not any(isinstance(s, ast.Assign) and "out" in ast.unparse(s) for s in top.body):
        top.body.insert(0, ast.Assign(targets=[ast.Name(id="out", ctx=ast.Store())],
                                      value=ast.List(elts=[], ctx=ast.Load())))
    return _unparse(t)


def ed_invert_cmp(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.NotEq):
            n.ops[0] = ast.Eq()
    return _unparse(t)


def ed_fix_mod(src):
    return src.replace("% 3", "% 2")


def ed_fix_arg(src):
    t = ast.parse(src); top = _top(t)
    for n in ast.walk(top):
        if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.BinOp):
            n.args[0] = n.args[0].left
    return _unparse(t)


def ed_noop(src):
    return src


def ed_pass(src):
    t = ast.parse(src); _top(t).body.insert(1, ast.Pass())
    return _unparse(t)


EDITS = [("append_return", ed_append_return), ("insert_append", ed_insert_append),
         ("insert_init", ed_insert_init), ("invert_cmp", ed_invert_cmp),
         ("fix_mod", ed_fix_mod), ("fix_arg", ed_fix_arg),
         ("noop", ed_noop), ("pass", ed_pass)]

BUG_EDIT = {"missing_return": 0, "missing_append": 1, "missing_init": 2,
            "invert_cmp": 3, "wrong_mod": 4, "extra_arg": 5}

TAGS = {
    0: [1, 0, 0, 0, 0, 0, 0, 0],   # append_return
    1: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_append
    2: [0, 0, 1, 0, 0, 0, 0, 0],   # insert_init
    3: [0, 0, 0, 1, 0, 0, 0, 0],   # invert_cmp
    4: [0, 0, 0, 0, 0, 0, 1, 0],   # fix_mod（常量错）
    5: [0, 0, 0, 0, 0, 0, 0, 1],   # fix_arg（参数多算）
    6: [0] * 8, 7: [0] * 8,
}


def defect_bits(src):
    t = ast.parse(src)
    top = _top(t)
    has_ret = any(isinstance(s, ast.Return) for s in top.body)
    n_ret = sum(isinstance(s, ast.Return) for s in top.body)
    loop_op = False
    has_init = any(isinstance(s, ast.Assign) and "out" in ast.unparse(s) for s in top.body)
    neq = any(isinstance(n, ast.Compare) and any(isinstance(o, ast.NotEq) for o in n.ops)
              for n in ast.walk(top))
    mod3 = "% 3" in src
    extra_arg = any(isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.BinOp)
                    for n in ast.walk(top))
    for n in ast.walk(top):
        if isinstance(n, ast.For):
            loop_op = any(isinstance(s, ast.Expr) for s in n.body)
    return [int(not has_ret), int(not loop_op), int(not has_init), int(neq),
            0, int(n_ret > 1), int(mod3), int(extra_arg)]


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
