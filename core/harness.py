"""rsi-harness 核心：真实函数库、修复算子、任务构造、记忆与策略。

设计原则（来自 plastic-net 的既有结论）：
  · 不更新任何模型权重；
  · 验收一律是真实 exec + 断言；
  · 改进只落在「记忆、技能、策略」上；
  · 策略判据必须来自观测（测试失败数），不能来自语法（def 数）。
"""

import itertools
import random

# ---------------- 算子：buggy 片段 → 正确片段 ----------------
OPS = [
    ("min(0.0", "max(0.0"),
    ("max(1.0", "min(1.0"),
    ("p != goal", "p == goal"),
    ("p == goal", "p != goal"),
    ("x < 0", "x > 0"),
    ("x > 0", "x < 0"),
    ("ord(c) + 2", "ord(c) + 1"),
    ("d + 2", "d + 1"),
    ("len(s) // 3", "len(s) // 2"),
    ("min(c, key", "max(c, key"),
]

BUDGET = 4

# ---------------- 真实函数库 ----------------
FUNCS = {
    "wilson": {
        "src": (
            "def wilson(k, n):\n"
            "    p = k / n\n"
            "    d = 1 + 3.84 / n\n"
            "    c = (p + 1.92 / n) / d\n"
            "    h = (p * (1 - p) / n + 0.96 / (n * n)) ** 0.5 / d\n"
            "    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)\n"
        ),
        "inputs": [(5, 10), (1, 4), (0, 5), (9, 10)],
        "bugs": [0, 1],
    },
    "bfs_dist": {
        "src": (
            "def bfs_dist(start, goal):\n"
            "    q = [(start, 0)]\n"
            "    seen = {start}\n"
            "    while q:\n"
            "        p, d = q.pop(0)\n"
            "        if p == goal:\n"
            "            return d\n"
            "        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n"
            "            nb = (p[0] + dx, p[1] + dy)\n"
            "            if 0 <= nb[0] < 10 and 0 <= nb[1] < 10 and nb not in seen:\n"
            "                seen.add(nb)\n"
            "                q.append((nb, d + 1))\n"
            "    return 99\n"
        ),
        "inputs": [((0, 0), (3, 4)), ((1, 1), (1, 1)), ((0, 0), (9, 9)), ((2, 2), (2, 7))],
        "bugs": [2, 7],
    },
    "total": {
        "src": (
            "def total(xs):\n"
            "    return sum(x for x in xs if x > 0)\n"
        ),
        "inputs": [[1, -2, 3], [0, 0], [-1, -5], [4, 4, -1]],
        "bugs": [4],
    },
    "median": {
        "src": (
            "def median(xs):\n"
            "    s = sorted(xs)\n"
            "    return s[len(s) // 2]\n"
        ),
        "inputs": [[3, 1, 2], [5, 1, 9, 3], [7], [2, 2, 9, 9]],
        "bugs": [8],
    },
    "mode": {
        "src": (
            "def mode(xs):\n"
            "    from collections import Counter\n"
            "    c = Counter(xs)\n"
            "    best = max(c, key=lambda k: c[k])\n"
            "    return best\n"
        ),
        "inputs": [[1, 1, 2], [3, 3, 3], [1, 2], [5, 5, 6, 6]],
        "bugs": [9],
    },
    "shift": {
        "src": (
            "def shift(s):\n"
            '    return "".join(chr(ord(c) + 1) for c in s)\n'
        ),
        "inputs": ["abc", "xyz", "a", "hello"],
        "bugs": [6],
    },
}


def run_src(src, fname, arg):
    ns = {}
    exec(src, ns)
    return ns[fname](*arg) if isinstance(arg, tuple) else ns[fname](arg)


def build_task(func_names, rng, buggy_mask=None):
    parts, checks, true_ops = [], [], []
    for i, fn in enumerate(func_names):
        spec = FUNCS[fn]
        src = spec["src"]
        inputs = spec["inputs"]
        exp = [run_src(src, fn, a) for a in inputs]
        used = None
        if buggy_mask is None or buggy_mask[i]:
            oi = rng.choice(spec["bugs"])
            a, b = OPS[oi]
            assert src.count(b) == 1, (fn, oi)
            src = src.replace(b, a)
            used = oi
        newname = "%s%d" % (fn, i)
        src = src.replace("def %s(" % fn, "def %s(" % newname)
        parts.append(src)
        checks.append((newname, inputs, exp))
        true_ops.append(used)
    return {"src": "\n".join(parts), "checks": checks, "ops": true_ops}


def failing_funcs(task):
    out = []
    for idx, (fname, inputs, exp) in enumerate(task["checks"]):
        try:
            got = [run_src(task["src"], fname, a) for a in inputs]
            if got != exp:
                out.append(idx)
        except Exception:
            out.append(idx)
    return out


def signature(src):
    toks = ["max(0.0", "min(1.0", "min(0.0", "max(1.0", "x > 0", "x < 0",
            "p == goal", "p != goal", "ord(c)", "d + 1", "d + 2"]
    return tuple(t for t in toks if t in src)


def parts_of(src):
    idxs = [i for i in range(len(src)) if src.startswith("def ", i)]
    if not idxs:
        return [src]
    return [src[lo:(idxs[i + 1] if i + 1 < len(idxs) else len(src))]
            for i, lo in enumerate(idxs)]


def try_ops(task, op_ids):
    if len(op_ids) != len(failing_funcs(task)):
        return False
    src = task["src"]
    for oi in op_ids:
        a, b = OPS[oi]
        src = src.replace(a, b)
    try:
        for fname, inputs, exp in task["checks"]:
            got = [run_src(src, fname, a) for a in inputs]
            if got != exp:
                return False
        return True
    except Exception:
        return False


def candidates(max_len=3):
    c = [(i,) for i in range(len(OPS))]
    for l in range(2, max_len + 1):
        c += list(itertools.combinations(range(len(OPS)), l))
    return c


class Memory:
    def __init__(self):
        self.sig = {}
        self.seen = set()

    def rank_single(self, sig, novelty=False):
        if novelty and not self.known(sig):
            return random.sample(range(len(OPS)), len(OPS))
        st = self.sig.get(sig)
        if st:
            return sorted(range(len(OPS)),
                          key=lambda o: -(st.get(o, [0, 0])[0] - 0.5 * st.get(o, [0, 0])[1]))
        return random.sample(range(len(OPS)), len(OPS))

    def known(self, sig):
        return sig in self.seen

    def update(self, sig, ops, ok):
        self.seen.add(sig)
        st = self.sig.setdefault(sig, {})
        for o in ops:
            e = st.setdefault(o, [0, 0])
            e[0 if ok else 1] += 1


def rank_random(task):
    c = candidates(len(task["ops"]))
    out = list(c); random.shuffle(out); return out


def rank_flat(task):
    c = [(i,) for i in range(len(OPS))]
    random.shuffle(c); return c


def rank_decompose(task, memory=None, novelty=False):
    fail = failing_funcs(task)
    parts = parts_of(task["src"])
    ranks = []
    for idx in fail:
        sig = signature(parts[idx])
        if memory is not None:
            ranks.append(memory.rank_single(sig, novelty=novelty)[:2])
        else:
            r = list(range(len(OPS))); random.shuffle(r); ranks.append(r[:2])
    order, pos = [], {}
    for combo in itertools.product(*[range(len(r)) for r in ranks]):
        key = tuple(sorted(ranks[i][combo[i]] for i in range(len(ranks))))
        pos[key] = sum(combo)
        order.append(key)
    return sorted(set(order), key=lambda o: pos.get(o, 99))


def run_task(task, strategy, memory=None, learn=True, novelty=False, noise=0.0, fn_rate=0.0):
    if strategy == "random":
        order = rank_random(task)
    elif strategy == "flat":
        order = rank_flat(task)
    else:
        order = rank_decompose(task, memory, novelty=novelty)
    for ops in order[:BUDGET]:
        ok = try_ops(task, ops)
        if ok and fn_rate and random.random() < fn_rate:
            ok = False         # 假阴性：测试误判失败
        if not ok and noise and random.random() < noise:
            ok = True          # 假阳性：测试误判通过
        if ok:
            if learn and memory is not None:
                parts = parts_of(task["src"])
                for idx in failing_funcs(task) if False else range(len(parts)):
                    pass
                for idx in range(len(task["checks"])):
                    memory.update(signature(parts[idx]), ops, True)
            return True
    return False
