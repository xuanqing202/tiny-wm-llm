"""自修改策略文件 —— 由 harness 生成/改写，不要手改。"""

RULES = {
    (0, 1, 1, 0, 0, 1, 1, 0): [2, 0, 1, 3, 4, 5, 6, 7],
    (1, 0, 1, 0, 0, 1, 1, 0): [1, 0, 2, 3, 4, 5, 6, 7],
    (1, 1, 0, 1, 0, 1, 1, 0): [0, 1, 2, 3, 4, 5, 6, 7],
    (1, 1, 1, 0, 0, 1, 1, 1): [5, 0, 1, 2, 3, 4, 6, 7],
    (1, 1, 1, 0, 1, 0, 1, 0): [3, 0, 1, 2, 4, 5, 6, 7],
}
DEFAULT = list(range(8))
BUDGET = 4


def order(sig):
    key = tuple(int(x) for x in sig)
    out = list(RULES[key]) if key in RULES else list(DEFAULT)
    for e in DEFAULT:
        if e not in out:
            out.append(e)
    return out
