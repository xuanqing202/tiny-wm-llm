"""表示替换：从「族私有签名」换成「共享语义（缺陷类型 × 编辑效果）」。

动机：§24 里 A 族规则到 B 族完全无效，因为签名键是族私有的。
若表示改成「缺陷语义 + 编辑效果 + 二者的匹配」，理论上可以跨族。

做法：
  · 每个任务从源码里抽 8 位「缺陷语义位」（缺 return/缺累加/缺初始化/比较反向/分支写反/多余 return/符号错/切片跳过）；
  · 每个编辑给 8 位「效果标签」（补 return/补累加/补初始化/反转比较/交换分支/重置常量/删多余 return/修运算符）；
  · 特征 = 缺陷位 + 效果位 + 二者的外积（8×8）；
  · 在 A 族上训练逻辑回归，**直接在 B 族上测试**。
判据：B 族上的预测准确率显著高于多数类，说明语义表示可跨族。

用法：python run_semantic.py
"""
import itertools
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import corpus2 as A
from core import corpus_b as Bc

OUT = os.path.join(BASE, "out", "semantic.json")

# 8 个语义位（缺陷）
DEF_NAMES = ["missing_return", "missing_aug", "missing_init", "inverted_cmp",
             "swapped_branches", "extra_return", "wrong_op", "slice_skip"]
# 8 个效果标签（编辑）
TAG_NAMES = ["adds_return", "adds_aug", "adds_init", "inverts_cmp",
             "swaps_branches", "resets_const", "removes_return", "fixes_op"]


def defect_bits(src):
    """通用缺陷位：不依赖具体变量名/常量，只看结构。"""
    import ast
    t = ast.parse(src)
    top = [n for n in t.body if isinstance(n, ast.FunctionDef)][-1]
    has_ret = any(isinstance(s, ast.Return) for s in top.body)
    n_ret = sum(isinstance(s, ast.Return) for s in top.body)

    # 找累加器：任何 AugAssign 或循环内的 Assign 目标
    acc = None
    loops = [n for n in ast.walk(top) if isinstance(n, ast.For)]
    for n in ast.walk(top):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            acc = n.target.id
            break
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n in getattr(n, "_loop_body", []):
            pass
    for lp in loops:
        for st in ast.walk(lp):
            if isinstance(st, (ast.Assign, ast.AugAssign)):
                tgt = st.targets[0] if isinstance(st, ast.Assign) else st.target
                if isinstance(tgt, ast.Name):
                    acc = tgt.id
    has_init = False
    if acc:
        for st in top.body:
            if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name) and st.targets[0].id == acc:
                has_init = True
    loop_modifies = False
    for lp in loops:
        for st in ast.walk(lp):
            if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                loop_modifies = True
            if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                loop_modifies = True
    aug_sub = any(isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Sub) for n in ast.walk(top))
    lt = any(isinstance(n, ast.Compare) and any(isinstance(o, ast.Lt) for o in n.ops) for n in ast.walk(top))
    gte = any(isinstance(n, ast.Compare) and any(isinstance(o, ast.GtE) for o in n.ops) for n in ast.walk(top))
    bool_and = any(isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And) for n in ast.walk(top))
    return np.array([int(not has_ret), int(loops and not loop_modifies), int(not has_init),
                     int(lt or gte), 0.0, int(n_ret > 1), int(aug_sub),
                     int(bool_and or "[1:]" in src)], dtype=np.float64)


# 每个编辑的效果标签（手工标注，跨族共用语义）
TAGS_A = {
    0: [1, 0, 0, 0, 0, 0, 0, 0],   # append_return → 补 return
    1: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_aug → 补循环操作
    2: [0, 0, 1, 0, 0, 0, 0, 0],   # set_zero → 补初始化
    3: [0] * 8,                    # swap_branches（本表示里无对应位）
    4: [0, 0, 0, 1, 0, 0, 0, 0],   # fix_compare → 消反向比较
    5: [0, 0, 1, 0, 0, 0, 0, 0],   # insert_init → 补初始化
    6: [0, 0, 0, 0, 0, 1, 0, 0],   # delete_extra_return → 删多余 return
    7: [0, 0, 0, 0, 0, 0, 1, 0],   # fix_aug_op → 修运算符
    8: [0] * 8, 9: [0] * 8, 10: [0] * 8, 11: [0] * 8,
}
TAGS_B = {
    0: [0, 0, 0, 1, 0, 0, 0, 0],   # invert_cmp → 消反向比较
    1: [0, 0, 1, 0, 0, 0, 0, 0],   # set_none → 补初始化（常量）
    2: [1, 0, 0, 0, 0, 0, 0, 0],   # append_return → 补 return
    3: [0, 0, 0, 0, 0, 0, 0, 1],   # or_to_and → 修运算符
    4: [0, 1, 0, 0, 0, 0, 0, 0],   # insert_assign → 补循环操作
    5: [0, 0, 0, 0, 0, 0, 0, 1],   # fix_slice → 修循环
    6: [0] * 8, 7: [0] * 8,
}


def feats(src, edit_id, tags):
    d = defect_bits(src)
    t = np.array(tags.get(edit_id, [0] * 8), dtype=np.float64)
    outer = np.outer(d, t).ravel()
    return np.concatenate([d, t, outer])


def build_A():
    rows = []
    rng = __import__("random").Random(0)
    for seed in range(240):
        src, inputs = A.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(A.BUGS)
        bname, bfn = A.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(A.EDITS)):
            rows.append((feats(buggy, ei, TAGS_A), A.fixes(buggy, src, name, inputs, ei)))
    return rows


def build_B():
    rows = []
    rng = __import__("random").Random(0)
    for seed in range(240):
        src, inputs = Bc.gen_program(seed, rng)
        name = "f%d" % seed
        bi = seed % len(Bc.BUGS)
        bname, bfn = Bc.BUGS[bi]
        buggy = bfn(src)
        for ei in range(len(Bc.EDITS)):
            rows.append((feats(buggy, ei, TAGS_B), Bc.fixes(buggy, src, name, inputs, ei)))
    return rows


def main():
    A_rows = build_A()
    B_rows = build_B()
    XA = np.array([r[0] for r in A_rows]); YA = np.array([r[1] for r in A_rows])
    XB = np.array([r[0] for r in B_rows]); YB = np.array([r[1] for r in B_rows])

    w = np.zeros(XA.shape[1]); b = 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-np.clip(XA @ w + b, -30, 30)))
        w -= 0.1 * (XA.T @ (p - YA) / len(YA))
        b -= 0.1 * float((p - YA).mean())

    pred = ((XB @ w + b) > 0).astype(float)
    acc = float((pred == YB).mean())
    pos = YB > 0.5
    tpr = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((pred[~pos] == 0).mean()) if (~pos).any() else 0.0
    base = max(float(YB.mean()), 1 - float(YB.mean()))
    res = {"A_train_n": len(YA), "B_test_n": len(YB),
           "B_acc": round(acc, 3), "B_majority": round(base, 3),
           "B_balanced": round((tpr + tnr) / 2, 3),
           "B_tpr": round(tpr, 3), "B_tnr": round(tnr, 3),
           "B_pos_rate": round(float(YB.mean()), 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
