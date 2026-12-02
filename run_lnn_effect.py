"""液态神经网络（LTC）当效果模型：用原始代码序列预测每个测试是否通过。

对照：
  · logistic + 手工特征（现有：平衡准确率 1.0）
  · LTC + 字符序列（本实验：不给「目标片段是否在」这种手工特征）

判据：LTC 能否在**没见过的函数**上接近 1.0 的平衡准确率。
"""
import json
import os
import random
import re
import sys

import numpy as np
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from core import harness as H

OUT = os.path.join(BASE, "out", "lnn_effect.json")

NEW = {
    "count_pos": {"src": ("def count_pos(xs):\n    c = 0\n    for x in xs:\n"
                          "        if x > 0:\n            c += 1\n    return c\n"),
                  "inputs": [[1, -2, 3], [0, 0], [-1, -5], [4, 4, -1]], "bugs": [4]},
    "first_neg": {"src": ("def first_neg(xs):\n    for i, x in enumerate(xs):\n"
                          "        if x < 0:\n            return i\n    return -1\n"),
                  "inputs": [[1, -2, 3], [1, 2], [-1], [0, -3, 4]], "bugs": [5]},
    "dist_ok": {"src": ("def dist_ok(p, goal):\n    d = abs(p[0] - goal[0]) + abs(p[1] - goal[1])\n"
                        "    return d == 0 or p == goal\n"),
                "inputs": [((1, 1), (1, 1)), ((0, 0), (3, 4)), ((2, 2), (2, 2))], "bugs": [2]},
    "steps": {"src": ("def steps(n):\n    d = 0\n    while n > 0:\n        n -= 1\n"
                      "        d += 1\n    return d + 1\n"),
              "inputs": [3, 5, 0], "bugs": [7]},
}

TRAIN_FN = ["wilson", "bfs_dist", "total", "shift", "count_pos", "dist_ok"]
HELD_FN = ["first_neg", "steps"]
MAXLEN = 96


def add_funcs():
    for k, v in NEW.items():
        H.FUNCS[k] = v


def labels(src, fn, op):
    a, b = H.OPS[op]
    ins = H.FUNCS[fn]["inputs"]
    out = [0.0] * len(ins)
    if a not in src:
        return out
    cand = src.replace(a, b)
    fname = re.search(r"def (\w+)\(", src).group(1)
    try:
        exp = [H.run_src(H.FUNCS[fn]["src"], fn, x) for x in ins]
        got = [H.run_src(cand, fname, x) for x in ins]
        return [1.0 if g == e else 0.0 for g, e in zip(got, exp)]
    except Exception:
        return out


def build_items(funcs):
    items = []
    for fn in funcs:
        correct = H.FUNCS[fn]["src"]
        for inj in H.FUNCS[fn]["bugs"]:
            a, b = H.OPS[inj]
            buggy = correct.replace(b, a)
            for vi in range(6):
                vs = buggy.replace("def ", "def v%d_" % vi, 1).replace("\n", "\n    # v%d\n" % vi, 1)
                for cand in range(len(H.OPS)):
                    items.append((fn, vs, cand, labels(vs, fn, cand)))
    return items


class LNN(nn.Module):
    def __init__(self, vocab, n_ops, n_tests, hidden=48, emb=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.op = nn.Embedding(n_ops, emb)
        try:
            from ncps.torch import LTC
            self.rnn = LTC(emb, hidden, batch_first=True, return_sequences=False)
            self.is_ltc = True
        except Exception:
            self.rnn = nn.GRU(emb, hidden, batch_first=True)
            self.is_ltc = False
        self.head = nn.Linear(hidden, n_tests)

    def forward(self, x, op):
        h = self.emb(x)
        o = self.op(op).unsqueeze(1)
        h = torch.cat([o, h], dim=1)
        out, _ = self.rnn(h)
        return self.head(out)


def main():
    add_funcs()
    random.seed(0); torch.manual_seed(0); np.random.seed(0)
    items = build_items(TRAIN_FN)
    held = build_items(HELD_FN)
    chars = sorted({c for _, s, _, _ in items for c in s})
    vocab = {c: i + 1 for i, c in enumerate(chars)}
    n_tests = max(len(t["inputs"]) for t in H.FUNCS.values())

    def enc(s):
        ids = [vocab.get(c, 0) for c in s[:MAXLEN]]
        return ids + [0] * (MAXLEN - len(ids))

    X = torch.tensor([enc(s) for _, s, _, _ in items])
    O = torch.tensor([o for _, _, o, _ in items])
    Y = torch.tensor([lab + [0.0] * (n_tests - len(lab)) for _, _, _, lab in items])

    model = LNN(len(vocab) + 1, len(H.OPS), n_tests).to("cuda")
    print("LTC?", model.is_ltc, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()

    X, O, Y = X.to("cuda"), O.to("cuda"), Y.to("cuda")
    n = len(items)
    for step in range(1, 401):
        idx = torch.randint(0, n, (16,), device="cuda")
        logits = model(X[idx], O[idx])
        loss = lossf(logits, Y[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 100 == 0:
            print("step", step, "loss", round(float(loss), 4), flush=True)

    model.eval()
    with torch.no_grad():
        HX = torch.tensor([enc(s) for _, s, _, _ in held]).to("cuda")
        HO = torch.tensor([o for _, _, o, _ in held]).to("cuda")
        HY = torch.tensor([lab + [0.0] * (n_tests - len(lab)) for _, _, _, lab in held]).to("cuda")
        pred = (model(HX, HO) > 0).float()
        mask = torch.tensor([[1.0] * len(lab) + [0.0] * (n_tests - len(lab)) for _, _, _, lab in held]).to("cuda")
        acc = float(((pred == HY).float() * mask).sum() / mask.sum())
        pos = (HY > 0.5) & (mask > 0.5)
        neg = (HY <= 0.5) & (mask > 0.5)
        tpr = float((pred[pos] == 1).float().mean()) if pos.any() else 0.0
        tnr = float((pred[neg] == 0).float().mean()) if neg.any() else 0.0
    res = {"model": "LTC" if model.is_ltc else "GRU", "held_acc": round(acc, 3),
           "balanced_acc": round((tpr + tnr) / 2, 3), "tpr": round(tpr, 3), "tnr": round(tnr, 3),
           "n_train": n, "n_held": len(held)}
    print(res, flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
