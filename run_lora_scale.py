"""公平的缩放实验：同样微调（LoRA）、同样数据与步数，比较 0.5B / 1.5B / 3B。

上一轮的 0.5B→3B 对比只说明「预训练模型的零样本能力」——它把「更多参数」和「更多预训练」混在一起。
这一轮的控制：
  · 同一套指令数据（描述 → 原语，含同义改写）；
  · 同样的 LoRA 配置与步数；
  · 同样在留出集上评测；
  · 对照：微调前（零样本）vs 微调后。

判据：若「微调后 3B > 微调后 0.5B」的差距明显大于零样本差距，才说明「涨参数」在训练后依然有用。

用法：python run_lora_scale.py --model 0.5b|1.5b|3b [--4bit]
"""
import argparse
import json
import os
import random
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE, "out")
MODELS = {
    "0.5b": r"D:/models/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master",
    "1.5b": r"D:/models/models/Qwen--Qwen2.5-1.5B-Instruct",
    "3b": r"D:/models/models/Qwen--Qwen2.5-3B-Instruct",
}
NAMES = ["map1", "map2", "map3", "rev", "rot1", "rot2", "rot3", "dup", "neg", "id"]

# 每个原语的多种说法（训练/留出按说法分）
SAY = {
    "map1": ["把每个字符向后移动一位", "每个字母后移一格", "字符整体加一", "所有字符向后挪一位"],
    "map2": ["把每个字符向后移动两位", "每个字母后移两格", "字符整体加二", "所有字符向后挪两位"],
    "map3": ["把每个字符向后移动三位", "每个字母后移三格", "字符整体加三", "所有字符向后挪三位"],
    "rev": ["把字符串反转", "把字符串倒过来", "逆序排列字符", "字符串前后颠倒"],
    "rot1": ["把字符串向左旋转一位", "循环左移一格", "把第一个字符挪到末尾"],
    "rot2": ["把字符串向左旋转两位", "循环左移两格", "把前两个字符挪到末尾"],
    "rot3": ["把字符串向左旋转三位", "循环左移三格", "把前三个字符挪到末尾"],
    "dup": ["把字符串重复一遍拼在后面", "把字符串复制一份接在后面", "自己拼自己"],
    "neg": ["把每个字符换成它对侧位置的字符", "字符取反（a变d）", "字母表里对称替换"],
    "id": ["保持不变", "原样返回", "不做任何修改"],
}


def build_data():
    train, held = [], []
    for name in NAMES:
        says = SAY[name]
        for i, s in enumerate(says):
            item = (s, name)
            (held if i == len(says) - 1 else train).append(item)
    return train, held


OPTIONS = "、".join(NAMES)
PROMPT = "描述：%s\n选项：%s\n这只对应哪一个？只回答选项名：\n"


def parse_label(text):
    m = re.search(r"(map[123]|rot[123]|rev|dup|neg|id)", text)
    return m.group(1) if m else ""


def evaluate(model, tok, items):
    import torch
    ok = 0
    samples = []
    for desc, name in items:
        ids = tok(PROMPT % (desc, OPTIONS), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        hit = parse_label(text) == name
        ok += int(hit)
        samples.append({"desc": desc, "truth": name, "pred": text.strip()[:20], "ok": hit})
    return round(ok / len(items), 3), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--4bit", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import peft.import_utils as _piu
    _piu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _lt
        _lt.is_torchao_available = lambda: False
    except Exception:
        pass
    from peft import LoraConfig, get_peft_model

    path = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True)
    if args.__dict__["4bit"]:
        from transformers import BitsAndBytesConfig
        kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True),
                  device_map={"": "cuda"}, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    model.config.use_cache = False

    train, held = build_data()
    rng = random.Random(0)

    zero_acc, _ = evaluate(model, tok, held)

    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                     lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    texts = [PROMPT % (d, OPTIONS) + n for d, n in train]
    for step in range(1, args.steps + 1):
        batch = [texts[rng.randrange(len(texts))] for _ in range(2)]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        labels = enc["input_ids"].clone()
        out = model(**enc, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print("step %d loss %.4f" % (step, float(out.loss)), flush=True)

    model.eval()
    ft_acc, samples = evaluate(model, tok, held)

    res = {"model": args.model, "4bit": bool(args.__dict__["4bit"]),
           "zero_shot_acc": zero_acc, "finetuned_acc": ft_acc,
           "n_held": len(held), "samples": samples}
    print(json.dumps({k: res[k] for k in ("model", "zero_shot_acc", "finetuned_acc")},
                     ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "lora_%s.json" % args.model), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", os.path.join(OUTDIR, "lora_%s.json" % args.model))


if __name__ == "__main__":
    main()
