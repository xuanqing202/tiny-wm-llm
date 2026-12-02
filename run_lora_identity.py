"""验证「出生即恒等」：LoRA 默认零初始化插入时，输出是否逐位不变。

做法（0.5B）：
  1. 原模型跑一个固定 prompt，记录 logits；
  2. 用 peft 插入 LoRA（默认 init：lora_B=0），再跑同一 prompt，比较最大差异；
  3. 把 lora_B 随机化（非恒等出生），再跑，比较差异。

判据：默认初始化下差异应 ≈ 0（浮点误差级）；随机初始化下应显著大于 0。

用法：python run_lora_identity.py
"""
import json
import os
import sys

import torch

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out", "lora_identity.json")
MODEL = r"D:/models/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master"


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # 绕过 peft 的 torchao 分派（本机 torchao 0.10 < 要求的 0.16）
    import peft.import_utils as _piu
    _piu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _lt
        _lt.is_torchao_available = lambda: False
    except Exception:
        pass
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, local_files_only=True).eval()
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        base = model(**ids).logits.float().clone()

    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                     lora_dropout=0.0, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.eval()

    with torch.no_grad():
        after_init = model(**ids).logits.float()

    diff_default = float((after_init - base).abs().max())

    # 非恒等出生：把 lora_B 随机化
    import torch.nn as nn
    n_perturbed = 0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                p.normal_(0.0, 0.05)
            n_perturbed += 1
    with torch.no_grad():
        after_random = model(**ids).logits.float()
    diff_random = float((after_random - base).abs().max())

    res = {"layers_perturbed": n_perturbed,
           "max_logit_diff_default_init": diff_default,
           "max_logit_diff_random_init": diff_random,
           "identity_at_birth": diff_default < 1e-3}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
