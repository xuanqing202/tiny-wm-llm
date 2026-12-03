"""一键冒烟：把纯 CPU 的实验跑一遍，打印结果表（不依赖 GPU / 大模型）。

覆盖：
  · 框架循环（run_frame_demo）
  · 规则写 vs 参数写（run_cut2）
  · 验证器判别力（run_verifier_depth）
  · 验证器分级（run_verifier_tiers）
  · 留一族评测（run_loso）

用法：python run_smoke.py
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable or r"D:\py311\python.exe"


def run(script):
    r = subprocess.run([PY, "-X", "utf8", script], cwd=BASE, capture_output=True, text=True)
    return r.returncode, r.stdout[-400:], r.stderr[-300:]


def main():
    scripts = ["run_frame_demo.py", "run_cut2.py", "run_verifier_depth.py",
               "run_verifier_tiers.py", "run_loso.py"]
    rows = []
    for s in scripts:
        code, out, err = run(s)
        rows.append({"script": s, "exit": code,
                     "tail": out.strip().splitlines()[-1] if out.strip() else ""})
        print("%-28s exit=%d  %s" % (s, code, rows[-1]["tail"]), flush=True)
    ok = all(r["exit"] == 0 for r in rows)
    print(json.dumps({"all_ok": ok, "n": len(rows)}, ensure_ascii=False), flush=True)
    json.dump(rows, open(os.path.join(BASE, "out", "smoke.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
