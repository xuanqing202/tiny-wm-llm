# tiny-wm-llm —— 小世界模型 × 小 LLM 的结合实验

> 在单机、小模型（0.5B–3B）上，把「小版世界模型 + 小 LLM + 验证器」接成一条流水线，
> 再把它放进「自修改」的循环里，用对照实验回答：**两者什么时候结合更强、什么时候只是成本。**

---

## 一句话结论

| 能力 | 结论 | 关键数字 |
|---|---|---|
| 参数扩容 | 只买到「读得懂/写得对」 | LoRA 缩放 .40 → .60 |
| 结构动作空间 | 换成 AST 编辑是最大单点提升 | 随机 .317 → **1.000** |
| 改自身代码 | 可行、可验证、可持久 | .883 → **1.000**，调用 1.98 → 1.12 |
| 跨代累积 | 成立、零回退 | 八代，.625 → **1.000**，成本 2.50 → 1.00 |
| 跨族迁移 | 取决于语义交集 | C .666 / D .500（上限约 .67） |
| 验证器 | 不是瓶颈，够用即可 | k=1 就 1.000 |
| LLM + 世界模型 | 失败集合错开时更强 | combined **.80** = 1 − 重叠 20% |
| 诊断条件化 | 把「哪里错了」告诉 LLM | .733 → **.933**（+20pp） |
| 共演化 | LLM 修法蒸馏成规则 | LLM 调用 **−30%**，成功率不变 |
| 验证器分级 | 纯工程收益 | 测试执行 **−53%** |

**总结：能被继承的是结构（动作空间、规则、策略文件）；跨族迁移卡在「语义表示」，不是参数。**

---

## 这个仓库是什么

一间**风洞**：不造飞机，只测「哪些设计在风洞里就散架」。

- 任务：4 个合成族（求和 / 求最大 / 过滤收集 / 夹取），每族 6–8 类结构缺陷；
- 验证：真实 `exec` + 断言，**没有学习出来的判官**；
- 动作：AST 编辑（结构动作），不是字符串替换；
- 自修改：harness 把学到的规则写进 `selfmod/strategy.py`，下一代继承；
- 对照：每个结论都有基线、预算与失败案例。

---

## 快速开始

环境：Windows + `D:\py311\python.exe`（torch / transformers / peft），8GB 显存足够跑 0.5B–3B。

```bash
# 1) 自适应循环（§21）：harness 改写自己的策略文件
python run_selfmod.py

# 2) 跨代累积（§22–23）：八代、成功率与成本曲线
python run_selfmod_gen3.py
python run_expand.py

# 3) 跨族迁移（§24–30）：A/B/C/D 四族与语义表示
python run_cross.py
python run_semantic.py
python run_loso.py

# 4) LLM + 世界模型（§31–32, §35–42）：流水线、补集、诊断、共演化
python run_pipeline.py
python run_complement2.py
python run_llm_context.py
python run_coevolve.py

# 5) 工具与效率（§39–41）
python run_multiturn.py
python run_verifier_tiers.py
python run_scale_diag.py --model 1.5b
```

所有结果写到 `out/*.json`，逐节记录在 [RESULTS.md](RESULTS.md)。

**一键冒烟**（纯 CPU，不需要 GPU）：

```bash
python run_smoke.py
```

---

## 目录

```
core/            四族合成任务（corpus2=A, corpus_b=B, corpus_c=C, corpus_d=D）
selfmod/         harness 自动改写的策略文件（不要手改）
frame/           五列接口（What/How/When/Who/Guard）与统一循环
run_*.py         每个实验一个入口
results 文档      RESULTS.md（逐节）、REPORT.md（总报告）、UNIFIED.md（框架）、
                 EXPLAIN.md（大白话）、深线重判-前人方法、嵌合与效率-小结
```

## 五列框架（工程接口）

```
What（改什么）  Artifact.read/write/snapshot/restore
How（怎么改）   Writer.apply(artifact, candidate)
When（何时改）  Detector.should_modify(state)
Who（谁提议）   Proposer.propose(state, artifact)
Guard（怎么不崩） Guard.accept(before, after)
```

`frame/loop.py` 把它们串成：观测 → 检测 → 提议 → 写入 → 验收 → 保留/回滚。

## 深线（理论主线）

> **所有自我修改，都是在「出生即恒等」的前提下重新分配容量；改完由选择器决定新容量是否可见。**

- 恒等造得干净（零初始化、不写入、快照）→ 插入不伤旧能力；
- 选择器够精确（留出集、验证器）→ 收益才兑现；
- 跨族迁移 = 让「不可见」变「可见」→ 需要共享坐标（表示）。

---

## 文档

- [已成立结果](已成立结果.md)：可复现的九条结论（含数字与复现命令）
- [未成功方向-RL顿悟](未成功方向-RL顿悟.md)：五次失败与边界
- [RESULTS.md](RESULTS.md)：逐节实验记录
- [UNIFIED.md](UNIFIED.md)：五列接口与深线
- [EXPLAIN.md](EXPLAIN.md)：大白话版

## 边界（重要）

- 任务全是模板生成的**合成任务**，不是真实仓库；
- 跨族上限约 .67，且**取于语义交集**，加族/加参数都推不动；
- LLM 只在「训练分布内」或「被诊断告知错在哪」时有效，分布外接近随机；
- 换更大模型在本样本上**非单调**（1.5B 最好，3B 回落）；
- 所有结论都在小规模、少样本条件下得到，**不能外推到通用能力**。

---

## 引用与致谢

本项目在方法上参考了（仅列名，未逐篇核实）：

- 程序修复与 AST 动作空间（Generate-and-Validate 系列）
- LoRA / PEFT（低秩增量）
- 世界模型与规划（Dreamer 系列、RAP）
- 测试时扩展 / 自一致性
- Net2Net / 模型生长（作为「恒等出生」的实例）

文献编号与年份待逐篇核对后补入。

## License

MIT © 2026 xuanqing202
