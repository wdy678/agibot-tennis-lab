# 中心目标 gated residual PPO 阶段 1–2 代码与 smoke

```yaml
contract_id: EXP-20261116-003
title: 中心目标 release-aware gated residual PPO 阶段 1–2 smoke
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

release-aware gated residual PPO 的动作窗口、零初始化和观测接口是否能在不改变零残差行为的前提下安全运行？

## 2. 假设与机制

- 假设：零初始化 actor 在 gate 外严格无残差，在 gate 内初始仍近零，并能完成短 smoke 更新而不出现数值或接口错误。
- 预期机制：残差只在 release-to-contact 的 6 个控制步开放；ball-held、release-speed 和 release-gate 观测使策略接口完整。
- 能推翻该假设的结果：零残差轨迹变化、gate 外泄漏、NaN/Inf、训练迭代不前进或 frozen eval 无法运行。

## 3. 结论边界

- 本实验能回答：代码/接口/smoke 是否满足进入后续 PPO quick screen 的前置条件。
- 本实验不能回答：PPO 是否改善正式落点、三 seed 稳定性或真机迁移。

## 4. 冻结 baseline

- baseline ID：`physical-grasp-v1`；reference 与中心目标同 EXP-20261116-002。
- 控制结构：`q_target=q_ref+residual*0.015`，clip residual 1.0；actor 输出层零初始化。
- 初始训练配置：`init_noise_std=0.008`、`lr=1e-5`、`clip_param=0.05`、1 epoch、entropy 0；奖励仅保留 smoke 所需的接触/事件项，`reward_approach_scale=0`。
- gate：release-to-contact 窗口；每 episode 期望约 6 个 policy steps。

## 5. 变量设计

### 对照组

- 同一 frozen center config 的 zero-residual evaluator。

### 干预组

- 只运行零初始化 actor 的 10 iteration smoke 与冻结评估；不进行正式长训练。

### 保持不变

- 物理、reference、目标、事件链、episode 结束条件和基线指标口径。

## 6. 数据与样本

- smoke 使用脚本预设短预算；冻结评估使用脚本固定样本。
- 关键验收是逐步 trace，不以 smoke 的小样本率替代正式 baseline。

## 7. 指标与验收

- zero-init policy 与 zero-residual reference 的 landing error gap 为 0（或机器精度范围内），legal/contact 一致。
- gate 外 residual 为 0；每 episode gate-open step 计数符合窗口。
- 10 iterations 单调推进，无 NaN/Inf，release-speed sensitivity 可观测，checkpoint/eval 可运行。
- 记录 `residual_gate_open_rate`、`residual_rad_open_mean` 和 duty-weighted `residual_rad_window_mean`；rollback guard 的阈值作用于窗口内指标。

## 8. 执行阶段与预算

1. 运行环境与 gating 回归测试。
2. 运行 center residual smoke（8 项检查）。
3. 仅在全部通过后，建议用户决定是否开始 PPO quick screen；本合同不自动启动长训练。

## 9. 判读分支

- 全部通过：阶段 1–2 `Verified`，可把后续 PPO quick screen 作为新合同/用户批准范围。
- 任一 gate 或零残差一致性失败：停止，修复接口并重新 smoke。
- 若只出现指标口径问题：不解释为训练失败，先修订评测器。

## 10. 允许和禁止

### 允许

- 修改 gating、观测、smoke 与评测器实现；添加测试和新产物。

### 禁止

- 不修改正式 baseline 的物理/reference/门槛。
- 不以 smoke 结果宣称 PPO 已提升。
- 不启动 100+ iteration 长训练、三 seed 正式 PPO 或改变课程，除非另有批准合同。

## 11. 交付物

- 测试日志、smoke 日志、逐项检查结果；
- 最终代码配置快照；
- 一份简短报告，列明已测/未测与下一步分支。

## 12. 批准记录

- 用户批准原话： “PPO 计划收到，从阶段 0 开始……同时并行推进阶段 1–2。”
- 批准日期：2026-11-16
- 批准范围：阶段 1–2 代码、测试、10 iteration smoke 与冻结评估。

