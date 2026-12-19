# 中心目标 physical-grasp 零残差正式基线

```yaml
contract_id: EXP-20261116-002
title: 中心目标 physical-grasp 零残差正式基线
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在当前 `physical-grasp-v1`、Top-1 中心参考轨迹和 `swing_speed_ff_gain=-2.0` 下，零残差控制的正式落点与合法性基线是多少？

## 2. 假设与机制

- 假设：零残差仍能稳定完成接触和事件链，但释放动力学会造成可测的落点散布。
- 预期机制：物理握持与真实离手产生释放状态方差，主要体现为落点 X/Y 误差及尾部误差。
- 能推翻该假设的结果：在冻结协议下无法完成规定覆盖，或零残差结果与历史候选差异无法由配置/物理变化解释。

## 3. 结论边界

- 本实验能回答：冻结中心目标下零残差的正式参考值，以及后续 residual PPO 的比较基线。
- 本实验不能回答：residual PPO 是否优于基线、释放后观测是否足以闭环控制、左/右目标或真机表现。
- 适用范围：MuJoCo `physical-grasp=True`、中心目标 `[2.47, 0.0]`、当前 Top-1 reference 与事件链。

## 4. 冻结 baseline

- baseline ID：`physical-grasp-v1`
- Git：运行时记录 `git_available`；若不可用记录关键文件 SHA256。
- 场景与资产：当前 MuJoCo drop-serve 场景，真实多指握持和接触分离释放。
- reference：`artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json`
- 控制器：零残差，`swing_speed_ff_gain=-2.0`，nominal release speed `0.45 m/s`。
- 目标与噪声：中心目标；不新增扰动注入，保留环境自然物理随机性；事件链与落点判据冻结。
- 评测协议：3 个独立进程 seed（0/1/2），每个 200 个完整 episode；Hit@K 分母为全部完整 episode；Mean/P90 只在有效远侧落点子集上计算并报告 coverage。

## 5. 变量设计

### 对照组

- 零残差 Top-1 控制：建立后续 PPO 的唯一正式比较基线。

### 干预组

- 无。本合同只测基线，不训练策略、不改变 reference。

### 保持不变

- 物理场景、抓握、释放语义、PD、控制频率、事件检测、目标、reference、episode 预算和指标分母。

## 6. 数据与样本

- 开发/screen 数据：已有 smoke 与历史 3×80 结果只作诊断，不并入正式 pooled 结果。
- 正式数据：seed 0/1/2，各 200 episodes。
- 每个 seed 必须由独立进程启动并记录实际 seed；ThreadedVecEnv 不声称位级复现。
- 缺失、超时或不完整 episode 不得静默丢弃；覆盖不足即正式验收失败。

## 7. 指标与验收

### 硬门槛

- 3 个 seed、每 seed 200 个完整 episode、中心目标桶齐全。
- 原始逐 episode 记录、配置/输入 hash、命令和完整日志齐全。
- Pooled 指标从 600 条原始 episode 重新计算，而非平均 per-seed P90 或标准差。

### 主要指标

- contact/legal/net-contact：全部完整 episode 分母。
- Hit@15/20：全部完整 episode 分母。
- landing coverage：有效远侧落点数 / 全部完整 episode。
- Mean error、P90 error、X/Y 均值与标准差：有效落点子集，并同时报告 coverage。

### 辅助诊断

- failure_reason、事件链、逐 seed 分布、release speed 与落点误差关系。

### 覆盖检查

- 目标数 1、seed 数 3、每桶 200、完整 episode 600；任何缺桶直接失败。

## 8. 执行阶段与预算

1. 静态检查/单元测试：环境回归、serve metrics、residual gating。
2. Smoke：当前 8 项 center residual smoke 全部通过。
3. Quick screen：不额外改变正式样本；若启动失败先修复协议/实现。
4. 正式评测：3 个独立 seed × 200 episodes。

- 时间或算力上限：按当前 CPU 预算运行；先保留已完成 seed 的原始产物。
- 提前停止：NaN/Inf、测试失败、配置漂移、覆盖或分母错误、事件链协议异常。

## 9. 判读分支

- 若覆盖和协议通过：将结果作为 `Verified` 或 `Supported` 的正式 zero-residual comparator，供 PPO 后续比较。
- 若合法性/事件链失败：先诊断环境或 reference，不启动 PPO 长训练。
- 若只精度门槛失败：保留为基线事实，不擅自修改 reference；进入已批准的 PPO 阶段时以该结果为比较对象。
- 若协议或证据无效：停止并修订合同，不沿用结果。

## 10. 允许和禁止

### 允许

- 修改评测器以修正分母、coverage 和 pooled 聚合。
- 创建新的 run 目录、manifest、逐 episode JSON、metrics、日志和报告。
- 运行冻结配置下的测试与正式评测。

### 禁止

- 不改物理、reference、奖励、事件链或验收门槛。
- 不把历史 3×80 或 40 集假设数字并入正式结果。
- 不启动 residual PPO 长训练或下一目标训练。
- 不覆盖旧结果或正式 reference bank。

## 11. 交付物

- 唯一 run ID 与 `manifest.json`；
- 每 seed 原始逐 episode 结果及 pooled `episodes.json`；
- 确定性 `metrics.json`；
- 完整 `run.log`；
- `RUN_REPORT_TEMPLATE.md` 格式报告。

## 12. 批准记录

- 用户批准原话： “PPO 计划收到，从阶段 0 开始……我先把正式零残差基线跑出来，同时并行推进阶段 1–2。”
- 批准日期：2026-11-16
- 批准范围：阶段 0 正式零残差基线；阶段 1–2 代码、回归与 smoke，不含未批准的长 PPO 训练。

