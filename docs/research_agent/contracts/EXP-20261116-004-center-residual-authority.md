# 中心目标 gated residual 控制权扫描

```yaml
contract_id: EXP-20261116-004
title: 中心目标 gated residual 成对控制权扫描
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1-center-top1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结的 physical-grasp 中心目标系统中，release-to-contact 的 7 维关节位置残差在 `±0.015 rad` 满预算下，能否安全且可测地移动远侧落点？

## 2. 假设与机制

- 假设：至少一个关节方向能在不破坏 Contact/Legal/Net 的前提下，使落点均值移动超过基线噪声。
- 机制：确认释放后到首次拍球接触前，恒定关节目标偏置改变击球拍位、拍速或拍面，从而改变落点。
- 推翻结果：所有安全方向的成对平均落点移动均小于 0.03 m，或置信区间无法排除零效应。

## 3. 结论边界

- 能回答：当前动作空间是否具有值得继续建模/训练的控制权。
- 不能回答：PPO 是否能学到该控制、局部线性模型是否成立、时间变化残差的全部能力、其他目标或真机表现。
- `±0.015 rad` 是全范围割线扫描，不称为局部导数；只有正负方向近似反对称时才报告中心割线斜率。

## 4. 冻结 baseline

- physical grasp、真实接触丢失释放、Top-1 center reference。
- `swing_speed_ff_gain=-2.0`，nominal release speed `0.45 m/s`。
- fixed target `[2.47, 0.0]`；reset noise 与阶段 0 正式基线一致。
- `residual_scale=0.015`，`clip_residual=1.0`，动作仅在确认释放到首次接触间生效。
- 不改变奖励、事件链、episode 终止或指标分母。

## 5. 变量设计

### 对照组

- `zero_a`：40 个完整 episode，零残差。
- `zero_b`：相同 seed 从新环境重复40集，用于验证逐 episode 可配对性。

### 干预组

- 7 个右臂关节逐一施加恒定 `+1.0` 或 `-1.0` action；物理关节目标偏置为 `±0.015 rad`。
- 其他6个动作维度为零。

### 保持不变

- 单环境顺序执行；每个 condition 都从相同 NumPy/Torch seed 和全新环境开始。
- reference、物理、reset noise、目标、episode 数和最大步数不变。

## 6. 数据与样本

- 可配对性检查：`zero_a` 对 `zero_b`，40 对逐 episode。
- 正式 screen：1 个 zero + 14 个关节/符号条件，各40集；加可配对复测共640集。
- 配对键：episode index；释放时间、位置、速度必须逐对一致。若失败，停止并改为 release-state snapshot 分叉，不输出控制权结论。
- Hit/Legal/Net 分母为全部完整 episode；落点位移仅用两条件都有有效远侧落点的配对子集，并报告覆盖。

## 7. 指标与验收

### 硬门槛

- 40/40 episode 每桶齐全；无 NaN/Inf；原始逐 episode、manifest、hash、日志齐全。
- `zero_a`/`zero_b` 的 release time/position/velocity 与 landing/事件逐条复现。
- 每个干预 condition 的 release state 与其 paired zero 一致。

### 安全门槛

- Contact >=95%，Legal >=90%，Net contact <=5%。不安全方向不作为可用控制权。

### 主要指标

- 成对 `Δlanding_x`、`Δlanding_y`、二维位移和 `Δerror` 的均值、中位数、95% bootstrap CI。
- Hit@15、Legal、Net 的成对差值。
- 正负条件中心割线 `(landing(+)-landing(-))/(2*0.015)` 与反对称误差。

### 判定区间

- 所有安全方向 `<0.03 m`：当前7D位置残差控制权不足，停止 PPO。
- 最大安全方向 `0.03–0.08 m`：只对最有效2–3维做多幅度线性区间复验。
- 最大安全方向 `>0.08 m` 且正负近似反对称：动作空间具备明显控制权，进入低维系统辨识/控制器设计。

## 8. 执行阶段与预算

1. 静态检查与合成数据单测。
2. 2–3 episode 协议 smoke。
3. 40 episode zero/zero 可配对性检查。
4. 14 个满幅干预条件。

- 预算：640 个完整 episode，单 CPU 进程；预计30–60分钟。
- 提前停止：复现失败、release state 不匹配、NaN/Inf、覆盖不足或协议漂移。

## 9. 判读分支

- 控制权不足：回到 reference/phase/swing-speed/racket-pose 动作设计。
- 有中等控制权：对 top directions 测 `±0.00375/±0.0075/±0.015`，再拟合局部模型。
- 有明显控制权：先拟合有界线性控制器和 oracle 上限，再决定是否恢复 PPO。
- 协议无效：停止，改用 release-state snapshot 分叉；不得沿用非配对结果。

## 10. 允许和禁止

### 允许

- 新建只读评测工具、测试与新 artifact 目录。
- 对原始成对结果做确定性 bootstrap 和汇总。

### 禁止

- 不启动 PPO、不修改 reference、不扩大 residual budget。
- 不用独立随机桶冒充成对结果。
- 不覆盖阶段 0/4 历史产物或正式 reference。

## 11. 交付物

- `manifest.json`、`episodes.json`、`metrics.json`、`run.log`、`report.md`。
- zero/zero 复现审计、逐关节安全性与控制权排名。

## 12. 批准记录

- 用户批准原话：`那开始吧`
- 批准日期：2026-11-16
- 批准范围：成对 residual 控制权测量；不含 PPO 训练或后续动作空间修改。
