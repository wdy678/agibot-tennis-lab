# 中心目标低维 residual 多幅度系统辨识

```yaml
contract_id: EXP-20261116-005
title: 中心目标低维 residual 多幅度响应与交叉验证控制器
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1-center-top1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

上一轮筛出的 shoulder pitch、shoulder roll、shoulder yaw 三个轴，在较小幅度下是否形成安全、可预测的落点响应，使仅依赖释放状态的低维控制器优于零残差？

## 2. 假设与机制

- 假设：至少两个方向在 `0.00375/0.0075/0.015 rad` 范围内具有单调响应，且按 episode 分组的交叉验证动作选择器能在不损害合法性的前提下改善中心目标精度。
- 机制：释放后到首次拍球接触前的低维关节偏置改变拍位、拍速或拍面；释放状态决定同一偏置的落点效果。
- 推翻结果：小幅响应仍不安全/不单调，或严格 out-of-fold 控制器相对零残差没有实质精度提升。

## 3. 结论边界

- 能回答：三个预选轴的多幅度响应、全局安全性，以及释放状态能否预测离散低维动作。
- 不能回答：PPO 的最终表现、连续动作最优性、独立 seed 泛化、其他目标和真机效果。
- 本轮是开发性系统辨识；交叉验证结果即使通过，也必须再做独立 seed 正式验证。

## 4. 冻结 baseline

- physical grasp、真实接触丢失释放、中心 Top-1 reference。
- `swing_speed_ff_gain=-2.0`，nominal release speed `0.45 m/s`。
- fixed target `[2.47, 0.0]`；reset noise、事件链和 episode 终止保持上一轮不变。
- `residual_scale=0.015`，动作仅在确认释放到首次接触间生效。
- 不修改 reference、奖励、物理资产或指标分母。

## 5. 变量设计

### 对照组

- `zero_a` 与 `zero_b`：相同 seed 各40集，验证逐 episode 位级配对。

### 干预组

- shoulder pitch：正负方向各 `0.00375/0.0075/0.015 rad`。
- shoulder roll：正方向三档；负方向仅 `0.00375/0.0075 rad`，避开上一轮不安全满幅。
- shoulder yaw：负方向三档；正方向仅 `0.00375/0.0075 rad`，避开上一轮不安全满幅。
- 每组仅一个关节施加恒定 gated residual，其他动作维为零。

### 保持不变

- 单环境、相同 seed、全新环境逐 condition执行。
- target、reference、物理、reset noise、episode数和最大步数不变。

## 6. 数据与样本

- 18组条件 × 40完整episode，共720集。
- 配对键为episode index；release time/position/velocity必须完全一致。
- 系统辨识用5折交叉验证，按episode index分组；同一释放状态的所有condition必须在同一折。
- 每折仅用训练episode拟合各动作的岭回归落点模型，在验证episode按预测误差选择安全动作。
- 无有效落点的episode仍计入Legal/Net/Hit分母。

## 7. 指标与验收

### 硬门槛

- 18组条件各40集；原始逐episode、manifest、hash和日志齐全。
- zero/zero及所有干预的释放状态逐条一致，无NaN/Inf。
- 安全条件：Contact >=95%、Legal >=90%、Net <=5%。

### 主要指标

- 各方向/幅度的成对落点位移、95% bootstrap CI、Legal/Net/Hit@15和误差。
- 响应幅度的单调性、线性拟合R²和反向安全边界。
- 5折out-of-fold选择器相对同episode零残差的Hit@15、mean error、P90、Legal和Net。

### 判定

- `predictive_gain`：OOF Hit@15至少提高10个百分点、mean error至少降低0.02 m，同时Legal >=90%、Net <=5%。
- `authority_but_not_predictive`：多幅度控制权明确，但OOF未达到上述提升。
- `insufficient_or_unsafe`：没有至少两个安全且有可测响应的方向。

## 8. 执行阶段与预算

1. 静态检查与合成数据单测。
2. 2集配对smoke。
3. 18组×40集正式开发扫描。
4. 仅对原始数据做确定性交叉验证和汇总。

- 上限：720完整episode，单CPU进程，预计45–75分钟。
- 提前停止：配对失败、NaN/Inf、覆盖不足或协议漂移。

## 9. 判读分支

- `predictive_gain`：冻结模型设计，另建独立seed验证合同；仍不自动启动PPO。
- `authority_but_not_predictive`：检查状态特征/时序动作，不用增加PPO迭代掩盖可预测性问题。
- `insufficient_or_unsafe`：回到reference、phase、swing-speed或拍面姿态控制变量。
- 协议无效：停止并修订合同，不沿用结果。

## 10. 允许和禁止

### 允许

- 新建评测脚本、单测和新artifact目录。
- 从原始配对结果做确定性bootstrap、线性拟合和交叉验证。

### 禁止

- 不启动PPO、不修改reference、不扩大`0.015 rad`预算。
- 不把交叉验证写成独立seed正式验证。
- 不覆盖历史产物或正式reference。

## 11. 交付物

- `manifest.json`、`episodes.json`、`metrics.json`、`run.log`、`report.md`。
- 多幅度响应表、OOF逐episode选择和判读分支。

## 12. 批准记录

- 用户批准原话：`继续`
- 批准日期：2026-11-16
- 批准范围：按上一轮建议继续低维多幅度系统辨识；不含PPO或独立seed正式验证。
