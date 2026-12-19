# EXP-20261115-001：完整球状态的可观测性增益

```yaml
contract_id: EXP-20261115-001
title: 完整球状态是否比 release-speed 标量更能预测发球结果
status: Draft
created: 2026-11-15
baseline_id: physical-grasp-v1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在 physical-grasp-v1 的固定中心目标条件下，释放后完整球状态是否能在独立 seed 上，比单一 `release_speed` 更准确地预测 landing X 和合法落台结果？

该实验先回答“信息是否足够”，不直接实现在线控制器。

## 2. 假设与机制

### 假设

标量 release speed 丢失了速度方向、球位置、击球前状态和拍球相对几何。加入这些状态后，简单局部模型应在 held-out seed 上显著降低 landing-X 预测误差，并更好地区分合法落台与失败。

### 预期机制

真实释放扰动经过抛物线飞行和击球几何非线性传播。现有标量 feedforward 只能补偿一阶趋势，完整事件状态能表示剩余变化。

### 可证伪结果

在按 seed 留出的评测中，完整状态模型相对 `release_speed -> landing_X` 基线没有稳定改善，或者改善只来自同一运行内的数据泄漏。

## 3. 结论边界

### 能回答

- 当前传感状态是否足以支持局部模型闭环；
- 哪个事件时刻的状态最有预测价值；
- 标量 feedforward 的剩余误差是否具有可预测结构。

### 不能回答

- 在线控制一定能通过 P6；
- P7/P8 多目标性能；
- PPO、iLQR 或某种控制器一定优于其他方法；
- 真机可用性。

## 4. 冻结 baseline

- 场景：physical-grasp scene。
- 目标：中心 `[2.47, 0.0]`。
- residual action：zero residual。
- 事件链和指标：保持当前 strict evaluator，不修改成功语义。
- 正式 reference bank：不覆盖。
- 对照控制器 A：默认无 timing/swing feedforward。
- 对照控制器 B：当前最好受支持候选，`swing_speed_ff_gain=-2.0`、nominal `0.45`、`swing_y=-0.0358`、`hit_x=-0.0545`。

执行前必须把实际场景、代码、reference 和配置 hash 写入 manifest。若配置与此处冲突，以停止并修订合同处理，不静默采用新默认值。

## 5. 数据记录

对每个完整 episode 至少记录：

- seed、run ID、控制器组和 episode index；
- release time、release position、三维 release velocity；
- 一个预注册的击球前决策时刻的球位置和速度；
- 同时刻的拍面位置、线速度、法向或可获得的等价状态；
- 首次拍球接触前的相对位置与相对速度；
- contact、near-side bounce、net contact、net cross、far-side bounce、legal；
- landing XY、landing error 和失败原因。

击球前决策时刻必须在查看正式标签前固定。若实现上无法可靠取得，先用 smoke 决定事件定义，然后修订合同再收正式数据。

## 6. 模型与对照

### 基线模型

- 输入：release speed magnitude；
- 输出：landing X；
- 模型：带截距的一元线性回归。

### 候选模型

- 输入：预注册的完整球状态和必要的拍球相对状态；
- 首选可解释的正则化线性或低阶模型；
- 本合同不使用深层神经网络；
- 特征标准化只在训练 fold 拟合。

### 评测拆分

按 seed 或独立 run 分组留出，禁止把同一并行运行的 episode 随机打散到训练和测试两侧。

landing-X 回归只在产生有效落点的 episode 上计算，但必须同步报告全部 episode 的合法率和落点覆盖率。不得用回归子集结果宣称整体控制成功。

## 7. 样本与阶段

### Smoke

- 每组 5 episodes；
- 验证所有字段存在、事件时序合理、单位正确；
- 不做研究结论。

### Quick screen

- 每组 1 个开发 seed × 40 episodes；
- 只检查是否有明显预测增益和数据问题；
- 不调正式验收门槛。

### 正式可行性评测

- 每组 3 seeds × 80 episodes；
- 每个 seed 使用独立进程；
- 所有组必须收满完整 episode；
- 候选模型和特征集合在正式运行前冻结。

## 8. 主要指标与建议判据

### 覆盖硬门槛

- 声明组别、seed 和 episode 全部出现；
- 每个字段缺失率为 0，或在报告中使对应 episode 明确无效并导致覆盖失败；
- 不允许左删失、只保留 landed 样本后仍声称整体通过。

### 主要指标

- 按 seed 留出的 landing-X RMSE；
- 相对一元 release-speed 基线的 RMSE 改善；
- 每个 fold 的改善方向；
- legal/landed 覆盖和失败原因。

建议的“值得进入控制器实现”判据：

- 完整状态模型在至少 2/3 held-out folds 上把 landing-X RMSE 降低至少 20%；
- 任一 fold 不得相对基线恶化超过 5%；
- 改善不能依赖删除更多失败 episode；
- 特征消融显示增益来自释放标量之外的状态，而非运行 ID 或泄漏变量。

该百分比是第一版工程判据，不是论文最终统计标准；执行前可由用户调整。

## 9. 判读分支

- 达到建议判据：新建合同，实现受约束的局部模型控制，并与无补偿、标量 feedforward 同协议比较。
- 有改善但不稳定：检查事件时刻、非线性和相对拍球状态；只允许一次预注册修订后复验。
- 无明显改善：停止局部模型控制路线，优先改释放源物理或增加真正可观测状态。
- 数据覆盖或事件记录失败：本合同无效；修复采集协议后重新开始，旧样本不混入正式集。

## 10. 预算与约束

- 先 smoke，再 quick screen；未通过不得进入正式运行。
- 不启动 PPO、长训练或多目标搜索。
- 不修改物理参数、事件判据和正式 reference bank。
- 不覆盖现有 P6/P7/P8 结果。
- 到预算或截止时间时交付已有原始数据和未完成原因，不追加无批准运行。

## 11. 交付物

- 数据采集字段和实现说明；
- 新 run 目录及 manifest；
- 原始逐 episode 数据；
- 固定拆分和模型配置；
- 每 fold 指标、特征消融和失败覆盖；
- 按 `RUN_REPORT_TEMPLATE.md` 编写的报告；
- 是否值得进入模型控制器合同的建议。

## 12. 批准记录

- 当前状态：等待用户审阅合同与 20% 建议判据。
- 批准原话：未填写。
- 批准范围：未填写。
