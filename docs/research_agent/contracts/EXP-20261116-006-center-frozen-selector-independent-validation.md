# 中心目标冻结可观测选择器的独立 seed 验证

```yaml
contract_id: EXP-20261116-006
title: 中心目标冻结可观测 residual 选择器的独立 seed 正式验证
status: Approved
created: 2026-11-16
baseline_id: physical-grasp-v1-center-top1
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在 `physical-grasp-v1-center-top1` 固定中心目标条件下，一个完全冻结、仅在确认释放时读取一次公开 policy observation，并从预注册离散 residual 动作中选择一个动作保持到首次拍球接触的在线控制器，能否在未参与开发的 seed 上稳定优于成对零残差，并恢复 P6 绝对精度？

本合同只回答这一问题。它不训练 PPO，也不扩展到左/右目标、连续目标或真机。

## 2. 上游证据与可证伪假设

### 上游证据

EXP-20261116-005 在单一开发 seed `20261116` 的 18 条件 × 40 episode 数据上得到 `Supported` 的 `predictive_gain`：

- OOF Hit@15：`47.5% -> 57.5%`，提高 `10.0` 个百分点；
- OOF mean error：`0.1879 m -> 0.1528 m`，降低 `0.0351 m`；
- OOF P90：`0.3467 m -> 0.3018 m`；
- OOF Legal `100%`，Net `2.5%`。

这些结果来自开发 seed 内严格分组交叉验证，并非独立 seed 结论。更重要的是，EXP-005 的模型输入包含 episode 记录中的世界坐标 `release_position/release_velocity/release_time`，它们不是当前 50 维 policy observation 中完整可得的在线输入。因此该结果只支持“状态中存在可预测信号”，不能直接支持“当前策略接口可在线实现”。

冻结证据来源：

- 源 episodes：`artifacts/drop_serve/ppo_center/multiamplitude/20261116-1430_EXP-20261116-005_multiamplitude/episodes.json`
- 源 episodes SHA256：`8982e2dac3b3fc9bcfa3e71a0911171b9f6042f8f1bdbaad6d8afc06fe2190d0`
- 最终 metrics：`artifacts/drop_serve/ppo_center/multiamplitude/20261116-1500_EXP-20261116-005_multiamplitude_final/metrics.json`
- 最终 metrics SHA256：`872c6509979c3e297e80e190b085c19bb9ec766ad01c5553cae2330e5970473a`

### 可证伪假设

冻结的、在线可观测的选择器在三个未参与开发的 seed 上，相对其同 seed 零残差对照仍能复制 EXP-005 的主要增益，同时不损害合法性；并且其绝对性能达到 P6 门槛。

以下任一结果均可推翻相应主张：

- 可观测特征重做开发 OOF 后不能复制 EXP-005 的相对增益；
- 独立 seed 上相对增益不满足预注册复制门槛；
- 控制器只通过幸存落点子集改善 mean error，却降低整体 Legal、landing coverage 或 Hit@15；
- 选择器读取了环境私有状态、episode extras、未来状态或接触后的信息；
- 绝对指标没有达到 P6 门槛。

## 3. 结论边界

### 能回答

- 当前公开 policy observation 是否足以驱动一次性离散 residual 选择；
- 冻结开发模型是否能泛化到三个独立 seed；
- 相对零残差的改善是否复制；
- 固定中心目标是否恢复 P6 绝对门槛。

### 不能回答

- 连续动作、多步闭环或 PPO 是否更好；
- 左/中/右或连续目标控制；
- 延迟、感知噪声、sim2sim 或真机性能；
- 三个 seed 之外的总体分布保证。

结论标签规则：开发可观测 OOF 通过只能记为 `Supported`；只有独立验证覆盖、协议和验收全部通过，冻结选择器的本合同结论才可记为 `Verified within tested center-target setup`。

## 4. 冻结物理与 baseline

- 场景：MuJoCo physical-grasp scene，`physical_grasp=True`，无 grasp weld。
- 释放：手指张开并由持续接触丢失确认真实离手；禁止速度覆盖。
- 目标：固定中心 `[2.47, 0.0]`。
- reference：`artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json`。
- reference SHA256：`17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246`。
- feedforward：`swing_speed_ff_gain=-2.0`，nominal release speed `0.45 m/s`，`release_speed_ff_gain=0.0`。
- residual：`residual_scale=0.015 rad`，`clip_residual=1.0`；确认释放前和首次球拍接触后强制为零。
- reset noise、PD、控制频率、事件链、episode 终止和指标分母与 EXP-002/005 保持一致。
- 额外 `perturb_joint_init/perturb_ball_pos/perturb_release_time=0`，`release_velocity_override_mode="none"`。
- 不修改 reference、物理资产、奖励、成功判据或正式 reference bank。

## 5. 在线可观测性预门

### 5.1 冻结决策时刻

每个 episode 只在 policy observation 的 residual gate 第一次从 `0` 变为 `1` 的那一帧决策一次。控制器看到该 observation 后选出动作，并把同一动作从紧接着的 `env.step` 保持到首次球拍接触；其余时间动作强制为零。

不得向前或向后移动决策时刻以改善结果。必须记录：gate 首开 step、完整 50 维 observation 快照、抽取的特征、候选预测、最终选择和动作开始/结束 step。

### 5.2 唯一允许的选择器输入

从 gate 首开帧的公开 `obs["policy"]` 抽取以下固定 8 维特征：

- `obs[20:23]`：球相对球拍位置，球拍坐标系；
- `obs[23:26]`：球相对球拍速度，球拍坐标系；
- `obs[31]`：strike phase；
- `obs[48]`：已确认释放后的速度标量。

`obs[49]` 只用于检测 gate 首开，不作为模型特征；固定目标下不加入 target 常量。严禁使用：

- env 私有字段；
- `extras`、episode 结束记录或 failure reason；
- 世界坐标 release position/velocity/time；
- 首次决策之后的 observation；
- landing、contact 或任何未来标签。

后验审计可以读取 episode extras 计算事件和落点指标，但这些字段不得进入选择器或影响动作。

### 5.3 开发 seed 可观测 OOF 预门

正式独立验证前，必须用原开发 seed `20261116` 重放 EXP-005 的完整预注册设计：18 条件 × 40 个完整 episode、单环境、每个 condition 从同一 seed 和新环境开始，并记录每个 episode 的 gate 首开 observation。总计 720 个开发 episode。

保持 EXP-005 的 5 折按 episode index 分组方式，同一释放实例的所有 condition 必须进入同一 fold。除输入替换为上述 8 维可观测特征外，模型形式、ridge 系数、候选动作、目标函数和 tie-break 不得改变。

开发预门必须同时满足：

- 18 条件 × 40 episode 覆盖完整；
- 所有 condition 的 gate 首开 observation 与 paired zero 在动作施加前逐 episode 一致；
- 无 NaN/Inf，特征缺失率为零；
- OOF Hit@15 相对 zero 提高至少 `10` 个百分点；
- OOF mean error 相对 zero 至少降低 `0.02 m`；
- OOF selector Legal `>=90%`、Net contact `<=5%`；
- 所有预注册候选动作在重放中仍满足 Contact `>=95%`、Legal `>=90%`、Net `<=5%`。

若任一项失败，本合同命中 `observable_pre_gate_failed`：立即停止，不拟合正式冻结模型，不启动 3×200。旧 EXP-005 仍保留为“私有状态存在预测信号”的 `Supported` 证据，但不得声称在线控制器已验证。

## 6. 冻结模型与候选动作

只有第 5 节预门通过后，才使用全部 40 个开发 episode 确定性拟合一次最终模型，并在任何独立 seed 数据生成前保存、哈希和封存 `selector_model.json` 与 `selector_spec.json`。

### 6.1 模型形式

- 输入标准化 mean/std 只在开发 seed 的 zero 条件上拟合；小于 `1e-9` 的 scale 置为 `1.0`。
- baseline landing XY：带截距 ridge 线性回归。
- 每轴 action effect：固定特征 `[a, a², a*z, a²*z]` 的 ridge 回归。
- ridge alpha：`1e-3`；截距不惩罚。
- 目标：预测中心目标的 landing XY；对每个候选计算预测 landing 到 `[2.47,0.0]` 的欧氏距离。
- 选择：预测误差最小者；数值相同按候选 label 字典序确定，禁止随机 tie-break。
- 模型不得输出候选集合之外的动作，不进行插值、缩放、在线更新或 test-time adaptation。

### 6.2 冻结候选动作

动作是 7 维向量，仅列出的一个右臂关节非零；物理偏置为 `action × 0.015 rad`。`zero_a` 是合法候选。候选集合固定为：

```text
zero_a
j0_m100  j0_m050  j0_m025  j0_p050  j0_p100
j1_m050  j1_p025  j1_p050  j1_p100
j2_m100  j2_m050  j2_m025  j2_p025  j2_p050
```

其中 `j0/j1/j2` 分别是 right shoulder pitch/roll/yaw；`m/p` 是负/正方向；`025/050/100` 对应 action 绝对值 `0.25/0.5/1.0`。EXP-005 不安全的 `j0_p025` 和 `j1_m025` 明确排除。`zero_b` 只用于开发配对复现，不是候选动作。

一旦封存，不得根据独立 seed 删除候选、调整阈值、改变特征、重拟合系数或更换 tie-break。任何此类需求必须终止本合同并新建修订合同。

## 7. 正式独立验证设计

### 7.1 固定 seed 和组别

正式 seed 固定为 `61006`、`61007`、`61008`。仓库现有开发证据中未使用这三个 seed；运行前 manifest 再次审计，若发现参与过模型、候选或阈值开发，停止并修订合同，不临时换 seed。

每个 seed 有两个组：

1. `zero`：全程零 residual；
2. `selector`：使用已封存在线选择器，只在 gate 首开 observation 决策一次并保持到接触。

每组收满 200 个完整 episode，共 `3 seeds × 2 groups × 200 = 1200` 个正式 episode。

### 7.2 独立进程与成对要求

- 每个 `seed × group` 必须是独立 OS 进程、`num_envs=1`、全新环境，共 6 个正式进程。
- 相同 seed 的 zero 与 selector 使用相同固定 seed、episode index 和冻结配置；不得在同一进程内切换组别。
- selector 在 gate 首开 observation 之前不得施加 residual，因此相同 seed 的两组必须逐 episode 配对。
- 配对主键：`seed + episode_index`。
- 必须审计 gate 首开 step、完整 decision observation、抽取特征以及可记录的 release event；动作施加前 decision observation 最大绝对差必须 `<=1e-12`。
- 若任一 seed 配对失败，正式协议无效；不得改成非配对比较或仅保留可配对样本。

ThreadedVecEnv 不保证多环境位级复现，本合同因此强制单环境和独立进程。即使如此也不得预设必然配对；实测审计才是证据。

### 7.3 评测不变量

- Contact、Legal、Net、Hit@15/20 的分母是全部完整 episode。
- landing coverage = 有效首次合法远侧落点数 / 全部完整 episode。
- mean/P90、landing X/Y 分布只在有效远侧落点子集上计算，必须同时报告 coverage。
- Pooled 指标从 600 条原始 episode/组重新计算，禁止平均 per-seed P90、标准差或相关系数。
- relative mean error 同时报告：两组各自有效落点子集的 aggregate delta，以及两组都有有效落点的 paired delta 与 paired coverage。
- 选择器 landing coverage 相对 zero 不得下降超过 5 个百分点，否则相对复制门失败，避免幸存样本偏差。
- 搜索/开发数据不得进入独立验证汇总。

## 8. 指标与双重验收门槛

### 8.1 覆盖和协议硬门槛

- 3 个预注册 seed、2 个组、每桶 200 个完整 episode，缺桶为零；
- 六个进程的实际 seed、命令、配置、模型/代码/资产 hash 和日志齐全；
- 冻结模型 hash 在全部正式进程中相同；
- decision observation 成对审计通过；
- 无 NaN/Inf、无私有状态或未来信息输入；
- 全部 Hit/Legal/Net 分母和 pooled 复算检查通过。

任一硬门槛失败，本合同为 `protocol_invalid`，不输出性能通过结论。

### 8.2 绝对 P6 门槛

selector 的每个 seed 和 pooled 均计算：

| 指标 | P6 门槛 |
|---|---:|
| Contact | `>=95%` |
| Legal serve | `>=90%` |
| Net contact | `<=5%` |
| Hit@15 | `>=60%` |
| Mean error | `<=0.15 m` |
| P90 error | `<=0.25 m` |

绝对门通过要求：

- pooled 600 episode 同时通过全部六项；
- 至少 2/3 个独立 seed 各自同时通过全部六项；
- 未通过精度门的剩余 seed 仍必须通过 Contact/Legal/Net 三项安全门。

Mean/P90 只描述有效落点，不能脱离 landing coverage 单独宣称通过。

### 8.3 相对复制门槛

selector 相对同 seed zero 的正式复制门必须同时满足：

- pooled Hit@15 提高至少 `10` 个百分点；
- pooled aggregate mean error 至少降低 `0.02 m`；
- pooled paired bootstrap 95% CI 对 Hit@15 的改善下界 `>0`；
- pooled 双有效落点配对误差差的 bootstrap 95% CI 上界 `<0`；
- 至少 2/3 seed 同时呈现 `ΔHit@15 > 0` 和 `Δmean error < 0`；
- 任一 seed 不得出现 Hit@15 降低超过 `5` 个百分点或 mean error 增加超过 `0.01 m`；
- selector 每个 seed 和 pooled 的 Contact `>=95%`、Legal `>=90%`、Net `<=5%`；
- selector landing coverage 相对 zero 的 pooled 降幅 `<=5` 个百分点。

Bootstrap 固定为 episode-pair 重采样、10,000 次、seed `62006`；Hit 差按全部配对 episode，误差差只按双有效落点配对子集并报告其覆盖。不得更换 bootstrap seed 或在看到结果后改变 CI 口径。

### 8.4 辅助诊断

- per-seed 和 pooled Hit@20、median/max error、X/Y mean/std；
- failure_reason 和事件链分布；
- 候选选择频率、预测误差校准、每候选实际安全性；
- first-open 特征相对开发集的范围外比例；
- zero/selector release 与 decision-observation 配对误差。

辅助指标不得替代主要门槛。

## 9. 执行阶段、预算与停止条件

### 阶段

1. 静态检查和单元测试：特征索引、首开只读一次、动作保持、候选映射、tie-break、无私有输入、分母和 pooled 复算。
2. 开发可观测预门：seed `20261116`，18 条件 × 40 episode。
3. 封存最终模型/spec/hash；封存后不得修改。
4. 协议 smoke：非正式 seed `61005`，zero/selector 各 2 episode，仅验证独立进程、配对和产物，不做性能判断。
5. 正式独立验证：6 个独立单环境进程，共 1200 episode。
6. 只从原始正式数据做确定性 pooled、bootstrap 和报告。

### 预算

- 开发可观测预门：最多 720 个完整 episode；
- smoke：最多 4 个完整 episode；
- 正式验证：最多 1200 个完整 episode；
- 总上限：1924 个完整 episode；
- CPU wall-clock 上限：180 分钟。到时保留原始产物，但覆盖不足直接判定未完成，不追加预算。

### 提前停止

以下情况立即停止，禁止继续累计到后续阶段：

- 开发可观测 OOF 预门失败；
- 测试、特征缺失、候选映射、模型封存或 hash 检查失败；
- smoke 配对失败；
- 正式进程出现 NaN/Inf、配置漂移、模型 hash 不一致或动作在授权窗口外泄漏；
- 任一正式 seed 的 zero/selector decision observation 无法按 episode 精确配对；
- 任一 selector seed 的前 50 个完整 episode 出现 Contact `<85%`、Legal `<80%` 或 Net `>15%`，记为预注册 safety abort。

不得因为前期精度不理想而提前停止或换 seed。safety abort 或覆盖不足时不得用部分结果宣称通过。

## 10. 判读分支

- `independent_p6_and_relative_pass`：协议、相对复制门和绝对 P6 门全部通过。冻结选择器在本合同范围内记为 `Verified`，可提议更新 G1；仍不自动进入 PPO/P7/P8。
- `relative_pass_but_p6_fail`：相对复制通过但绝对 P6 失败。说明在线可观测控制方向有效，但精度仍不足；新建合同研究候选/模型，不启动 PPO掩盖问题。
- `p6_pass_without_relative_replication`：绝对 P6 通过但相对复制失败。只能说该批次 selector 达到绝对门，不能把改善归因于冻结模型；需要独立复验或诊断 baseline shift。
- `independent_replication_failed`：协议有效但相对复制失败。停止当前冻结选择器路线，检查可观测状态、模型偏移或决策时刻；EXP-005 保持 `Supported`，不升级。
- `observable_pre_gate_failed`：8 维公开观测不能在开发 seed 复制增益；停止，不进入独立验证。
- `unsafe`：命中 safety abort 或正式安全门失败；停止该控制器。
- `protocol_invalid`：覆盖、配对、输入隔离、hash 或分母失败；修复协议并新建修订运行，旧样本不得混入。

## 11. 允许修改和禁止事项

### 允许

- 新建专用 selector 实现、评测脚本和针对性单元测试；
- 新建 run 目录与标准科研产物；
- 确定性重算开发 OOF、正式 pooled 和预注册 bootstrap；
- 为审计记录完整 observation、选择过程和动作窗口。

### 允许修改的文件范围

- `scripts/mujoco_rl/` 下本合同专用的新脚本；
- `tests/` 下本合同专用测试；
- `artifacts/drop_serve/ppo_center/frozen_selector_independent/` 下的新 run 目录；
- 本合同文件及本合同完成后的 `PROJECT_STATUS.md` 状态更新。

### 禁止

- 禁止 PPO、behavior cloning、神经网络训练或在线参数更新；
- 禁止改变 reference、物理、抓握/释放、奖励、事件链、动作预算或验收门槛；
- 禁止把 env 私有状态、extras 或未来信息输入选择器；
- 禁止根据独立 seed 调特征、候选、模型、tie-break、seed 或阈值；
- 禁止扩大 residual 超过 `0.015 rad`；
- 禁止覆盖 EXP-002/004/005 或正式 reference 产物；
- 禁止把开发 OOF、smoke 或不完整正式运行混入独立验证结果。

## 12. 运行与交付物

建议 run root：

`artifacts/drop_serve/ppo_center/frozen_selector_independent/<run_id>/`

每次正式 run 使用唯一 ID：`YYYYMMDD-HHMM_EXP-20261116-006_<short-name>`。至少保存：

- `manifest.json`：合同、命令、实际 seed、进程、配置、Git 状态、输入/代码/资产 hash；
- `selector_spec.json` 和 `selector_model.json`：在正式数据生成前封存并记录 SHA256；
- `development/episodes.json`、可观测 OOF `metrics.json` 和预门报告；
- `formal/<seed>/<group>/episodes.json` 与逐决策记录；
- pooled `episodes.json`、`metrics.json`、bootstrap 原始/汇总结果；
- `run.log` 及六个正式子进程日志；
- 按 `RUN_REPORT_TEMPLATE.md` 编写的 `report.md`。

当前仓库若仍不是 Git working tree，必须写 `git_available=false`，并记录关键文件 SHA256，禁止伪造 commit。

## 13. 批准记录

- 用户批准原话：`继续，你可以一次完成多个流程吧...`
- 批准日期：2026-11-16
- 批准范围：开发可观测 OOF 预门、冻结选择器、smoke，以及预门通过后的 3 个独立 seed × zero/selector × 200 完整 episode 正式验证；允许按合同依次完成多个流程。
- 明确不含：PPO、扩大动作预算、多目标、连续目标、真机或任何协议外追加搜索。

