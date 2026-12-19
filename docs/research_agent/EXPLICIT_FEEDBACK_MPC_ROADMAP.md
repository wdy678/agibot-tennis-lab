# Physical-grasp 固定中心目标：显式释放状态反馈 / MPC 长路线图

```yaml
document_type: research_roadmap_and_delegation_package
status: Draft
created: 2026-11-19
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
coordination_owner: primary_agent
execution_authority: none_by_this_document
current_gate: G1 physical-grasp fixed-center revalidation
ppo_status: NO-GO
```

> 本文件是一份长期路线图和 AI 委派包，不是实验合同，也不自动批准仿真、长搜索、训练、
> held-out 评测或正式 baseline 变更。每个产生新 episode 的工作包都必须先拆成独立 `Draft`
> 合同，经用户批准后才可执行。

## 0. 给接手 AI 的第一条指令

先读并服从：

1. 仓库根目录 `AGENTS.md`；
2. `docs/research_agent/PROJECT_STATUS.md`；
3. 本路线图；
4. 当前要执行工作包对应的单独实验合同；
5. 只读与该工作包直接相关的原始 JSON、manifest、代码和报告。

禁止仅凭聊天记录继续运行。禁止把本路线图中的“建议预算”当成用户已经批准的预算。

接手后先输出四行：

- 当前 baseline ID；
- 当前唯一研究问题；
- 本次准备执行的工作包与合同状态；
- 本次明确禁止的动作。

如果 `PROJECT_STATUS.md`、合同、磁盘产物和聊天描述互相冲突，以原始产物与当前状态页为起点，
先提交冲突清单，不得自行选择一个版本继续。

## 1. 路线结论

当前不应继续围绕 PPO checkpoint 评测器反复调门槛。已经建立的证据更适合走下面这条链路：

```text
证据收口
  → 决策时刻与可观测状态冻结
  → 当前物理下的安全局部控制权辨识
  → 可解释的局部动力学/落点模型
  → 带安全约束和零动作回退的显式反馈控制器
  → 开发 quick screen
  → 一次性 held-out 正式验收
  → 通过后恢复 G1；部分通过时才讨论受约束 PPO 微调
```

路线优先使用显式释放状态反馈 / 局部 MPC，原因是：

- physical grasp 产生的离手速度与方向波动已经是主要扰动源；
- `near_a` 在不同 seed 上方向反转，提示最优动作可能依赖释放状态；
- EXP-008 已证明接触前晚窗具有强控制权，但固定满幅动作破坏精度；
- 当前缺少的不是“更大动作”，而是“给定当前球状态应该施加什么小动作”；
- 显式模型能先回答可观测性、控制权、安全边界与泛化问题，失败原因也比 PPO 更容易定位。

## 2. 当前可信边界

### 2.1 可以作为路线输入的事实

- 当前 baseline：`physical-grasp-v1-exp006-r4`。
- 固定中心目标：`[2.47, 0.0]`。
- 配置边界尚有必须收口的差异：状态页所列默认 `swing_speed_ff_gain=0.0`，而 EXP-009/R1/R2
  及当前最好静态候选使用 `-2.0`。二者不是同一 baseline；新合同不得只写 baseline ID 或“当前默认值”。
- 真实物理握持、自然离手、合法事件链已实现。
- 当前 physical-grasp 零残差中心基线大致为 Hit@15 约 47%、mean error 约 0.175 m；
  正式数字以对应 run 的原始结果为准。
- 离手状态与落点 X 强相关，固定释放速度干预曾显著降低 X 方差。
- EXP-008 在当前中心任务上证明晚窗 residual 具有强落点控制权。
- 当前观测代码已经包含球相对拍面的三维位置、三维速度、拍面法向和目标信息；
  但这些字段在真实决策时刻是否数值正确、是否留有足够控制延迟，尚未正式验收。
- 同 seed、`num_envs=1`、当前场景/reference 组合下已经观察到跨进程位级复现；
  该性质不能无条件外推到其它并行设置。

### 2.2 不能作为已验证结论的内容

- R2-v2 screen 不能证明 ensemble selector 可用，也不能证明 residual PPO 不可学习。
- `near_b` 触网退化在完成逐 episode 事件链审计前只保留为 `Supported` 线索。
- R1 的 1,926 / 978 ep/seed 是特定固定探针下的诊断估计，不是所有策略的通用样本量。
- 旧 P6/P7/P8 在切换 physical grasp 之前的通过结果不能恢复当前 gate。
- 视频、截图和单条成功轨迹不能代替逐 episode 指标。
- “必须用 PPO”没有证据支持。

### 2.3 当前科学目标

在固定中心目标和 physical-grasp 条件下，回答：

> 离手后、首次拍球前能够观测到的球/拍相对状态，是否足以驱动一个小幅、受约束、可回退的显式控制器，
> 在不损害 Contact / Legal / Net safety 的前提下改善 Hit@15、mean error 与 P90？

## 3. 总体阶段与停止点

| 阶段 | 工作包 | 新 episode | 主要输出 | 自动进入下一阶段？ |
|---|---|---:|---|---|
| A | WP0 证据与 R2 收口 | 0 | 状态页建议、R2 screen 定位、near_b 审计 | 否 |
| A | WP1 观测/时序接口审计 | 0 | 决策时刻定义、字段与延迟表、测试计划 | 否 |
| B | WP2 决策状态可观测性实验 | 建议 255–300 | 可预测性、无泄漏数据集、LOSO 报告 | 否，需验收 |
| C | WP3 当前物理局部响应辨识 | 建议 450 screen；通过后再议 formal | 安全动作包络、状态依赖响应矩阵 | 否，需验收 |
| D | WP4 离线模型与 MPC 设计 | 0 | 冻结模型、QP/优化器、fallback、单测 | 否 |
| E | WP5 闭环 smoke / quick screen | 建议 270–360 | 开发 seed 上的方向性与安全性 | 否，需验收 |
| F | WP6 held-out 正式验证 | 建议 1,200 | 独立多 seed P6 结论 | 否，终止交付 |
| G | WP7 G1 后续 | 另立合同 | P7/P8 或 PPO 再入决策 | 用户决定 |

任何阶段出现协议错误、物理/hash 变化、事件语义变化或输入泄漏，立即停止并修订合同；
禁止一边修改协议一边累计正式样本。

## 4. WP0：证据、R2 与事件链收口

### 4.1 目的

在开始新物理实验前，把 R2-v2 的探索性 screen、状态页和 `near_b` 安全线索收口，避免后续 AI
把一个未正式验证的评测器当成可用组件。

### 4.2 可并行任务（全部 0 episodes）

#### WP0-A：R2 治理审计

- 核对 R2-v2 合同是否错误标记为 `Approved`；
- 记录 v2 相对用户批准范围的扩张：A/B 层从诊断变硬门、两成员面板 top3 的结构冲突、
  把“未跨 MEIG”误写为“真实等价”等；
- 保留所有 screen 产物，不覆盖、不删除；
- 建议将合同标为 `Stopped at screen` 或 `Superseded`；
- screen 结论上限为 `Supported exploratory diagnostic`；
- 不生成 `two_tier_protocol_ready`，不冻结 C1/C2/C3。

#### WP0-B：`near_b` 逐 episode 事件链审计

从 R1 三个正式 seed 的原始 `episodes.json` 逐条复算：

- `net_contact` 总数与逐 seed 数；
- `failure_reason` 分布；
- `net_cross`、`legal_serve`、`landed`、`far_side_bounce` 的一致性；
- 触网 episode 是否存在半记录或状态机矛盾；
- `near_b` 与 `zero_a` 的同索引事件差；
- 17 次触网中多少直接导致非法/未落台；
- 是否有重复 episode 或错误分母。

只允许确定性复算，不重新仿真。若 17 次触网与状态链一致，可将“该探针在该配置下安全退化”维持为
`Supported`；不能升级为通用关节结论。

#### WP0-C：hash 与归档角色表

生成只读表格：

- run ID、合同、场景 XML、`drop_serve.py`、cfg、reference hash；
- seed、条件、episode 数、是否唯一轨迹；
- 可作硬证据 / 只作诊断 / 已失效；
- 是否包含决策时刻球状态；
- 是否包含逐 step residual 日志。

#### WP0-D：baseline 配置裁定包

- 对照状态页、EXP-006、EXP-009/R1 与当前静态候选的配置快照；
- 明确哪些结果使用 `swing_speed_ff_gain=0.0`，哪些使用 `-2.0`；
- 列出每个候选的 reference hash、release/timing feedforward、residual window、噪声、目标和分母；
- 只提交对照表与建议，不自行把其中一个提升为正式 baseline；
- 在 WP2 合同批准前，由用户确认固定中心的新基准臂及准确配置。

### 4.3 交付物

- `docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md`；
- `docs/research_agent/audits/R1_NEAR_B_EVENT_AUDIT.md`；
- `artifacts/drop_serve/research_inventory/current_physics_archive_inventory.json`；
- 对 `PROJECT_STATUS.md` 的建议补丁，由主协调者单独审核后应用；
- baseline 配置裁定表，作为所有后续合同的逐字段冻结输入。

### 4.4 通过条件

- 没有新 episode；
- 所有计数能从原始 JSON 确定性重现；
- R2 screen 不再被描述成正式通过或正式失败；
- 当前唯一下一问题切换到“决策状态可观测性与显式反馈可行性”；
- 新实验 baseline 的 reference 与全部补偿参数已有单一、无歧义配置；
- PPO 保持 `NO-GO`。

## 5. WP1：观测、决策时刻和控制延迟审计

### 5.1 唯一问题

在不运行仿真的静态层面，当前环境是否已经提供构建显式释放状态反馈所需的状态、时钟、动作门控和日志接口？

### 5.2 必查实现

- `drop_serve_cfg.py` 中 observation layout；
- `drop_serve.py::_get_observation()` 的每一维语义、坐标系和更新时间；
- release 确认逻辑与 `_release_times`；
- `_effective_release_time()` 与参考轨迹时钟；
- residual gate、`residual_phase_window` 和 contact 后关门逻辑；
- 50 Hz 控制周期与 MuJoCo 内部子步；
- 球速度是否包含拍面/机身速度补偿；
- racket frame 的轴定义和拍面法向；
- observation 中 target 的坐标原点；
- episode extras 是否能记录决策时刻状态而不使用接触后信息。

### 5.3 决策时刻定义原则

不能直接把 `prestrike_ball_pos/vel` 当在线输入，因为它在首次拍球接触时才记录，属于控制决策之后的信息。

新的决策时刻必须满足：

1. 已确认自然离手；
2. 首次拍球接触尚未发生；
3. 至少保留一个完整控制周期用于计算和下发动作；
4. 不依赖未来接触时间或最终落点；
5. 在所有完整 episode 上定义明确；
6. 与 late gate 的起点分离，避免“在动作已经生效后才读取状态”。

建议审计 `phase=0.45–0.55` 作为候选决策区间，最终数值必须由静态时序和后续 smoke 冻结；
不得因某个值表现更好而事后移动时刻。

### 5.4 建议观测向量

最小版本：

- release position XYZ；
- release velocity XYZ；
- 当前球相对拍面 position XYZ（racket frame）；
- 当前球相对拍面 velocity XYZ（racket frame）；
- racket position、normal、必要时线速度；
- phase / 距离 late gate 剩余时间；
- target XY；
- 当前 reference joint state 或最小必要的拍面参考状态。

禁止输入：

- contact 后球状态；
- landing XY / error；
- failure reason；
- episode 最终长度；
- 由未来事件回填的 prestrike/contact 字段；
- run ID、seed ID 等可造成数据泄漏的标识。

### 5.5 测试清单

- observation shape 与索引单测；
- 世界系 ↔ racket frame 变换单测；
- 零动作时记录不改变物理轨迹；
- release 前字段标记与 release 后字段更新语义；
- contact 后 gate 必须关闭；
- 决策快照只写一次；
- reset 后所有缓存清零；
- 多 env 不串数据；
-日志字段使用 float64 原始值或明确精度。

### 5.6 交付物与停止点

- `docs/research_agent/audits/EXPLICIT_FEEDBACK_INTERFACE_AUDIT.md`；
- 决策时刻状态 schema；
- 建议的新合同 `EXP-20261119-010-release-state-observability-v2.md`，状态必须为 `Draft`；
- 未经用户批准，不实现环境改动、不运行 smoke。

## 6. WP2：决策状态可观测性与可预测性

### 6.1 研究问题

在动作生效前采集的球/拍状态，是否比 release-speed 标量更能预测零动作下的合法性与落点？

该阶段只验证“信息是否足够”，不实现控制器。

### 6.2 合同关系

已有 `EXP-20261115-001-ball-state-observability.md` 是旧草案。协调者应新建 v2 合同或明确 supersede，
不得直接执行旧草案，因为 baseline、hash、事件字段和已有证据已经变化。

### 6.3 数据采集设计（建议，待合同批准）

- 控制器：冻结零 residual；
- reference 与 scene：当前 physical-grasp baseline；
- 目标：中心 `[2.47, 0.0]`；
- 开发 seed，不使用 65001–65003；
- smoke：1 seed × 15 episodes；
- quick screen：1 seed × 40 episodes；
- 正式可行性：3 seed × 80 episodes = 240；
- 建议总预算：255–295 episodes，具体以合同为准；
- 每个 seed 独立进程，`num_envs=1`；
- 新结果写新目录，禁止混入旧数据弥补缺桶。

### 6.4 数据 schema

每个 episode 至少记录：

- release time/position/velocity；
- 决策快照的时间、phase、球位置/速度、拍面位置/法向/速度；
- 球相对拍面状态；
- 从决策到实际接触的步数与秒数；
- contact、near bounce、net contact/cross、far bounce、legal；
- landing XY/error；
- failure reason；
- 所有配置与关键 hash。

### 6.5 模型对照

按复杂度冻结四个模型，不允许正式运行后增加：

1. 常数均值模型；
2. `|release_velocity|` 一元线性模型；
3. release position + velocity 的正则化线性模型；
4. 决策快照完整相对状态的正则化线性/低阶模型。

分类输出：Legal / Net / Landed；回归输出：landing X/Y 与 error。

按 seed LOSO；标准化、特征选择和正则化只能在训练 fold 拟合。不得随机打散同 run episode。

### 6.6 建议验收门

- 字段覆盖 100%，无未来信息泄漏；
- 决策时刻距 late gate 至少一个控制周期；
- 完整状态模型在至少 2/3 held-out folds 上，相对 release-speed 基线把 landing XY RMSE 降低 ≥20%；
- 任一 fold 不得恶化 >5%；
- Legal/Net 分类的校准与召回同时报告；
- landed-only 回归必须同时报告全 episode 落台覆盖；
- 消融证明增益不只来自 seed/run 标识；
- 若正式样本不足或字段缺失，协议失败，不用幸存样本宣布通过。

### 6.7 判读

- **通过**：进入 WP3，识别状态条件动作响应；
- **改善但不稳定**：只允许一次预注册的时刻/模型修订；
- **无改善**：停止 MPC/PPO 控制器路线，回到释放源物理或传感状态；
- **协议错误**：修采集协议，新样本重新开始。

## 7. WP3：当前物理下的安全局部响应辨识

### 7.1 研究问题

在冻结决策状态与 late gate 下，小幅 shoulder-yaw residual 对接触后球状态和落点的响应，
是否具有可预测、跨 seed 一致且不破坏安全门的局部结构？

### 7.2 为什么先做单关节

- shoulder yaw 已在 EXP-008 表现出强控制权；
- `near_a` 小幅 yaw 在 R1 中没有触发安全门；
- shoulder roll 的 `near_b` 有触网线索，不能一开始进入控制器动作空间；
- 单关节足以先证伪“局部响应完全不可建模”；
- 只有单关节不足时，才允许另立合同扩到两个关节。

### 7.3 建议动作设计（待独立合同冻结）

- 时间窗：晚窗，具体 phase 由 WP1/WP2 冻结；
- 条件：zero、yaw `±0.0015 rad`、yaw `±0.0030 rad`；
- residual 在窗口外严格 0，contact 后立即 0；
- 不使用 roll；不使用 EXP-008 的 `±0.015 rad` 满幅动作；
- 同 seed 同 episode 流配对，用于识别响应，不用于宣称最终性能；
- 所有动作幅度和顺序在采样前写入合同。

### 7.4 分阶段预算建议

1. 单元测试：0 episodes；
2. smoke：5 条件 × 1 seed × 10 = 50；
3. safety screen：5 条件 × 2 seed × 40 = 400；
4. formal identification：只在 screen 通过后另行批准，建议 5 条件 × 3 seed × 80 = 1,200。

screen 和 formal 必须分开 run/seed；不得用 screen 数据选择幅度后又混入 formal 验收。

### 7.5 记录字段

除 WP2 字段外增加：

- commanded residual 与实际授权步；
- 每个授权步的 phase 与球/拍状态；
- 接触前拍面速度/法向；
- 接触后第一个稳定球速度；
- net crossing state；
- action 到 landing XY 的配对差；
- action 到 safety event 的配对差。

### 7.6 硬安全门

逐条件、逐 seed：

- Contact ≥95%；
- Legal ≥90%；
- Net contact ≤5%；
- post-release hand recontact = 0；
- 窗外 commanded residual = 0；
- 决策快照发生在动作授权之前；
- 任一幅度显著违反安全门，立即停止更大幅值，不自动换关节。

### 7.7 识别指标

- `∂landing_x/∂u`、`∂landing_y/∂u` 及 CI；
- 接触后速度对动作的响应；
- 响应与 release/decision state 的交互项；
- 符号跨 seed 一致性；
- 局部线性残差与异方差；
- 是否存在响应饱和、符号反转或安全边界。

### 7.8 通过条件建议

- 至少一个安全幅度在 3 seed 中 ≥2 seed 响应方向一致；
- 状态条件模型相对常数动作模型的 held-out 响应预测 RMSE 改善 ≥20%；
- 安全分类器对 Net/illegal 的召回 ≥95%，或采用更保守的规则使所有不确定动作回退为 0；
- 响应量足以在动作预算内移动落点至少 0.05 m；
- 不以 Hit@15 单一阈值作为识别是否成功的唯一依据。

### 7.9 判读

- **安全、可预测、有足够控制权**：进入 WP4；
- **安全但控制权不足**：另立合同讨论第二关节或 reference 调整；
- **控制权强但不可预测**：停止显式局部模型，检查决策时刻和观测；
- **安全失败**：停止该动作空间，不放宽 Net 门。

## 8. WP4：显式局部模型与受约束 MPC

### 8.1 目标

用 WP2/WP3 的开发数据构建一个可解释、可审计、随时回退零动作的在线控制器。

### 8.2 建议模型

第一版采用控制仿射局部模型：

```text
predicted_landing_xy = f_state(x_decision) + B(x_decision) * u
```

其中：

- `x_decision` 是冻结的决策快照；
- `u` 初始只有 shoulder-yaw 单维 residual；
- `f_state` 预测零动作落点；
- `B` 可先为常数，再比较低阶状态交互；
- 模型训练按 seed LOSO；
- 禁止深网、在线自适应或同时调 reference。

### 8.3 控制问题

每个 episode 只在决策时刻求解一次：

```text
min_u  ||predicted_landing_xy(u) - target_xy||_W^2
       + lambda_u * ||u||^2
       + lambda_uncertainty * uncertainty(x,u)

subject to:
  |u| <= frozen_safe_bound
  predicted_net_risk <= frozen_limit
  predicted_contact_probability >= frozen_limit
  authorized phase only
```

如果任一输入缺失、超出训练分布、预测不确定性过大、求解失败或安全约束无可行解：`u=0`。

### 8.4 必须实现的保护

- OOD 检测；
- action clip 与 slew/hold 规则；
- contact 后动作清零；
- 求解超时回退；
- 零输入严格复现 baseline；
- 日志记录 raw proposal、clipped action、fallback reason；
- 不允许控制器修改 release、reference、物理参数或目标。

### 8.5 离线验收

- 单元测试覆盖解析解、边界、fallback、NaN、OOD；
- LOSO 预测与动作方向；
- 不使用同 episode 的最终落点生成其动作；
- 逐 episode replay 只能作为模型诊断，不能冒充闭环反事实；
- 输出冻结 model spec、特征顺序、标准化参数、hash。

### 8.6 交付物

- `scripts/mujoco_rl/fit_release_state_response_model.py`；
- `source/.../controllers/release_state_mpc.py` 或仓库现有控制器目录中的等价文件；
- 模型 spec JSON，不保存不可审计的 pickle；
- 单测；
- `Draft` 的闭环 screen 合同。

## 9. WP5：显式反馈闭环 smoke 与 quick screen

### 9.1 对照

最低限度两个臂：

- A：冻结 zero residual baseline；
- B：冻结 explicit feedback/MPC。

可选第三臂仅在合同明确时加入当前最好标量 feedforward；禁止临时加入 PPO 或新 reference。

### 9.2 建议预算

- plumbing smoke：2 臂 × 1 seed × 10 = 20；
- safety smoke：2 臂 × 1 seed × 30 = 60；
- quick screen：2 臂 × 3 dev seed × 40 = 240；
- 合计建议 320 episodes；每 seed 独立进程。

### 9.3 主要指标

- Contact / Legal / Net / Landed；
- Hit@10/15/20/30；
- all-episode Hit 分母；
- mean/median/P90 error 与 landed coverage；
- action magnitude、fallback rate、OOD rate；
- 每 seed 相对 zero 的方向；
- release-state 分桶后的改善与退化；
- 失败原因分布。

### 9.4 Quick screen 建议门

- Contact ≥95%、Legal ≥90%、Net ≤5%；
- 3 seed 中至少 2 个 seed 的 Hit@15 与 mean error 同向改善；
- pooled 至少达到一个 MEIG：Hit@15 +5 pp 或 mean error −0.020 m；
- P90 不得恶化 >0.02 m；
- fallback 不是 100%，也不能通过对困难状态全部回退来制造幸存者改善；
- 所有 episode 与失败均计入分母；
- 不触碰最终 held-out seed。

### 9.5 提前停止

- Net >8% 或相对 baseline 明显恶化；
- contact 丢失；
- action 泄漏到授权窗外；
- 模型输入出现系统性 NaN/OOD；
- fallback/clip 逻辑与 spec 不一致；
- 某 seed 出现方向强反转且无法由预注册分桶解释。

### 9.6 判读

- **达到安全门与方向门**：可以起草 WP6 正式合同；
- **安全且小幅改善但未达 MEIG**：只允许一次预注册模型修订；
- **无改善**：停止该显式控制器，不直接改成 PPO；
- **安全失败**：回到 WP3 动作包络，不放宽门。

## 10. WP6：一次性独立正式验证

### 10.1 前置条件

- WP2–WP5 的合同、原始数据、报告均完成；
- 控制器代码/model spec/reference/scene hash 冻结；
- quick-screen seed 与正式 seed 分离；
- 65001–65003 从未参与拟合、幅度选择、门槛选择或 checkpoint 选择；
- 正式评测脚本通过单测和 smoke；
- 用户单独批准正式预算。

### 10.2 建议设计

- 2 臂：zero vs frozen MPC；
- 3 held-out seed × 200 episodes/臂 = 1,200 episodes；
- 每 seed 独立进程；
- 相同物理场景、reference、目标、噪声和事件链；
- 不在正式运行中回滚、重选模型或修改门槛；
- 任何桶不足 200 直接失败。

### 10.3 建议正式门

安全：

- Contact ≥95%；
- Legal ≥90%；
- Net contact ≤5%；
- post-release hand recontact = 0。

相对改善：

- Hit@15 相对 zero ≥ +5 pp；
- mean error 相对 zero ≤ −0.020 m；
- 至少 2/3 seed 同时同向；
- P90 不恶化。

G1 绝对恢复建议门：

- Hit@15 ≥60%；
- mean error ≤0.15 m；
- P90 ≤0.25 m；
- 合法性与 Net 同时通过。

相对改善通过但绝对门未过时，只能记为 `Supported improvement`，不得恢复 G1。

### 10.4 产物

每个正式 run：

- `manifest.json`；
- `episodes.json`；
- `metrics.json`；
- `run.log`；
- `report.md`；
- 代码、模型、资产、reference SHA256；
- 逐 seed、pooled、失败原因和 coverage；
- 明确的 `Verified / Supported / Invalidated` 标签。

运行完成后停止，是否更新 `PROJECT_STATUS.md` 由用户确认。

## 11. WP7：通过后的路线

### 11.1 MPC 正式通过 G1

- 更新 baseline 与 G1；
- 归档中心控制器；
- 先重建 physical-grasp 左/中/右 reference/control bank；
- 再进入 P7 离散目标；
- P8 连续目标必须使用新的 physical-grasp anchors；
- 不自动进入 PPO。

### 11.2 只有相对改善、未过绝对门

- 允许一次原因导向的修订合同；
- 只能改一个主要因素：状态特征、决策时刻、局部模型或第二关节之一；
- 不得同时换 reference、奖励、动作和评测器；
- 修订仍失败则停止该路线。

### 11.3 可观测性失败

- 检查是否需要更早/更晚的状态、球旋转、拍面速度或传感滤波；
- 若状态本身不可观测，优先改传感/物理，而不是训练更大的网络。

### 11.4 控制权不足

- 先判断 reference 均值是否需要重建；
- 再考虑第二关节；
- 任何扩动作空间都要重新做安全包络，不继承单关节结论。

## 12. PPO 重新进入的必要条件

只有同时满足以下条件，协调者才可以起草 PPO 合同；仍需用户另行批准：

1. 决策时刻状态覆盖、单位、坐标系与延迟已通过；
2. 状态对落点具有 held-out 可预测性；
3. 安全动作包络已在当前物理下验证；
4. 零动作严格复现 baseline；
5. 有一个可用的开发期选择协议，但最终科学验收仍使用冻结 Hit/mean/P90/safety；
6. 显式控制器至少取得稳定方向性改善，能作为 teacher、warm start 或 fallback；
7. PPO 动作只是在显式控制器上的小 residual，不重新学习整条发球轨迹；
8. actor 初始化复现显式控制器；
9. 探索噪声经物理灵敏度标定，不用任意标准差；
10. 长训练、seed、checkpoint、回滚与正式预算写入独立 Approved 合同。

若显式模型完全不能利用观测改善任务，则不得以“也许神经网络能学到”为由直接启动 PPO。

## 13. 并行分工建议

### 13.1 现在可以并行的 0-episode 工作

| Agent | 角色 | 任务 | 可写范围 |
|---|---|---|---|
| A | 协调/治理 | R2 screen closeout、合同状态与状态页建议 | `docs/research_agent/audits/` |
| B | 验收 | `near_b` 逐 episode 事件链审计 | 新 audit + 新只读汇总目录 |
| C | 接口审计 | observation、时序、gate、坐标系和延迟审计 | 新 audit，不改核心环境 |
| D | 数据审计 | hash/归档/字段/唯一轨迹 inventory | `artifacts/.../research_inventory/` |

主协调 Agent 等四份结果齐全后统一复核。子 Agent 不得直接更新 `PROJECT_STATUS.md`。

### 13.2 后续代码阶段的文件所有权

- 核心环境 `drop_serve.py/cfg.py` 同一时间只允许一个实现 Agent 修改；
- 数据工具、模型拟合、控制器、测试分文件所有权；
- 验收 Agent 不修改产生数据的脚本，只做复算和报告；
- 正式采样期间禁止并发修改被 manifest hash 的文件；
- 所有 Agent 共用工作区，开始前和交付前必须重查文件 SHA256。

### 13.3 禁止的并行方式

- 两个 Agent 同时改环境状态机；
- 一个 Agent 调门槛、另一个继续累计正式数据；
- 多个进程写同一个 run 目录；
- screen 与 held-out 同时启动；
- 验收者用自己生成的摘要替代原始 `episodes.json`。

## 14. 建议合同序列

以下 ID 只是建议，创建前先检查冲突；所有合同初始状态均为 `Draft`：

1. `EXP-20261119-010-release-state-observability-v2.md`；
2. `EXP-20261119-011-current-physics-local-response.md`；
3. `EXP-20261119-012-release-state-mpc-screen.md`；
4. `EXP-20261119-013-release-state-mpc-independent-validation.md`；
5. `EXP-20261119-014-ppo-reentry-decision.md`（仅在满足 §12 时创建）。

每份合同只回答一个主要问题。不要把采集协议、模型选择、控制器实现和正式验收写进同一合同。

## 15. 预算总览（仅规划，不是授权）

| 项目 | 建议 episode | 说明 |
|---|---:|---|
| WP0–WP1 | 0 | 只读审计与合同 |
| WP2 可观测性 | 255–295 | smoke + screen + 3×80 formal feasibility |
| WP3 响应 safety screen | 450 | 5 条件，screen 级 |
| WP3 formal identification | 1,200 | 仅 screen 通过后另批 |
| WP4 | 0 | 离线拟合与控制器实现 |
| WP5 闭环开发评测 | 约 320 | 不用 held-out |
| WP6 held-out | 1,200 | 一次性最终验证 |
| 合计上限参考 | 约 3,425–3,465 | 分合同逐段批准，不能一次性视为已授权 |

若 WP2/WP3 早停，后续预算自动取消。不得因为表中列出总额就提前启动 formal。

## 16. 每阶段汇报格式

每个 Agent 交付必须先写结论，再写：

1. 实际修改；
2. 实际运行与 episode 记账；
3. 原始证据绝对路径；
4. 硬门逐项通过/失败；
5. 已测与未测；
6. 结论标签与适用范围；
7. 命中的判读分支；
8. 是否建议更新 `PROJECT_STATUS.md`；
9. 下一阶段是否需要用户批准。

禁止使用“应该没问题”“大致通过”“看视频效果很好”作为验收措辞。

## 17. 当前立即可执行与不可执行事项

### 可立即执行（0 episodes）

- WP0-A/B/C；
- WP1 静态接口审计；
- 起草 WP2 合同；
- 补充单元测试计划；
- 确定性复算已有 JSON；
- 生成新 audit/inventory 文件。

### 当前不可执行

- 任何新仿真 episode；
- WP2 smoke；
- WP3 动作探针；
- MPC 闭环；
- held-out 65001–65003；
- PPO 训练；
- P7/P8；
- 真机；
- 修改正式门槛、reference bank 或物理参数。

## 18. 本路线图的完成定义

本路线图不是以“写完代码”为完成，而是以下某一终局：

1. **G1 恢复**：显式反馈控制器在独立 held-out 上满足安全、相对改善和绝对 P6 门；
2. **受支持改善但未恢复 G1**：完整记录边界，用户决定一次修订或停止；
3. **可观测性失败**：证明当前状态不足，路线回到传感/释放源；
4. **安全控制权失败**：证明当前动作/晚窗不适用，停止控制器扩展；
5. **模型控制失败**：显式状态反馈未改善，PPO 不自动获得资格；
6. **PPO 再入**：只有满足 §12 且新合同获批，才进入受约束 residual PPO。

任何终局都必须有原始证据、manifest、确定性汇总和状态页记录；聊天结论不能作为唯一记录。
