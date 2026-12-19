# Physical-grasp 中心目标：正式 PPO 开训前执行计划

```yaml
plan_id: ROADMAP-20261118-PPO-PREFLIGHT
title: physical-grasp 固定中心目标 residual PPO 开训前验证与交接计划
status: Draft
created: 2026-11-18
baseline_id: physical-grasp-v1-exp006-r4
current_gate: G1 physical-grasp 固定中心目标
decision_owner: user
coordination_owner: primary_agent
scope_end: 形成可供用户批准的正式 PPO 训练合同，不执行正式 PPO 长训练
```

> 本文件是交给后续 AI 的执行型路线图，但当前仍是 `Draft`。它不等于用户已经批准长训练、正式多 seed 评测、大规模搜索、baseline 替换或 reference bank 覆盖。后续 AI 必须按阶段建立单独合同并在授权边界内执行。

## 0. 给接手 AI 的第一条指令

开始任何研究判断、代码修改或运行前，严格按以下顺序读取：

1. 仓库根目录 `AGENTS.md`；
2. `docs/research_agent/PROJECT_STATUS.md`；
3. 本文件；
4. 本阶段对应的已批准合同；
5. 本文件列出的相关原始证据、代码和测试。

不要根据聊天记录、最新文件名或旧 P6/P7/P8 报告推断当前状态。不要把本计划中的建议写成已经验证的结论。

执行纪律：

- 每份实验合同只回答一个主要问题；
- 前一阶段验收通过后才能准备下一阶段；
- 协议错误、覆盖错误或代码行为漂移时立即停止并修订合同；
- 不允许边改协议边继续累计正式样本；
- 搜索数据、候选选择数据和最终 held-out 数据严格分开；
- 任何长训练、正式多 seed 评测或新增大规模搜索，都必须有 `Approved` 合同或用户当前请求中的同等明确授权；
- 新结果只能写入新 run 目录，禁止覆盖历史产物和正式 reference bank；
- 页面、视频和图表仅作视图，不能替代原始逐 episode 数据。

## 1. 当前可信状态

### 1.1 当前 baseline

- Baseline ID：`physical-grasp-v1-exp006-r4`。
- 仿真：MuJoCo drop-serve。
- 抓握：`physical_grasp=True`，无 grasp weld。
- 释放：手指张开，持续接触丢失确认真实离手。
- 主要目标：中心点 `[2.47, 0.0]`。
- 当前 gate：G1 固定中心目标重新验收。
- 当前总体状态：`G1 not passed; EXP-006/007 negative results Verified`。
- 当前正式 reference bank 尚未针对 physical-grasp-v1 完整重建。

### 1.2 已验证或受支持的事实

1. `Verified within tested center-target setup`：physical grasp 引入的释放速度波动是 landing X 散布的主要扰动源。
2. `Verified within EXP-004 screen`：`0.015 rad` gated joint residual 具有足够的物理控制权；最大安全成对均值落点位移约 `0.2656 m`。
3. `Supported`：开发 seed 内的低维多幅度 residual 可以产生预测增益，但未达到 P6 绝对门槛。
4. `Verified negative result`：EXP-006 的一次性冻结 selector 在独立 3 seeds × 200 episodes 中有真实改善，但未通过 Hit@15、mean error 和 P90 门槛。
5. `Verified negative result`：EXP-007 多 seed 校准失败，119/120 样本回退到零动作，不能通过继续调 selector 阈值恢复 G1。
6. `Invalidated`：旧 Stage 4 PPO 的“最佳 checkpoint 优于基线”读数被评测噪声推翻；策略窗口内 residual 只有约 `3.4e-5 rad`，没有真正离开零策略。
7. `Hypothesis`：利用释放后完整球状态进行短窗口闭环控制，可能恢复落点精度。
8. `Unsupported`：当前证据不能证明必须使用 PPO，也不能证明 PPO 已经可正式训练。

### 1.3 关键原始证据入口

- 当前状态：`docs/research_agent/PROJECT_STATUS.md`
- Gating smoke 合同：`docs/research_agent/contracts/EXP-20261116-003-center-residual-ppo-gating-smoke.md`
- 控制权合同：`docs/research_agent/contracts/EXP-20261116-004-center-residual-authority.md`
- 控制权正式结果：`artifacts/drop_serve/ppo_center/authority_scan/20261116-1353_EXP-20261116-004_authority_final/`
- 多幅度正式结果：`artifacts/drop_serve/ppo_center/multiamplitude/20261116-1500_EXP-20261116-005_multiamplitude_final/`
- EXP-006 独立验证：`artifacts/drop_serve/ppo_center/frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/`
- EXP-007 多 seed 校准：`artifacts/drop_serve/ppo_center/frozen_selector_calibration/20261116-1932_EXP-20261116-007_development_formal/`
- EXP-007 OOF 结果：`artifacts/drop_serve/ppo_center/frozen_selector_calibration/20261116-1953_EXP-20261116-007_oof_fit/`
- 旧 Stage 4 报告：`logs/drop_serve/center_residual/20261116-0945_PPO-stage4_trial_s0/report.md`
- Stage 4 噪声地板：`artifacts/drop_serve/ppo_center/stage4_noise_floor_best_vs_zero.json`

## 2. 本计划要回答的问题

本计划最终只回答：

> 在 physical-grasp 固定中心目标下，是否已经具备一个安全、有控制权、可观察、可学习且能被稳定评测的 residual PPO 闭环，使正式 PPO 长训练值得启动？

本计划不回答：

- PPO 最终是否通过 P6；
- P7 左/中/右目标是否恢复；
- P8 连续目标是否恢复；
- 二维目标、平衡、sim2sim 或真机是否可行；
- PPO 是否优于所有模型控制或 reference 重建方法。

## 3. 到“正式 PPO 可启动”的完成定义

只有以下条件全部满足，才允许向用户提交正式 PPO 训练合同：

- [ ] 当前 baseline、物理、reference、目标、事件链和指标口径已冻结并记录 hash；
- [ ] 新控制接口在零 residual 时行为等价于冻结 baseline；
- [ ] residual 在未授权窗口严格为零；
- [ ] 至少存在一个跨 seed 安全、方向一致、效果大于噪声的动作时序与动作基；
- [ ] PPO 观测包含释放后闭环控制所需状态，且归一化和时间对齐正确；
- [ ] 奖励对合法落点误差单调，无重复奖励和明显 reward hacking 通道；
- [ ] 评测协议能区分 zero-vs-zero 和已知有效正对照；
- [ ] checkpoint 排序不依赖单个 100-episode seed 的随机波动；
- [ ] PPO quick screen 中策略确实离开零 residual；
- [ ] quick screen 的物理效果和指标改善超过评测噪声；
- [ ] 至少两个开发运行的改善方向一致；
- [ ] save/load、冻结评测、NaN/Inf、动作泄漏和覆盖测试通过；
- [ ] 正式 PPO 合同包含固定预算、停止条件、开发/held-out 隔离和用户批准记录。

任一项失败，都不能用“多跑迭代”替代。

## 4. 总执行顺序

```text
WP0 基线冻结与只读审计
        ↓ 通过
EXP-20261118-008 动态控制权与时序 screen
        ↓ 通过
EXP-20261118-009 评测器与 checkpoint 协议校准
        ↓ 通过
EXP-20261118-010 PPO 可学习性 quick screen
        ↓ 通过
EXP-20261118-011 正式 PPO 训练合同草案与独立验收
        ↓ 用户批准
正式 PPO 长训练（不在本计划授权范围内）
```

## 5. WP0：基线冻结与接口审计

### 5.1 目的

确认后续实验只改变声明的控制变量，不因物理、reference、事件链、评测或零动作行为漂移产生伪增益。

### 5.2 允许工作

- 只读检查当前环境、配置、reference、训练脚本和评测脚本；
- 对关键文件计算 SHA256；
- 列出 observation/action/reward/event/termination 字段；
- 运行现有单元测试和零成本静态检查；
- 为发现的接口缺陷准备补丁，但控制语义变化必须进入 EXP-008 合同。

### 5.3 必查文件

- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py`
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py`
- `scripts/mujoco_rl/center_residual_baseline.py`
- `scripts/mujoco_rl/train_drop_serve_center_residual.py`
- `scripts/debug/smoke_test_center_residual.py`
- `scripts/debug/eval_center_residual_noise_floor.py`
- `tests/test_drop_serve_env.py`
- `tests/test_residual_gating.py`
- `tests/test_center_residual_metrics.py`

### 5.4 审计清单

#### 物理与 reference

- physical grasp、释放检测、碰撞、摩擦、恢复系数、PD 和控制频率；
- 当前中心 reference 的实际加载路径和 hash；
- `release_speed_ff_gain`、`swing_speed_ff_gain` 和其他补偿的最终生效值；
- reset 噪声范围、episode 生命周期和最大步数。

#### 观测

逐项记录 shape、单位、坐标系、更新时间和归一化方式：

- ball position/velocity；
- racket position/orientation/linear velocity/angular velocity；
- ball-racket relative position/velocity；
- release flag、contact flag、phase 或 time-since-release；
- right-arm joint position/velocity/reference error；
- target position 或 target-relative quantity。

不得仅因为变量名存在，就认为策略在正确时刻看到了正确数值。至少检查一次逐步 trace。

#### 动作与门控

- action 到物理 joint residual 的确切映射；
- residual 量纲、缩放、clip 和正负方向；
- gate 打开和关闭的事件时刻；
- gate 外动作是否严格清零；
- episode reset 时残差状态是否清零；
- 当前是否每个授权控制步都能更新动作，还是首次开门后保持动作。

#### 奖励与指标

- 每个奖励项的触发事件和是否只发一次；
- Hit@K、成功率和 Legal 的分母是否为全部完整 episode；
- mean/P90 的有效落点子集覆盖率是否同时报告；
- far-side landing 和 target error 是否使用首次合法远侧弹跳。

### 5.5 WP0 通过条件

- 当前 baseline ID 和关键输入 hash 完整；
- 零 residual 的代码路径明确；
- 没有隐藏默认值或未记录补偿；
- observation/action/reward/event 字段清单完整；
- 现有相关回归测试通过；
- 所有潜在行为变化均被列为 EXP-008 的显式变量，不在 WP0 中静默修改。

### 5.6 WP0 交付物

建议新建：

- `docs/research_agent/audits/PPO_PREFLIGHT_BASELINE_AUDIT.md`
- `artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/manifest.json`
- `artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/interface_schema.json`
- `artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/run.log`

WP0 是审计，不修改 `PROJECT_STATUS.md`。

## 6. EXP-20261118-008：动态控制权与时序 screen

### 6.1 合同状态

后续 AI 必须先创建：

`docs/research_agent/contracts/EXP-20261118-008-center-residual-timing-authority.md`

初始状态必须是 `Draft`。得到用户批准后才执行超出静态检查和 smoke 的样本运行。

### 6.2 唯一研究问题

> 在保持动作方向、幅度、物理、reference 和评测不变时，改变 residual 的作用时序，是否能得到跨 seed 一致且安全的落点控制响应？

### 6.3 可证伪假设

- 假设：至少一种 release-to-contact 时间窗能在保持 Legal/Net 安全门的同时，使落点相对 paired zero 产生大于 `0.05 m` 的稳定二维均值位移，并在多个 seed 中保持相同主要方向。
- 推翻条件：所有安全时间窗的响应都小于 `0.05 m`、95% bootstrap CI 不能排除零、方向跨 seed 翻转，或安全门失败。

### 6.4 冻结动作探针

优先从 EXP-005 已测且相对安全的低幅动作中冻结探针，不在本合同重新搜索关节：

- `j0_m050`：right shoulder pitch `-0.0075 rad`；
- `j1_m050`：right shoulder roll `-0.0075 rad`；
- `j2_m025`：right shoulder yaw `-0.00375 rad`。

执行前必须从 EXP-005 原始 `episodes.json` 和 `metrics.json` 复核以上标签、幅度和安全指标。若标签与代码映射不一致，停止并修订合同，不得凭本文件直接运行。

### 6.5 唯一干预变量：时间窗

对每个冻结探针测试相同的时间结构：

1. `full_gate`：确认释放后到首次球拍接触前全部授权步；
2. `early_gate`：授权窗口的前部 phase bin；
3. `middle_gate`：授权窗口的中部 phase bin；
4. `late_gate`：授权窗口的末部 phase bin。

时间窗必须由当前 reference phase、time-since-release 或其他开环可复现量定义，不能使用“未来几步后会触球”一类未来信息。所有时间窗的定义在采样前写入合同和配置快照。

### 6.6 对照和配对

- `zero_a`：零 residual；
- `zero_b`：同 seed 新环境重放，用于验证配对性；
- 当前 `full_gate` 同时作为旧控制时序对照；
- 每个探针/时序条件从相同初始随机流运行；
- 若 release state 无法逐 episode 匹配，停止并改用已验证的 snapshot/replay 方法，不能用独立随机桶冒充 paired screen。

### 6.7 样本与 seed

建议预注册 seed：

- 开发 screen：`64001`、`64002`；
- 独立候选确认：`64003`。

执行合同前必须搜索所有历史 manifest，确认这些 seed 未被用于当前候选选择。若已使用，生成新的固定 seed 并在合同批准前写死。

样本预算：

- smoke：每个必要代码路径 3–5 episodes；
- zero/zero 配对检查：每个开发 seed 20 对；
- quick screen：每个开发 seed、每条件 40 完整 episodes；
- 候选确认：冻结 top-1 时序/探针，在 `64003` 上跑 zero 与 candidate 各 80 episodes；
- 不得因某条件提前表现好而增加其样本、减少其他条件样本或重新选择 seed。

### 6.8 指标与分母

硬门和比率指标以全部完整 episode 为分母：

- Contact rate；
- Legal serve rate；
- Net contact rate；
- Hit@15/20；
- failure reason 分布。

有效落点配对子集上计算并报告覆盖率：

- `Δlanding_x`、`Δlanding_y`；
- 二维落点位移；
- `Δtarget_error`；
- 均值、中位数和 95% paired bootstrap CI。

辅助物理诊断：

- residual 实际生效步数和 phase；
- racket pose/velocity/angular velocity at contact；
- ball-racket relative state at first contact；
- contact impulse 或当前环境可用的等价量；
- release state 配对误差。

### 6.9 硬门槛

- 覆盖 100%，无缺桶、无 NaN/Inf；
- zero_a/zero_b 配对检查通过；
- release state 配对误差满足已有 paired evaluator 的机器精度要求；
- Contact ≥95%；
- Legal ≥90%；
- Net contact ≤5%；
- 至少一个候选在两个开发 seed 中二维均值位移均 ≥`0.05 m`；
- 该候选主要位移方向在两个开发 seed 中一致；
- pooled 95% paired bootstrap CI 排除零；
- held-out `64003` 中保持安全，且主要位移方向不翻转。

### 6.10 判读分支

- `timing_authority_pass`：冻结 top-1 时序、动作基和安全 bounds，进入 EXP-009。
- `authority_only_full_gate`：控制权存在但时间分辨不足；允许 PPO 使用 full gate 每步更新，但必须在 EXP-010 明确监控实际时序。
- `seed_inconsistent`：不进入 PPO；优先检查观测时序、释放状态对齐和控制延迟。
- `unsafe`：不扩大动作，不降低安全门；缩小 bounds 需要新修订合同。
- `insufficient_authority`：停止 residual PPO 路线，向用户提交 reference/feedforward 或 racket-space 控制方案。
- `protocol_invalid`：本轮结果无效，修订协议后从配对检查重新开始。

### 6.11 允许修改

- 新增独立时序 screen 工具；
- 为 phase-binned gate 增加显式配置和只读日志；
- 增加对应单元测试；
- 修复不改变 baseline 行为的指标/日志缺陷。

### 6.12 禁止

- 不训练 PPO；
- 不改变 reference、物理、目标、奖励或评测门槛；
- 不扩大 `0.015 rad` 总 residual 预算；
- 不用事后 oracle 当作可部署策略；
- 不覆盖 EXP-004/005/006/007 历史产物。

## 7. EXP-20261118-009：评测器和 checkpoint 协议校准

### 7.1 合同文件

通过 EXP-008 后，创建：

`docs/research_agent/contracts/EXP-20261118-009-center-ppo-evaluator-calibration.md`

初始状态 `Draft`，用户批准后执行。

### 7.2 唯一研究问题

> 冻结评测协议能否在控制假阳性的同时，稳定地区分零策略与 EXP-008 已确认的正对照？

### 7.3 假设

- zero-vs-zero 不应产生系统性差异；
- EXP-008 的 top-1 正对照应在多 seed 上被同一评测器识别；
- 评测噪声区间应小于计划用于 checkpoint 选择的最小有意义增益。

### 7.4 对照

- 负对照：zero_a vs zero_b；
- 正对照：EXP-008 top-1 candidate vs paired zero；
- 所有条件冻结相同物理、reference、目标、噪声、episode 数和指标实现。

### 7.5 预留 seed

建议评测校准 seed：`64101`、`64102`、`64103`，每个 seed 独立进程。

建议提前保留而不查看的最终 PPO held-out seed：`65001`、`65002`、`65003`。这些 seed 在正式 PPO 最终评测前不得用于调参、checkpoint 选择、可视化筛选或失败诊断。

执行前同样检查历史 manifest，避免 seed 污染。

### 7.6 样本预算

- 每个校准 seed：zero_a 100、zero_b 100、positive control 100 完整 episodes；
- 总计 900 episodes；
- 若 paired replay 可以做到逐 episode 完全复现，则同时保存逐对差值；
- 若不能位级配对，必须报告独立样本 CI，不能继续使用 paired 统计。

### 7.7 评测输出

每 seed 和 pooled 同时报告：

- Contact、Legal、Net contact、Hit@10/15/20；
- valid landing coverage；
- mean、median、P90 error；
- failure reason；
- zero-vs-zero 差值；
- positive-vs-zero 差值；
- 95% bootstrap CI；
- 跨 seed 最差值和方向一致性。

### 7.8 checkpoint 排序协议

checkpoint 必须先通过安全 gate，再比较精度：

1. Contact ≥95%；
2. Legal ≥90%；
3. Net contact ≤5%；
4. pooled Hit@15；
5. pooled mean error；
6. pooled P90 error。

规则：

- 不允许用单个 eval seed 的一次结果选 best；
- 不允许用“连续两次点估计下降”直接回滚；
- 改善必须超过本合同测得的噪声地板或由预注册 CI 支持；
- 开发评测 seed 固定，held-out seed 不参与排序；
- checkpoint 比较使用相同 episode 数、相同 seed 集和相同协议；
- 若不同 checkpoint 的区间重叠且差异小于最小有意义增益，判定为并列，优先 residual 更小或更早的 checkpoint。

### 7.9 通过条件

- zero-vs-zero 没有系统偏差；
- 负对照不会被错误判为超过预注册最小有意义增益；
- 正对照在至少 2/3 seed 上方向一致；
- pooled 正对照主要指标 CI 支持非零效应；
- checkpoint 规则在重算中确定性一致；
- 原始 episodes、配置、seed、hash 和日志完整。

### 7.10 判读分支

- `evaluator_valid`：冻结 evaluator、开发 seed、样本数和 checkpoint 规则，进入 EXP-010。
- `too_noisy`：增加评测样本或改善 paired replay；不进入 PPO。
- `positive_control_not_detected`：回到 EXP-008，不能靠更复杂评分掩盖。
- `pairing_invalid`：废弃 paired 推断，修订合同并重新采样。

### 7.11 禁止

- 不训练 PPO；
- 不依据看到的结果修改最小有意义增益；
- 不触碰 `65001–65003` held-out seed；
- 不通过减少样本或改变分母获得更窄区间；
- 不用 landed-only Hit@K。

## 8. EXP-20261118-010：PPO 可学习性 quick screen

### 8.1 合同文件

EXP-008 和 EXP-009 都通过后，创建：

`docs/research_agent/contracts/EXP-20261118-010-center-residual-ppo-learnability.md`

本合同只允许短训练和开发评测，不允许正式 PPO 长训练或最终 P6 宣称。

### 8.2 唯一研究问题

> 在冻结的动作接口、评测器和安全预算下，PPO 能否在短预算内离开零 residual，并在两个独立开发训练运行中产生方向一致、超过噪声地板的安全落点改善？

### 8.3 控制器边界

- reference 是主控制器；
- PPO 只输出 residual；
- action basis、时间窗和 bounds 来自 EXP-008；
- gate 外 residual 严格为零；
- actor 输出层零初始化，初始 deterministic policy 等价于 reference；
- 不在本合同同时更换 reference 或物理参数。

### 8.4 观测要求

训练前用单元测试和 trace 确认策略实际看到：

- ball position/velocity；
- racket pose/linear velocity/angular velocity；
- ball-racket relative position/velocity；
- release/contact/phase 或 time-since-release；
- right-arm joint position/velocity/reference error；
- target-relative state。

所有字段必须记录：单位、坐标系、归一化、clip、更新时间。若某字段只有 episode reset 值或存在一拍延迟，必须在合同中说明并决定是否修复；修复后重新执行零动作等价 smoke。

### 8.5 奖励要求

在任何训练前冻结奖励公式和权重，并为以下性质写单元测试：

- 合法首次远侧落点误差越小，accuracy reward 严格不下降；
- target reward 只在首次合法远侧弹跳发放一次；
- 擦网、未接触、非法事件链不能通过其他 dense reward 获得更高总回报；
- residual magnitude/smoothness 正则不能压过主要精度奖励；
- reward 中不使用最终评测不可获得的未来信息；
- 所有 reward term 写入 episode extras 和 TensorBoard。

若奖励公式发生变化，该变化必须在 EXP-010 合同批准前完成；训练开始后不得按曲线临时改权重并沿用旧结果。

### 8.6 探索校准

旧配置的 `init_noise_std=0.008` 在 `0.015 rad` scale 下仅约 `1.2e-4 rad`，已证明不足。新探索不允许凭感觉一次跳到大噪声，应按物理 residual 标定：

1. 根据 EXP-008 的安全 bounds 把 normalized action 转换为实际 rad；
2. 无训练采样 3 个预注册探索等级，例如安全范围的 10%、20%、30%；
3. 每档运行小样本 action-distribution smoke，检查 Contact/Legal/Net、动作饱和和实际触球变化；
4. 选择“能产生可测物理变化且保持安全”的最低档；
5. 选择完成后冻结噪声，不在 quick training 中继续调。

如果 10% 已不安全，停止并回到 EXP-008。若 30% 仍没有可测物理变化，说明 action mapping 或时序有问题，不能开始 PPO。

### 8.7 执行阶段

#### A. 静态和单元测试

- observation shape、finite、normalization；
- zero-init deterministic action；
- gate leakage；
- asymmetric/symmetric bounds 映射；
- reward monotonicity 和一次性事件；
- residual window metrics；
- checkpoint save/load；
- frozen evaluator 可重算。

#### B. Smoke

- 8 envs；
- 2–5 iterations；
- 验证训练计数、梯度、checkpoint、eval、恢复和日志；
- 不用 smoke 成功率声明性能改善。

#### C. 小型优化配置 screen

只允许小规模、预注册的候选：

- 探索噪声已由 8.6 冻结；
- 最多比较 2 个 learning rate；
- 其他 PPO 参数保持一致；
- 单个开发训练 seed；
- 每候选最多 20–30 iterations；
- 使用 EXP-009 的固定开发 evaluator 排序；
- 候选选择后立即冻结，不进行循环式手调。

#### D. 独立 quick confirmation

- 从零初始化重新训练；
- 使用第二个未参与候选选择的训练 seed；
- 32 envs；
- 最多 50 iterations；
- 固定 evaluator 每 10 iterations 评测；
- 不使用 held-out `65001–65003`；
- 训练结束后停止，不能自动扩到正式训练。

### 8.8 建议开发 seed

- 候选选择训练 seed：`64201`；
- quick confirmation 训练 seed：`64202`；
- 固定开发评测 seed：由 EXP-009 冻结，不能与正式 held-out 混用。

若 seed 已在历史调参中使用，必须在合同批准前替换并写死。

### 8.9 训练监控

每 iteration 或合理窗口记录：

- mean reward 和分项 reward；
- policy/value loss；
- KL、entropy、clip fraction、learning rate；
- action mean/std；
- `residual_rad_window_mean/max`；
- action saturation rate；
- gate open duty；
- Contact、Legal、Net、Hit@15/20；
- mean/P90 error 和 landing coverage；
- contact pose/velocity 诊断；
- failure reason。

不得只记录全 episode 平均 residual，因为 gate 只占少量 policy steps，会严重稀释真实动作幅度。

### 8.10 Quick screen 通过门槛

安全硬门：

- Contact ≥95%；
- Legal ≥90%；
- Net contact ≤5%；
- 无 NaN/Inf；
- gate 外 residual 泄漏为 0；
- 动作不长期饱和；
- save/load 后 deterministic 动作和指标在协议容差内一致。

可学习性硬门：

- 策略相对 zero-init 产生可测非零窗口 residual；
- residual 对 racket contact state 或 landing outcome 产生超过数值噪声的变化；
- 两个开发训练运行的主要改善方向一致；
- pooled 开发评测至少满足以下之一，并且另一主要指标不显著恶化：
  - Hit@15 相对 zero 提升 ≥5 个百分点；
  - mean error 相对 zero 降低 ≥`0.01 m`；
- P90 不得相对 zero 恶化超过 `0.02 m`；
- 改善必须超过 EXP-009 测得的噪声地板或由预注册 CI 支持。

以上是进入正式训练的可学习性门，不是最终 P6 通过门。最终门仍是 Hit@15 ≥60%、mean ≤0.15m、P90 ≤0.25m、Legal ≥90%、Net ≤5%。

### 8.11 提前停止条件

- 任意 NaN/Inf；
- 单元测试或协议覆盖失败；
- residual gate 泄漏；
- Legal 或 Net 安全门在两个连续冻结评测中失守，并且差异超过 EXP-009 噪声；
- 动作饱和率持续超过合同预注册上限；
- 训练实现与合同配置不一致；
- 评测 seed 或 held-out seed 被污染；
- 发现 reward hacking；
- checkpoint 无法恢复或恢复后行为不一致。

### 8.12 判读分支

- `learnability_pass`：停止 quick screen，进入 EXP-011 正式合同准备。
- `policy_stays_zero`：不延长训练；检查探索尺度、梯度、优势归一化和 action mapping，另立修订合同。
- `moves_but_no_metric_gain`：检查 observability、reward credit 和 timing，不增加迭代预算。
- `single_seed_only`：判定泛化不足，不进入正式训练。
- `unsafe_learning`：回到 action bounds/timing，不降低门槛。
- `protocol_invalid`：所有相关结果无效，修订后重跑。

### 8.13 允许修改

- residual PPO 专用训练脚本和配置；
- observation、action mapping、reward 和 logging 的显式实现；
- 新增对应测试；
- 新建 quick-screen logs/artifacts。

### 8.14 禁止

- 不修改物理、reference 或正式 P6 门槛；
- 不启动 100+ iteration × 多 seed 的正式训练；
- 不触碰正式 held-out seed；
- 不因为某次 eval 好看就扩大样本或换 seed；
- 不用 best checkpoint 的开发结果宣布 G1 通过；
- 不自动进入 P7/P8。

## 9. EXP-20261118-011：正式 PPO 合同准备与 Go/No-Go

### 9.1 目的

EXP-010 通过后，由协调者整理正式训练合同，由独立验收者核查证据。此阶段只形成合同和 Go/No-Go 建议，不启动训练。

### 9.2 合同文件

建议创建：

`docs/research_agent/contracts/EXP-20261118-011-center-residual-ppo-formal-training.md`

初始状态必须是 `Draft`，用户明确批准后才能改为 `Approved`。

### 9.3 合同必须冻结

- baseline ID 和全部关键 SHA256；
- environment/reference/physics/event/termination；
- observation schema 和 normalization；
- action basis、bounds、gate 和 residual scale；
- reward 公式和所有权重；
- PPO 网络结构和完整超参数；
- 训练 seed、环境数、每 seed 最大 iteration；
- checkpoint 频率和开发 evaluator；
- checkpoint 排序与并列规则；
- early stop、rollback 和超时规则；
- held-out seed、样本量和最终评测协议；
- 失败时禁止自动扩预算。

### 9.4 建议正式训练轮廓

最终数值必须由 EXP-010 实测学习速度决定，不能在本计划中假装已经冻结。建议边界：

- 3 个独立训练 seed；
- 每个 seed 使用独立进程；
- 32 envs；
- 每 seed 最多 150–300 iterations；
- 每 10–20 iterations 做一次固定开发评测；
- 开发 checkpoint 选择不查看 held-out；
- 正式训练完成后，候选 checkpoint 才进入 `65001–65003`、每 seed 200 episodes 的最终 held-out 验收；
- 如果达到合同超时，交付已有原始结果和未完成原因，不自动续跑。

### 9.5 最终 P6 验收门

以全部完整 episodes 为 Hit/比率分母：

- Contact ≥95%；
- Legal ≥90%；
- Net contact ≤5%；
- Hit@15 ≥60%；
- mean landing error ≤`0.15 m`；
- P90 landing error ≤`0.25 m`；
- coverage、failure reason 和 per-seed 最差值必须同时报告。

开发 checkpoint 达标不能替代 held-out 验收。

### 9.6 Go 条件

只有以下证据全部可复核，验收者才建议 `GO`：

- EXP-008：动态控制权和安全时序通过；
- EXP-009：评测器能识别负/正对照；
- EXP-010：两个开发训练运行可学习性通过；
- 全部 run 都有 manifest、episodes、metrics、run.log、report；
- 关键文件 hash 与合同一致；
- 没有 held-out 污染；
- 训练预算和停止条件明确；
- 用户明确批准。

其他情况一律 `NO-GO` 或 `REVISE`。

## 10. 运行产物规范

正式或合同要求的运行使用唯一 run ID：

`YYYYMMDD-HHMM_<contract-id>_<short-name>`

推荐目录：

- EXP-008：`artifacts/drop_serve/ppo_center/timing_authority/<run_id>/`
- EXP-009：`artifacts/drop_serve/ppo_center/evaluator_calibration/<run_id>/`
- EXP-010：`logs/drop_serve/center_residual_quick/<run_id>/`，并在 `artifacts/` 保存确定性汇总；
- EXP-011：只写合同，不产生训练 run。

每个正式 run 至少包含：

- `manifest.json`；
- `episodes.json` 或等价逐 episode 原始结果；
- `metrics.json`；
- `run.log`；
- `report.md`；
- 配置快照；
- 关键输入 SHA256；
- 实际命令、开始/结束时间、退出码和 seed。

如果不是 Git working tree：

- `manifest.json` 必须写 `git_available=false`；
- 记录关键代码、配置、资产和 reference 的 SHA256；
- 禁止伪造 commit ID。

## 11. 测试与验收分工

如果后续用户允许使用多个 Agent，可按以下边界分工，但不要让多个 Agent 同时修改同一文件：

### 协调者

- 创建和维护单阶段合同；
- 检查授权范围；
- 冻结 seed、配置、预算和判读分支；
- 不替执行者编造结果。

### 执行者

- 只执行当前 `Approved` 合同；
- 静态检查 → smoke → quick screen → 合同规定的正式样本；
- 保存原始证据；
- 到决策点立即停止。

### 验收者

- 不依赖执行者摘要；
- 从 `episodes.json` 确定性复算 metrics；
- 核对覆盖、分母、seed、配置和 hash；
- 检查失败 episode 和未测项；
- 给出 `Verified/Supported/Inferred/Hypothesis/Invalidated` 标签。

### 主协调 Agent

- 维护串行 gate；
- 防止多个会话覆盖同一文件或 run 目录；
- 处理用户中途新增要求；
- 不因某个子任务提前完成而跳过验收。

## 12. 并发规则

允许并行：

- 只读代码审计与历史原始证据核查；
- 测试设计与报告模板准备；
- 不同只读数据集上的确定性复算。

禁止并行：

- 同时修改 `drop_serve.py`、`drop_serve_cfg.py` 或同一训练脚本；
- evaluator 尚未冻结时启动 quick training；
- EXP-008 尚未验收时开始 EXP-009 正式采样；
- EXP-009 尚未验收时开始 EXP-010 quick training；
- 多个进程写同一 artifact/run 目录；
- 一个 Agent 改协议，另一个 Agent 继续累计旧协议结果。

发现其他会话正在修改同批文件时：

1. 停止写入；
2. 读取当前 diff/mtime 和对方 run 状态；
3. 合并或明确文件所有权；
4. 重新执行相关 smoke；
5. 在 manifest/report 记录并发变更影响。

## 13. 预计预算

| 工作包 | 预计墙钟时间 | 主要预算 | 是否需要额外用户批准 |
|---|---:|---:|---|
| WP0 基线审计 | 1–2 h | 只读 + 单测 | 否 |
| EXP-008 时序控制权 | 2–4 h | smoke + paired screen + 1 held-out candidate | 执行正式 screen 前需要合同批准 |
| EXP-009 evaluator 校准 | 1–3 h | 3 seeds × 3 conditions × 100 ep | 需要合同批准 |
| EXP-010 PPO quick screen | 3–6 h | 短训练；不超过合同预算 | 需要合同批准 |
| EXP-011 合同和验收 | 约 1 h | 无训练 | 正式 PPO 启动需要用户批准 |

以上为估计，不得把超时当作自动扩预算理由。

## 14. 每阶段交付格式

每次阶段结束先给结论，再按以下顺序交付：

1. 实际修改；
2. 实际运行命令和退出码；
3. 原始证据绝对路径；
4. 覆盖和样本分母；
5. 通过/失败的验收项；
6. 已测与未测；
7. 结论标签及适用范围；
8. 命中的判读分支；
9. 是否需要更新 `PROJECT_STATUS.md`；
10. 下一阶段是否具备资格；
11. 是否需要用户批准。

推荐简表：

| 项目 | 结果 |
|---|---|
| Contract | `<id>` |
| Run ID | `<run_id>` |
| Coverage | `<actual/required>` |
| Safety gates | `<pass/fail>` |
| Primary gate | `<pass/fail>` |
| Branch | `<branch>` |
| Conclusion label | `<label>` |
| Next eligibility | `<eligible/not eligible>` |

## 15. `PROJECT_STATUS.md` 更新规则

以下情况不更新当前科研结论：

- 只完成代码；
- 单元测试或 smoke 通过；
- 单 seed 开发结果；
- 视频效果好看；
- PPO reward 上升但正式指标未验证；
- 缺原始 episodes、manifest 或覆盖不足。

只有合同要求的证据、覆盖、独立验收和结论边界全部通过，才建议更新。路线变化、baseline 替换、正式 PPO 启动或门槛变化仍由用户决定。

## 16. 接手 AI 的停止点

如果用户只说“按这个文件开始”，默认授权范围仍需结合用户原话判断：

- 可直接进行 WP0 只读审计、静态检查和已有测试；
- 可准备 EXP-008 `Draft` 合同；
- 不得仅凭本计划启动 EXP-008 正式 screen、EXP-009 900-episode 校准、EXP-010 PPO quick training 或 EXP-011 正式 PPO；
- 必须向用户清楚列出下一份待批准合同、预算和停止点。

如果用户明确说“批准并执行 EXP-008 合同所列全部范围”，才进入 EXP-008；之后仍需按 gate 停止，不能自动串行跑到 PPO。

## 17. 当前结论

- 当前缺的不是 PPO 基础代码，而是动态控制时序、稳定评测和短预算可学习性证据。
- 静态 residual 控制权已经 `Verified within tested screen`。
- 当前一次性 selector 多 seed 失败为 `Verified negative result`。
- 旧 Stage 4 PPO 的提升读数为 `Invalidated`。
- “闭环 residual PPO 可以恢复中心目标精度”目前仍是 `Hypothesis`。
- 在 EXP-008、009、010 依次通过并由用户批准 EXP-011 前，正式 PPO 长训练状态为 `NO-GO`。

