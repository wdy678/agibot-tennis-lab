# 发球项目当前科研状态

> 更新时间：2026-11-19（EXP-20261119-010 A/B/P1 完成 → **C 级已执行完毕**：S2b 40 ep + S2c 3×80 ep + S3 0-ep 分析，295/295 预算用尽；命中父合同 §9 **分支 2**（H-6 未达，其余门槛全过）；用户已裁定唯一一次修订取**选项 (b)**，新合同 `EXP-20261119-010-B` 处于 `Draft`——**仅起草获批，采样未获批**）  
> 状态负责人：用户  
> 当前 baseline ID：`physical-grasp-v1-exp006-r4`  
> 当前 gate：固定中心目标 P6 重新验收  
> 总体状态：`G1 not passed; EXP-006/007 negative results Verified; 独立口径 checkpoint 评测 Invalidated; 当前固定探针在 n=100/seed 条件下未达到预注册灵敏度（EXP-009-R1 protocol_invalid）; EXP-009-R2 离线重构 Approved 待执行; 正式 PPO NO-GO 直到 EXP-009-R2 通过; EXP-009-R2 收口为 Stopped at screen / Superseded（WP0-A）; WP0-A/B/C/D 与 WP1 只读审计全部完成; 显式释放状态反馈路线（ROADMAP-20261118-EXPLICIT-FEEDBACK-MPC）的合同 EXP-20261119-010：A 级（0 ep）与 B 级 S2a（15 ep）已获批并执行，按修订合同 EXP-20261119-010-P1 的 E1/E2/E3 口径 S2a 记为**工程子检查通过**（正式 H-1、正式 H-10 与 H-6…H-9 未测），P1 为 0-episode 文字修正与哈希重绑、已交付并验收通过（`Verified`）；**C 级已执行完毕（S2b 40 ep @64311 + S2c 3×80 ep @64301–64303 + S3 0-ep 分析，累计 295/295）**：6 项协议门槛全过，**H-6 主增益未达**（Δ vs M2 = 18.1 %/3.5 %/3.2 %，需 ≥20 % 且 ≥2/3 折），H-7/H-8/H-9 通过，pooled Δ=0.0730、95 % CI 含 0 ⇒ 命中 §9 分支 2 ⇒ **本批不得宣布任何可观测性结论**；用户已裁定采用唯一一次预注册修订的**选项 (b)**（M4 → 线性+固定二阶平方），新合同 `EXP-20261119-010-B` 已起草为 `Draft`，**采样尚未批准**；失败即自动执行"选择 3"关闭路线；WP3/MPC/PPO 采样仍未授权`

## 1. 长期研究目标

在真实多指物理握持和自然释放条件下，让 A3 人形机器人完成合法、稳定、可指定落点的乒乓球发球，并建立可迁移到真机的感知、控制和评测链路。

当前更具体的研究问题是：

> 真实多指释放产生不可复现球状态时，能否利用释放后可观测的球状态闭环调整击球，在不损害合法性的前提下恢复落点精度？

## 2. 当前有效系统边界

- 仿真：MuJoCo drop-serve 环境。
- 抓握：`physical_grasp=True`，无 grasp weld。
- 释放：手指张开并由持续接触丢失确认真实离手。
- 默认补偿（**代码默认值**）：`release_speed_ff_gain=0.0`、`swing_speed_ff_gain=0.0`。
  任何已采集臂都不是该默认值：46/46 个记录了 `swing_speed_ff_gain` 的 manifest 全部为 `-2.0`
  （证据：`docs/research_agent/audits/BASELINE_CONFIG_ADJUDICATION_TABLE.md`）。
- 当前冻结工作点（EXP-20261119-010 D-1a 裁定）：`swing_speed_ff_gain=-2.0`、`release_speed_ff_gain=0.0`、
  `residual_scale=0.015`、`clip_residual=1.0`、`residual_gating=True`、`residual_phase_window=None`、
  reference `natural_arm_swingy_n00358_hitx_n00545`、中心目标 `[2.47, 0.00]`。
- 当前主要目标：中心点 `[2.47, 0.0]`。
- 当前正式 reference bank 尚未针对 physical-grasp-v1 完整重建。

实现入口：

- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py`
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py`

## 3. 当前最好受支持结果

### EXP-006 独立正式验证

冻结的一次性离散 residual selector 在 3 seeds × 200 episodes 的独立正式验证中，相比同协议 zero residual 有真实改善：

| 指标 | zero | selector | 变化 | 当前门槛 | 判定 |
|---|---:|---:|---:|---:|---|
| Hit@15 | 47.67% | 54.83% | +7.17pp | 相对 >= +10pp；绝对 >= 60% | 失败 |
| Mean error | 0.17338m | 0.15141m | -0.02196m | 绝对 <= 0.15m | 失败 |
| P90 error | 0.32668m | 0.29065m | -0.03603m | <= 0.25m | 失败 |
| Legal | 98.83% | 98.83% | 0 | >= 90% | 通过 |
| Net contact | 1.50% | 1.00% | -0.50pp | <= 5% | 通过 |

结论：改善受支持且安全性保持，但没有通过预注册的相对 Hit@15 和绝对 P6 门，不能恢复 G1。

证据：`artifacts/drop_serve/ppo_center/frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/`。

### EXP-007 多 seed 校准

为检验 EXP-006 的不足是否仅来自单开发 seed 校准偏移，EXP-007 新采集 63001/63002 各 18 条件 × 40 episodes，并与既有开发 seed 20261116 做三折 LOSO。原始开发矩阵和配对协议通过验收，但 OOF 预门明确失败：

| 指标 | zero | selector | 预门 | 判定 |
|---|---:|---:|---:|---|
| Hit@15 | 54.17% | 54.17% | 相对 >= +10pp | 失败 |
| Mean error | 0.17219m | 0.17377m | 相对 <= -0.02m | 失败，反而恶化 0.00157m |
| 同时改善 seed | - | 0/3 | >= 2/3 | 失败 |
| Zero fallback | - | 99.17% | 辅助诊断 | 119/120 回退 |

唯一一次非零选择把实际误差从 0.24831m 增至 0.43554m。该负结果已由独立审计逐字节复算；分支为 `calibration_failed`。按合同未生成 model/spec，也未启动 63003 smoke 或 61009–61011 正式评测。

证据：

- `artifacts/drop_serve/ppo_center/frozen_selector_calibration/20261116-1932_EXP-20261116-007_development_formal/`
- `artifacts/drop_serve/ppo_center/frozen_selector_calibration/20261116-1953_EXP-20261116-007_oof_fit/`
- `artifacts/drop_serve/ppo_center/frozen_selector_calibration/20261116-1956_EXP-20261116-007_oof_independent_audit/`

结论标签：EXP-007 协议执行和负结果为 `Verified`；当前多 seed selector 的正式验证资格为 `not eligible`。

### 先前静态参考候选

当前保留的 fixed-center 候选：

- reference：`swing_y=-0.0358, hit_x=-0.0545`
- 补偿：`swing_speed_ff_gain=-2.0`
- nominal release speed：`0.45 m/s`
- 评测：3 seeds × 80 episodes，共 240 episodes

汇总结果：

| 指标 | 当前结果 | 当前恢复门槛 | 判定 |
|---|---:|---:|---|
| Legal | 96.7% | 保持高合法率 | 通过当前检查 |
| Net contact | 4.2% | <= 5% | 通过 |
| Mean error | 0.186 m | <= 0.15 m | 失败 |
| P90 error | 0.363 m | <= 0.25 m | 失败 |
| Hit@15 | 45.0% | >= 60% | 失败 |
| Hit@20 | 59.2% | 辅助指标 | 未作为通过依据 |

结论：`Supported`。合法性已基本恢复，但落点精度和尾部误差尚未恢复到 P6 门槛。因此暂不启动正式 P7/P8 重建或 PPO。

主要证据：

- `artifacts/drop_serve/revalidation/p6/robustness_3x80/summary.md`
- `artifacts/drop_serve/revalidation/p6/robustness_3x80/top1_seed{0,1,2}.json`

### EXP-008 residual 授权时序（受限证据记录，2026-11-18）

**EXP-20261118-008 条件通过。** 在 fixed-center physical-grasp 条件下，residual 的授权时序对落点具有稳定且跨 seed 的强控制权：只在接触前最后 1–2 步授权时，开发 pooled 位移 `0.3085 m`（seed 64001/64002 为 `0.3180 / 0.2990 m`），独立复验 seed 64003 为 `0.3365 m`，主轴 CI 排除零，安全门通过。冻结的 top-1 条件为 `j2_m100__late_gate`（`-0.015 rad`，`phase ∈ [0.60, 0.85)`），`late/early` 位移比 `5.56 / 3.37 / 3.17`。

但同一动作把 Hit@15 从约 `45 %` 降到 `0–5 %`、mean error 增加约 `0.199 m`，因此它是**强控制探针**，不是可直接部署的精度控制器，也**不得**作为 PPO 的动作范围。本轮只证明动作时机与动作空间有效，不证明残差控制能提高发球精度，也不证明可以启动正式 PPO 长训练。

结论标签：

- 时序控制权：`Verified within tested center-target scope`
- 精度改善：`Invalidated / negative`
- residual PPO 可学习性：仍是 `Hypothesis`
- G1：仍未通过，状态保持 `In progress`
- 正式 PPO 长训练：仍不能启动

执行期偏差（已记录，不作为科学结果扩样）：评测器覆盖检查把“未落台”与“记录损坏”混为一谈，已改为分别判定并从原始 1120 episodes 确定性复算，未重采样；实际墙钟内累计 1380 episodes 对合同 1280，属预算记账偏差（多出的是 smoke 20 + 两次协议自检 40+40，screen/confirm 样本量未增加）；`delivered_minus_window_start_reference*` 不是泄漏指标（零 residual 条件下同样非零，衡量的是换向/限幅跟踪差），泄漏判据改为逐 step **commanded** residual 严格为 0，该字段在 EXP-009 前必须重命名或重新定义。

证据：

- `artifacts/drop_serve/ppo_center/timing_authority/20261118-1700_EXP-20261118-008_final-aggregate/report.md`
- 同目录 `metrics.json`、`manifest.json`；逐 seed 原始结果在 `20261118-1540_..._screen/seed{64001,64002}/episodes.partial.json` 与 `20261118-1655_..._confirmation_seed64003/`

### EXP-009 评测器与 checkpoint 协议校准（受限证据记录，2026-11-18）

**EXP-20261118-009 判读分支 `too_noisy`（9 项硬门槛 8 通过，仅 `6_floor_below_meig` 失败；`protocol_invalid=false`）。** 3 条件（`zero_a` / 独立重复 `zero_b` / 正对照 `positive_late`）× 3 seed（64101–64103，重复臂 64201–64203）× 100 episodes = 900，held-out 65001–65003 未触碰。

- 冻结评测器**能**稳定看见 EXP-008 的正对照：3/3 seed 主轴 CI 排除 0、方向一致，pooled 配对位移 `Δx=+0.3561 m`（CI [0.3220, 0.3893]）、`ΔHit@15 = −44.3 pp`；配对合法性由 300 对 release 位置/速度/时间差严格 `0.0` 支撑。
- 但**独立样本**重复的地板过大：逐 seed `zero_a` vs `zero_b` 的 Hit@15 差最大 **12 pp**（pooled 半宽 8.0 pp），≥ 预注册 MEIG 5 pp；mean error 地板 0.0142 m 虽 < 0.020 m，其半宽 0.0199 m 已贴门槛。checkpoint 排序规则因此会把两个统计不可区分的零臂排出名次（`zero_b → zero_a → positive_late`）。
- 样本量算术已更正并固化在 `metrics.json.noise_floor_planning`：把独立 Hit@15 差的 95 % CI 半宽压到 5 pp 需 **768 episodes/臂**（p≈0.48），即 3 seed 下 **256/seed/臂**、两臂 **1 536 集**；**"补到 128 ep/seed 即可"不成立**（128/seed = 384/臂，半宽仍 7.1 pp）。后续 Agent 不得按 128 补样。
- MEIG 保持不变（Hit@15 ≥ +5 pp、mean error ≥ 0.020 m）：测量方法改（转配对），科学门槛不动。

结论标签：

- 冻结评测器可检出 EXP-008 量级的大正对照（同 seed 配对口径）：`Verified`
- 100 ep/seed 的**独立** Hit@15 地板达 12 pp、超过 MEIG：`Verified within tested scope`（中心目标、该 seed 集、该噪声口径）
- **当前独立口径 evaluator 直接用于 PPO checkpoint 排序：`Invalidated`**
- 配对口径能否识别 MEIG 量级的**近零**策略差异：`Hypothesis`（本合同只验证了大位移正对照，未验证近零灵敏度）
- residual PPO 可学习性：仍是 `Hypothesis`；G1 保持 `In progress`；正式 PPO 长训练仍 `NO-GO`

执行偏差（如实保留，未被后续重算抹掉）：smoke 实际花费 60 episodes 对合同 20（两次失败均在采样完成后的记账代码），总仿真 960 对合同 920；合同 §5 的"同 seed 重跑 10 ep 位级确定性检查"未执行，属未测项，不据此声称位级可复现。正式 900 episodes 零崩溃、零重跑。

证据：

- 逐 episode 原始结果（900 ep）：`artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed{64101,64102,64103}/`
- 权威汇总（0 episodes 确定性重算，含修正后的配对字段与样本量字段）：`.../20261118-2203_EXP-20261118-009_aggregate_recomputed/{metrics.json,report.md}`
- 原始正式汇总（保留，顶部已加勘误横幅）：`.../20261118-1956_EXP-20261118-009_aggregate/report.md`

### EXP-009-R1 同 seed 配对灵敏度（受限记录，2026-11-18）

**EXP-20261118-009-R1 判读分支 `protocol_invalid`（合同 §9 分支 1）**：11 项硬门槛中门 1/2/3/4/8/9 通过，**门 10（安全）与门 11（有效配对覆盖）失败** → 本合同数据整体不沿用；门 5/6/7 同时未达标，但按"先命中先定"不参与定标。

预算与执行：smoke 40 + 位级确定性自检 30 + 正式 1 200 = **1 270 episodes**（与批准额精确相等），墙钟 ≈33 min（上限 2.0 h），12/12 桶、零缺桶、零重跑，held-out 65001–65003 未触碰。

- 失败原因（原始事件链计数，pooled 300/条件）：`near_b`（`right_shoulder_roll_joint`，−0.00750 rad，`full_gate`）触网 **17 次**对基线 6 次，pooled 触网率 **5.67 %**（逐 seed 6 %/5 %/6 %，2/3 seed > 5 % 上限）且未落台 12 次 → 其 mean error 有效配对覆盖率 pooled **0.9433 < 0.95**。
- 非采纳诊断（不得当灵敏度结论）：标定臂 `near_a` 的 pooled 配对 CI 半宽实测 **6.33 pp / 0.0181 m**（门 6 目标 ≤2.5 pp / ≤0.010 m）；同一批 300 对上配对/独立半宽比 **0.792 / 0.828**（门 7 要求 ≤0.5），即配对只比独立少约 17–21 % 方差，远低于预期的 2 倍优势。
- 方向异质性：`near_a` 的配对 ΔHit@15 在 64101/64102 为 `+7 / +10 pp`，在 64103 为 `−7 pp`（mean error 同样 2/3 同向）；`near_b` 的 ΔHit@15 在 3/3 seed 全为负（`−5 / −2 / −5 pp`）。
- 正面副产品（本次唯一在有效协议条件下站住的测量事实）：`zero_a` vs `zero_c` 同进程 Δ 严格 `0.0`；`zero_a` 的 300 集与 EXP-009 归档 `20261118-1910` 逐 episode 对比，release 位置/速度/时间与落点差全部 `0.0`（`bit_identical_across_processes = true`），30 集确定性自检同样全零。
- 由实测配对 sd 反解的样本量：Hit@15 口径 **1 926 ep/seed**、mean error 口径 **978 ep/seed** 才能把配对半宽压到 MEIG/2。按 R1 正式吞吐（≈2.5 s/集/进程，3 进程并行）折算，仅做一次 `zero + candidate` 比较就需 ≈`2 × 3 × 1 926 = 11 556` 集 ≈ **2.7 h**。该行只是**成本算术**；该成本能否放进 PPO 训练循环属决策者判断，不由本行给出结论。

结论标签（保守表述，均不改变 G1）：

- R1 主问题"配对窄 CI 能否分辨 MEIG 量级近零差异"：仍为 `Hypothesis`（数据不沿用）。
- 配对合法性（residual 在离手后才作用于球，release 状态逐对严格相等）与跨进程位级复现：受限 `Verified`（适用范围：中心目标 `[2.47, 0.0]`、`num_envs=1`、本场景/reference/`drop_serve.py` 哈希组合）。
- `near_b` roll 探针的安全退化（触网率超过 5 % 上限）：`Supported`（来自不沿用数据集的原始事件链计数，只作为另立合同验证的线索）。
- 1 926 / 978 ep/seed：**当前这两条固定探针下的诊断估计**，不是通用扩样要求，也不构成对任何策略优劣的判断。
- residual PPO 可学习性：仍是 `Hypothesis`；G1 保持 `In progress`；正式 PPO 长训练 `NO-GO`，直到 EXP-009-R2 通过。

执行偏差（如实保留）：smoke run 目录名手写为 `20261119-0010_*`，实际时刻 2026-11-18 22:58 CST（manifest 时间为真，未为此重采样）；聚合 manifest 的 `protocol.declared_episode_total=400`（单 seed 口径）与 `raw_episode_count=1 200` 不一致，门 1 用实际逐桶计数，判决未受影响。

证据：

- `artifacts/drop_serve/ppo_center/paired_sensitivity/20261118-2330_EXP-20261118-009-R1_aggregate/{report.md,metrics.json,manifest.json}`
- 逐 episode 原始（1 200 ep）：`.../20261118-2307_EXP-20261118-009-R1_formal/seed{64101,64102,64103}/episodes.json`
- 位级确定性自检与 EXP-009 归档对比：`.../20261118-2300_EXP-20261118-009-R1_determinism/seed{64101,64102,64103}/`

### WP0–WP1 收口（显式反馈路线，2026-11-19，0 episodes）

EXP-20261118-009-R2（v2，development-time policy ensemble selector）在 §8 阶段 3 screen 档停止，
分支 `no_candidate_qualifies`，处置为 `Stopped at screen / Superseded`，结论上限
`Supported exploratory diagnostic`；门 11/12/13 在批准档位 n=30/seed 下算术不可达（P-C 实测 |ΔS|
噪声半宽 0.077–0.099 对门槛 0.01），正式档从未运行，不冻结候选、不做两级协议、R3 不 Draft。
证据：`docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md`；
`artifacts/drop_serve/ppo_center/evaluator_refit/SCREEN_dev_offline_evaluator_refit_v2/`

- near_b 触网 17 次逐 episode 事件链复核：原始记录内部自洽（12/12 桶 × 恰 100 集、0 违规、
  900/900 配对 release 三字段位级一致），"roll 探针安全退化"这一测量本身 `Supported`；
  R1 的 `protocol_invalid` 判定不变。证据：`docs/research_agent/audits/R1_NEAR_B_EVENT_AUDIT.md`
- 当前哈希硬证据归档单元：6（EXP-009 formal ×3 seed、R1 formal ×3 seed）；另 22 个单元哈希层 unknown；
  **无任何归档记录决策时刻（接触前）状态**，仅层 B/C 有逐步 commanded residual 日志。
  证据：`artifacts/drop_serve/research_inventory/current_physics_archive_inventory.{json,md}`
- baseline 配置裁定：46/46 个记录 `swing_speed_ff_gain` 的 manifest 全为 `-2.0`，状态页"默认补偿 0.0"
  指代码默认值而非任何采集臂（措辞已按 D-3 修正，见 §2）。
  证据：`docs/research_agent/audits/BASELINE_CONFIG_ADJUDICATION_TABLE.md`
- WP1 接口审计结论：决策时刻可**纯开环**唯一定义（`phase ∈ [0.45,0.55)` 内恰 1 个 policy step，
  400/400 episode；离手后 78–85 ms、距接触 2–3 个周期、距 late gate ≥1 个周期，9 % 情形恰为 1 个周期）；
  但当前 50D 观测不足以喂 MPC（G1–G6），且**不存在任何决策时刻快照字段**（`prestrike_*` 系接触后写入，
  已列入禁止输入清单）。结论 `PARTIAL / Blocking`：需 D1+D6（本合同范围）与 D2–D5（WP4 范围）。
  证据：`docs/research_agent/audits/EXPLICIT_FEEDBACK_INTERFACE_AUDIT.md`

正式 PPO 仍 NO-GO；G1 仍 `In progress`；held-out 65001–65003 未触碰。

### EXP-20261119-010 A 级执行（S1a/S1b，2026-11-19，0 个研究 episode）

用户 2026-11-19 仅批准 **A 级**（D-1 取方案 (a)、D-2 取方案 (c)、D-3 措辞修正批准、D2–D5 推迟到 WP4）；
B/C 级与任何仿真采样**未获批准**。A 级交付物：

- D1 决策快照 + D6 gate/late-gate 步号 + 严格 JSON 写出，仅改动 `drop_serve.py` / `drop_serve_cfg.py`
  两个合同允许文件；`obs` 布局与 50 维内容不变，物理/reference/奖励/事件链/终止逻辑未触碰。
- 新建 `scripts/mujoco_rl/collect_release_state_observability.py`、
  `scripts/mujoco_rl/analyze_release_state_observability.py`、
  `scripts/mujoco_rl/test_decision_snapshot_interface.py`（A 级时 29 项，全部通过；P1 后为 31 项）。
- 既有相关回归 283 passed + 7 subtests；`test_step_total=899`，`research_episodes=0`。
- 冻结特征清单（42 维 M4 白名单 + 禁止清单 + 预注册拟合口径）与层 D 哈希：
  `artifacts/drop_serve/release_state_observability/EXP-20261119-010/{frozen_feature_manifest.json,hash_layer_d.json,s1a_test_report.json,s1b_selftest.json}`
- 分析脚本已在合成数据与 11 项阴性对照上自检通过（P1 重跑后为 15 项），**未在任何真实 episode 上拟合或调参**；
  对真实归档只做只读门槛复算（S2a `s2a_verification.json`、P1 `s2a_recompute_p1.json`）。

结论标签：以上全部为**测量器械层**交付，不构成对可观测性问题（H1–H10）的任何判定；
主问题仍是 `Hypothesis`，需 B 级（15 ep R-gate）获批后才可能得到第一个数据点。
D-4（`tt_contact_est` 冻结面公式在实测上系统性高估 19–43 ms，无法框住真实接触时刻）
曾作为**待用户裁定项**写入合同 §12.2；用户 2026-11-19 随 B 级批准裁定 **方案 (a)**：字段保留，
只称"确定性接触几何特征"，禁止解释为真实剩余碰撞时间（登记：
`artifacts/drop_serve/release_state_observability/EXP-20261119-010/d4_ruling_a.json`）。

### EXP-20261119-010 B 级执行（S2a R-gate + schema smoke，2026-11-19，15 个 episode）

用户批准范围为 **仅 B 级**：seed `64101` × 15 episodes，打开 `decision_snapshot_log` 与
`residual_step_log`，检验记录惰性；**同时明确暂不放行 C 级 280 episodes**，并规定
"不论哪种结果，都不能据此恢复 G1 或启动 PPO"。

- 实际运行：`collect_release_state_observability.py smoke --run-id 20261119-1553_..._S2a-rgate-smoke`，
  15 集全部 `complete`，新消耗研究 episode = 15（累计 15 / 295）。
- **R-gate：15 集 × 15 字段 = 225 项最大绝对差全部严格 `0.0`**，`bit_identical=true`、`failed_fields=[]`，
  第二进程离线复算与本次 P1 复算再次一致 ⇒ 新增记录不改变物理轨迹。
- 覆盖与零动作：`decision_status` 恒 `recorded`（15/15）、`decision_missing_rate=0.0`、
  结构性停止码 0 例、`commanded_action` 最大绝对值 **0.0 rad**、`decision_band_hit_count` 恒 `{1}`。
- 真实数据首个观测的决策步分布：`step_index ∈ {48,49,50,51}`、`phase ∈ [0.46471, 0.47941]`、
  `t_rel_s ∈ [0.0790, 0.0815] s`（WP1 预测 78–85 ms 命中）、`steps_to_late_gate_start ≡ 2`。
- 运动学数字（`Hit@15=26.67 %`、`mean_error=0.24829 m`）**只作记账**：n=15 无统计功效，
  且 64101 是 R-gate 参照 seed，**不进入任何拟合或测试池**。
- 证据：`artifacts/drop_serve/release_state_observability/EXP-20261119-010/20261119-1553_EXP-20261119-010_S2a-rgate-smoke_smoke_seed64101/{episodes.json,manifest.json,metrics.json,run.log,report.md,s2a_verification.json}`。

### EXP-20261119-010-P1 协议文字修正与哈希重绑（2026-11-19，0 个研究 episode）

用户在 S2a 后独立复算并裁定"核心工程事实可以保留，但暂不放行 C 级；先在 C 级采样前做一次
0-episode 协议修订，不能采样后再解释"。修订合同
`docs/research_agent/contracts/EXP-20261119-010-P1-protocol-correction.md`
（SHA256 `402df888…`，父合同 `93e4a42d…` 原文未改）只动三条文字/口径：

- **E1**：H-5 交叉校验的锚点是**决策步**。父合同 §6.3 第 272 行把锚点钉成 `gate_rising_edge_step`，
  在既有 15 集上反推值为 4（11 集）或 5（4 集），而字段恒为 2 ⇒ 按字面 15/15 失败；
  修订后三式（相位公式 == 字段 == `late_gate_start_step − step_index`）在同一批原始数据上 **15/15 成立**。
- **E2**：决策快照 schema 是 **26 键**（68 个数值标量位 + 2 个字符串位），父合同字段表漏列的
  `racket_site_linvel_sensor_raw` / `racket_site_angvel_sensor_raw` 显式声明为**诊断字段**；
  二者早已在分析器禁止清单内、且不在 42 维白名单中 ⇒ 无特征泄漏。原报告"25 项"由
  `report_P1-AMENDMENT.md` 作废（原报告字节未改）。
- **E3**：S2a 只支撑"**工程子检查通过**"。正式 H-1（3 formal seed × 80 集）与正式 H-10
  （formal run 三方一致）以及 H-6…H-9 **未测**；不得写"H-1～H-5、H-10 全部正式通过"。

执行与验收（全部 0 ep，`research_episodes=0`）：

- 只编辑 4 个 EXP-010 工具文件的合同常量/H-5 文档串/自测夹具；
  **`drop_serve.py` 与 `drop_serve_cfg.py` 一字未改**（`93b5261a…` / `9355fc42…`），
  白名单产物字节不变（`6211be4c…`，内含 `8000f7ff…`、`M4_DIM=42`）。
- 0-ep 测试全绿：新套件 **31 passed**（含 26 键封闭集、E1 三式恒等与被作废锚点的反例）、
  `tests/` 282 passed + 7 subtests、`scripts/tests/` 1 passed、分析器 `--selftest` 合成世界 10 门槛全过
  并落 branch 4、**15 条反向控制全部可失败**。
- 层 D 记录按父合同 §12.3 预写流程重绑：旧记录改名保留为 `hash_layer_d_pre_p1.json`，
  新记录 `stage=P1`、同时绑定父合同与修订合同哈希，并新增"环境文件未动 + 白名单未动"两条校验；
  可确定性重建，`check_layer_d_binding()` 通过。
- **前瞻性绑定**：修订只约束 S2b 及以后。S2a manifest 继续绑定父合同文本哈希——那是采样当时生效的文本，
  不是缺陷也不是漂移；分析器 `gate_h10` 只遍历 formal run 目录，正式 H-10 判定不受影响。
- S2a 原始数据以确定性复算处置（**不重采、不改写**）：
  `artifacts/drop_serve/release_state_observability/EXP-20261119-010/s2a_recompute_p1.json`。
- 判读：父合同 §9 **无分支命中**（分支 1 不触发，其名称与权力保留给 C 级；因此本修订命名 `-P1`
  而非 `-R1`）。验收汇总：`.../protocol_correction_p1.json`、`.../report_P1-AMENDMENT.md`。

**下一步需要用户批准**：C 级（`40 ep @64311` 的 S2b，之后才是 `3 × 80 ep @64301–64303` 的 S2c）
现已具备审议条件，但**尚未批准**；P1 执行期间未启动任何仿真采样。任一预门失败立即停止，不在同批数据上改协议。
（该段是 P1 交付时的原文，已被下一小节作废：C 级已于同日获批。）

### EXP-20261119-010 C 级批准与 S2b 前 preflight（2026-11-19，0 个研究 episode）

用户 2026-11-19 独立复核 P1（只读、0 ep、未修改文件）后裁定：**P1 验收通过；批准 C 级**，
授权范围 = S2b 40 ep + 条件式 S2c 240 ep + S3 的 0-episode 分析；**不授权 WP3、MPC 或 PPO**。

- 批准记录（append-only，逐字摘录裁定与六条执行条件）：
  `artifacts/drop_serve/release_state_observability/EXP-20261119-010/c_level_approval.json`。
  它显式取代层 D 记录里历史性的 `not_authorised` 字段（其中写着 S2b/S2c/任何仿真采样未授权）；
  `hash_layer_d.json` 字节未改，其文件哈希 `fbb3d08e…` 被写进取代关系里。取代后仍未授权的是
  WP3 / MPC / PPO / held-out 65001–65003。
- preflight（只读、0 ep、S2b 之前）：`.../c_preflight.json`，`all_pass=true`，11 项检查。
  其中按用户条件 2 人工补齐了采样门禁的 fail-open 缺口——
  `manifest.input_sha256.contract == hash_layer_d.contract_sha256 == 磁盘 P1 合同 SHA256`
  三方同为 `402df888…`；父合同亦三方同为 `93e4a42d…`（磁盘 == 层 D == `hash_layer_d_pre_p1.json`）。
  其余：16 项层 D/层 C 哈希零漂移、`check_layer_d_binding()` 不抛、seed↔mode 全映射正确
  （65001–65003 在三条模式下全部被拒）、预算 15→55→295 位级吻合、无 S2b/S2c 既有目录、
  两个环境文件 `93b5261a…`/`9355fc42…` 与白名单产物 `6211be4c…`（`8000f7ff…`、42 维）未变、
  S2a 六文件哈希逐一致、层 D 记录可确定性重建（除 `generated_at`）。
- **已登记的残余弱点（非本批阻塞）**：`collect_release_state_observability.py:203` 的
  `check_layer_d_binding()` 仍只比代码哈希、不自动比合同文本哈希，故门禁对协议文本是 fail-open 的。
  本批由上面的手工 preflight 与最终 H-10 复算兜底；**后续复用该采样门禁前必须改为 fail-closed**。
- 状态页本次写入把上一次编辑后的哈希 `9c058abf…` 改为新值；层 D 记录里
  `d3_status_page_patch.status_page_sha256_after_patch` 是 D-3 补丁时点的快照字段，记录本身已冻结、
  不再重绑，因此"重建后与磁盘逐字段一致"这一性质自本次状态页写入起仅在该字段上失效；
  16 项代码/资产哈希与 H-10 判定不受影响（采样门禁与分析器都不读状态页哈希）。
- 授权口径：S2b 的工程预门全过才允许进入 S2c；S2b 的预测结果只作预览，不设事后科学阈值、
  不用于选特征或调参；失败桶只允许合同规定的 `attempt=2`；正式池不得混入 64101 或 64311。
- 本小节只登记授权与 preflight 事实：**G1 仍 `In progress`，正式 PPO 仍 `NO-GO`，
  EXP-010 的科学问题仍是 `Hypothesis`**；父合同 §9 无分支命中。

### EXP-20261119-010 C 级执行结果（2026-11-19，280 个 episode，S2b + S2c + S3）

**结论：命中父合同 §9 分支 2「有增益但不足或不稳」；本批不得宣布任何可观测性结论
（`conclusion_ceiling` 原文见 `.../20261119-093652_EXP-20261119-010_S3/analysis/metrics.json`）。**

- 实际运行：S2b screen 40 ep @64311（1 进程）→ 11 项工程预门全过 → S2c formal 3×80 ep
  @64301/64302/64303（三个独立进程，均 attempt=1，未使用 `attempt=2`）→ S3 只读分析 0 ep。
  本会话新增 **280 ep**，合同累计 **295/295，预算恰好用尽**。实测吞吐 **2.468 s/ep**
  （三进程并行、`num_envs=1`），继续沿用"不要拿 9.2 s/ep 当规划值"的更正。
- 协议门槛：H-1 coverage、H-2 recording laziness（R-gate 15 字段 delta 严格 0.0）、
  H-3 无未来泄漏且零动作、H-4 每集快照恰 1 张、H-5 时序分离、H-10 层与池一致 —— **全过**。
  E1 三式在 240/240 集成立（分布 76/4、74/6、75/5），P1 作废的上升沿锚点在 **240/240** 集仍不符
  ⇒ 修订锚点不是过拟合 15 集。
- 科学门槛：**H-6 失败**。`Δ(f)=1−RMSE_XY(M4)/RMSE_XY(M2)` 逐折 **18.1 % / 3.5 % / 3.2 %**，
  预注册要求 ≥20 % 且在 ≥2/3 折 ⇒ **0/3 折达标**。pooled `Δ=0.0730`，2000 次 bootstrap
  95 % CI `[-0.0058, +0.1365]`（n=238，seed 20261119）**含 0**。
  H-7（无折退化）、H-8（置换安慰剂：−46 %/−49 %/−23 %）、H-9（同 seed 块留出 gap ≤10 pp）**通过**
  ⇒ 增益真实但小且强烈依赖 fold。
- 关键结构观察（预注册消融，不用于选特征）：`Δ vs M3`（只用 release pos+vel）为
  **+12.3 % / −4.0 % / +0.5 %** ⇒ 42 维里除去离手状态本身，C1 决策时刻的球/拍相对状态
  几乎没有额外解释力；去掉 racket 相对块（`M4_no_rel`）逐折 Δ 仅变化 ≤0.2 pp，
  去掉面运动在 64301 折反而略升（19.6 %）。这些是诊断，不构成特征筛选结论。
- 未测：决策带 `[0.35,0.45)`（§9 修订选项 a）与"线性+二阶低阶项"的 M4 形式（选项 b）**完全未测**；
  新 seed 64304–64306、非中心目标、WP3 动作权限辨识、MPC、PPO、真机均未授权或未测；
  为何只有 64301 折接近门槛——本批设计无法分辨，属 `Hypothesis`。
- 证据：`artifacts/drop_serve/release_state_observability/EXP-20261119-010/` 下
  `20261119-1724_..._S2b-screen_screen_seed64311/`（含 `s2b_verification.json`、`report_S2b.md`）、
  三个 `20261119-1731_..._S2c-formal_formal_seed6430X/`（各含 `report.md`）、
  `s2c_verification.json`、`20261119-093652_EXP-20261119-010_S3/`（`gates.json`、`gate_table.md`、
  `analysis/{metrics.json,per_fold.csv,placebo.csv,ablations.csv,calibration.csv}`、`report_S3.md`）。
- **下一步需要用户裁定**（分支 2 只允许一次预注册修订，且必须二选一、不得临场发明第三种）：
  (a) 决策带改 `[0.35, 0.45)`；或 (b) M4 改线性+二阶低阶项（无交互项）；均只重跑 S2b+S2c 于
  新 seed 64304–64306，预算另计并需新合同获批。或者收口本路线。
  G1 仍 `In progress`、正式 PPO 仍 `NO-GO`、WP3/WP4/MPC 仍需另行批准；分支 3（终局 3）与
  分支 4（可 Draft WP3）都**未**成立。

### EXP-20261119-010-B：修订 (b) 已裁定并起草（2026-11-19，0 个 episode，未采样）

- 用户裁定（2026-11-19）：分支 2 的唯一一次预注册修订选 **选项 (b)**——M4 改为"线性 + 预先写死的二阶平方项"，
  不选 (a)，暂不关闭路线；**只批准起草新合同，不批准采样**。授权边界：decision band 仍为
  `[0.45,0.55)`，H-6/H-7 门槛及其他协议不变；不允许交互项；formal seeds 固定 `64304–64306`；
  总预算 ≤ 280 episodes；held-out `65001–65003` 继续封存；**这是唯一一次修订，若仍未完整过门槛即自动执行"选择 3"关闭路线**；
  WP3/PPO/MPC 及旁路实验未授权。
- 交付：`docs/research_agent/contracts/EXP-20261119-010-B-revision-b-quadratic-state.md`
  （SHA256 `6c296e3b67d18d589e56afbf29c3ee3711de5f98191681bb79708104fbad7b9b`，状态 `Draft`）。
  模型空间在本批采样前一次性固定为 **77 维 = 42 线性 + 35 平方**（排除规则只读附录 A 的单位列，
  不看任何数据，以满足"禁止依据旧 fold 结果挑特征"）；H-8 安慰剂的语义被写明为"先置换 42 维整行、
  再展开平方列"，否则测的不是本批的增量。
- 本轮实际动作：**只新建上述一个合同文件**；未修改任何脚本、未修改冻结记录、未启动任何仿真采样或分析。
- 唯一待裁定项（合同 §13 D-1）：因新 seed 允许集与采样门禁 fail-closed 必须改动采集器，
  层 D 的位级惰性证据不再覆盖新字节 ⇒ 需重跑 15 集 R-gate；在 280 上限下只能是
  (a) `15 R-gate + 25 screen + 240 formal = 280`（建议）或 (b) 放宽到 295 以保留 40 集 screen。
- G1 仍 `In progress`，正式 PPO 仍 `NO-GO`，EXP-010 的科学问题仍为 `Hypothesis`（分支 2 的结论封条继续有效）。

### EXP-20261119-010-B 执行终局（2026-11-19，280 个 episode，S1a′→S3′，§9 分支 2 ⇒ 自动执行"选择 3"）

- 授权：用户 2026-11-19 裁定「批准 D-1 方案 (a)，并批准合同 §8 的完整执行预算」，绑定合同磁盘
  SHA256 `6c296e3b67d18d589e56afbf29c3ee3711de5f98191681bb79708104fbad7b9b`（已复验一致）；
  批准以 append-only `artifacts/drop_serve/release_state_observability/EXP-20261119-010-B/approval_record_b.json`
  （SHA256 `15de30eed37dfe9c…`，status `Approved`）登记。**合同正文未改动。**
  裁定原文中的补充解释已写入批准记录并全程遵守：S2b′ 的数值增益仅供预览，不得用于提前停止、选列、
  调参或决定是否运行 S2c′。
- 阶段与 episode 记账（**280 / 280，预算恰好用尽**）：S1a′ 0 ep（B 套件 `s1a_test_report.json` 当时记
  **21 passed + 1 skipped**，那条 skip 的用例断言 S1b′ 尚未发射的冻结工件，冻结后（含 S2c′ 之后）重跑为
  **22 passed**；接口套件两次均 **33 passed + 1 deselected**；既有回归 283 passed / 255.09 s 见
  `s1a_regression_run.log` `5fdcd853…`；负控 selftest 31/31 全触发且合成世界落 branch 4）
  → S1b′ 0 ep（`hash_layer_revision_b.json` `82d8e71c…`、
  `frozen_model_space_revision_b.json` `b7c4538c…`、`b_preflight.json` `2aa3fedf…`，`--verify` → `ok:true`）
  → S2a′ 15 ep R-gate @64101 → S2b′ 25 ep screen @64312 → S2c′ 240 ep formal @64304/64305/64306
  （三个独立进程、`num_envs=1`、每桶 `declared == simulated == 80 ==` 记录条数、attempt=1、
  `protocol_stop=false`、`s2c_verification_b.json` `all_buckets_pass:true`）→ S3′ 0 ep LOSO 分析。
  采样实测 2.332–2.431 s/ep/进程，未沿用旧的 9.2 s/ep 规划值。
- 硬门槛逐项：**H-1′ / H-2′ / H-3′ / H-4′ / H-5′ / H-10′ 全部 PASS**（协议有效，分支 1 不触发）；
  **H-6′ FAIL**：`Δ = 1 − RMSE_XY(M4b)/RMSE_XY(M2)` 逐折 **−10.85 % / +6.08 % / −18.52 %**，
  要求 ≥ +20 % 且 ≥2/3 折 ⇒ **0/3 折达标**；**H-7′ FAIL**：`RMSE(M4b) > 1.05 × RMSE(M2)` 在 64304
  （1.109×）与 64306（1.185×）两折被破坏；H-8′ PASS 3/3（置换整行后 `Δ_perm` = −29.40 %/−45.38 %/−47.48 %）；
  H-9′ PASS（+8.08 / +5.81 / −0.84 pp）。
- pooled：`Δ = −0.0653`，2000 次 paired bootstrap（seed `20261120`，n=239）95 % CI
  `[-0.1924, +0.0518]`，`positive_in_every_draw = false`。α 端点披露：主模型 M4b 三折均未饱和；
  诊断模型 M4（42 列）与预注册消融 `M4b_no_squares` 在 64304、64306 折 α `= 1e−06` 落在网格下界，
  **只披露、不改判**。
- **命中的判读分支：本合同 §9 分支 2**（`H-6′` 或 `H-7′` 未达且 `H-8′`/`H-9′` 通过）⇒
  **按用户裁定自动执行"选择 3"：关闭该路线**。roadmap §6.7 的"无改善"处置、§11.3 与 §18 终局 3 生效；
  **WP3 不 Draft**（分支 4 未成立，其前提不满足）、**PPO 保持 `NO-GO`**、**不据此恢复 G1**、
  held-out `65001–65003` 未触碰。**唯一一次修订机会已由本合同消耗，不新建第三次修订，不再追加采样。**
- 状态登记（合同 §9 分支 2 要求的措辞）：**"线性 + 固定二阶的设定不足假设在本 n 下未获支持，
  且修订机会已用尽"**。
- 跨批对照（只陈述两次实测数字，不作物理外推）：父批 42 维线性 M4 的 Δ 为
  `+18.1 % / +3.5 % / +3.2 %`（pooled `+0.0730`，CI 含 0）；本批用**新 seed** 重测同一 42 维设计
  （作为预注册消融 `M4b_no_squares`）得 `+5.1 % / +5.5 % / −22.4 %`。
  当初支持"选择 2"的那 7.3 % 合并增益**未在新 seed 上复现**，pooled 符号翻转。
- 相对合同的偏差：`s1a_test_report.json`（`565c8f1e…`）的 `deviations_from_the_parent_pattern` 4 条原文 +
  `test_step_total_provenance` + `revision_of_this_report`，即——接口套件的父工件导出用例被 deselect
  （不重写 `EXP-20261119-010/`）、附录 A 工件继承 + 哈希校验、环境侧测量继承不重测、
  两个父批接口断言因合同强制常量而改为批次相对（letter deviation，判据未变弱）、
  `test_step_total = 899` 继承带出处、该报告自身的 draft1 有修订指向。
  **本处补齐一条该 JSON 未列入 deviations 数组的事实**：`frozen_model_space_revision_b_draft1.json`
  是 S1b′ 首次发射中途异常留下的半成品改名（append-only，未覆盖任何历史文件，正式工件
  `b7c4538c…` 由随后一次完整运行产生并被冻结记录引用）。
  采样后与测试重跑后各做一次 `--verify`：**零漂移**（`ok:true`、`problems:[]`、9 个跟踪文件、
  三方合同哈希一致）。
- 证据：`/data/wdy/Projects/agibot_tennis_lab/artifacts/drop_serve/release_state_observability/EXP-20261119-010-B/`
  下 `20261119-144236_EXP-20261119-010-B_S3/{gates.json,gate_table.md,report_S3.md,analysis/*}` 与
  五个 run 目录。分析器 `conclusion_ceiling` 原文仍生效：**"no observability conclusion may be
  announced from this batch (branch 2, contract section 9)"**——本批只判定门槛，不宣布可观测性结论，
  也不足以宣布"该状态整体无信息"这一物理命题。

### EXP-20261130-PICKUP-001 A3 左手桌面拾球（2026-11-30 → 2026-12-01，负结果，screen 预算 24/24 用尽）

- 结论标签：`Verified`（负结果）。在冻结判据下，脚本化教师**没有**把 20 mm 乒乓球从平桌面上拾起并保持：
  smoke 0/10（独立授权）、screen 累计 0/24（R1 0/6 + R2a 0/3 + R2b 0/3 + R3 0/6 + R4 0/6；§14.6 预算 12/12、
  §15 预算 6/6 与 §16 预算 6/6 均已用尽），全部运行 `protocol_valid` 均为 true，
  分母为全部完整 episode，无补跑。confirm（seeds 91101–91103）与 held-out（65001–65003）未触碰。
- 已证实的因果链（`Supported`）：R2a 的 0/3 由教师 v2 的裸关节空间扫掠把张开的手推入球体 19.1 mm 造成；
  改为 v3 笛卡尔垂直下降 + 计划级预检后，同一冻结包覆候选 `WRAP-T05-C100` 首次产生三指支持接触
  （峰值法向力 0.49/0.15/0.25 N）并把球底抬到 84.7 mm。
- R2b 剩余卡点（量化，见合同 §14.12）：包覆位姿的 `closing` 桶最小桌面间隙只有 3.23 mm（门限 2 mm），
  执行偏差使手指掠过桌面 ⇒ 每条 episode 13–14 个控制步触发致命 `forbidden_contact`；同时"球在冻结
  25 mm 区域内"与"拇指+对向指同时接触"从未同时成立（0 样本），球是被弹开的自由球；
  squeeze 位支持间隙已顶到穿透上限（thumb −0.99 mm），无"再捏紧"余量；+2 mm 球偏移即完全失去接触。
- R3 三指顶抓重搜（§15，A0 v4 + 6/6 预算）：GIM3 深挤候选（静态间隙 0.17–0.43 mm、squeeze 后
  −0.36…−1.66 mm、§15.5 窗口 21 步）screen 0/6，但三指在 6/6 episode 均真实接触（1 条 index 未触）——
  抬升 ≤0.5 mm、hold=0 s，球被击出 0.33–0.45 m。命中合同 §15.9 分支 B。
  根因（`Supported`，0-episode 确定性复算）：冻结 17 自由度运动学模型（含全部 gate 与 §15.5 窗口）
  假设腰关节 `waist_*=0`；env 中 `waist_pitch` 在手臂负载下偏转 +0.0130…+0.0165 rad（≈0.9°），
  把手端压低 ~6.7 mm——恰等于全部静态设计余量。后果：物理接触比模型预测早 6 个命令步，落在五阶闭合
  快速段（~135 mm/s，峰值法向力 7.4–8.7 N），三指是"击打"而非"静息包裹"2.7 g 球，球从开放侧（−y）
  逃逸；squeeze 相位到达时三指已闭合到空气。步 117 末 env 精确间隙 +0.034 mm vs 冻结模型 +6.712 mm，
  代入 env 实际腰关节后 +0.031 mm（差 0.003 mm）⇒ 失配被躯干柔度完全解释；跟踪（≤0.005 rad）与
  mimic equality（≤1.2 mrad）均已排除。
- R4 慢速笼合（§16，teacher v4，6/6 预算）：同一 GIM3 population screen 0/6，命中 §16.6 **分支 C**
  （max lift ≤0.1 mm、hold=0 s，球仍被推走（最大 XY 位移 0.24–0.63 m，2/6 落桌））。教师按预注册把物理接触搬进了 ≤15 mm/s
  的蠕合段（(0,0) 首次接触 index 147–151 / thumb 152–156 / middle 160（E40；E35 未触）），但**到达顺序仍被反转**：
  命令几何里拇指最近（9.0 mm）、物理几何里拇指最远（≈14.3 mm）而食指/中指已贴球（0.8–3.9 mm）。
  0-episode 确定性复算（报告 §11）：dwell 步 144 的总命令→物理偏移 ≈ [+5.4, −11.8, −9.7] mm（T/I/M），
  可分为臂伺服稳态 ≈ [+2.8, −5.6, −4.9] mm 与 `waist_pitch`（+0.0157 rad）柔度追加 ≈ [+2.6, −6.2, −4.9] mm。
  三指以单边按压（2.7 g 球约 19 mN 即滑动）把球推出，拇指墙闭合前球已逃逸 ⇒ “接触时序是唯一卡点”被证伪，
  时序/速度再放慢不能修复到达顺序；卡点归属（`Supported`）：命令层位姿与物理到达位姿之间的静态不对称偏移。
- 唯一下一问题（属用户 §8 决定；§14.6/§15/§16 预算均已用尽，任何一项都需新的单问题合同）：是否做
  **命令层静态位姿补偿**——以实测 plant 位姿（q17 + 腰）反解臂/手命令，使“实际到达位姿”等于计划位姿，
  从而恢复三指同时到达；该机制可在 0 episode 静态验证（冻结模型 + 实测腰）。备选：把 waist 3 DOF 正式
  纳入运动学/gate（重算 §15.5 窗口并重搜角度），或更换抓型几何。不得在 R4 结果上直接调阈值或进入 confirm。
- 证据：`artifacts/left_hand_pickup/` 下 `20261130-2158_A0-pickup-static-r1`、
  `20261201-1138_A0-pickup-static-r2`（A0 v3 冻结）、`20261201-1609_A0-pickup-static-r3`（A0 v4，0 episode，
  11 个冻结文件字节不变）、`20261201-1144_screen-pickup-r2`、`20261201-1221_screen-pickup-r2b`、
  `20261201-1621_screen-pickup-r3`、`20261201-1703_screen-pickup-r4`（各 6 条完整回合 MP4，画面标注 FAIL；
  `git_available=false` + SHA256；R4 计划摘要 SHA256 `e31a547daa2d514c…`）；
  合同 `docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md`
  §14–§16（R2/R2b/R3/R4 注册、执行登记与决定项）。视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。
- 轮次结束（用户决定，2026-12-02）：本轮 pickup 检查收口——不进入 confirm、不在 PICKUP-001 下追加
  episode，`EXP-20261130-PICKUP-001` 置为 `Complete`（负结果）。下一轮以新 Draft 合同
  `EXP-20261202-PICKUP-002-static-pose-compensation`（命令层静态位姿补偿：A1 0-episode 静态认证先行、
  通过后 ≤6 screen）提交审议；未批准前不执行、不采样。

### EXP-20261202-PICKUP-002 R5 命令层静态位姿补偿（2026-12-02，A1 通过 + screen 0/6，负结果）

- 结论标签：`Supported`（负结果，screen 口径：固定底座、标称球位 ±2 mm 三个固定开发初始化、
  程序教师 v5 + A1 静态补偿；未 confirm）。用户批准范围（合同 §12）：A1 静态认证（0 episode）
  与 A1 通过后 B ≤6 episode screen；无重跑。confirm seeds 91101–91103 与 held-out 65001–65003 未触碰。
- A1 静态认证（0 episode，wall 32.7 s，run `20261202-0927_A1-static-pose-r5`，`cert.pass=true`）：
  两候选各 4 次不动点迭代收敛（`max|q_err| = 7e-6 rad`）；检查点 α ∈ {α_pre, mid, 1.0} 的
  间隙误差 E40 0.884/0.065/0.046 mm、E35 0.928/0.032/0.064 mm（门限 1.0 mm）；
  45 点扫描的物理到达窗口首步 178/177（与设计逐位相同，时移 0）、窗口内桌面最小间隙 22.68/22.67 mm；
  未补偿 dwell 到达间隙复现 R4 复算值（逐指 Δ ≤ 0.0003 mm，工具交叉校验通过）。
  trim 为 constant 模式、采样前冻结（SHA `9cc3e808…` / `fb4e2394…`），证书 SHA `6dae70de…`。
- B screen（run `20261202-0928_screen-pickup-r5`，wall 32.8 s）：教师 v5、seed 91001、
  2 候选 × 3 初始化 = 6/6 预算，24 项硬门全 PASS、`protocol_valid=true`、**0/6 成功**，
  命中合同 §9 **分支 B**（A1 通过 + 三指接触已建立但未 3/3，无抬升/持稳）。
  - 关键定性变化（`Verified within screen scope`）：三指首触步全部落在设计蠕合窗口内（178/177 起），
    三指首触跨度 1–7 个控制步，R4 的单侧提前弹出（食指/中指先贴球）未再出现
    ⇒ **静态同时性已修复，并经动态执行证实**。
  - 残余卡点（`Supported`）：**夹持/摩擦（force closure）不足**。抬升段球心 z 恒为 0.780 m
    （球底始终贴桌，max lift ≤0.1 mm，hold = 0 s）；拇指/食指峰值法向力 7.3–9.3 N / 8.2–8.9 N，
    而中指仅 1.1–1.5 N；拇指-食指夹持在抬升时把球侧向（−y）挤出，球随后在桌面上自由滚动，
    全 6 episode 球 XY 位移 0.23–0.29 m。`separation` / `lift` 事件全部为 null。
  - 偏差记录：报告视图在 run 完成后做了一次确定性重建（R5 分支文字初版按"仅 lift/hold"误判为 C，
    与 §9 分支 B 的"有接触"口径不符；仅改 `run_screen.py` 报告分支文字，不涉及计划、物理、判据或硬门；
    `episodes.json`、`metrics.json`、`manifest.json`、`teacher_plan.json` 与视频未被改写）。
- 判读后果：不进入 confirm；不因本轮结果改动任何阈值；唯一残余卡点为夹持力/摩擦（接触载荷下的
  force closure），下一轮需新的单问题合同（例如夹持力/摩擦建模或接触反馈闭环），不得在本次结果上
  直接调阈值。G1 与发球路线状态不受影响（本结论只属 pickup screen 范围）。
- 证据：`artifacts/left_hand_pickup/20261202-0927_A1-static-pose-r5/static_cert.json`（SHA `6dae70de…`）；
  `artifacts/left_hand_pickup/20261202-0928_screen-pickup-r5/`
  （`teacher_plan.json` SHA `0fbe494a873ca8e89458bf58edf653fa20fb543bcc63fcc54862f7db0db624f4`、
  `episodes.json`、`metrics.json`、`manifest.json`、`run.log`、`report.md`、6 条完整回合 MP4，画面标注 FAIL；
  `git_available=false` + SHA256）。合同 `docs/research_agent/contracts/EXP-20261202-PICKUP-002-static-pose-compensation.md`
  §13（执行记录）。视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。

### EXP-20261202-PICKUP-003 R6 低面包覆三指（2026-12-02，A1 通过 + screen 0/6，负结果）

- 结论标签：`Supported`（screen 负结果；固定底座、标称球位 ±2 mm 三个固定开发初始化、
  教师 v5 + R6 A1 静态 trim；未 confirm）。用户 2026-12-02 指示"把抓取面移到下半球、
  至少三指稳定抓起"，批准冻结 + A1 + ≤6 episode screen；confirm seeds 91101–91103 与
  held-out 65001–65003 未触碰。
- 几何（冻结）：WRAP3 在同一冻结臂种子 `WRAPSEED-T05-DEEPEST` 上重解支持指（目标静态间隙
  0.3 mm）；拇指/中指触点落在赤道以下（−9.5°/−5.8°），食指 +20.1°；两候选静态间隙
  0.16–0.34 mm、squeeze −0.55…−1.99 mm、闭手桌面 6.97 mm。population
  `WRAP3-Eneg10x15-C100`、`WRAP3-Eneg5x15-C100`（freeze `20261202-1011_A0-pickup-static-r6`，
  `frozen_setup` SHA `d4b875d2…`，12/12 冻结文件不变，0 episode）。
- A1（0 episode）：首次尝试 `20261202-1014` 证书 FAIL——测量从关键帧直接跳入低位位形，
  手指穿桌（步 145 实测间隙 146.77/80.11/84.11 mm、桌面 −75.77 mm，设计意图 20.6/8.77/9.54 mm）；
  仅修复测量预热（保持前先回放计划步 0–144），限幅/迭代/容差/门未变；重跑
  `20261202-1020_A1-static-pose-r6b` **PASS**（cert SHA `b41f2341…`）：两候选 constant trim
  （SHA `2c72dc07…`/`fd65a8e1…`），检查点最大间隙误差 0.053 mm（门 1.0），窗口 180–189
  （时移 0）、窗口桌面 6.60 mm，计量自检逐指偏差 −0.0001 mm（门 0.5 mm）。
- Screen（`20261202-1030_screen-pickup-r6`，6/6 预算，wall 33.9 s）：全部硬门 PASS、
  `protocol_valid=true`、**0/6 成功**，命中合同 §9 **分支 B**（B1=4，B2=0，B3=0）。
  - 三指同时接触已出现（4/6 episode，`aux_contact_flags` 步 187–190/207/187–190/187–190），
    但载荷集中在拇指+食指（峰值 1.8–4.5 N），中指仅 0.03–0.29 N。
  - 残余卡点（`Supported`）：球仍从 −y/+x 被挤出，四条有接触 episode 的球 XY 位移
    0.123/0.358/0.184/0.132 m、最大抬升 ≤5.0 mm、hold=0 s；`(+2,0) mm` 两集在步 179
    （蠕合末段 α≈0.9）球即开始移动、支持接触为 0。冻结方位角显示食指/中指相邻
    （+25.8°/+79.2°）、拇指对侧（−159.6°/−153.0°），拇指—食指间约 185° 的开放弧横跨
    −y/+x 逃逸方向；中指接触不承载，三向 force closure 未形成 ⇒ "下移触点"单独不足以
    闭合逃逸弧。
- 判读后果：分支 B 负结果 ⇒ 不进入 confirm；不因本轮结果改动任何阈值/判据/物理；
  下一轮仅可另立**单问题合同**（候选几何/教师时序，例如重分配三指方位角），需用户批准。
- 偏差：`report.md` 两处生成器措辞（"三指支持采样"实为拇+对指采样；§10 通用 confirm
  建议句）与 §6 数字格式在运行后修正，`run_screen.py` 模板同步；`episodes.json`/
  `metrics.json`/`manifest.json`/`teacher_plan.json`/视频未改写；`metrics.json` 的
  `r6_b_subbranch` 为 null（写序），细分在 `report.md` §4f 且可由原始记录确定性复算。
- 证据：`artifacts/left_hand_pickup/20261202-1011_A0-pickup-static-r6/`、
  `20261202-1020_A1-static-pose-r6b/static_cert.json`、
  `20261202-1030_screen-pickup-r6/`（`teacher_plan.json` SHA `a2b59a91…`、`episodes.json`、
  `metrics.json`、`manifest.json`、`run.log`、`report.md`、6 条完整回合 MP4；
  `git_available=false` + SHA256）。合同
  `docs/research_agent/contracts/EXP-20261202-PICKUP-003-low-wrap-three-finger.md` §14。
  视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。

### EXP-20261202-PICKUP-004 R7 轻停闭合（2026-12-02，A1 通过 + screen 0/6，分支 B2，负结果）

- 结论标签：`Supported`（screen 负结果；固定底座、标称球位 ±2 mm 三个固定开发初始化、
  教师 v7 + A1 v7 静态 trim；未 confirm）。用户 2026-12-02"授权开这一轮"（候选几何/教师时序，
  0-ep A1 + ≤6 ep screen；R6 几何逐字节冻结）；confirm seeds 91101–91103 与 held-out
  65001–65003 未触碰。
- 干预：v5 闭合时序替换为 v7 力管理轻停闭合——75 步粗蠕合到最坏模型间隙 +0.30 mm 节点、
  15 步细蠕合到 minimax 停止节点 α_stop（Eneg10 0.962526 / Eneg5 0.961251，设计间隙
  −0.086/−0.098/+0.098 与 −0.123/−0.066/+0.123 mm）、20 步驻留、抬升/持稳全程保持 α_stop
  （support 闭合 = 1.05·α_stop、非支持 = α_stop）。候选/预检/判据/阈值全部不变。
- A1 v7（0 episode，wall 39.7 s，`20261202-0320_A1-static-pose-r7`，cert SHA `88518998…`，
  PASS）：计量自检偏差 −0.0001 mm（门 0.5）；三检查点最大间隙误差 0.053 mm（门 1.0）；
  窗口首步 212.09/213.07（设计 212/213，时移 ≤0.09 步，门 2）；窗口桌面最小 6.89/6.90 mm（门 5）；
  新增拒绝型深度帽 α_stop 实测最小支持间隙 −0.127/−0.108 mm（门 −1.0，通过）；constant trim
  （SHA `2c72dc07…`/`fd65a8e1…`）；`teacher_plan.json` 先于任何 episode 写入。
- Screen（`20261202-0321_screen-pickup-r7`，6/6 预算，wall 42.3 s）：29 项硬门全 PASS、
  `protocol_valid=true`、**0/6 成功**，命中合同 §9 **分支 B**（B1=0，B2=2，B3=0）。
  - 定性变化（`Verified within screen scope`）：**B1（闭合期挤压逃逸）未再现**——标称球位两集
    三指轻托建立（三指同时支持采样 3/2 个）且球未被挤飞；Eneg10 标称初始化首次实现
    **≥50 mm 完整抬升（球底 82.2 mm，随 80 mm 手部抬升被托起）**、水平漂移仅 16 mm，
    三指法向力峰值 0.42/0.13/0.16 N（R6 为 1.8–4.5 N）。
  - 残余卡点（`Supported`）：**抬升期保持（retention）**——抬升/持稳段相对速度多次超 0.05 m/s
    （峰值 0.26 m/s）、in-hand 距离最后 31.5 mm 漂出 25 mm 球域，拇指+对指共同支持占抬升区
    仅 6.2 %；Eneg5 标称集只抬 6.5 mm 即沿方位 159° 滚离 371 mm 并滚出桌沿。
  - 偏移初始化（+2 mm ×4 集）仍未建立拇指+对指支持（与 R6 相同）；screen-05/06 各有 1 个
    禁止接触采样（记录 260，穿透 0.0023 mm）。
- 判读后果：B1 未再现 ⇒ §9"该候选族收口轮"条款未触发；不进入 confirm；不因本轮结果改动
  任何阈值/判据/物理。下一轮（若继续）需另立**单问题新合同**（例如抬升期保持/接触刚度时序或
  掌心漏斗几何），需用户批准；不得基于本轮数值调阈值。G1 与发球路线状态不受影响。
- 偏差：无协议偏差、无重跑；`report.md` 由运行末尾一次生成、未事后重建；`episodes.json`/
  `metrics.json`/`manifest.json`/`teacher_plan.json`/视频未改写。
- 证据：`artifacts/left_hand_pickup/20261202-0320_A1-static-pose-r7/static_cert.json`；
  `20261202-0321_screen-pickup-r7/`（`teacher_plan.json` SHA `803857d8…`、`episodes.json`、
  `metrics.json`、`manifest.json`、`run.log`、`report.md`、6 条完整回合 MP4 画面标注 FAIL；
  `git_available=false` + SHA256）。合同
  `docs/research_agent/contracts/EXP-20261202-PICKUP-004-force-managed-light-stop.md` §14。
  视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。

### EXP-20261203-PICKUP-005 R8 抓稳闸门 + trim 连续 + 慢升（2026-12-03，A1 通过 + screen 0/6，分支 B2，负结果；H8 被推翻）

- 结论标签：`Supported`（screen 负结果；固定底座、seed 91001 三个毫米级开发初始化、
  教师 v8 + A1 v8 静态 trim；未 confirm）。用户 2026-12-03 设计原话"抓起之前判断有没有抓稳，
  然后再起来，抓起到一个高度保持不动"，并批准"单测 → A1 v8（0 ep）→ screen"；
  confirm seeds 91101–91103 与 held-out 65001–65003 未触碰。
- 干预（教师 v8，全部冻结在采样前的 plan 中）：① A1 trim 从步 100 连续携带到 plan 末
  （步 100–394；settle 末步→首 lift 步 max|Δarm| 2.2e-05 rad，v7 为 0.0377 rad）；
  ② settle 后新增 W=20 步抓稳闸门（α=α_stop；逐控制步要求 thumb∧opposing 支持、
  ‖ball_palm_rel_vel‖≤0.05 m/s、‖ball_in_palm−IN_HAND_CENTER‖≤25 mm；连续 K=5 步
  即提前起升，超时则不起升）；③ lift 40→70 步准静态（峰值掌速 0.188→0.107 m/s）。
  判据/阈值/候选/冻结物理全部不变。单测 377 passed + 7 subtests（含 11 项 R8 新测与
  v5/v7 归档计划摘要逐字节回归）。
- A1 v8（0 episode，wall 38.3 s，`20261203-1441_A1-static-pose-r8`，cert SHA `293e4f33…`，
  PASS）：测量协议与 R7 完全相同（45 节点、三检查点、深度帽全过；计量自检偏差 −0.0001 mm）；
  trim SHA 与 R7 证书**逐字节相同**（`2c72dc07…`/`fd65a8e1…`）；`teacher_plan.json` 先于任何
  episode 写入（`c66b91f4…`，含 `lift_gate`/`trim_carry` 字段，screen 逐字节复现）。
- Screen（`20261203-1445_screen-pickup-r8`，6/6 预算，wall 43.7 s）：31 项硬门全 PASS、
  `protocol_valid=true`、**0/6 成功**，命中合同 §8 **分支 B2**（B1=5，B2=1，B3=0）。
  - 闸门按设计工作：4 个偏移/超域 init（settle 期 dc 31.7–59.7 mm > 25 mm）全部
    gate_timeout、不起升——"掌中已偏离的球"被排除在起升之外（`Supported within screen scope`）。
  - 关键负结果（`Verified within screen scope`）：Eneg10 标称 init 闸门**通过**（wait=10，
    记录 261–265 连续 5 步达标）并执行起升，但**球从未离开桌面**（球底最大抬升 0.28 mm、
    separation 事件不出现），掌上升时 dc 单调增大 22.6→164.6 mm、支持在记录 278 全失，
    球随后在桌面滚离 150.9 mm；接触期峰值力 T/I/M 仅 0.33/0.13/0.17 N。
  - Eneg5 标称 init：球几乎不动（XY 0.43 mm、both-support 采样 110）、力 0.35/0.16/0.25 N，
    但 rel-vel 在 0.05 门限附近抖动，从未凑满 K=5 连步（streak_max=3）⇒ timeout。
  - **H8 判定（按合同 §2 预注册反证条件）**：trim 连续 + 慢升 + 闸门仍 0/6 且失败仍为
    起升中丢球（B2）⇒ **H8 被推翻**——v7 失稳主因不是起升瞬态指令不连续/速度过高；
    去除瞬态后轻停接触（0.1–0.35 N、index/middle 断续）连 2.7 g 球都无法随掌托起，
    残余上限在**预载/力闭合**。对照：R7 的 40 步起升 + trim 撤除瞬态反而把球撞托起 82.2 mm
    后才丢失。
- 判读后果：不进入 confirm；不因本轮结果改动任何阈值/判据/物理/闸门参数（K=5 为采样前
  注册值，不事后调整）。下一杠杆按合同 §2/§8 为**预载（更深干涉/力目标）或升中限停**，
  需另立单问题新合同并经用户批准。G1 与发球路线状态不受影响。
- 偏差：无协议偏差、无重跑；`report.md` 由运行末尾一次生成、未事后重建；`episodes.json`/
  `metrics.json`/`manifest.json`/`teacher_plan.json`/视频未改写。
- 证据：`artifacts/left_hand_pickup/20261203-1441_A1-static-pose-r8/static_cert.json`；
  `20261203-1445_screen-pickup-r8/`（`teacher_plan.json` SHA `1b064eca…`、`episodes.json`
  含逐集 `gate` 记录、`metrics.json`（`r8`/`r8_b_subbranch`）、`manifest.json`（`r8` 块 +
  design_basis 引用 R7 screen 原始记录 SHA256）、`run.log`、`report.md`、6 条完整回合 MP4
  画面标注 FAIL；`git_available=false` + SHA256）。合同
  `docs/research_agent/contracts/EXP-20261203-PICKUP-005-grasp-verified-lift.md` §14。
  视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。

### EXP-20261210-PICKUP-008 R11 单候选起升 screen（2026-12-10，A1 复现通过 + screen 0/3，分支 B1，负结果）

- 结论标签：`Supported`（screen 负结果；固定底座、seed 91001 三个毫米级开发初始化、
  教师 v9 + R11 A1 静态 trim；未 confirm）。用户 2026-12-10 批准执行（"批准，跑"）。
  R11 是 R9（v9 预载保压，0-ep 扫描 6/6 持稳末断触→静态分支 C，screen 未跑）与
  R10（WRAP3B 中指接触化，A1 仅 `Eneg5x15-C100` 通过、screen 未跑）之后的
  零自由度缩族修订：population 缩为 R10 A1 唯一通过行，冻结/A1 必须逐行复现
  R10 A1 证据（扫描行 tol 1e-9、trim SHA、plan digest、g*=0.30 mm）；
  confirm seeds 91101–91103 与 held-out 65001–65003 未触碰。
- 前置（0 episode）：单测 400 passed + 7 subtests；冻结 run `20261210-1509_A0-pickup-static-r11`
  PASS（`frozen_setup.json` SHA `47954f26…`；population 规则 passing=registered=Eneg5；
  718 字段 / 486 浮点行级复现 tol 1e-12）；A1 v9 run `20261210-1509_A1-static-pose-r11`
  PASS（rows/trim/plan/g*=0.300 mm/pass-map 全 MATCH；`static_cert.json` SHA `32a3679c…`；
  `preload_scan.json` SHA `8ad691f3…`；预载扫描三档 0.15 FAIL（持稳末 index/middle 断触）
  / 0.22 PASS / 0.30 PASS；预载节点检查点（步 254）最差 0.029 mm）。
- Screen（`20261210-1510_screen-pickup-r11`，3/3 预算，wall 22.7 s）：47 项硬门全 PASS、
  `protocol_valid=true`、**0/3 成功**，命中合同 §9 **分支 B1**（三集 `r11_b_subbranch`
  均为 B1；机制判定 `servo/contact-tracking`）。
  - screen-01 (0,0)：三指首触 234/234/235，预载段均值力 T/I/M 0.212/0.042/0.085 N
    （相对 A1 静态度量 0.301/0.057/0.061 N 的比值 0.70/0.74/1.40，预载真实建立；
    三指同支持 6 步 242–259），球在起升第 10 个控制步（step 265、az −58°）脱落，
    最大抬升 0.32 mm、XY 位移 0.172 m ⇒ 起升初失持。
  - screen-02 (+2,0)：食指 step 208 短暂接触（峰力 0.026 N）后球被推走（XY 0.352 m），
    预载段三指力为 0；screen-03 (0,+2)：无任何接触，XY 0.161 m ⇒ 闭合段扰动把球推走。
  - 机制判定（预注册分流规则）：预载段实际法向力未在所有集达到 A1 静态度量的 50 %
    （2/3 集为 0）⇒ `servo/contact-tracking`（伺服/接触跟踪问题），而非
    "接触化成立但几何/开放弧逃逸"。
- 判读后果：分支 B1 负结果 ⇒ 不进入 confirm；不因本轮数值改动任何判据/阈值/
  成功口径/分母/物理。下一杠杆（力带闭环预载或更慢斜坡/扰动补偿）需另立
  单问题新合同并经用户批准。G1 与发球路线状态不受影响（本结论只属 pickup screen 范围）。
- 偏差：全部 episode 与原始 JSON/教师计划/视频落盘后，`report.md` 渲染在 R9 遗留的
  未执行代码路径触发 `%`/`⇒` 格式化缺陷；随后仅修复报告文字转义，并用
  `run_screen.py --report-only` 从同 run 原始产物重建 `report.md`。
  `episodes.json`（`4539b6e3…`）、`metrics.json`（`387a51f1…`）、`manifest.json`
  （`0eaf59d8…`）、`teacher_plan.json`（`c711e69d…`）、`run.log`（`ad2dbacc…`）
  与 3 条视频未改写；未新增 episode、未新建 run。
- 证据：`artifacts/left_hand_pickup/20261210-1509_A0-pickup-static-r11/`、
  `20261210-1509_A1-static-pose-r11/`（`static_cert.json`、`preload_scan.json`、
  `teacher_plan.json`）、`20261210-1510_screen-pickup-r11/`（`episodes.json`、
  `metrics.json`、`manifest.json`、`teacher_plan.json`、`run.log`、`report.md`、
  3 条完整回合 MP4 画面标注 FAIL；`git_available=false` + SHA256）。
  运行报告 `docs/research_agent/reports/20261210_A3-pickup-R11-run.md`；合同
  `docs/research_agent/contracts/EXP-20261210-PICKUP-008-single-candidate-lift.md` §13。
  视频与图表只是视图，判据来自逐控制步记录与 `pickup.criteria`。

## 4. 已建立的因果证据

当前证据支持以下链路：

1. physical grasp 使离手速度成为接触分离动力学的涌现量；
2. release speed 的波动是 landing X 散布的主要来源；
3. 固定释放速度的 A/B/C 干预显著降低 X 方差，说明关系不只是相关；
4. timing feedforward 和 swing-speed feedforward 能部分改善，但标量补偿仍无法通过 P6；
5. 继续移动静态 reference 主要修正均值，不能消除真实释放速度方差。

结论标签：

- “release speed 是主要扰动源”：`Verified within tested center-target setup`
- “完整球状态反馈可以解决问题”：`Hypothesis`
- “必须使用 PPO”：`Unsupported`

主要证据：`artifacts/drop_serve/revalidation/comparison_after_grasp_fix.md`。

## 5. 失效或待复验结论

| 旧结论 | 当前标签 | 原因 |
|---|---|---|
| P7 三离散目标正式通过 | `Invalidated for physical-grasp-v1` | 评测早于真实物理握持切换 |
| P8a 连续 Y 插值结果 | `Invalidated for physical-grasp-v1` | 依赖旧 P7 anchors 与旧释放条件 |
| 旧 P6 nominal 精度 | `Historical baseline` | 确定性释放与当前物理释放不可直接比较 |
| 100 ep/seed 独立口径 evaluator 用于 PPO checkpoint 排序 | `Invalidated`（EXP-009 `too_noisy`） | 独立重复 Hit@15 地板 12 pp ≥ MEIG 5 pp；补到 128/seed 仍为 7.1 pp |
| 用 Hit@15 / mean error 的**配对窄 CI** 在 n=100/seed 上分辨 MEIG 量级差异 | `Hypothesis`（EXP-009-R1 判读 `protocol_invalid`，数据不沿用；未达成，未被否证） | **当前固定探针在 n=100/seed 条件下没有达到预注册灵敏度**：标定臂配对半宽实测 6.33 pp / 0.0181 m（目标 ≤2.5 pp / ≤0.010 m），配对只比独立窄 17–21 % 方差（要求 ≥50 %）。按 R1 实测吞吐折算，达 MEIG/2 半宽需 ≈11 556 集 ≈2.7 h/次比较，该成本是否可接受属决策事项，不由本行判定 |
| 用固定近零探针扩样来标定评测器 | `Unsupported by current probes`（EXP-009-R1 §9 分支 1，R1 数据不沿用） | `near_a` 逐 seed 方向不一致（+7/+10/−7 pp）：残差效果可能依赖释放状态，但该线索来自不沿用数据集，只记为另立合同验证的方向，不作为结论 |
| `residual_delivered_outside_authorized_max_rad` 一类"窗外非零即泄漏"的解释 | `Invalidated`（EXP-009 仪器变更） | 该量在零 commanded residual 下同样非零；泄漏判据改为逐 step commanded residual 严格 0 |
| 连续全-episode 分数可作为开发期策略组合选择器 | `Unsupported at approved n`（EXP-009-R2 screen 收口） | 门 5/8 实测失败；门 11/13 在 n=30/seed 算术不可达；正式档未运行，故不升级为"统计量被否证" |
| "extras 现有字段即可训练决策时刻模型" | `Invalidated`（WP1 §6/§11） | `prestrike_*`/`landing_*`/`failure_reason`/事件位全部晚于决策时刻；须新增一次性快照字段（D1）后才可能有训练输入 |
| S2a 报告"快照列名集合 == 25 项"与"H-1/H-3/H-4/H-5、层 D 绑定 通过"的**正式**读法 | `Superseded by EXP-20261119-010-P1`（E2/E3；append-only 更正 `report_P1-AMENDMENT.md`，原报告字节保留） | schema 实测为 26 键（2 个 `*_sensor_raw` 是诊断字段）；15 集只能支撑工程子检查，正式 H-1（3 seed × 80）与正式 H-10 未测；H-5 锚点按 E1 改为决策步后 15/15 成立 |

| C1 决策时刻的 42 维状态可把 landing XY RMSE 相对 `|release_velocity|` 一元基线稳定降低 ≥20 % | `Unsupported at pre-registered n`（EXP-20261119-010 S3，§9 分支 2；`Verified within this contract` 仅指门槛判定本身） | H-6 **0/3 折**达标：Δ vs M2 = 18.1 %/3.5 %/3.2 %；pooled Δ=0.0730，2000 次 bootstrap 95 % CI `[-0.0058, +0.1365]` 含 0。H-1…H-5/H-10 全过、H-7/H-8/H-9 过 ⇒ 增益状态可归因但小且强依赖 fold；`Δ vs M3` = +12.3 %/−4.0 %/+0.5 % ⇒ 除去离手状态外的相对状态几乎无额外解释力。分支 2 的一次性修订（决策带 `[0.35,0.45)` 或低阶 M4）未测，故**不**升级为"被否证"，也**不**得宣布任何可观测性结论 |
| 正式 H-1（3 seed × 80）与正式 H-10 未测 | 已消解（EXP-20261119-010 S2c/S3，2026-11-19） | 三桶各 80/80、attempt=1、池纯净（无 64101/64311）、E1 三式 240/240、层与池一致性 H-10 通过；上行 S2a 行中的"未测"措辞自本日起只代表当时状态 |
| C1 决策时刻的 **77 维（42 线性 + 35 固定平方，无交互）**状态可把 landing XY RMSE 相对 `|release_velocity|` 一元基线稳定降低 ≥20 % | `Unsupported at pre-registered n`（EXP-20261119-010-B S3′，§9 分支 2；**修订机会已用尽 ⇒ 路线关闭**） | H-6′ **0/3 折**达标：Δ = −10.85 %/+6.08 %/−18.52 %，pooled −0.0653，95 % CI `[-0.1924,+0.0518]`；H-7′ 在 64304、64306 两折被破坏（1.109×、1.185×）。H-1′…H-5′/H-10′ 全过 ⇒ 协议有效；H-8′ 置换安慰剂 3/3 过 ⇒ 不是自由度假增益；H-9′ 过 ⇒ 不依赖运行身份。加平方项相对 42 维线性版本的 Δ 为 −16.8 %/+0.6 %/+3.1 % ⇒ 固定二阶本身没带来解释力。同一 42 维设计在新 seed 上为 +5.1 %/+5.5 %/−22.4 % ⇒ 父批 64301 折的 18.1 % **未复现**。因阈值/设计已预注册且修订机会已消耗，本行**不**升级为"该状态整体无信息"这一物理否证，只支撑路线关闭的判据 |

旧报告仍保留作为历史证据，但不能写入当前摘要或用作当前 gate 通过依据。

另外，`p8a_quick_screen_target_reference_bank_recommended_seed0_ep30.json` 声明 12 个目标，但实际只有 9 个 per-target 结果、270 episodes，左外推区没有样本。该结果只能作为开发记录，不能正式验收。

## 6. 当前唯一下一问题

> 在 physical-grasp 当前物理、固定中心目标、冻结零 residual 下，C1 决策时刻（离手后 78–85 ms、接触前
> 2–3 个控制周期）一次性记录的球/拍相对状态，能否在按 seed 留出的 3 折上把 landing XY RMSE 相对
> `|release_velocity|` 一元基线稳定降低 ≥20 %？

即 WP2 可观测性检验，合同 `docs/research_agent/contracts/EXP-20261119-010-release-state-observability-v2.md`
（295 episodes 预算，批准范围分 A/B/C 三级）。**当前状态：三级批准全部执行完毕（A 级 0 ep、B 级 S2a
15 ep、C 级 S2b 40 ep + S2c 240 ep + S3 0 ep，累计 295/295）。该问题「未获得肯定答案」：H-6 未达
⇒ §9 分支 2，且合同的 conclusion_ceiling 规定"本批不得宣布任何可观测性结论"——既不宣告成立，
也不足以宣告该状态整体无信息（用户已裁定一次性修订取选项 (b)，选项 (a) 明确不选；两者数据均未测）。**
本合同预算已用尽，任何后续采样都需要用户批准一份新合同；
通过与否都不改变 G1、不授权 MPC 实现、不授权 PPO。

**上述"当前状态"自 2026-11-19 晚起只代表当时状态。当前事实（EXP-20261119-010-B 终局，S3′）：**
选项 (b) 已按预注册协议完整执行并判定——77 维（42 线性 + 35 固定平方，无交互）在三个新 formal seed 上
H-6′ **0/3 折**达标、H-7′ 两折被破坏，pooled `Δ = −0.0653`（CI 含 0 且点估计为负），
命中该合同 §9 分支 2 ⇒ **按用户裁定自动执行"选择 3"，这条"用 C1 决策时刻状态解释落点"的
显式反馈/可观测性路线就此关闭**，唯一修订机会已消耗。**因此本问题不再是"待验证的唯一下一问题"，
它已按其预注册判据收口为 `Unsupported at pre-registered n / route closed`。**
在剩余证据下，roadmap §18 终局 3 生效：若继续这条链路，方向是回到**释放源物理与传感/状态本身**
（例如更早或更晚的状态、球旋转、拍面速度的可测性），而不是在同一状态空间上换模型或加项。
**G1 未恢复也未被关闭**——本批既不构成 G1 通过证据，也不改变 PPO 的 `NO-GO`。
**下一个研究问题需要用户指定**；G1 目前没有任何已获批准的推进路径。

EXP-009-R2 已收口为 `Stopped at screen / Superseded`，不再作为路线等待项；其结论上限与不冻结候选的处置
见 §3 与 `docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md`。

以下工作仍未授权，不得启动（EXP-20261119-010 的 A/B/C 三级已全部执行，295/295 预算用尽）：

- PPO checkpoint 选择、正式 PPO 长训练（仍 `NO-GO`）；
- 用 Hit@15 / mean error 的配对窄 CI 在训练循环内选点，或为 R1 探针扩样、换幅度、换窗口（合同禁止，且当前探针未达预注册灵敏度）；
- P7 reference bank 正式覆盖；
- P8 连续目标正式验收；
- EXP-007 的 63003 smoke 或 61009–61011 正式评测；
- 完整二维目标控制；
- 低幅值/符号标定（`±0.001..0.004 rad` 一类的权限标定）——EXP-009/009-R1/010/011 均无该问题位置，需另立合同；
- MPC 实现（属 WP4/WP5，需另批）、WP3（分支 2 不满足其 Draft 前提）、PPO；
- EXP-20261119-010 名下的任何新采样（295 集预算已用尽，§9 分支 2 的唯一一次修订机会已由
  `EXP-20261119-010-B` 消耗，**不新增第三次修订**）；`EXP-20261119-010-B` 已于 2026-11-19 按批准范围
  全部执行完毕（S1a′/S1b′ 0 ep、S2a′ 15 ep、S2b′ 25 ep、S2c′ 240 ep、S3′ 0 ep，**280/280 用尽**），
  命中其 §9 分支 2 ⇒ **该路线已按用户裁定关闭，本 Agent 不再发起任何采样**；
  held-out 65001–65003 依旧禁止、依旧未触碰；
- 真机结论。

## 7. Gate 状态

| Gate | 内容 | 状态 |
|---|---|---|
| G0 | 物理握持、真实离手与事件链 | `Supported` |
| G1 | physical-grasp 固定中心目标 | `In progress` |
| G2 | physical-grasp 左中右离散目标 | `Needs revalidation` |
| G3 | 连续 Y 目标 | `Invalidated` |
| G4 | 二维连续目标 | `Not started` |
| G5 | 平衡、sim2sim、延迟与真机准备 | `Not started for integrated serve` |

## 8. 状态更新规则

只有满足以下条件才修改当前 gate：

- 使用批准的合同和冻结协议；
- 原始逐 episode 结果、配置和运行信息完整；
- 覆盖检查通过；
- 对照与正式结果由原件复核；
- 报告写明已测和未测；
- 用户确认涉及研究路线或正式 baseline 的变化。

新物理、指标或 reference 变化必须先执行结论失效审查，再决定从哪个 gate 重新验证。
