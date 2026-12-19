# EXP-20261118-008 中心目标 residual 时间窗控制权 screen

```yaml
contract_id: EXP-20261118-008
title: physical-grasp 中心目标下 residual 时间窗的配对落点控制权与安全边界
status: Approved         # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-11-18
approved: 2026-11-18
plan_id: ROADMAP-20261118-PPO-PREFLIGHT
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
upstream_evidence: docs/research_agent/audits/PPO_PREFLIGHT_BASELINE_AUDIT.md (WP0, Complete)
requires_user_approval_before: 除静态检查、单元测试与 3-5 episode smoke 之外的任何样本运行
```

## 0. 与上游计划 §6.4 的偏离声明（必须先读）

`PPO_PREFLIGHT_EXECUTION_PLAN.md` §6.4 把探针冻结为 `j0_m050 / j1_m050 / j2_m025`。WP0 对该集合从
EXP-005 **原始** `metrics.json` 做了复核（证据见审计报告 §3.2）：

- 标签、幅度约定与 `joint_index → 关节名` 映射全部一致，因此 §6.4 的字面停止条件未触发；
- 但这三个条件在全窗口（等价于本合同 `full_gate`）下的配对二维均值位移只有
  `0.0043 / 0.0123 / 0.0448 m`，且 dx、dy 的 95% bootstrap CI 均含零，
  **全部低于 §6.3 预注册的 `0.05 m` 判据**。更窄的时间窗只会减小位移，
  按原集合执行将不可避免落入 `insufficient_authority`，属于计划自身规定的"修订合同"情形。

本合同因此把探针集合改为 EXP-005 原始数据中"安全 + 位移 ≥0.05 m + CI 排除零"的三个条件
（§4）。除此之外，本合同保持计划 §6 的研究问题、时间窗定义方式、配对协议、样本结构、
硬门槛与判读分支不变。**该偏离需用户批准后方视为成立；若用户要求严格按 §6.4 原集合执行，
本合同 §7 的主门槛判定预计直接失败，且失败本身即构成对 §6.3 假设的一次否定。**

## 1. 研究问题

> 在保持动作方向、幅度、物理、reference 和评测不变时，改变 residual 的作用时序，
> 是否能得到跨 seed 一致且安全的落点控制响应？

## 2. 假设与机制

- 假设：至少一种 (probe, window) 组合能在保持 Contact ≥95 %、Legal ≥90 %、Net ≤5 % 的同时，
  使相对 paired zero 的二维落点均值位移在两个开发 seed 上均 ≥ `0.05 m`，主要方向跨 seed 一致，
  且 pooled 95% paired bootstrap CI 排除零。
- 预期机制：授权窗口实测仅 6–7 个 policy step（20 ms/step，`t_hit=0.11 s`、`t_post=0.17 s`）。
  残差撤除后 50 Hz PD（肩 kp=1000/kv=50，yaw kp=800/kv=40）会把臂拉回 reference，
  因此离接触越近的窗口，对接触瞬间 racket pose/velocity 的影响越大；
  早窗的预期位移应显著小于同幅度晚窗。
- 能推翻该假设的结果：所有安全窗口的位移 < `0.05 m`；或 CI 不能排除零；
  或主要方向在两个开发 seed 间翻转；或任一窗口破坏安全门。

## 3. 结论边界

- 能回答：residual 的**时间结构**是否携带可用的落点控制权，以及哪种时序在安全预算内响应最大、
  方向最稳；`full_gate` 是否显著优于窄窗（从而判断 PPO 是否值得每步自由度）。
- 不能回答：PPO 能否学到该响应（EXP-010）；评测器能否稳定区分正负对照（EXP-009）；
  P6 是否通过；P7/P8 目标；多关节组合或关节搜索；真机可迁移性。
- 适用范围：physical-grasp-v1 场景、固定中心目标 `[2.47, 0.0]`、单关节常量 residual、
  `residual_gating=True` 的现有事件链、`swing_speed_ff_gain=-2.0`。不覆盖多关节叠加与时变策略。

## 4. 冻结 baseline 与输入

- baseline ID：`physical-grasp-v1-exp006-r4`。
- Git：`git_available=false`（仓库根不是 working tree）。代码状态以 SHA256 记录，
  全部取自 `artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/manifest.json`，执行前必须
  重新计算并与该 manifest 比对，**任一不一致即停止**（`protocol_invalid`）。关键 hash：

  | 文件 | SHA256（前 12） |
  |---|---|
  | `.../mujoco_envs/tasks/drop_serve.py` | `9037123bc308` |
  | `.../mujoco_envs/tasks/drop_serve_cfg.py` | `edf084bf7b1c` |
  | `.../mujoco_envs/base_env.py` | `3b23735b6797` |
  | `scripts/mujoco_rl/center_residual_baseline.py` | `5f86d500c365` |
  | `scripts/mujoco_rl/eval_center_residual_authority.py` | `746d3ca53baf` |
  | `.../center_reference_natural_arm_swingy_n00358_hitx_n00545.json` | `17166c30ccd1` |
  | `.../a3_omnihand_drop_serve_physical_grasp_scene.xml` | `580d6cb4b462` |

- 配置边界（不得改，必须写入每个 run 的配置快照）：
  `residual_scale=0.015`、`clip_residual=1.0`、`residual_gating=True`、`curriculum_stage=3`、
  `terminate_on_contact=False`、`terminate_on_first_far_bounce=True`、
  `swing_speed_ff_gain=-2.0`、`release_speed_ff_gain=0.0`、FF nominal `0.45`、
  `target_mode=fixed` / `fixed_target=(2.47, 0.0)`、`use_target_reference_bank=False`、
  reset noise `root_pos 0.0 / root_rot 0.0 / root_vel 0.01 / joint_pos 0.005 / joint_vel 0.01`、
  `perturb_* = 0.0`、`sim_dt=0.00025`、`decimation=80`（50 Hz）、`release_contact_free_s=0.020`、
  `finger_open_rate=1.0`、`finger_cmd_ema_alpha=1.0`、`release_velocity_override_mode="none"`。
  新工具必须**显式断言** `cfg.residual_scale == 0.015`（dataclass 默认是 0.08，见审计报告 §2 提醒）。
- 场景/物理不变：free ball（`m=0.0027`、`r=0.02`、`solref 0.004 0.07`）、台面
  `friction 0.25 0.005 0.0001`、网 `solref 0.02 1`、pelvis weld 到 world、无 grasp weld。

## 5. 变量设计

### 5.1 冻结探针（唯一动作变量，来自 EXP-005 原始安全集）

| probe label | joint_index | 关节 | action | residual (rad) | EXP-005 全窗口 paired 位移 | Net | Legal |
|---|---|---|---:|---:|---:|---:|---:|
| `j2_m050` | 2 | right shoulder yaw | −0.50 | −0.00750 | 0.1038 m | 0.025 | 0.975 |
| `j1_p050` | 1 | right shoulder roll | +0.50 | +0.00750 | 0.0750 m | 0.000 | 1.000 |
| `j2_m100` | 2 | right shoulder yaw | −1.00 | −0.01500 | 0.2000 m | 0.000 | 0.975 |

- 选择依据：EXP-005 中同时满足 `safe=true`、`|shift| ≥ 0.05 m`、CI 排除零；
  覆盖半预算/满预算、两个不同关节、以及唯一带显著 Y 分量的方向（`j2_m100`, dy −0.0617 m）。
- 明确排除：`j0_p100`（该方向 `all_tested_amplitudes_safe=false`，`j0_p025` net 0.075 非单调）；
  任何 `pitch−`/`roll−` 低幅条件（§0）。
- 不在本合同搜索关节、幅度或组合；动作在整个窗口内为常量，仅"生效步集合"变化。

### 5.2 唯一干预变量：生效时间窗

phase 定义（开环、可复现、无未来信息）：
`phase = clip((t − effective_release_time) / t_post, 0, 1)`，`t_post = 0.17 s`，
即 `obs[31]`。gate 判定必须在 **policy step 开始时**用同一 `_phase_buf` 值，也就是产生该动作的
观测所看到的那个 phase（obs 在第 k 步末写入，其动作在第 k+1 步初生效，两者时刻一致）。
采样前把 bins 写入配置快照。

| window | 条件（同时始终要求 `released AND NOT racket_contact`） | 预期生效步数 |
|---|---|---|
| `full_gate` | 不加 phase 条件（与当前 EXP-005 行为逐字节等价，作为旧时序对照） | 6–7 |
| `early_gate` | `phase ∈ [0.10, 0.35)` | ≈2 |
| `middle_gate` | `phase ∈ [0.35, 0.60)` | ≈2 |
| `late_gate` | `phase ∈ [0.60, 0.85)` | ≈2（可能部分被接触事件截断） |

### 5.3 对照组

- `zero_a`：零 residual，paired 参考集；
- `zero_b`：同 seed 新进程重放，仅用于配对性审计（不做统计结论）；
- `full_gate` 同探针结果 = 旧控制时序对照。

### 5.4 保持不变

物理、场景、reference、事件链、目标、噪声、episode 生命周期、指标实现与分母、bootstrap 种子、
`residual_scale`、单关节常量幅度、`num_envs=1` 的 paired 协议。

## 6. 数据与样本

- seed（WP0 已核实全部未在任何 run manifest / episodes / log 中出现）：
  开发 `64001`、`64002`；独立确认 `64003`。执行前重新扫描一次历史 artifacts，
  若发现已被使用则**停止并替换**，替换结果写入合同批准记录。
- 协议自检（廉价、必做）：先用 `seed=20261116` 跑 `j2_m050 / full_gate`，
  要求与 EXP-005 原始 `episodes.json` 中 `j2_m050` 的落点记录逐 episode 一致
  （`PAIR_ATOL=1e-10`）。这验证新 phase-bin 工具在关闭 bin 条件时没有改变基线路径。
  该自检数据属于搜索/工具验证数据，**不计入**正式 screen。
- Smoke：每个必要代码路径 3–5 episodes（4 个 window × 1 个探针），只验路径，不做性能声明。
- zero/zero 配对检查：每个开发 seed 20 对。
- Quick screen（正式 screen，本合同主体）：
  每个开发 seed、每个 (probe, window) 条件 **40 完整 episodes**；
  `3 probes × 4 windows × 2 seeds = 24 条件 = 960 ep`，加 `zero_a/zero_b × 2 seeds = 160 ep`，
  合计 **1120 episodes**。
- 候选确认：冻结 `64001/64002` 上位移 pooled 最大的 **top-1** (probe, window)，
  在 `64003` 上跑 `zero` 与该候选各 **80 episodes**（160 ep）。
- 不得因某条件提前表现好而增样、减样或换 seed；缺桶或每桶不足 40 ep → 正式验收直接失败。
- 并行：允许按 seed 启动独立进程并写各自子目录（EXP-005 实测约 96 s / 40 ep / 单 env，
  24+4 条件单进程约 40 min；三 seed 并行可压到约 45 min 墙钟），
  禁止多进程写同一 run 目录。

## 7. 指标与验收

### 7.1 硬门槛（任一失败即不能宣布通过）

1. 覆盖 100 %，无缺桶，obs/reward/landing 无 NaN/Inf；
2. 关键文件 hash 与 §4 表一致；
3. 协议自检（§6 的 seed 20261116 等价性）通过；
4. 每个开发 seed 的 `zero_a/zero_b` 配对审计通过，
   `release_position/release_velocity/release_time` 最大偏差 ≤ `1e-10`；
5. 未授权窗口残差泄漏为 0（每步记录，见 §7.3）；
6. 候选在两个开发 seed 上均 Contact ≥95 %、Legal ≥90 %、Net ≤5 %；
7. 候选在两个开发 seed 上的二维配对均值位移均 ≥ `0.05 m`；
8. 两个开发 seed 的主要位移方向一致（主轴符号相同，且与 `full_gate` 同探针方向不矛盾）；
9. pooled 95 % paired bootstrap CI 在主要位移轴上排除零；
10. `64003` 确认：安全门保持且主要位移方向不翻转。

### 7.2 主要指标（回答研究问题）

paired 有效落点子集上，`candidate − zero_a` 的 `Δlanding_x`、`Δlanding_y`、二维位移范数、
`Δtarget_error`：均值、中位数、95 % paired bootstrap CI（bootstrap RNG 种子固定并写入 manifest），
**同时报告 `valid_landing_pair_coverage`**。比率类指标（Contact/Legal/Net/Hit@15/Hit@20/failure reason）
一律以全部完整 episode 为分母。跨 seed 报告最差值，不得只报 pooled。

### 7.3 辅助诊断（用于定位，不取代主要指标）

- 每 episode 逐 residual 步记录：实际生效步数、每步的 phase、交付到 `d.ctrl` 的
  `|delivered − reference|` 最大值（rad）；授权步外的同量必须为 0。
  （WP0 已确认当前 `episodes.json` **不含**任何 action/residual 字段，本工具必须自己写入原始记录。）
- 接触瞬间诊断：racket site pos/linvel/angvel、ball-racket 相对位置与真实相对速度、
  `prestrike_ball_pos/vel`、`landing_xy`、`release_speed`；
  如当前环境无 contact impulse 记录，可退化为 post-contact 球速变化 `Δ|v_ball|`，需注明。
- 每个 (probe, window) 的 `late/early` 位移比，作为 EXP-010 gate 设计的输入。
- `full_gate` 与 EXP-005 同探针结果的位移差异（应仅由 seed 不同解释，需给出量化差）。

### 7.4 覆盖检查

`probes × windows × seeds` 全桶齐备；每桶 40 ep；确认桶 80+80 ep；
逐 episode 记录齐备（release 三量、landing、failure_reason、residual 步表）。

## 8. 执行阶段与预算

1. 静态检查/单元测试：新增 phase-binned gate 配置项与 screen 工具的单测——
   (a) `full_gate` 路径与现行行为逐字节等价；(b) 未选中的 phase bin 内交付严格为 0；
   (c) `residual_scale` 断言；(d) 逐 episode residual 记录可重算。预计 ≤1 h。
2. Smoke：4 window × 1 probe × 3–5 ep；同时跑 §6 协议自检。预计 ≤0.3 h。
3. Quick screen：§6 定义的 1120 episodes。预计 0.7–1.5 h（并行程度决定）。
4. 候选确认：`64003` 上 160 episodes。预计 ≤0.2 h。
5. 汇总与报告：确定性复算 + `RUN_REPORT_TEMPLATE.md`。预计 ≤0.5 h。

- 总预算上限：**4 h 墙钟 / 1280 episodes**（含 smoke 与自检）。到截止时间仍未完成时，
  交付已有原始结果与未完成原因，**不自动扩预算、不补 seed、不加样本**。
- 提前停止条件：hash 不符；协议自检失败；单测失败；NaN/Inf；配对审计失败；
  未授权步出现非零 residual；某条件安全门在两 seed 同时失守；
  发现工具改变了 `full_gate` 的既有行为。

## 9. 判读分支

- `timing_authority_pass`：存在满足 §7.1 的 (probe, window)。冻结 top-1 时序、动作基与安全 bounds，
  进入 EXP-009 合同准备。
- `authority_only_full_gate`：仅 `full_gate` 达门槛，窄窗均不足。
  允许 PPO 使用 full gate 每步更新，但 EXP-010 必须显式监控实际生效时序分布。
- `seed_inconsistent`：两开发 seed 方向不一致 → 不进入 PPO；
  优先排查 obs 时序对齐（obs 末写入 vs 下一步初生效）、release 事件确认延迟（20 ms）与 PD 控制延迟。
- `unsafe`：任一候选破坏 Contact/Legal/Net → 不扩大动作、不降低门槛；缩小 bounds 需新修订合同。
- `insufficient_authority`：所有安全组合位移 < 0.05 m 或 CI 含零 → 停止 residual PPO 路线，
  向用户提交 reference/feedforward 或 racket-space 控制方案供决策。
  **注意**：若用户选择保留 §6.4 原探针集合，本合同几乎必然落入本分支。
- `protocol_invalid`：hash/覆盖/配对/等价自检任一失效 → 本轮结果作废，修订合同后从配对检查重新开始。

## 10. 允许和禁止

### 允许

- 可修改/新增文件：
  新增独立 screen 工具（建议 `scripts/mujoco_rl/screen_center_residual_timing.py`）与对应单测
  （建议 `tests/test_center_residual_timing_screen.py`）；
  为 phase-binned gate 增加**默认关闭、显式配置**的门控项与只读日志；
  修复不改变 baseline 行为的指标/日志缺陷。
- 可运行命令类型：静态检查、pytest、smoke、本合同规定的 paired screen 与确认运行。
- 可创建产物：`artifacts/drop_serve/ppo_center/timing_authority/<run_id>/` 下全部原始与汇总结果，
  `logs/drop_serve/center_residual_timing/<run_id>/`。

### 禁止

- 不训练 PPO，不加载/构造任何策略网络；
- 不改 reference、reference bank、物理、碰撞/摩擦/恢复、目标、事件链、奖励或评测门槛；
- 不扩大 `0.015 rad` 总 residual 预算，不做多关节叠加或幅度搜索；
- 不用"未来几步后触球"等未来信息定义时间窗；
- 不用事后 oracle 选择当作可部署策略；
- 不覆盖 EXP-004/005/006/007 与 `preflight/baseline_snapshot` 的历史产物；
- 不在结果出来后顺手准备 P7/P8 或真机结论；
- 不使用 `63001/63002`（EXP-007 已污染）、`20261116`（EXP-004/005 开发 seed，仅允许 §6 自检用途）、
  `61006–61008`（EXP-006 正式 forbidden）、`65001–65003`（未来 held-out）。

## 11. 交付物

- `artifacts/drop_serve/ppo_center/timing_authority/<run_id>/manifest.json`
  （合同 ID、命令、`git_available=false`、关键文件 SHA256、配置快照、seed、phase bin 定义、
  bootstrap 种子、开始/结束时间、退出码）；
- `episodes.json`：逐 episode 原始记录，含 §7.3 要求的 residual 生效步表；
- `metrics.json`：由 `episodes.json` 确定性复算的 per-seed + pooled 结果与 CI；
- `run.log`；
- `report.md`（`docs/research_agent/RUN_REPORT_TEMPLATE.md` 格式），写明已测/未测与结论标签；
- 对 `PROJECT_STATUS.md` 的**建议**更新（不自行修改状态页，不改研究路线）。

## 12. 批准记录

- 用户批准原话：`完全批准`（2026-11-18，针对上一轮列出的 EXP-20261118-008 待批三点决定）。
- 批准日期：2026-11-18
- 批准范围：本合同 §1–§11 全部列出的范围，即三点决定全部按合同草案接受：
  1. **接受** §0 的探针集合修订（`j2_m050 / j1_p050 / j2_m100`）；
  2. **接受** `40 ep × 3 probes × 4 windows × 2 dev seeds + 80 ep × 2` 的样本与 4 h 墙钟预算；
  3. **接受** `net_contact` 安全门在本合同统一取 **≤5 %**，5 %-vs-8 % 冲突留到 EXP-009 正式冻结。
  批准**不**延伸到 EXP-009/010/011；本合同结果出来后必须按 §9 分支停止并交回用户。

### 12.1 执行前 gate 核查（合同 §4、§6 要求，2026-11-18 实测）

- 关键文件 SHA256 前 12 位与 §4 表逐字节一致：
  `drop_serve.py 9037123bc308`、`drop_serve_cfg.py edf084bf7b1c`、`base_env.py 3b23735b6797`、
  `center_residual_baseline.py 5f86d500c365`、`eval_center_residual_authority.py 746d3ca53baf`、
  冻结 reference `17166c30ccd1`、场景 XML `580d6cb4b462`。→ §7.1 门槛 2 在实现前成立。
- seed 复扫：`64001/64002/64003/64101/64102/64103/64201/64202` 在 `artifacts/ logs/ config/ scripts/
  source/ tests/` 中仅出现在 WP0 `preflight/baseline_snapshot/{run.log,manifest.json}` 的**污染扫描声明**
  自身，无任何 run 使用它们 → 无需替换，§6 的 seed 冻结有效。
- 实现 phase-binned gate 必然改变 `drop_serve.py` / `drop_serve_cfg.py` 的 hash；该偏离是被 §10
  "允许"条款授权的，其风险由两个机制替代承担：(a) §8.1 单测证明 `full_gate` 代码路径与现行行为等价；
  (b) §6 协议自检证明 `seed=20261116 / j2_m050 / full_gate` 与 EXP-005 原始 `episodes.json`
  逐 episode 一致（`1e-10`）。修改后的 hash 记入每个 run 的 manifest。

### 12.2 执行期记录（2026-11-18，结果出来后追加；不改动 §1–§11 的判据）

- 实现后的环境文件 hash 在**全部 5 个 run** 中逐字节一致：`drop_serve.py d190ccedf9b6`、
  `drop_serve_cfg.py eb24371a6c62`；其余 5 项与 §12.1 相同。用最终工具复跑 §6 协议自检：
  `max_landing_delta_m = 0.0`（`20261118-1635_..._protocol-self-check_final`）→ 门槛 3 在最终代码版本上成立。
- **§7.1 第 1 条的落地口径（需用户确认）**：冻结的 EXP-004/005 协议把"未落台"编码为
  `landing_xy` 非有限 + `landing_error=None`（EXP-005 正式归档 18 条件中 8 个含此类记录）。
  因此"landing 无 NaN"不能读成"每个 episode 必须落台"（与同一合同的 `net_contact ≤5 %` 门槛自相矛盾）。
  实际执行的判据：release 三量必须存在且有限；`landing_xy` 与 `landing_error` 必须同时有限或同时缺失；
  落台覆盖率逐条件上报且**不**用作筛选（比率分母仍是全部完整 episode）。判据由单测
  `test_coverage_gate_separates_a_miss_from_a_half_recorded_landing` 固定。
- **§7.3 一项辅助诊断判据不成立（需修订，本合同未据此放宽门槛 5）**：
  逐步字段 `delivered_minus_window_start_reference_max_abs_rad`（episode 汇总
  `residual_delivered_outside_authorized_max_rad`）实测记录的是交付 ctrl 与**当前步**限幅后 reference 的差，
  在**零残差**条件上同样为 `0.1017/0.1113 rad` 且与窗口配置无关 → 它不是残差泄漏量，
  合同"授权步外该量必须为 0"无法由该字段判定。门槛 5 改用逐步**命令残差**（`residual_cmd_rad`）判定：
  全部 1280 个测量 episode 上最大值为精确 `0.0`，并有逐关节单测直证。字段改名/重定义留待修订合同。
- **episode 记账与 §8 上限不一致（需用户确认口径）**：实际采样 `1380 = 1120 (screen) + 160 (confirm)
  + 20 (smoke) + 40 + 40 (协议自检两次)`。§8 的 `1280（含 smoke 与自检）`与其自身列出的
  `1120 + 160` 不闭合。两个测量阶段严格按批准样本量执行，未扩 seed、未加样本；
  额外 `40` 是上一条自检复跑。墙钟 `≈51 min ≤ 4 h`。
- `full_gate` 的实测物理授权区间为 `phase 0.121–0.847`（`3944` 条授权步记录、`0` 条越界），
  窄窗各约 2 步（40 ms）→ §7.3 的"每 episode 生效步数"诊断已具备，作为 EXP-010 gate 设计输入。
- 结果与判读见 `artifacts/drop_serve/ppo_center/timing_authority/20261118-1700_EXP-20261118-008_final-aggregate/report.md`
  （分支 `timing_authority_pass`，§7.1 门槛 1–10 全通过，`protocol_invalid=false`）。
  按 §12 批准范围，结果出来后**停止**：EXP-009/010/011 未启动，`PROJECT_STATUS.md` 未修改。
