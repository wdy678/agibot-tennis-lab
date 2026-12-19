# 实验合同 EXP-20261118-009-R1：同 seed 配对评测在近零策略差异上的灵敏度

```yaml
contract_id: EXP-20261118-009-R1
title: 同 seed、同 episode 流的配对评测能否识别 MEIG 量级的近零策略差异
status: Approved  # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-11-18
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
approved: 2026-11-18 (conditional, see section 12)
budget_episodes: 1270
supersedes_scope: EXP-20261118-009 的判读分支 too_noisy 之后的方法学后续（不替代其结论）
```

> 本合同由用户对 EXP-20261118-009 的裁定生成：**接受 `too_noisy`，不补 128 ep/seed，改走配对评测路线，
> MEIG 不放宽。** 用户已于 2026-11-18 **有条件批准**（§12）：按 §12 完成合同修订后可执行，
> 预算 1 270 episodes、墙钟 2.0 h，**暂不进入 PPO**；批准范围仅限本合同。
> 本合同只回答"配对估计量能否分辨近零差异"，不训练策略，不做 checkpoint 选择，不进入 PPO。

## 1. 研究问题

> 在同一 seed、同一 episode 索引流下，配对（逐对差值）口径的 Hit@15 与 mean error 估计量，
> 是否能在 100 episodes/seed × 3 seed 的预算内，稳定识别 MEIG 量级（Hit@15 +5 pp、
> mean error 0.020 m）的近零策略差异，并同时把"同一零策略逐对比较"的假阳性压到零？

## 2. 假设与机制

- 假设：residual 在离手之后才作用于球，因此同一 seed、同一 episode 流下两个策略的
  `release_position/velocity/time` 逐对严格相等（EXP-009 已在 300 对上实测 `max_release_delta = 0.0`）；
  把"离手前"的全部随机性从差值中扣除后，配对差值的散布远小于 EXP-009 的独立样本地板（8.0 pp 半宽），
  足以在 100 ep/seed 识别 5 pp / 0.020 m 量级的效果。
- 预期机制：落点散布的主导项是真实释放速度方差（`corr(release_speed, land_x)` 在冻结基线上为 −0.88），
  该项在两臂中逐对相同 → 差值估计量的方差只剩击球之后的差异；因此配对方差应显著小于独立方差。
- 能推翻该假设的结果：
  1. 两个同为零 residual、同 seed 同流的臂出现 CI 排除 0 的配对差（说明共享流假设不成立，配对口径非法）；
  2. 近零臂的配对差 CI 半宽 > MEIG/2，或 3 seed 中不足 2 个 seed 方向一致；
  3. 近零臂的真实效应远大于 MEIG（见 §9 优先级 6），说明本实验并未在 MEIG 边界上完成标定。

## 3. 结论边界

- 本实验能回答：配对口径的**测量灵敏度与假阳性**；它能否作为 PPO checkpoint 的选择协议（方法学结论）。
- 本实验不能回答：残差控制是否提高发球精度（EXP-008 已判负）；PPO 是否可学习；策略的**绝对性能**；
  任何多目标/连续目标/真机问题。
- 适用范围：fixed center target `[2.47, 0.0]`、physical-grasp、`swing_speed_ff_gain=-2.0`、
  `full_gate` 授权窗口、`j2/j1` 小幅值常值 residual、开发 seed 64101–64103、100 ep/条件/seed。
  结论不得外推到其它窗口、其它目标或闭环策略。
- 绝对性能仍由独立 held-out（65001–65003，本合同不采样）给出；**配对口径只用于相对比较**。

## 4. 冻结 baseline

- baseline ID：`physical-grasp-v1-exp006-r4`（与 EXP-008/EXP-009 同一 baseline）。
- 代码状态：本目录**不是 git working tree** → `git_available=false`，manifest 记录关键文件 SHA256，禁止伪造 commit。
  - `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py`
    `3b0a1b9697250087272d332ffb44ab5239c905e038753cf0f4f681dc193a9180`（EXP-009 仪器变更后版本，采样期未再改动）
  - `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py`
    `eb24371a6c62a016c9303cee30245791d1ce90114d90e7b60a1a51964f0be726`（未改）
  - `scripts/mujoco_rl/screen_center_residual_timing.py` `44d8e98cce6dccef…`（EXP-008 冻结工具，只 import，不改）
  - `scripts/mujoco_rl/eval_center_residual_authority.py` `746d3ca53baf9c50…`（配对统计原语，只 import，不改）
  - `scripts/mujoco_rl/calibrate_center_evaluator.py` `be473b7537a90af1dc29…`（EXP-009 汇总工具；本合同只复用其常量与覆盖/审计函数）
- 场景与资产：`deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml`
  `580d6cb4b4626a2d…`；50 Hz；`physical_grasp=True`，无 grasp weld；离手由持续接触丢失确认。
- reference：`artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json`
  `17166c30ccd15af0…`（唯一冻结中心参考，不重建、不覆盖）。
- 控制器：reference + 常值 residual。`residual_scale=0.015 rad/unit`、`clip_residual=1.0`、
  `residual_gating=True`、`release_speed_ff_gain=0.0`、`swing_speed_ff_gain=-2.0`。
- 评测协议：`num_envs=1`；分母一律为全部完整 episode；未落台计为 Hit@K 失败；
  落点分布统计只描述有效落点子集并同时报告覆盖率；`PAIR_ATOL=1e-10`；
  bootstrap base 8000、重采样 10 000 次。

## 5. 变量设计

唯一研究变量 = "该 episode 是否施加预注册常值 residual（哪个 residual）"。其余全部同构。

### 对照组

| 条件 | 配置 | 作用 |
|---|---|---|
| `zero_a` | 零 residual，dev seed（64101/64102/64103），episode 流 `0..99` | 配对基准臂 |
| `zero_c` | **同 dev seed、同 episode 流**的第二遍零 residual | 配对假阳性控制（同一策略逐对比较应无系统差） |

`zero_c` 不做 seed 偏移（EXP-009 的 `zero_b` 是独立样本臂，偏移 +100；那是地板口径，本合同不用它做配对）。
因此 `zero_a` vs `zero_c` 的配对差为 0 时，含义是"同 seed 仿真位级可复现 + 配对不产生假差"；
不为 0 时，含义是"配对口径自身存在非零散布/泄漏"，两者都要如实记录并分别判读（§9）。

### 干预组（用户 2026-11-18 裁定固定的两条探针；不搜索、不事后调换）

| 条件 | joint_index | 关节名 | action | residual | 授权窗口 | EXP-005 40 ep 开发观测（**仅作幅度选择依据，非结论**） |
|---|---|---|---|---|---|---|
| `near_a` | 2 | `right_shoulder_yaw_joint` | −0.25 | **−0.00375 rad** | `full_gate` | Hit@15 0.550 vs 0.475（+7.5 pp）、mean err 0.1565 vs 0.1879（−0.0314 m） |
| `near_b` | 1 | `right_shoulder_roll_joint` | −0.50 | **−0.00750 rad** | `full_gate` | Hit@15 0.525 vs 0.475（+5.0 pp）、mean err 0.1651 vs 0.1879（−0.0228 m） |

两条均取自 EXP-005 归档幅度网格（`j2_m025` / `j1_m050`，关节名按 `RIGHT_ARM_JOINT_NAMES` 与
EXP-005 `metrics.json` 的 `joint_name` 字段核对：index 1 = roll，index 2 = yaw），
40 ep 开发观测的安全门均通过（`j2_m025` Contact 1.00/Legal 0.975/Net 0.025；
`j1_m050` Contact 1.00/Legal 1.00/Net 0.00），`|Δerror|` 分别落在 MEIG 的 1.6 倍与 1.1 倍。
标定臂（用于"能否检出 MEIG 量级"这一命题的臂）按**确定性规则**选定：
取 pooled `||Δerror| − 0.020 m|` 较小的一个，相等时取 `near_a`。
该规则只看效应量与 MEIG 的距离，**不看显著性**，因此不构成结果依赖挑选；两臂的全部数值一律报告。
若标定臂测得效应 > 2×MEIG，判读走 §9 优先级 6（标定未落在 MEIG 边界），**不改标签、不加臂、不事后重选**。


### 保持不变

物理场景/碰撞/摩擦/恢复、资产、reference bank、目标 `[2.47, 0.0]`、episode 生命周期与分母、
控制频率与 PD、动作空间、噪声、`residual_scale`、指标实现、bootstrap 随机种子基、
`num_envs=1`、seed 集。EXP-008/009 的 `late_gate` 满幅探针**不作为本合同条件**，
更不得作为 PPO 动作范围。

## 6. 数据与样本

- 开发：4 条件 × 3 dev seed（64101/64102/64103）× 100 episodes = **12/12 桶 = 1 200 episodes**。
- 位级确定性自检（`--mode determinism`）：**独立进程**内同 seed、同配置 `zero` 重跑 10 episodes，
  3 个 dev seed 各一次共 **30 集**，与 EXP-009 归档
  `20261118-1910_EXP-20261118-009_formal/seed*/zero_a` 的前 10 集逐 episode 对比
  `release_position/velocity/time` 与 `landing_xy`，并记录最大差与不一致条数。
  它回答"跨进程/跨运行是否位级复现"，与 `zero_a` vs `zero_c`（同进程第二遍）分开报告：
  前者不为 0 而后者为 0 时，含义是"配对口径依赖同进程流"，必须在报告里显式说明，不得合并成一句"可复现"。
- 正式/held-out：65001–65003 **本合同不采样、不使用**（保留给绝对性能评测；工具必须拒绝）。
- seed 与进程：每个 dev seed 独立进程启动，`num_envs=1`，记录实际 seed；4 条件在**同一进程内顺序采样**
  以保证 episode 索引流一致；不声称 ThreadedVecEnv 位级复现。
- 缺失/失败：任何桶不足 100 集 → 覆盖硬门槛直接失败；未落台是合法结果，计为 Hit@K 失败，
  但 `landing_xy`/`landing_error` 半记录视为数据损坏并 raise。

## 7. 指标与验收

### 硬门槛（任一失败即不能宣布配对口径可用；判读优先级见 §9）

1. `1_coverage_12_of_12_buckets_1200_episodes`：**12/12 桶 = 1 200 episodes**
   （4 条件 × 3 dev seed × 100），声明数与实际数必须逐桶相等；任何不等长桶直接失败。
2. `2_release_state_paired_identical`：每个近零臂 vs `zero_a` 的 300 对
   `release_position/release_velocity/release_time` 最大差 ≤ `PAIR_ATOL=1e-10`，逐 seed 报告。
   `zero_a` vs `zero_c` 同样逐对审计。**落点是否一致不在本门判定**（见"主要指标"的配对落点差）。
3. `3_commanded_residual_exactly_zero_outside_window`：授权窗外逐 step **commanded** residual 严格 0。
   （注意：诊断量 `residual_ctrl_minus_reference_outside_authorized_max_rad` 在零命令下同样非零，
   **不是**泄漏判据，只作诊断。）
4. `4_paired_null_covers_zero`：`zero_a` vs `zero_c` 的配对 ΔHit@15 与配对 Δerror 的 95 % CI
   都覆盖 0（或差值严格为 0，并记录为"同进程位级可复现"）。
5. `5_calibration_arm_detected`：**标定臂**（§5 确定性规则选定）pooled 配对 ΔHit@15 与配对 Δerror 的
   95 % CI 均排除 0，且 **≥ 2/3 dev seed 方向一致**。单 seed 不要求达到门 6 的半宽。
   另一臂的同口径数值一律报告，但不作为门槛。
6. `6_paired_halfwidth_below_half_meig`：**以三 seed 合并的 300 对（pooled）**计算——
   配对 ΔHit@15 的 95 % CI 半宽 ≤ **2.5 pp**，配对 Δerror 半宽 ≤ **0.010 m**（= MEIG 的一半）。
   单 seed（100 对）不要求达到该半宽，只要求门 5 的方向一致性。
7. `7_paired_beats_independent_same_data`：确定性数值条件，无事后解释空间——
   对**标定臂 vs `zero_a` 的同一组 300 对**用两种估计量各算一次 95 % CI 半宽：
   配对比（两臂同 index 一起重采样）`hw_paired`，独立比（两臂各自重采样、不保持配对）`hw_indep`；
   要求 **`hw_paired ≤ 0.5 × hw_indep` 对 ΔHit@15 与 Δerror 同时成立**。
   同一比值另在 `zero_a` vs `zero_c` 上报告为**诊断**（同进程位级一致时 `hw_paired=0`，
   该对比退化，不参与判定）。EXP-009 归档实测独立地板半宽（0.0800 / 0.019907 m）
   只作为对照诊断写入报告，不参与判定。
8. `8_manifest_complete`：每 seed manifest 含合同 ID、命令、`git_available=false`、配置快照、
   ≥ 8 个输入 SHA256，且三个 seed 的 `drop_serve.py` 哈希一致。
9. `9_hit_at_k_denominator_is_all_episodes`：原件复算 Hit@15 与存储值差 < 1e-12，
   且配对口径的 ΔHit@15 用全部完整 episode（未落台计 0）。
10. `10_safety_unchanged`：四个条件的安全门
    （Contact ≥ 0.95 / Legal ≥ 0.90 / **Net ≤ 5 %**）逐 seed 通过——本合同不因为"只是测灵敏度"而放宽安全。
11. `11_valid_error_pair_coverage_at_least_95pct`：两近零臂的 **mean error 有效配对覆盖率**
    （两臂同 index 都有效落台的 pair 数 / 100）逐 seed 与 pooled 均 ≥ **0.95**。
    该门属数据完整性/覆盖类，失败即 `protocol_invalid`（不得用幸存 pair 的低方差宣称灵敏度）。

### 主要指标

- 配对 ΔHit@15 = `mean[ hit(candidate) − hit(zero_a) ]`，逐对同 episode 索引，分母 = 全部完整 episode；
  CI 用**配对 bootstrap**（对 episode 索引整体重采样，两臂同索引，保持配对结构），10 000 次，
  基 `8000 + 10 + dev_seed`（与 EXP-009 同一基，可复算）；pooled 用 `8000 + 900`。
  `half_width = (CI上界 − CI下界)/2`。
- 配对 Δmean error = `mean[ err(candidate) − err(zero_a) ]`；只含两臂都有效落台的 pair，
  并同时给出门 11 的有效配对覆盖率；未落台 pair 数量单独报告，不得静默丢弃。
- 辅助：`|Δ|` 的符号跨 seed 一致性、配对差值分布 sd、由实测配对 sd 反解的
  "达到半宽 ≤ MEIG/2 所需 episodes/seed"（确定性字段，禁止再出现"128 够用"类口头估算）。

### MEIG（不变，不因测量方法改变而放宽）

- Hit@15 相对提升 ≥ **+5.0 pp**；mean error 改善 ≥ **0.020 m**。
- 本合同检验的是估计量能否**检出** MEIG 量级差异，不是把 MEIG 改小。

### 辅助诊断（不得取代主要指标）

落点 X/Y 配对均值与中位数、主轴 CI、`land_x_std`、`release_speed` 配对差（应严格 0）、
触网率与非法发球率配对差、覆盖率逐桶值。

### 覆盖检查

`12/12 buckets = 1 200 episodes`（4 条件 × 3 seed × 100），逐桶声明数与实际数必须相等；
held-out seed 出现即 `protocol_invalid`；近零臂与 `zero_a` 长度不等即失败（本合同禁止不等长桶）；
mean error 有效配对覆盖率 < 0.95 即 `protocol_invalid`（门 11）。

## 8. 执行阶段与预算

1. 静态检查/单元测试：0 episodes。新工具 `scripts/mujoco_rl/paired_checkpoint_sensitivity.py`
   的合成数据测试（配对 CI 覆盖 0/排除 0、位级确定性、release 不一致拒绝、半记录拒绝、
   held-out 拒绝、分支表、冻结常量与本合同一致）。既有
   `tests/test_center_evaluator_calibration.py`、`tests/test_residual_log_semantics.py`、
   EXP-008 回归必须全绿。
2. Smoke：**40 episodes**（每条件 10 集，单 seed 64101），只验接线与字段语义。
3. 位级确定性自检：**30 episodes**（3 dev seed × 10 集零 residual 重跑）。
4. 正式评测：**1 200 episodes**（4 × 3 × 100），3 进程并行。

- 预算合计 **1 270 episodes**（smoke 40 + 确定性自检 30 + 正式 1 200），**用户已批准该总额**。
  按 EXP-009 实测 ≈9.2 s/ep/进程（3 进程折算 ≈3.1 s/ep）≈ **66 min** 仿真墙钟；
  **墙钟上限 2.0 h**。
- **不得追加样本、不得使用 held-out seed、不得调换或新增探针、不得启动 PPO**（用户裁定原文，§12）。
- 到截止时间的交付：已有原始结果 + 未完成原因；不得为赶预算缩减桶或改分母。
- 提前停止条件：单测失败、smoke 未通过、NaN、release 状态配对不一致（门 2）、
  授权窗外 commanded residual 非零（门 3）、覆盖不足（门 1/门 11）、安全门失败（门 10）。
- 明确不采样：held-out 65001–65003；EXP-009 未点选的 `j2_m050__late_gate` 加项；任何 PPO 训练迭代。
- 无论结果落入哪一支：**运行结束后停止并交回用户**，正式 PPO 仍需另行批准。

## 9. 判读分支

**优先级自上而下，先命中先定；分支名写入 `metrics.json.decision.branch`，不得事后改标。**

1. **`protocol_invalid`**（门 1 / **2** / 3 / 8 / 9 / 10 / 11 任一失败）：数据或协议无效，
   不沿用结果，修订合同后重跑。门 2 并入此支（执行前一致性修正，见 §12.3）：release 状态
   一旦不可配对，配对口径就没有比较对象，它与门 1/11 同属数据有效性；本合同不设独立分支名，
   工具也不得输出未预注册的分支字符串。
2. **`paired_null_biased`**（门 4 失败）：`zero_a` vs `zero_c` 出现 CI 排除 0 的配对差 →
   "同 seed 同流"前提不成立（存在未声明的非确定性或状态泄漏）→ 配对口径不可用，停止；
   不得改用更宽 `PAIR_ATOL` 蒙混。
3. **`paired_blind_at_meig`**（**仅当门 6 失败**时可用此名）：pooled 300 对的配对 CI 半宽
   > 2.5 pp 或 > 0.010 m → 估计量在 MEIG 量级确实分辨率不足。
   报告实测配对 sd 与"达到 MEIG/2 半宽所需 episodes/seed"（由数据算出），交回用户决定是否扩样。
4. **`pairing_no_variance_advantage`**（门 6 通过但门 7 失败）：配对 CI 已足够窄，
   但没有比同一批数据上的独立比重采样窄到一半以上 → 配对并未带来预期的方差优势，
   §2 的机制假设存疑。既不得称"评测器失明"，也不得称"标定成功"；交回用户判断是否换协议。
5. **`stimulus_too_weak`**（门 6 与门 7 通过，但门 5 失败）：估计量精度达标，
   而标定臂 CI 不排除 0（或不足 2/3 seed 方向一致）→ **这是探针太弱，不是评测器失明**，
   禁止表述为 `paired_blind_at_meig`；下一步需要的是更大幅度（属新合同、需用户批准）。
6. **`effects_outside_meig_band`**（门 5、6、7 通过，但标定臂 pooled `|Δerror| > 2×MEIG = 0.040 m`
   或 pooled `|ΔHit@15| > 2×MEIG = 10 pp`）：检出成功但**未标定在 MEIG 边界**，
   灵敏度结论只能标 `Inferred`，需要更小幅值臂（新的幅度选择需用户批准，本合同不追加）。
7. **`paired_protocol_valid`**（门 1–11 全过且不落入 3–6）：
   配对口径在 MEIG 边界上完成标定，可作为 checkpoint 选择的**候选**协议；
   是否据此批准 EXP-010 PPO 短训与配对选点仍由用户决定，本合同不自动进入。

判定顺序即上表编号：1 → 2 → 3 → 4 → 5 → 6 → 7，先命中先定。

补充（不改变上述判定）：标定臂效应量若**低于** 0.5×MEIG 但 CI 排除 0 且门 6 达标，
说明估计量已具备优于 MEIG 的分辨率，不构成失败；报告须单列实测效应量与 0.5×/2×MEIG 带的位置关系。

## 10. 允许和禁止

### 允许

- 可修改/新建文件：`scripts/mujoco_rl/paired_checkpoint_sensitivity.py`、
  `tests/test_paired_checkpoint_sensitivity.py`；
  只 import 复用 `eval_center_residual_authority.py`、`screen_center_residual_timing.py`、
  `center_residual_baseline.py`、`calibrate_center_evaluator.py`，**不修改它们**。
- 可运行：单测；`--mode smoke`（40 集）；`--mode determinism`（3 × 10 集）；
  `--mode seed`（3 个正式 seed 进程）；`--mode aggregate`（0 集确定性复算，含与 EXP-009 归档的
  跨运行一致性对比）。
- 可创建产物：`artifacts/drop_serve/ppo_center/paired_sensitivity/<run_id>/`，
  含 `manifest.json`、`episodes.json`、`metrics.json`、`run.log`、`report.md`。
- 禁止写入既有目录：`evaluator_calibration/20261118-19*`、`timing_authority/20261118-1*`、
  reference bank；工具必须拒绝覆盖已存在的 run 目录。

### 禁止

- 不改评测协议、不改分母、**不降低 MEIG（+5 pp / 0.020 m 固定）**；
- 不覆盖 EXP-008/009 归档、reference bank、旧 JSON 或旧报告（新目录写入）；
- 不训练、不加载 PPO policy，不做 checkpoint 选择，不启动 EXP-010/011/012；
- 不使用 `late_gate` 满幅 `±0.015 rad` 作为 PPO 动作范围或本合同条件；
- 不做幅度/关节/窗口的事后搜索或事后挑选；
- 不采样 held-out seed；不启动真机。

## 11. 交付物

- 每 seed `manifest.json` + `episodes.json`（逐 episode 原始）+ `metrics.json` + `run.log`；
- 聚合 run：`metrics.json`（含硬门槛、配对 CI、`zero_a` vs EXP-009 归档一致性、
  由实测配对 sd 反解的样本量）、`manifest.json`（含 12 个输入 SHA256）、`report.md`
  （`RUN_REPORT_TEMPLATE.md` 格式，含 §2.1 偏差表与已测/未测）；
- 对 `PROJECT_STATUS.md` 的建议更新（结论标签 + 唯一下一问题），由用户确认后写入；
- 明确声明本合同未产生任何策略性能结论，也未改变 G1 状态。

## 12. 批准记录

- 用户批准原话（2026-11-18）：
  > **有条件批准 EXP-20261118-009-R1**。先修合同中的以下内容，随后可执行，暂不进入 PPO。
  > 1. 接受两条固定探针：`near_a = j2_m025`（shoulder yaw，−0.00375 rad）、
  >    `near_b = j1_m050`（shoulder roll，−0.00750 rad），均使用 `full_gate`；
  >    合同第 88 行关节名写错了：应为 `right_shoulder_roll_joint`，不是 pitch。
  > 2. 接受门 6：以三个 seed 合并的 300 对 episode 计算（Hit@15 配对 CI 半宽 ≤2.5 pp、
  >    mean error 配对 CI 半宽 ≤0.010 m）；单 seed 不要求达到此半宽，只要求至少 2/3 seed 方向一致；
  >    mean error 的有效落点配对覆盖率必须同时报告，建议硬门槛 ≥95 %。
  > 3. 批准总预算 **1 270 episodes**（smoke 40 / 确定性自检 30 / 正式 1 200），墙钟上限 2 小时；
  >    不得追加样本、使用 held-out seed、调换探针或启动 PPO。
  >    执行前还需修正判读逻辑：只有门 6 失败才能称为 `paired_blind_at_meig`；
  >    门 6 通过但探针 CI 不排除零应标为 `stimulus_too_weak`；探针效应超过 2×MEIG 走
  >    `effects_outside_meig_band`；门 7 的"显著小于"改成确定性数值条件；覆盖字段改为
  >    `12/12 buckets = 1 200 episodes`。
  >    批准范围仅限 R1 合同。修正后可把状态改为 `Approved` 并开始执行。
  >    无论结果如何，运行结束后停止，正式 PPO 仍需另行批准。
- 批准日期：2026-11-18。
- 批准范围：**仅本合同**。1 270 episodes 预算 + 2.0 h 墙钟；`full_gate` 两条固定探针；
  3 个 dev seed（64101–64103）。**不含**：追加样本、held-out seed 采样、探针调换、
  PPO 训练或 checkpoint 选择、EXP-010/011/012、reference bank 覆盖、真机。
- 修订落实情况：关节名 → `right_shoulder_roll_joint`（§5，已按 EXP-005 `joint_name` 与
  `RIGHT_ARM_JOINT_NAMES` 双重核对）；门 6/门 5 口径与门 11 覆盖率（§7）；门 7 确定性数值条件（§7）；
  判读优先级与 `stimulus_too_weak`（§9）；覆盖字段 `12/12 buckets = 1 200 episodes`（§7 门 1 与覆盖检查）；
  预算与非扩样约束（§8）。
- 状态转换：`Draft` → **`Approved`**（本条修订落实后），执行由 Agent 在批准范围内进行。

### 12.1 起草依据（0 集，来自已归档证据）

| 输入 | 用途 |
|---|---|
| `.../evaluator_calibration/20261118-2203_EXP-20261118-009_aggregate_recomputed/{metrics.json,report.md}` | `too_noisy` 权威汇总；`noise_floor_planning` 给出独立口径真实代价（768/臂、256/seed/臂、128 不成立）；`max_release_delta=0.0`（300 对）证明配对合法性；`outcome_comparison_skipped=true` 修正配对字段读法 |
| `.../multiamplitude/20261116-1500_EXP-20261116-005_multiamplitude_final/metrics.json` | 幅度网格的 40 ep 开发观测，用于预先选择 `near_a`/`near_b` |
| `.../timing_authority/20261118-1700_EXP-20261118-008_final-aggregate/metrics.json` | 时序控制权 `Verified within tested center-target scope`；满幅探针禁止作为 PPO 动作范围 |
| `docs/research_agent/PROJECT_STATUS.md` §3/§6 | G1 `In progress`；正式 PPO `NO-GO`；唯一下一问题即本合同问题 |

### 12.2 原未决事项 → 裁定结果（已关闭）

1. `near_a`/`near_b` 幅度选择 → **用户接受固定两条**（`j2_m025` yaw −0.00375 rad、
   `j1_m050` roll −0.00750 rad，`full_gate`）；标定臂按 §5 确定性规则选，禁止事后调换。
2. 门 6 口径 → **接受"pooled 300 对半宽 ≤ MEIG/2"**，并明确单 seed 只要求 ≥2/3 方向一致；
   mean error 有效配对覆盖率升为硬门槛（门 11，≥0.95）。
3. 预算 → **批准 1 270 episodes / 2.0 h**，且禁止追加样本。

### 12.3 执行前（0 episodes）工具一致性修正

写工具时对照 §7/§9 发现三处合同自身的不一致，按"不放松任何门槛"的原则就地修正，未改门限数值：

1. **门 2 无归属分支**：§8 把"release 状态配对不一致（门 2）"列为提前停止条件，但 §9 分支 1
   只写了门 1/3/8/9/10/11。工具若为此另起分支名就是使用未预注册的标签，故把门 2 并入
   `protocol_invalid`（§9 分支 1 已改写），门槛本身不变。
2. **配对审计的失败形态**：`audit_pairing` 在 release 自由度漂移超过 `PAIR_ATOL` 时抛异常。
   直接抛出会丢掉刚采完的原始 episode，因此工具把异常记为
   `pairing_release_state[<arm>].passed=false` + 审计原文，仍由门 2 → `protocol_invalid` 判定；
   同时 `episodes.json` 在汇总计算之前落盘。判定口径不变，证据不再丢失。
3. **不可测半宽的读法**：某臂无任何有效落点 pair 时，`half_width`/`diff` 记为 `null` 而非 0，
   `ci_excludes_zero=false`；这种状态必然由门 11 触发 `protocol_invalid`，
   不允许出现"半宽为 0 所以通过门 6"的假通过。标定臂选择规则对不可测臂记距离 `inf`。

安全门阈值改为从 `screen_center_residual_timing.SAFETY` 导入而非在本工具里重述，杜绝口径漂移。
