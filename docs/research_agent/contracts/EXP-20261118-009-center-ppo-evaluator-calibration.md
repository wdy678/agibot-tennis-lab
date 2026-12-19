```yaml
contract_id: EXP-20261118-009
title: 冻结中心目标评测器能否稳定区分零策略与 EXP-008 已确认的正对照
status: Complete  # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-11-18
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
```

> 本合同由 `docs/research_agent/PPO_PREFLIGHT_EXECUTION_PLAN.md` §7 生成，前置条件
> EXP-20261118-008 已按 `timing_authority_pass` 收口（**条件通过**：时序控制权 `Verified
> within tested center-target scope`，精度改善 `Invalidated/negative`）。
> 未获用户批准前不执行任何仿真采样。

## 1. 研究问题

> 冻结的中心目标评测协议能否在控制假阳性的同时，稳定地区分零 residual 策略与 EXP-008
> 已确认的正对照，并给出可用于 checkpoint 排序的噪声地板？

本合同只回答评测器与排序协议的有效性，不回答“残差控制能否提高发球精度”，也不回答
“PPO 是否可训练”。

## 2. 假设与机制

- 假设：同一 seed、同一 episode 索引流下，除 residual 外全同的两组实验不产生系统性差异；
  EXP-008 的 top-1 正对照在 3 个开发 seed 上被同一评测器以一致方向识别；100-episode 条件的
  噪声地板小于 checkpoint 选择所需的最小有意义增益（MEIG）。
- 预期机制：落点散布主要来自真实释放速度方差；评测器的分辨力取决于残余随机性（reset 噪声、
  episode 索引流、policy 无关的物理抖动）相对正对照位移的量级。
- 能推翻该假设的结果：零-零独立重复之间的差异超过 MEIG；或正对照在 <2/3 seed 上方向一致；
  或 checkpoint 排序规则在确定性重算下给出不一致名次。

## 3. 结论边界

- 本实验能回答：评测器的假阳性控制、正对照检出能力、噪声地板、checkpoint 排序规则是否确定。
- 本实验不能回答：
  - **残差控制是否提高精度**。EXP-008 已给出 `Invalidated/negative`：`late_gate` 满幅把
    Hit@15 从约 45 % 降到 0–5 %、mean error 增加约 0.199 m。
  - **PPO 是否可学习**（仍是 `Hypothesis`，属 EXP-010）。
  - G1 是否通过；本合同通过不改变 G1 的 `In progress`。
- 结果适用范围：fixed-center physical-grasp-v1、目标 `[2.47, 0.0]`、`residual_scale=0.015 rad/unit`、
  `swing_speed_ff_gain=-2.0`、50 Hz 控制、`num_envs=1` 配对评测。
- **`late_gate` 满幅（`j2_m100__late_gate`，joint 2，`-0.015 rad`，`phase ∈ [0.60, 0.85)`）在本合同中
  只作为评测器的正对照使用，用于证明评测器能看见一个已知的大位移。它不是精度控制器，
  不得作为 PPO 的动作范围、动作先验或“可达性能”的证据；任何把该幅度或该窗口当作部署策略
  的解释都属于越界。**

## 4. 冻结 baseline

- baseline ID：`physical-grasp-v1-exp006-r4`（同 EXP-008）。
- Git：仓库不是 git working tree，`git_available=false`；以关键文件 SHA256 为凭。
- EXP-008 收口时的工具/环境哈希（执行前必须重算并逐项相等，否则按 §8 停止）：
  - `scripts/mujoco_rl/screen_center_residual_timing.py` → `44d8e98cce6d…`
  - `source/.../mujoco_envs/tasks/drop_serve.py` → `d190ccedf9b6…`
  - `source/.../mujoco_envs/tasks/drop_serve_cfg.py` → `eb24371a6c62…`
  - `tests/test_center_residual_timing_screen.py`（7 passed）
- 场景与资产、reference、目标、噪声、事件链、episode 生命周期：与 EXP-008 一致，
  取自 `center_residual_baseline.build_center_cfg`，reference 路径 `FROZEN_REFERENCE_PATH` 不变。
- 正对照规格（冻结自 EXP-008，不允许重新挑选）：probe `j2_m100`（joint_index 2，action `-1.00`，
  实际 residual `-0.015 rad`）+ window `late_gate` `(0.60, 0.85)`。
- 评测协议：`num_envs=1` 配对评测，per-episode 记录 + 确定性 `metrics.json` 复算，
  paired bootstrap 95 % CI（10 000 次重采样，base seed 递增声明）。

## 5. 变量设计

### 对照组

| 条件 | 配置 | 目的 |
|---|---|---|
| `zero_a` | 冻结 baseline，policy 输出全零 residual | 参考臂 |
| `zero_b` | 与 `zero_a` 配置逐字段相同，仅评测 seed 不同（§7.5 声明的 +100 偏移） | 独立重复，给出真实噪声地板与假阳性控制 |
| `zero_a` 同 seed 同配置重跑 10  episodes | — | 位级可复现性检查（EXP-008 已观测到 delta 恰为 0，本合同只作 smoke 复核，不据此声称位级复现） |

EXP-008 的事实记录：其 `zero_a` 与 `zero_b` 使用同一 seed，因此 `max_landing_delta` 与
release 状态差全部恰为 `0.0` —— 那是**确定性检查**，不是噪声估计。本合同必须把噪声地板与
确定性分开测量，否则 `too_noisy` 与 `evaluator_valid` 的判定基础是未定义的。

### 干预组

| 条件 | 唯一变量 | 说明 |
|---|---|---|
| `positive_late` | 在 `late_gate` 窗口对 joint 2 施加恒定 `-0.015 rad` | EXP-008 top-1，评测器正对照 |

### 仪器变更（声明为合同范围的一部分，非研究变量）

1. 逐 step logged 字段 `delivered_minus_window_start_reference_max_abs_rad`
   （[drop_serve.py:1106](file:///data/wdy/Projects/agibot_tennis_lab/source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py#L1106)）
   与 episode 级 `residual_delivered_outside_authorized_max_rad`
   （[drop_serve.py:1434](file:///data/wdy/Projects/agibot_tennis_lab/source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py#L1434)）
   **不是 residual 泄漏指标**：实测该值为 `|d.ctrl − clamp(q_ref(t_now))|`，零 residual 条件下同样非零
   （EXP-008：`0.101704 / 0.111258`，且与窗口无关），它衡量的是换向/限幅跟踪差。
   处理方式：字段改名并把语义写进 docstring，保留为诊断量；旧的“泄漏”解释不得沿用。
2. 泄漏判据唯一以**逐 step commanded residual** 为准：授权窗口外
   `residual_cmd_max_abs_rad` 必须严格为 `0.0`，episode 级聚合为
   `residual_cmd_outside_authorized_max_rad == 0.0`（EXP-008 在全部 1280 个计量 episode 上为 0，
   并有逐关节单元测试）。
3. 覆盖检查必须严格区分**未落台**（合法结果，`landing_xy` 非有限且 `landing_error is None`，计入
   `valid_landing_coverage`）与**记录损坏/半记录**（`raise`），沿用 EXP-008 修订后的
   `_coverage_or_raise` 语义，并加单元测试。
4. 以上改名/新增测试在批准后、正式采样前完成，并只跑 §8 的 smoke；EXP-008 归档产物与其哈希不改。

### 保持不变

物理场景/碰撞/摩擦/恢复系数、抓握与释放语义、事件链、reference、目标 `[2.47, 0.0]`、噪声、
控制频率与 PD、`residual_scale=0.015`、`clip_residual=1.0`、`residual_gating=True`、
`swing_speed_ff_gain=-2.0`、每条件 episode 数、指标实现与分母、bootstrap 参数。

## 6. 数据与样本

- 开发/screen 数据：§8 的 smoke 20 episodes，只用于接线与日志字段检查，不参与任何结论。
- 正式/held-out 数据：3 conditions × 3 seeds × 100 episodes = 900 episodes，全部完整 episode。
- seed：`64101 / 64102 / 64103`（`zero_a`、`positive_late`）；
  `64201 / 64202 / 64203`（`zero_b`，即 +100 偏移的独立重复臂）。每 seed 独立进程，记录实际 seed。
- held-out（本合同不得触碰）：`65001 / 65002 / 65003`，保留给正式 PPO 最终评测。
- 执行前重扫历史 manifest，确认上述 seed 未被使用过。
- 缺失或失败 episode：任何桶样本不足、或覆盖检查判为记录损坏 → 正式验收直接失败；
  未落台按合法结果计入分母并在 `valid_landing_coverage` 中报告。

## 7. 指标与验收

### 硬门槛（任一项失败即不能宣布通过）

1. 覆盖：3×3×100 全部完整 episode；未落台与记录损坏分别统计，覆盖率如实报告。
2. 泄漏：所有 `positive_late` episode 授权窗口外 commanded residual 严格为 `0.0`；
   两个零条件全程 commanded residual 严格为 `0.0`。
3. 安全（用于证明正对照本身合法）：`positive_late` 每 seed
   Contact ≥ 0.95、Legal ≥ 0.90、**Net contact ≤ 5 %**。
4. 假阳性控制：`zero_a` 与 `zero_b` 的 pooled 差值 95 % CI 必须覆盖 0（Hit@15 与 mean error）。
5. 正对照检出：`positive_late` vs 同 seed `zero_a` 的配对位移量，主轴 95 % CI 在 ≥ 2/3 seed 排除 0
   且方向一致，pooled 亦排除 0。
6. 噪声地板判据：§7.4 声明的地板必须 < MEIG。
7. 排序确定性：checkpoint 规则（§7.8）在同一份原始 `episodes.json` 上重算两次，名次完全一致。
8. 完整性：manifest 记录合同 ID、命令、seed、配置、代码/资产 SHA256、`git_available=false`。
9. 分母不变量：Hit@K 与成功率一律以全部完整 episode 为分母；禁止 landed-only。

**门槛冲突的处理**：`Net contact` 门槛在 EXP-008 §12 被统一冻结为 **≤ 5 %**，5 %-vs-8 % 的冲突
留到本合同正式冻结。本合同默认继续 **≤ 5 %**；改为 8 % 或其他值属门槛变化，需用户单独批准，
不得依据看到的 `positive_late` 数据临时放宽。

### 主要指标

- 每 seed 与 pooled：Contact、Legal、Net contact、Hit@10/15/20、`valid_landing_coverage`、
  mean/median/P90 error、failure reason 分布。
- `zero_a` vs `zero_b`：独立样本差值及 95 % CI（假阳性与地板）。
- `positive_late` vs 同 seed `zero_a`：逐 episode 配对差值、主轴位移、95 % bootstrap CI。
- 跨 seed：最差值、方向一致性、CI 排除 0 的 seed 数。

### 噪声地板定义（预先注册）

- `floor_hit15 = max |Hit@15(zero_a,s) − Hit@15(zero_b,s)|`，`floor_mean = max |mean_error 差|`（跨 3 对 seed 取最大）。
- 同时报告 `zero_a` vs `zero_b` pooled 差的 95 % CI 半宽作为第二地板口径。
- 已知风险：既有记录显示单个 100-episode 中心目标评测的地板约 `±0.02 m` / `~14 pp`
  （`project-ppo-center-stages-0-4`）。若实测地板 ≥ MEIG，本合同判为 `too_noisy`，这是有效负结果。

### MEIG（checkpoint 选择的最小有意义增益，预先注册）

- Hit@15 相对提升 ≥ **+5.0 pp** 且 mean error 改善 ≥ **0.020 m**，且配对 95 % CI 支持非零。
- 该数值在看到本合同任何新数据后不得修改。

### 辅助诊断

- 正对照的失败原因构成（Net / Legal / 未落台）；release 状态与落点散布的对应；
  改名后的 `|d.ctrl − clamp(q_ref(t_now))|` 诊断量分布。

### checkpoint 排序协议

安全优先，再比精度：Contact ≥ 95 % → Legal ≥ 90 % → **Net contact ≤ 5 %** → pooled Hit@15 →
pooled mean error → pooled P90 error。

- 不允许用单个 eval seed 的一次结果选 best；
- 不允许用“连续两次点估计下降”直接回滚；
- 改善必须超过本合同实测地板或由预注册 CI 支持；
- 开发评测 seed 固定，held-out seed 不参与排序；
- 不同 checkpoint 用相同 episode 数、相同 seed 集、相同协议比较；
- 区间重叠且差值 < MEIG 时判为并列，优先 residual 更小或更早的 checkpoint。

## 8. 执行阶段与预算

1. 静态检查/单元测试：现有 `test_center_residual_timing_screen.py`（7 passed）+ 字段改名与
   覆盖语义新增测试；0 episodes 仿真。
2. 哈希门与 seed 扫描：§4 哈希逐项相等、held-out 未被占用；不通过即停止。
3. Smoke：seed `64101`，`zero_a` 5 + `zero_b` 5 + `positive_late` 10 = **20 episodes**；
   验证新字段名、日志完整性、覆盖判定与正对照接线。
4. 正式评测：3 conditions × 3 seeds × 100 = **900 episodes**。

预算记账（吸取 EXP-008 的 1380-vs-1280 记账偏差教训，此处逐项列出、不合并）：

- 仿真 episodes 合计 **920**（smoke 20 + 正式 900）；本合同不安排额外协议自检轮次，
  确定性重算不消耗仿真 episodes。
- 实测速率参考：EXP-008 为 1380 episodes / ~51 min ≈ 2.2 s/episode，故 920 episodes ≈ 35 min；
  含汇总与报告，**墙钟上限 2.0 h**。
- 到截止时间的交付：已有原始逐 episode 结果、部分汇总、未完成原因；不擅自扩样。
- 提前停止条件：单元测试失败、哈希或 seed 门失败、NaN/Inf、泄漏判据非零、覆盖不足、
  正对照安全门失守、paired 前提被证伪（release 状态差 > `1e-10`）。
- 可选加项（需用户在批准时一并决定）：第 4 个条件
  `j2_m050__late_gate`（±0.0075 rad，EXP-008 判为跨 seed 边缘）作为“近零扰动”灵敏度对照，
  用于在**被扰动策略**而非零策略上测地板；+300 episodes，总预算 1 220 episodes、墙钟上限 2.5 h。
  不选则本合同只以 null 重复定义地板。

## 9. 判读分支

- `evaluator_valid`（地板 < MEIG，正对照 ≥2/3 seed 检出，排序确定）：冻结 evaluator、开发 seed 集、
  每条件 100 episodes、checkpoint 规则，向用户申请 EXP-010 quick screen 合同。
- `too_noisy`（地板 ≥ MEIG）：按 §7.4 加大每条件 episode 数或改用已验证的配对推断，
  修订本合同后重跑；**不进入 PPO**。
- `positive_control_not_detected`：回到 EXP-008 复核协议与正对照规格，不用更复杂评分掩盖。
- `pairing_invalid`：废弃 paired 推断，全部改独立样本 CI，修订合同并重新采样。
- 协议或证据无效：停止，修订合同，不沿用已生成结果。

任何分支都停止于此，等待用户决定下一步，不自动串联 EXP-010/011。

## 10. 允许和禁止

### 允许

- 可修改文件：`scripts/mujoco_rl/` 下本合同评测脚本；
  `source/.../mujoco_envs/tasks/drop_serve.py` 与 `drop_serve_cfg.py` 中**仅限**
  residual step 日志字段改名/语义注释；相应 `tests/`。
- 可运行命令类型：单元测试、smoke、正式评测、确定性重算与汇总。
- 可创建产物：`artifacts/drop_serve/ppo_center/evaluator_calibration/<run_id>/` 新目录、报告、manifest。

### 禁止

- 不训练 PPO，不创建 policy/checkpoint；
- 不把 `late_gate` 满幅当作精度控制器或 PPO 动作范围；
- 不降低或改动硬门槛（含 Net contact ≤ 5 %）；
- 不依据看到的结果修改 MEIG 或地板口径；
- 不通过减少样本、改分母或 landed-only 获得更窄区间；
- 不触碰 `65001–65003`，不覆盖正式 reference bank、EXP-008 归档与旧结果；
- 不在 EXP-008 未正式验收前开始正式采样（当前状态：条件通过，等待用户接受归档）；
- 不自动进入下一研究阶段。

## 11. 交付物

- `manifest.json`（合同、命令、代码/资产 SHA256、seed、配置快照、`git_available=false`）；
- 逐 episode `episodes.json`；
- 由原件确定性复算的 `metrics.json`（per-seed + pooled + CI + 地板 + MEIG 判定）；
- `run.log`；
- `docs/research_agent/RUN_REPORT_TEMPLATE.md` 格式 `report.md`，写明已测/未测与结论标签；
- 对 `PROJECT_STATUS.md` 的**建议**更新（不自行改 gate 状态，不改研究路线）。

## 12. 批准记录

- 用户批准原话：`批准 EXP-009 并开始采样`（2026-11-18）。
- 批准日期：2026-11-18
- 批准范围：本合同 §1–§11 草案全文，即
  (a) 接受 §3 把 `late_gate` 满幅限定为评测器正对照、禁止当作精度控制器或 PPO 动作范围；
  (b) 批准 §5 仪器变更（leak 字段改名/重定义、覆盖语义区分未落台与记录损坏）与 §7 冻结
      `Net contact ≤ 5 %`；
  (c) 批准 §6 seed 布局（`64101–64103` 开发、`64201–64203` 独立重复臂、`65001–65003` held-out 不触碰）
      与 §8 的 **920 episodes / 2.0 h** 预算。
- **未选择项**：§8 的近零扰动加项 `j2_m050__late_gate`（+300 episodes，总 1 220 / 2.5 h）在批准时
  未被用户点选，因此**不执行**；本合同地板按 §7.4 只用 null 独立重复定义。后续如要加需另行批准。
- 批准不延伸到 EXP-010/011/012；按 §9 出分支后停止并交回用户。

### 12.1 执行前置门记录（2026-11-18）

- 哈希门：`screen_center_residual_timing.py 44d8e98cce6dccef…`、
  `drop_serve.py d190ccedf9b6f2ca…`、`drop_serve_cfg.py eb24371a6c62a016…` 与 EXP-008 归档值逐项一致；
  依赖模块 `center_residual_baseline.py 5f86d500c365c3da…`、
  `eval_center_residual_authority.py 746d3ca53baf9c50…` 一并登记。
- seed 扫描：`artifacts/` 下 223 个 JSON 的 `*seed*` 字段中，`64101/64102/64103/64201/64202/64203/
  65001/65002/65003` 均未出现（无污染）。
- 仪器变更（§5）在正式采样前实施，会改动 `drop_serve.py` 哈希；因此本合同 manifest 记录**变更前**
  EXP-008 哈希与**变更后**新哈希，并写明改动仅限 residual step 日志字段命名与注释，
  不改物理、门控语义或奖励。EXP-008 归档产物与其哈希不回改。

### 12.2 仪器变更后的哈希与测试记录（2026-11-18）

- §5 仪器变更已实施，仅改 `drop_serve.py` 的 residual step 日志字段命名与注释，
  不改物理、门控语义、奖励或观测：
  - 逐步字段 `delivered_minus_window_start_reference_max_abs_rad`
    → `ctrl_minus_current_clamped_reference_max_abs_rad`；
  - episode 汇总 `residual_delivered_outside_authorized_max_rad`
    → `residual_ctrl_minus_reference_outside_authorized_max_rad`；
  - 内部计数 `_residual_delivered_outside_max` → `_residual_ctrl_minus_reference_outside_max`；
  - docstring 明确写出该量**不是**泄漏指标，泄漏判据唯一为逐 step commanded residual。
- 变更前 `drop_serve.py` = `d190ccedf9b6f2ca…`（EXP-008 归档值，§12.1）；
  变更后 = `3b0a1b9697250087272d332ffb44ab52…`。
  `drop_serve_cfg.py` 保持 `eb24371a6c62a016…`，`screen_center_residual_timing.py`
  保持 `44d8e98cce6dccef…`（作为 EXP-008 冻结仪器**不回改**）。
- 新增只读测试 `tests/test_residual_log_semantics.py`（`3911c3cce35ea5cd…`，4 passed）：
  其中一条直接读 EXP-008 归档 `seed64001/episodes.partial.json`，锁定
  「零 commanded residual + 非零控制路径诊断量」这一改名依据（40 个 `zero_a` episode 中
  38 个诊断量非零、全部 250 个授权 step 记录为 0）。
- 回归：`tests/test_center_residual_timing_screen.py` + `tests/test_residual_gating.py`
  在改名后 **17 passed**，说明该变更未触碰物理与门控语义。
- 兼容性说明：EXP-008 的 `screen` 模式若 Against 变更后环境重跑，其
  `residual_delivered_outside_authorized_max_rad` 读取会退化为 0（键已改名），
  因此 EXP-008 工具只允许 `recompute-screen` / `aggregate` 模式复核归档，不再用于新采样；
  EXP-008 归档产物本身不受影响。

### 12.3 执行结果记录（2026-11-18，已收口）

- 正式运行：`20261118-1910_EXP-20261118-009_formal`（3 并行进程，900 episodes，零重跑）；
  汇总：`20261118-1956_EXP-20261118-009_aggregate`；报告：该目录 `report.md`。
- **命中分支：§9 `too_noisy`**。9 项硬门槛 8 通过，仅 `6_floor_below_meig` 失败：
  `zero_a` vs `zero_b` 独立重复在 seed 64102 上 Hit@15 差 **+0.120**（≥ MEIG 0.05），
  三 seed 分别 −0.050 / +0.120 / −0.010；mean error 地板 0.0142 m < 0.020 m 勉强通过，
  但 pooled 半宽 0.0199 m 已贴门槛。`protocol_invalid=false`。
- 正对照检出：3/3 seed 方向一致（`+x`），pooled 位移 `Δx = +0.3561 m`（CI [0.3220, 0.3893]），
  `Δerror = +0.2065 m`，`ΔHit@15 = −44.3 pp`；300 对 release 状态差严格为 `0.0` → 配对推断合法，
  `pairing_invalid` 未触发。评测器**能**看见已确认的大效应，这条是 `Verified`。
- checkpoint 排序 `zero_b → zero_a → positive_late`，两次重算一致（门 7 通过）。
- 仪器变更后果实测：三条件 commanded residual 全为 `0.0`；改名后的控制路径诊断量在零 residual 臂上
  仍达 `0.1076 / 0.1110 rad` → 证明其不能作泄漏判据，旧解释已停用。
- 偏差：smoke 实际 60 ep 对合同 20（两次采样后记账崩溃，目录保留），总仿真 960 ep 对 920；
  §5 第三行同 seed 位级确定性对照**未执行**（920 预算内无额度，列为未测，不声称位级复现）。
- §8 可选加项未选，因此**配对口径在近似策略之间的灵敏度未测**，这是下一步修订的关键未知项。
- 按 §12 批准范围，执行到此停止：未训练 PPO，未触碰 held-out seed `65001–65003`，
  未修改 `PROJECT_STATUS.md` 的 gate 状态（建议的受限证据追加见报告 §10，待用户确认）。

### 12.4 用户裁定与记录修正（2026-11-18，0 集重算，不改科学结论）

- 用户裁定：**接受 `too_noisy`；不补 128 ep/seed；选择"同 seed、同 episode 流"的配对评测路线；
  MEIG 保持 Hit@15 +5 pp、mean error −0.020 m，不放宽门槛。** 修订合同为
  `EXP-20261118-009-R1-paired-checkpoint-selection.md`（`Draft`，未采样）。
- 修正 1（样本量算术，原报告 §6.1/§10 选项 1 的 "100 → 128 ep/seed" **不成立**）：
  两个独立比例的差要把 95 % CI 半宽压到 5 pp，在 p≈0.48 时需 `n = 1.96²·2·p(1−p)/0.05² ≈ 768`
  **每臂**，3 seed 下即 **256 ep/seed/臂**（两臂 1 536 集）。128/seed = 384/臂 的半宽仍是 7.1 pp。
  n=300 时公式给 0.0800，与实测 bootstrap 半宽 0.0800 吻合 → 公式适用，口头估算不适用。
  该算术现由 `metrics.json.noise_floor_planning` 确定性产出，后续 Agent 不得再按 128 补样。
- 修正 2（字段语义）：`positive_vs_zero_pairing.max_landing_delta=0.0` 与 `outcome_mismatches=0`
  是 `audit_pairing(compare_outcome=False)` 的**初始默认值**，不是"落点一致"的测量结果。
  工具新增 `annotate_pairing()` 把它们显式置 `null` 并写 `outcome_comparison_skipped=true`；
  配对口径可主张的只有 `max_release_delta`（三项严格 0.0，300 对）与
  `positive_vs_zero_paired` 中真正计算的落点差（`Δx=+0.3561 m`）。
- 修正 3（执行偏差保留）：smoke 实际 60 ep（合同 20）、同 seed 10-ep 位级确定性检查未执行，
  均为**真实执行偏差**，本合同不写成"完全无偏差执行"；两者不影响 900 集正式负结论的方向，
  位级确定性检查改为 R1 的正式内容（§5 对照组 `zero_c` + §8 第 3 步）。
- 载体：`.../evaluator_calibration/20261118-2203_EXP-20261118-009_aggregate_recomputed/`
  （0 episodes 确定性重算；除 `per_seed[*].positive_vs_zero_pairing`、`pairing`、`noise_floor_planning`
  外与 `20261118-1956` 逐字段相等；`hard_gates` 与 `decision` 完全相等）。
  旧目录与其 `report.md` 保留，旧报告顶部只加勘误横幅，未删除任何内容。

## 13. 与后续路线的衔接（待用户决定，不属本合同）

EXP-008 之后用户提出的“在 PPO 前增加低幅度/符号标定，找出能产生可测修正但不会把落点推飞的
residual 范围”，在现行计划的 EXP-009/010/011 中**没有归属合同**：EXP-009 只校准评测器，
EXP-010 只测 PPO 可学习性，EXP-011 只是正式训练合同草案。按 AGENTS.md §4，
一个合同只回答一个问题，研究问题与评测协议改动不得混装。建议为标定问题新建
`EXP-20261118-012`（幅度/符号扫描 + 精度响应曲线），置于 EXP-009 之后、EXP-010 之前。
是否新建、编号与顺序由用户决定；本合同不声称已覆盖该问题。
补充（2026-11-18）：`EXP-20261118-009-R1` 只回答"配对口径能否识别近零差异"这一测量学问题，
**同样不覆盖低幅值/符号标定**；该问题在 EXP-009 / R1 / EXP-010 / EXP-011 中仍无归属合同。
