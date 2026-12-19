# 实验合同 EXP-20261118-009-R2（v2）：离线重构开发期策略组合选择器（0 episodes）

```yaml
contract_id: EXP-20261118-009-R2
version: v2
title: 连续全-episode 排序分数能否在既有原始数据上选出值得进入正式评测的少数策略（开发期策略组合选择器）
status: Approved
created: 2026-11-19
approved: 2026-11-19
amended: 2026-11-19  # v1 -> v2：按用户裁定把结论上限从 coarse prioritizer 升级为 development-time policy ensemble selector
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
budget_episodes: 0
budget_wall_clock_min: 20
conclusion_ceiling: >
  development-time policy ensemble selector —— 只用于从一批候选策略中选出值得进入正式评测的少数策略；
  不是科学验收指标；不得宣称能分辨 MEIG 量级的近似 checkpoint；不得单独授权正式 PPO。
supersedes_scope: EXP-20261118-009-R1 判读之后的方法学后续（不替代其 protocol_invalid，也不替代 EXP-009 的 too_noisy）
```

## 0. v1 → v2 变更记录（透明化，不改已批准的历史结论）

| 项 | v1 | v2（用户 2026-11-19 追加裁定） |
|---|---|---|
| 结论上限 | `coarse checkpoint prioritizer`（只淘汰明显退化） | **`development-time policy ensemble selector`（选出值得进入正式评测的少数策略）** |
| 真实策略对 | 无 | **新增 `selector` vs `zero`**（EXP-20261116-006 r4，唯一可用的真实策略对；旧物理层） |
| 门槛 | 门 1–10 | 门 1–10 ＋ **门 11–15**（`near_zero_gap`、`clear_degradation_gap`、`ensemble_screening_accuracy ≥ 0.95`、`top3_recall ≥ 0.90`、`优于独立口径`） |
| 通过定义 | 门 1–10 全过 | **真零不过筛 ∧ 真退化不漏 ∧ 明显优于独立口径 ∧ 跨 seed 稳定 ∧ 层 A/B 仅作诊断**（§7.3） |

**分层与真实策略对的张力（起草时如实暴露，不掩盖）**：裁定 4 说"层 A/B 只作跨版本诊断，不承载任何硬门槛"；
追加裁定要求用真实策略对（`selector` vs `zero`）验证组合选择能力，而该对只存在于层 A（旧物理）。
v2 的处置：**门 11–15 是硬门槛，但必须在每一个可用面板上分别成立**（层 C 当前物理面板 ∧ 层 B 面板 ∧ 层 A 真实策略对面板），
任何面板不达标即不通过；层 A/B **不得替代**层 C，只在层 C 已达标的前提下作为追加必要条件。
这样既不允许跨层混判，也不允许只用固定探针面板冒充"能选真实策略"。

## 1. 研究问题

> 只用已归档的逐 episode 原始结果（0 新集），能否冻结一个**连续的全-episode 分数**，
> 使它成为**开发期策略组合选择器**：对同一/近似策略不误选（真零不过筛）、
> 对真实退化不漏选、在包含真实策略对的多策略面板上组合筛选正确率 ≥ 95 %、
> 前三召回率 ≥ 90 %、明显优于现有独立口径 Hit@15、且跨 seed 稳定？

本合同只回答**统计量能否承担组合选择**，不回答任何策略的物理优劣，不回答 MEIG 尺度的检出能力（§3）。

## 2. 假设与机制

- 假设：EXP-009 的地板来自二值指示函数（p≈0.47 时 sd≈0.50）与幸存落点子集的选择效应；
  逐集连续 + 分母固定为全部完整 episode 后，每集方差下降，
  使"同策略/近似策略不被分开、真实策略差异被分开"在同一 n 上同时成立。
- 预期机制：连续核使用 15 cm 边界内外的幅度信息；非法/未落台计 0 消除幸存者低方差假象；
  配对（同流）比较进一步扣除逐集共同噪声。
- 能推翻该假设的结果（任一即否证"可当组合选择器"）：
  1. 真零/近似策略对的 `|ΔS|` 超过 `near_zero_gap = 0.01`，或在置换真零上假阳率 Wilson 上界 > 0.075；
  2. 真实退化（冻结指标 ΔHit@15 ≥ MEIG，或违反安全门）的 `|ΔS|` 不足 `clear_degradation_gap = 0.05`，或被漏选；
  3. `ensemble_screening_accuracy < 0.95` 或 `top3_recall < 0.90`（任一面板）；
  4. 与独立口径 Hit@15 在同一面板、同一 n 上**没有明显优势**；
  5. leave-one-seed-out 翻转第一名单或 Kendall τ < 0.90；
  6. 门 6/13 只在 `bootstrap_extrapolation` 档（n ≥ 150/seed）成立。

## 3. 结论边界

- 能回答：候选分数在三个既有面板上的确定性、真零可控性、真实策略对上的组合筛选正确率与前三召回、
  相对独立口径的优势幅度、跨 seed 稳定性、以及成本（所需 n）曲线。
- 不能回答：
  1. **MEIG 尺度（+5 pp / 0.020 m）差异的可检出性** —— 三层面板里都不存在 MEIG 尺度的臂对，未测；
  2. 任何 PPO checkpoint 的相对好坏、residual PPO 可学习性、G1 是否恢复；
  3. **当前物理哈希下的真实学习策略对** —— 层 C 只有固定探针，真实策略对只在层 A（旧物理），
     故"能在当前物理上选真实策略"本合同**未测**，只能记为跨物理外推；
  4. 边界削薄型 +5 pp（15 cm 邻域内移动）上的敏感性（门 7 显式处置）。
- 适用范围：固定中心目标 `[2.47, 0.0]`；physical-grasp 场景；§4 三个哈希层；
  结论标签上限 **`Supported`**（`Verified` 需要后续合同的独立新数据）。
- **结论上限（用户 2026-11-19 追加裁定）**：即使 R2 全部硬门槛通过，候选也只能称
  `development-time policy ensemble selector`，用途是**从一批候选中选出值得进入正式评测的少数策略**；
  仍不得宣称能排列 MEIG 量级的近似 checkpoint，仍不得单独授权正式 PPO。

## 4. 冻结 baseline

- baseline ID：`physical-grasp-v1-exp006-r4`（不改 baseline）。
- 代码状态：**`git_available=false`**；关键文件以 SHA256 记录于 manifest（含本合同 .md）。
- 物理哈希分层（已实测核对，禁止跨层混判；层 A/B 不得替代层 C）：

| 层 | 归档 | `drop_serve.py` | `drop_serve_cfg.py` | `base_env.py` | 场景 XML | 角色 |
|---|---|---|---|---|---|---|
| **C** | EXP-009 formal + EXP-009-R1 formal | `3b0a1b96…`（当前） | `eb24371a…` | `3b23735b…` | `580d6cb4…` | **硬门槛主层**（固定探针面板） |
| B | EXP-008 screen + confirmation | `d190cced…` | `eb24371a…` | `3b23735b…` | `580d6cb4…` | 多策略面板（14 条固定残差策略）＋门 11–15 必要条件之一 |
| A | EXP-006 r4 validation | `9037123b…` | `edf084bf…` | `3b23735b…` | `580d6cb4…` | **真实策略对面板**（`zero` vs `selector`）＋门 11–15 必要条件之一 |

- 场景 XML `580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3`（三层一致）；
  reference `center_reference_natural_arm_swingy_n00358_hitx_n00545.json`
  `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246`。
- 层 C 控制配置（只读复用）：`residual_scale=0.015 rad`、`clip_residual=1.0`、`residual_gating=True`、
  `residual_phase_window=None`（`full_gate`）、`swing_speed_ff_gain=-2.0`、`release_speed_ff_gain=0.0`、`num_envs=1`、50 Hz。
- 评测不变量（逐条断言）：MEIG 固定（Hit@15 +5.0 pp、mean error −0.020 m）；
  安全门从 `screen_center_residual_timing.SAFETY` **import** 复用（Contact ≥0.95 / Legal ≥0.90 / Net ≤0.05），工具内禁止重述阈值；
  所有比率分母 = **全部完整 episode**；重复零臂只作完整性检查。

## 5. 变量设计

### 5.1 面板（policy panel）定义

**面板 = 同一物理层内一组策略，每个策略有自己的逐 episode 记录；面板内两两比较构成本合同的组合选择任务。**

| 面板 | 层 | 成员（策略） | 唯一 episode | 真值来源 |
|---|---|---|---:|---|
| **P-C** | C | `zero_a`、`zero_b`、`positive_late`、`near_a`、`near_b`（R1 的 `zero_a`/`zero_c` 为完整性副本，不入面板） | 1 500 | 冻结 Hit@15 / mean error / SAFETY |
| **P-B** | B | EXP-008 14 条 ×2 seed（`zero_a`、`zero_b` + 12 条 `j*_m*/p*__*_gate` 固定残差策略）＋seed64003 确认桶 | 1 280 | 同上 |
| **P-A** | A | **`zero` vs `selector`（真实策略对）**，seed 61006/61007/61008 | 1 200 | 同上（EXP-006 已给 +7.17 pp / −0.0220 m） |

- 层 C 记账（v1 已定，不变）：**21 个存储桶、15 个唯一条件×seed 桶；2 100 条存储记录、1 500 条唯一策略轨迹**；
  重复的 6 桶 / 600 条（R1 `zero_a`、R1 `zero_c`）**只能用于完整性验证**，禁止计入任何样本量、方差、CI、功效、假阳率或面板统计。
- **同流/独立流判定（数据驱动）**：同 seed 下两桶逐 episode 的 `release_position`/`release_velocity`
  在 `PAIR_ATOL=1e-10` 内逐字段相等 → 同流 → **必须用逐 episode 配对差**；否则独立流 → 独立两样本口径。
  工具必须输出同流矩阵。`zero_a` vs `zero_b` 是独立流，仅用于真零诊断与"同策略不被分开"检查。

### 5.2 干预组（唯一的"干预"＝统计量定义；恰好 3 个候选，预先固定，禁止事后增删/调带宽）

- **C1 `soft_hit_w005`**：`s_i = g_i / (1 + exp((e_i − 0.15)/0.05))`
- **C2 `soft_hit_w010`**：同上，带宽 `0.10 m`
- **C3 `winsor_err`**：`s_i = 1 − min(e_i, 0.50)/0.50`
- `e_i` = 落点误差（米）；`g_i = 1` 当且仅当 `landed=True ∧ legal_serve=True`；否则 `s_i = 0`（C3 记为 cap）。
  `landed` 与 `landing_error` 不一致（半记录）→ 协议错误（门 9）。
- **选择规则（部署语义，所有面板与门 11–15 共用）**：
  1. 先 `SAFETY` → `safe=False` 者标 `excluded_by_safety`，永不进入被选集合；
  2. 其余按 `S` 降序；**同分即并列，不做任何决胜**（用户裁定 1）；输出时并列成员按名称字典序，仅为可读性；
  3. **死区**：`|ΔS| ≤ 0.01` 视为"分数不可分辨"，不得据此作出选择（不得判优、不得进入 top-k 差异）；
  4. 判定"选出 i 优于 j"还需该差在所选口径（同流=配对 95 % CI；独立流=Welch 95 % CI）下排除 0；
  5. 组合选择输出 = 安全 ∧ 分数降序的前 `k`（`k = 3`，`top3_recall` 用）。

### 5.3 对照组

| 用途 | 对象 | 性质 |
|---|---|---|
| 真零/近似策略 | P-C `zero_a` vs `zero_b`；`zero_a` vs 其副本 | 同策略；pooled 0.470 vs 0.490（2 pp 为偶然，禁止固化进真零构造） |
| 真实退化（固定探针） | P-C `positive_late`、P-B `j2_m100__late_gate` 等 | 冻结指标判为劣化 |
| **真实策略对** | **P-A `selector` vs `zero`** | 冻结指标 +7.17 pp / −0.0220 m（`selector` 更优） |
| 亚 MEIG 近零臂 | P-C `near_a`、`near_b` | 冻结指标不可判；`near_b` 违反安全门 |
| ** incumbent 独立口径** | 同一面板上用原始 Hit@15 + 独立两样本 95 % CI 的同一选择规则 | 门 14 的对照，必须并列报告 |

### 5.4 保持不变

全部输入为既有 `episodes.json`，**0 次仿真**；目标、物理、reference、噪声、episode 索引流、分母、MEIG、
安全阈值、bootstrap 基（`8000 + 10 + dev_seed`、pooled `8900`）、主指标重采样 10 000、
死区 0.01、退化阈 0.05、准确率阈 0.95、召回阈 0.90、k=3；held-out 65001–65003 不得出现在任何输入路径。

## 6. 数据与样本

- 层 C：`.../evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed{64101,64102,64103}/episodes.json`（900 集 / 9 桶）
  ＋ `.../paired_sensitivity/20261118-2307_EXP-20261118-009-R1_formal/seed{64101,64102,64103}/episodes.json`（1 200 集 / 12 桶）；
- 层 B：`.../timing_authority/20261118-1540_EXP-20261118-008_screen/seed{64001,64002}/episodes.partial.json`（1 120 集，14 条件 × 40）
  ＋ `.../20261118-1655_EXP-20261118-008_confirmation_seed64003/seed64003/episodes.json`（160 集）；
- 层 A：`.../frozen_selector_validation/20261116-174517_EXP-20261116-006_independent_validation_r4/aggregate/episodes.json`
  （`zero` 600 ＋ `selector` 600，逐集 `seed` 61006/61007/61008）；
- 正式/held-out：**无**；本合同不产生正式验证资格。
- 每桶 episode 数：声明 = 实际，工具逐桶重数（层 C 21 桶各 100；层 B 每 seed 14 桶各 40；层 A 2 策略 × 3 seed 各 200）；
  缺桶/桶长不符/解析失败 → `protocol_invalid`。
- 未落台/非法发球保留在分母内并计 0；`contact=False` 单独计数只作诊断；NaN/inf 误差 → 协议错误。

## 7. 指标与验收

### 7.1 硬门槛 1–10（沿用 v1，全部只在层 C 唯一桶上判定）

1. `1_inputs_read_only_and_hashed`：输入只来自 §6 白名单；manifest 记录工具/合同/每个 `episodes.json` 的 SHA256；
   `simulated=false`；拒绝覆盖既有目录；逐桶计数 = **21 存储桶 / 15 唯一桶**。
2. `2_bit_identical_ties_exactly`：EXP-009 `zero_a` vs R1 `zero_a` vs R1 `zero_c` 每集分数 Δ 严格 `0.0`（仅完整性检查，不计样本量）。
3. `3_safety_gate_first`：违反 `SAFETY` 者（层 C 为 `near_b`）被 `excluded_by_safety` 且永不出现在名次序列；
   同时记录"若不设安全门它是否会排到安全臂之上"。
4. `4_positive_control_last`：`positive_late` 在每个候选、每个 seed 与 pooled 上都是**单独**最后一名。
5. `5_true_null_permutation_calibration`：每 seed 内**合并** `zero_a`+`zero_b`（200 集零策略总体）后随机重贴标签为两组各 n（无放回、不相交），
   Welch 95 % CI 判"排除 0"；每候选 × n ∈ {10,20,30,50,100} × 每 seed 各 **2 000 次**；
   3 seed 合并（6 000 次）假阳率的 **Wilson 95 % 上界 ≤ 0.075**（名义 α = 0.05，不放宽 0.10，不硬卡实测 0.05）。
   **禁止**分别从两臂各自重采样。
6. `6_power_at_operating_n`：同流大效果对 `zero_a` vs `positive_late` 按 episode 索引配对，n = **30/seed**（合并 90 对）时
   "方向正确且配对 95 % CI 排除 0" ≥ **0.95** 且 3 seed 各自达标；
   `n ∈ {10,20,30,50,100}` 为**实测**（可进门），`n ∈ {150,300}` 标 **`bootstrap_extrapolation`**（只报告，不进门）；
   并列输出 Hit@15 同网格曲线与 `n_ratio`。
7. `7_no_contradiction_with_frozen_metric`：decidable 集（`|ΔHit@15| ≥ 5 pp` 或 `|Δmean error| ≥ 0.020 m` 且双方安全）
   方向必须与 Hit@15 一致，**0 矛盾**；其余记 `undecidable_by_frozen_metric`，不得用于宣称检出能力；
   并记录显式限制：连续核对"边界削薄型 +5 pp"响应 ≈ 0，**永不替代 MEIG 科学判定**。
8. `8_rank_stability`：LOSO（3 折）第一名单完全一致；折间 Kendall τ ≥ **0.90**；逐 seed decidable 方向一致 ≥ 2/3。
9. `9_denominator_and_schema_honesty`：重算 Hit@15 与归档存储值差 < 1e-12；三候选在 1 500 条唯一轨迹上全有定义；
   半记录 = 0；所有比例带分母；**任何统计量若含重复桶记录即本门失败**。
10. `10_manifest_complete`：合同 ID、命令、`git_available=false`、≥ 8 个输入 SHA256、候选公式、钉住网格与随机基、
    21/15/1 500 记账、同流矩阵、面板成员表、死区与阈值常量。

### 7.2 硬门槛 11–15（v2 新增：组合选择能力；**每个面板分别判定，全部面板都要过**）

真值（ground truth）在面板内用**冻结指标 + MEIG 死区**定义，与候选分数无关：
`i BETTER j` 若 `Hit@15_i − Hit@15_j ≥ 5 pp` 或（`|ΔHit@15| < 5 pp` 且 `mean_error_j − mean_error_i ≥ 0.020 m`）；
`EQUIVALENT` 若两者都不满足；任一方违反 `SAFETY` → 该方为 `UNSAFE`（真值上必须不被选）。

11. `11_near_zero_gap`（真零不过筛）：对每个面板中真值为 `EQUIVALENT` 的臂对与同策略臂对，
    **`|ΔS| ≤ 0.01`**（在全 n 与在 n = 30/seed 的重抽样 95 分位上都成立），且选择规则**不得**判出优劣
    （死区 + CI 双条件）；任何一次违反即本门失败。
12. `12_clear_degradation_gap`（真退化不漏）：对每个面板中真值 `i BETTER j` 且 `j` 属真实退化
    （`ΔHit@15 ≥ 5 pp`，或 `j` 违反安全门）的臂对，必须同时满足
    **`|ΔS| ≥ 0.05`**、符号正确、`j` 被正确判劣（或 `j` 被安全门排除）、且 `j ∉ top3`。
    层 P-A 的 `selector` vs `zero` 与层 P-B 的 `j2_m100__late_gate` 系是本门的必查对象。
13. `13_ensemble_screening_accuracy`：面板内全部有序臂对上，
    候选在 **n = 30/seed**（层 B 用其桶长上限，层 A 用 200/seed 中的 30）重抽样 **2 000 次**下的
    决策（选 i / 选 j / 不判定）与真值（BETTER / BETTER 反 / EQUIVALENT）一致的比率
    （对 `UNSAFE` 者按"必须不选"计分），**≥ 0.95**，每个面板都要达标；3 seed 的 LOSO 也各自达标。
14. `14_beats_independent_incumbent`：同一面板、同一 n、同一重抽样网格上，用**原始独立口径 Hit@15 + 独立两样本 95 % CI**
    跑同一选择规则作为 incumbent；候选必须**严格优于** incumbent：
    `screening_accuracy_candidate > accuracy_incumbent` **且** `top3_recall_candidate ≥ top3_recall_incumbent`
    **且**（门 5 口径下）真零假阳率 Wilson 上界不高于 incumbent；三条缺一即失败，差值与样本量必须写出。
15. `15_top3_recall`：每个面板按真值排出前 3（`k = 3`，安全且 Hit@15 最高；并列按 §5.2 规则 3 处理），
    候选在 n = 30/seed 的 2 000 次重抽样中，命中真前 3 的召回率
    `|GT_top3 ∩ Sel_top3| / |GT_top3|` 的均值 **≥ 0.90**，每个面板都要达标（层 C 只有 5 个成员，
    故 P-C 的召回门槛与 P-B（14 成员）同时判定，不得只报 P-C）。

### 7.3 "R2 通过"的定义（用户裁定，逐条对应门槛）

**R2 通过 ⇔ 门 1–10 全过 ∧ 门 11–15 在全部三个面板上全过**，其中：

- **真零不过筛** = 门 5 ∧ 门 11；
- **真退化不漏** = 门 12 ∧ 门 4；
- **明显优于独立口径** = 门 14；
- **跨 seed 稳定** = 门 8 ∧ 门 13 的 LOSO 子判据；
- **层 A/B 仅作诊断** = 层 A/B 不得替代层 C 的门 1–10；门 11–15 是**追加必要条件**而非替代，
  且 P-A 结果必须标注 `cross_physics_real_policy_pair`。

### 7.4 主要指标与辅助诊断

- 主要：每候选 × 每面板 × 每 n 的 `screening_accuracy`、`top3_recall`、`|ΔS|` 分布、假阳率 Wilson 上界、
  incumbent 同网格值、`n_ratio`。
- 辅助（不进门）：每集方差/CV、与 `p90_error`/`legal_serve_rate`/`net_contact_rate` 的秩相关；
  候选间的选择分歧矩阵；`near_a`/`near_b` 方向异质性复述；层 C 重复桶完整性差值。

### 7.5 覆盖检查

6 个输入归档全部存在且逐桶计数与声明一致（层 C 21/15/2 100/1 500；层 B 1 280；层 A 1 200）；
出现 held-out seed、桶长不符、白名单外文件、或任何面板成员数 < 2 → `protocol_invalid`。

## 8. 执行阶段与预算

1. 静态检查/单元测试（0 episodes）：候选公式、非法/未落台计 0、位级打平、安全优先淘汰、同流判定与配对抽样、
   死区与 `|ΔS|` 阈值语义、置换真零的两组不相交与期望 0、Wilson 上界公式、
   **真值标签由冻结指标独立构造（不得由候选分数决定）**、`ensemble_screening_accuracy`/`top3_recall` 合成用例、
   incumbent 同网格可比性、外推档不 gating、LOSO/τ、held-out 拒绝、半记录拒绝、跨层不混判、重复桶不入统计。
   既有 `tests/test_paired_checkpoint_sensitivity.py`、`tests/test_center_evaluator_calibration.py`、
   `tests/test_residual_log_semantics.py`、EXP-008 回归必须全绿。
2. Smoke：只读层 C seed 64101，验证门 1/2/9 接线、面板构造、真值标签、同流矩阵。
3. Quick screen：三面板全量，每格试验 200 次，预览门 4–8、11–15。
4. 正式离线评测：三面板全量，门 5 每格 2 000 次、门 13–15 每格 2 000 次，落盘 `manifest.json`、`scores.json`、
   `metrics.json`、`run.log`、`report.md`。
- 上限：**墙钟 20 分钟，0 episodes**。超时交付已有结果与未完成原因。
- 提前停止：单测失败、解析/哈希异常、smoke 未过、NaN/inf、门 2/9 失败、held-out 进入输入。

## 9. 判读分支

**自上而下先命中先定；分支名写入 `metrics.json.decision.branch`；工具不得输出未预注册的分支字符串。**

1. **`protocol_invalid`**（门 1/2/9 任一失败）：输入或工具不完整，结果不沿用；修订后重跑（仍 0 episodes）。
2. **`no_candidate_qualifies`**（门 5/7/8/11/12/13/14/15 中存在对**所有候选**都失败者；
   门 6 对所有候选失败且**不**满足分支 4 的外推条件时同样落入本分支）：
   连续分数不能给出可用的组合选择 → 按用户裁定停止 residual PPO 路线，
   转显式释放状态反馈 / MPC（新合同，需批准），不再消耗 PPO 预算。
3. **`cross_version_only`**（层 C 门 1–10 达标但门 11–15 在 P-C 上不达标，而 P-B/P-A 达标）：
   说明候选只在旧物理面板上可选中策略 → 不冻结候选，标 `Inferred`，
   交回用户：是否批准**在当前物理下新增一个小规模真实策略面板**（需新采样与批准）。
4. **`candidate_needs_larger_n`**（门 1–5、7–15 通过，门 6 在工作档位 n 未达到 0.95，
   但只在 `bootstrap_extrapolation` 档达到 0.95）：
   省样不足，训练循环成本不可接受 → 停止并交回用户，与分支 2 同等处置。
5. **`ensemble_selector_qualifies`**（§7.3 全部满足）：
   冻结唯一候选（`n_ratio` 最小者；平局按 C1→C2→C3），交付
   (a) **两级评测协议 `Draft`**：训练中用固定小开发集 + 该分数做**策略组合选择**；
       训练末用完整多 seed 的 Hit@15 / mean error / P90 / Legal / Net 做科学验收（MEIG 不变）；
       held-out 65001–65003 只用于最后一次正式验收；
   (b) **`R3` 状态条件残差合同 `Draft`**（预注册最小可检测效应，**不使用固定探针**）。
   本合同不启动 PPO、不采样、不使用 held-out；R3 仅 Draft，执行需用户批准。

## 10. 允许和禁止

### 允许

- 新建/修改：`scripts/mujoco_rl/offline_evaluator_refit.py`、`tests/test_offline_evaluator_refit.py`；
  只 import 复用 `calibrate_center_evaluator.py`、`screen_center_residual_timing.py`、`paired_checkpoint_sensitivity.py`，**不修改它们**；
  `PROJECT_STATUS.md` 只按 §13 的措辞范围更新。
- 运行：单测；`--mode smoke|screen|formal`（均 0 episodes，只读盘）；对既有原始结果的确定性复算。
- 产物：`artifacts/drop_serve/ppo_center/evaluator_refit/<run_id>/`（拒绝覆盖）。

### 禁止

- 不新增仿真、不调用 MuJoCo/Isaac、不训练、不加载 PPO policy、不做 checkpoint 选择；
- 不放宽 MEIG、不改分母、不改安全阈值、不把连续分数写成验收指标；
- 不覆盖任何既有归档/reference bank/旧 JSON/旧报告；
- 不新增候选、不调带宽 `w`/cap/死区 0.01/退化阈 0.05/准确率 0.95/召回 0.90/k=3，不事后加权或事后挑选；
- 不用层 A/B **替代**层 C 的门 1–10；不让 `n=150/300` 外推档承载硬门槛；不让重复的 600 条记录进入任何统计；
- 不用"同分决胜"；不得用候选分数自身定义真值标签；
- 不使用 held-out 65001–65003；不启动 EXP-010/011/012/013；R3 只可 Draft 不可执行；不启动真机；
- 不因"只是离线复算"而省略 manifest 哈希、逐桶计数与报告模板。

## 11. 交付物

`manifest.json`（含 ≥ 8 输入哈希、面板成员表、阈值常量、21/15/1 500 记账、同流矩阵）；
`scores.json`（每面板每策略每 episode 的 3 个候选值 + 旗标 + 唯一性标记 + 分母）；
`metrics.json`（门 1–15、每面板 `screening_accuracy`/`top3_recall`/`|ΔS|`/假阳 Wilson 上界、incumbent 并列值、
`n_ratio`、`decision.branch`、外推标记）；`run.log`；`report.md`（`RUN_REPORT_TEMPLATE.md` 格式，含偏差表、
门 7 边界削薄限制单列、P-A 跨物理标注、已测/未测）；分支 5 时另交两级协议 `Draft` 与 R3 `Draft`。

## 12. 批准记录

- 2026-11-19 第一次裁定（R2 立项，0-episode 离线重构；连续全-episode 分数；Hit@15/mean error/P90/Legal/Net
  仍为最终科学验收，MEIG 不变；用现有 EXP-008/009/R1 数据验证零策略打平、`positive_late` 排最后、
  `near_b` 先被安全门淘汰、逐 seed 与 LOSO 不翻转；若无法稳定排序则停止 residual PPO 路线转显式释放状态反馈 / MPC）。
  原文见 v1 §12 与本文件 §0。
- 2026-11-19 第二次裁定（批准执行＋四项修订：接受 C1/C2/C3 与带宽、删除同分决胜改并列；
  工作档位 n=30/seed，n≤100 实测、150/300 标 bootstrap 外推且不进门；名义 α=0.05 且门改为
  "2 000 次试验假阳率 Wilson 95 % 上界 ≤ 0.075"；层 A/B 仅跨版本诊断、不需物理等价合同。
  执行前必修四点：层 C 2 100 条存储记录只有 1 500 条唯一策略轨迹、重复零臂只作完整性验证；
  覆盖写 21 存储桶 / 15 唯一条件×seed 桶；同流比较用逐 episode 配对差、`zero_a`/`zero_b` 仅独立流诊断；
  门 5 每 seed 合并后随机重贴标签构造真零。结论上限 `coarse checkpoint prioritizer`。
  批准范围仅限 R2 离线执行，不含仿真、PPO 或 held-out。）
- 2026-11-19 第三次裁定（优先级与措辞）：
  > 状态页不要写"配对窄 CI 路线退役"，只写"当前固定探针在 n=100/seed 条件下没有达到预注册灵敏度"。
  > `near_b` 的 17 次触网要重新按事件链逐集核查，确认是真实物理退化还是混沌路径差异。
  > R2 不启动 PPO 或 held-out，先过门 5/6/8 再做两级协议 Draft；
  > R3（状态条件残差，带预注册最小可检测效应、不用固定探针）只有在 R2 通过后才能 Draft，并要你批准。
  > EXP-011/012/013 只作为历史候选池或架构前置诊断，不直接批准训练。
  > 优先级：R2 离线 → near_b 事件链复核 → R3 Draft。
- 2026-11-19 第四次裁定（v1 → v2 升级，本合同）：
  > 立即调整任务优先级：先升级 R2 合同和测试，不要先做状态页或记忆修正。不要先给 R2 窄门结论，
  > 因为 `coarse prioritizer` 只能淘汰明显退化策略，无法支持后续 checkpoint 选择。
  > 把 R2 从 `coarse checkpoint prioritizer` 升级为 **`development-time policy ensemble selector`**：
  > 目标不是精确分辨 MEIG 量级差异，而是选出值得进入正式评测的少数策略。
  > 加一个真实策略对（`selector` vs `zero`），并预注册阈值：
  > `near_zero_gap`：|ΔS| ≤ 0.01（同一策略/近似策略）；
  > `clear_degradation_gap`：|ΔS| ≥ 0.05（真实退化）；
  > `ensemble_screening_accuracy` ≥ 95 %；`top3_recall` ≥ 90 %。
  > R2 通过的条件是：真零不过筛、真退化不漏、明显优于独立口径、跨 seed 稳定，且层 A/B 仅作诊断。
- 批准范围：**仅本合同 v2 的离线执行**（0 episodes / 20 分钟）＋ 状态页措辞修正（§13）。
  **不含**：新采样、held-out seed、PPO 训练或 checkpoint 选择、两级协议实施、R3 执行、
  EXP-010/011/012/013、reference bank 覆盖、真机、MEIG 修改。
  （`near_b` 事件链逐集复核是对既有原始数据的只读核查，属第三次裁定指定的后续项，不在本合同产物范围内，单独交付。）
- 2026-11-19 执行前协议自纠（正式运行落盘前完成，不改变任何阈值、门槛或结论上限）：
  v2 §9 原分支 2 把门 6 列入"对所有候选失败即停止"，而分支 4 的前提恰是"门 6 是唯一未通过的门"，
  在"先命中先定"规则下分支 4 永不可达。现把门 6 从分支 2 的判据中移出，
  明确：门 6 在工作档位失败但在 `bootstrap_extrapolation` 档达到 0.95 → 分支 4；
  门 6 在两种档位都失败 → 分支 2。判据、阈值与预算不变，属文字自洽性修正。

## 13. 状态页措辞范围

- 不写"配对窄 CI 路线退役"之类的决策性表述；只写
  **当前固定探针在 n=100/seed 条件下没有达到预注册灵敏度**；
- R1 主问题保持 `Hypothesis`；G1 `In progress`；正式 PPO `NO-GO`（直到 R2 之后由用户裁定）；
- 未执行的 R2 结论、两级协议、R3 一律不得预写为已成立。
