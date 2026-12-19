# R2 screen 收口治理审计（WP0-A）

```yaml
document_type: governance_closeout_audit
work_package: WP0-A（EXPLICIT_FEEDBACK_MPC_ROADMAP.md §4.2 WP0-A）
audit_owner: primary_agent（协调/治理）
created: 2026-11-19
subject_contract: EXP-20261118-009-R2（v2，offline evaluator refit）
subject_run: artifacts/drop_serve/ppo_center/evaluator_refit/SCREEN_dev_offline_evaluator_refit_v2/
new_simulator_episodes: 0
evidence_grade: 原始 manifest / metrics / scores + 合同文本 + §12 批准记录；未使用任何摘要替代原件
conclusion_ceiling_for_subject: Supported exploratory diagnostic
ppo_status_after_this_audit: NO-GO（不变）
g1_status: In progress（不变）
```

> 本文件是 R2 screen 的**状态权威指针**。`EXP-20261118-009-R2-offline-evaluator-refit.md` 的文本
> **保持原样不编辑**（理由见 §6）；任何"该合同处于什么状态、结论上限是什么"的判断以本文件为准。

---

## 1. 结论

1. **`status: Approved` 不是错误标记。** 合同 §12 记录了 2026-11-19 四次裁定，第四次（v1→v2 升级）
   明确批准"仅本合同 v2 的离线执行（0 episodes / 20 分钟）＋状态页措辞修正"。
   screen 运行的 manifest 记录 `episodes_simulated=0`、`simulated=false`、`mode=screen`、
   `budget.episodes=0`，与批准范围一致。路线图 §4.2 中"核对 R2-v2 合同是否错误标记为 Approved"
   这一怀疑项，**核验结果为否**。
2. **但 v2 的门槛构造相对批准范围存在四处实质性扩张/改写，其中两处直接决定了 screen 的失败单元格**
   （§3 表 E1–E5，逐项带原件证据）。
3. **这些扩张没有改变分支结论。** 即使按用户裁定的宽松读法（层 A/B 仅诊断、门 11–15 只在层 C 判定），
   三个候选在 P-C 上仍失败门 11/12/13/14，且层 C 自身门 5/8 对所有候选失败
   （§4 反事实核算）。因此 §9 分支 2 `no_candidate_qualifies` 与"停止 residual PPO 路线"的处置
   **不需要通过重跑或改门槛来重新推导**。
4. **screen 真正留下的科学线索只有一条，且与 MPC 路线一致**：连续全-episode 分数把失效从
   "独立 Hit@15 地板 12 pp" 变成"方向正确但分辨率不足 + 名次不稳定"，
   它**没有**修复 EXP-009 的核心缺陷（把统计上不可区分的臂排出名次）；
   同时 LOSO 排名里 `near_a` 在 2/3 fold 排到 `zero` 之上，与"残差效果依赖释放状态"的既有线索同向。
5. 处置建议：R2 标 `Stopped at screen / Superseded`；产物全部保留、不覆盖、不重跑；
   不生成两级评测协议；不冻结 C1/C2/C3；PPO 保持 `NO-GO`；唯一下一问题切换到
   "决策状态可观测性与显式反馈可行性"（WP1/WP2）。

---

## 2. 实际执行（全部只读，0 episodes）

| 项 | 内容 |
|---|---|
| 读取原件 | `SCREEN_dev_offline_evaluator_refit_v2/{manifest.json,metrics.json,scores.json,run.log}`、`20261119-0113_..._R2_smoke/`、`SCREEN_dev_offline_evaluator_refit/`（v1 screen）、合同全文 §0/§7/§9/§12/§13 |
| 哈希核验命令 | `sha256sum docs/research_agent/contracts/EXP-20261118-009-R2-offline-evaluator-refit.md` |
| 核验结果 | 磁盘当前值 `5d4ede7a3f5cc4c7ad76231b734b17ee52afd48f965a42327fac051b5d282bcf` **等于** screen manifest `result.input_sha256.contract` → 合同在 screen 运行后未被改动，该归档的契约哈希可复核 |
| 复算方式 | 用 `python3 -c` 直接从 `metrics.json` 取 `decision.branch_evidence`、`result.per_candidate_gates`、`result.gate5_detail`、`result.gate6_detail`、`result.gate8_detail`、`panel_gate_cells.{candidates,gate_semantics,incumbent_reference}`；本文件所有数字均出自这些字段，无手工改写 |
| 修改 | 仅新增本文件；未编辑合同、未编辑任何既有归档 |

`run.log` 显示 screen 阶段 trials/cell = 200（合同 §8 阶段 3 的预览档），
正式档（阶段 4，每格 2 000 次）**从未运行**；`metrics.json.decision.frozen_candidate = null`。

---

## 3. 扩张 / 改写清单（相对用户批准范围）

| # | 项 | 用户批准的表述（合同 §12 原件） | v2 实际落地 | 原件证据 | 是否影响本次分支 |
|---|---|---|---|---|---|
| **E1** | 层 A/B 由"仅作诊断"变成硬门槛承载面板 | 裁定 2："层 A/B 仅跨版本诊断、不需物理等价合同"；裁定 4："…且层 A/B 仅作诊断" | §7.2 "每个面板分别判定，全部面板都要过"；§0 起草时自述该张力并选择严格读法 | manifest `panels['P-A'].panel_role = "hard_gate_panel_cross_physics"`、`P-B` 同；metrics `panel_gate_cells.gate_semantics.panel_rule = "a candidate passes a panel gate only if it passes on every available panel"` | **否**（§4：只按层 C 判也失败） |
| **E2** | 真值 `EQUIVALENT` 的定义把"未跨 MEIG"当成"真实等价" | 裁定 1 要求"零策略不被分开、真值由冻结指标独立构造" | §7.2：`EQUIVALENT` = 既不是 `Hit@15` 差 ≥5 pp 也不是 mean error 差 ≥0.020 m —— 即"冻结指标在这个 n 上检不出来"，而不是"两臂真的等价" | metrics `decision_rules.truth_labels` 只说用冻结指标构造；合同 §3"不能回答 1：MEIG 尺度差异的可检出性——三层面板里都不存在 MEIG 尺度的臂对，未测" 与 §7.2 的 EQUIVALENT 集合直接冲突 | **是**：门 11 的不可达性部分来自此定义（见下） |
| **E3** | 两成员面板的 top3 / near-zero 结构冲突 | 裁定 4 要求"加一个真实策略对"以检验组合选择能力 | P-A 只有 `zero` / `selector` 两个成员，却进入 `k=3` 的 top3 与真零判定 | metrics `...P-A.11_near_zero_gap.applicable = false`，`not_applicable_reason = "panel has no EQUIVALENT or same-policy pair to test"` 而 `"pass": true`；`...P-A.12...zero\|selector...loser_not_in_top3.applicable = false, reason "panel has 2 members <= k=3"` | 是：P-A 上门 11 平凡通过、门 12 的"loser ∉ top3"子句**恒空**；即真实策略对唯一可用的"真退化不漏"检验被削弱为只剩 `\|ΔS\| ≥ 0.05` 与符号 |
| **E4** | 批准后单方面改写 §9 决策映射 | 批准范围只含"本合同 v2 的离线执行" | §12 末段"执行前协议自纠"：把门 6 从分支 2 判据移出，重排分支 2/4 优先级。理由成立（原分支 4 在"先命中先定"下永不可达），但这是对预注册判读规则的编辑 | 合同 §12 行 336–340 | **否**：本次门 6 对三候选全 pass（`result.gate6_detail[*]`：measured 档 `decided_correct_rate = 1.0`，`extrapolation_reaches_0.95 = true`），`branch_evidence.gate6_failing_for_all_candidates = false`、`candidates_needing_extrapolated_n = []` → 自纠未参与定标 |
| **E5** | 预览档数值可被误当门判定 | §8 阶段 3 = preview，阶段 4 才是正式档（每格 2 000 次） | screen 实际 200 次/格、门 5 pooled 600 次 | metrics `result.trials_per_permutation_cell` / `trials_per_power_cell = 200`；`gate5_detail[*].n30.pooled_trials = 600` | 否，但**上限**：screen 任何数值都不得写作"门 5 实测假阳率 = x"而不带"preview 档"限定 |

### 3.1 E2 的算术不可达性（本审计的核心可复核结论）

门 11 要求真零/等价臂对 `|ΔS| ≤ 0.01`，且要求在 n=30/seed 重抽样 95 分位上也成立。同一面板、
同一估计器实测（`panel_gate_cells.candidates.C1_soft_hit_w005.panels['P-C'].11_near_zero_gap`）：

| 臂对 | 是否同策略 | 估计器 | 实测 `\|ΔS\|`（全 n） | 该估计器重抽样半宽均值 | 重抽样 `\|ΔS\|` p95 | 门 11 判定 |
|---|---|---|---:|---:|---:|---|
| `zero_a\|zero_b` | 是（真零） | Welch 独立 | 0.0209 | 0.0977 | 0.0832 | 失败 |
| `zero_b\|near_a` | 否（等价） | Welch 独立 | 0.0279 | 0.0985 | 0.0963 | 失败 |
| `zero_a\|near_a` | 否（等价） | 配对 | 0.0488 | 0.0768 | 0.0956 | 失败 |

即：在 n=30/seed（pooled 90）下，估计器自身的噪声水平是门槛值的 **7.7–9.9 倍**。
一个 `|ΔS|` 上限为 0.01 的门槛，在这个样本量上对**任何**无偏估计器都不可满足；
它约束的是蒙特卡洛噪声而非统计量的分辨能力。半宽 ∝ n^(−1/2)，要把半宽压到 0.01
需要 pooled ≈ 80–90×(0.08/0.01)² ≈ **5 000–7 000 条唯一轨迹/面板**，与合同批准的工作档位相差两个数量级。
门 13 同理：`value = 0.8725`，其 95 % CI 为 **[0.70, 0.90]**，**连上界都够不到 0.95 限值**。

**结论**：R2 screen 的 门 11/12/13 失败单元格中，至少这一部分属**预注册门槛与批准样本量的算术不相容**，
不属"连续分数统计量本身无效"的证据。二者必须分开记录，不得互相冒充。

---

## 4. 反事实核算：只按用户裁定（层 C 判门 11–15）会不会改分支

门 11–15 在 P-C 上、对全部三候选的结果（`decision.panel_gates_by_candidate_and_panel`）：

| 候选 | P-C 门 11 | P-C 门 12 | P-C 门 13 | P-C 门 14 | P-C 门 15 |
|---|---|---|---|---|---|
| C1 `soft_hit_w005` | false | false | false（0.8725） | false（0.8725 < incumbent 0.8970） | true |
| C2 `soft_hit_w010` | false | false | false | false | true |
| C3 `winsor_err` | false | false | false | false | true |

层 C 自身门 1–10（`result.per_candidate_gates`，三候选一致）：
门 2/3/4/6/7/9 通过；**门 5 与门 8 对所有候选失败**；门 1/10 在 screen 档为 `null`（未判定，属阶段 4 项）。

- 门 5：`false_positive_rate = 0.0633 / 0.0683 / 0.0633`（C1/C2/C3），
  `wilson_95_upper_bound = 0.0857`（pooled 600 次、38 次拒绝）对限值 0.075 → 失败。
  逐 seed UB 0.1378 / 0.0769 / 0.1019（C1）。
- 门 8：`loso_top_identical = false`（drop64101 → `zero_b`；drop64102/03 → `near_a`），
  Kendall τ = 0.333 / 0.667 / 0.667 对限值 0.90 → 失败。`decidable_pairs = 3`，方向一致 3/3 通过。

因此：去掉层 A/B 的硬门属性后，`no_candidate_qualifies`（分支 2）**仍然成立**。
E1 属治理偏差，不属结论性偏差。这是本审计"不需要重跑 R2"的判据。

---

## 5. 失败单元格归因（区分三件事，禁止互相冒充）

| 归因 | 门 | 性质 | 上限措辞 |
|---|---|---|---|
| **算术不可达** | 11（`\|ΔS\| ≤ 0.01` vs 噪声 0.077–0.099）、13（0.95 限值在 CI 上界之外）、12 的 `decision_ok ≥ 0.95` 子句（P-B 66 对里 26 对 `\|ΔS\| ≥ 0.05` 仍选不出） | 门槛与批准 n 不相容 | "该门槛在 n=30/seed 下不可判定"，**不是** "统计量不能区分" |
| **统计量的真实性质** | 5（Wilson UB 0.0857 > 0.075）、8（τ ≤ 0.67、LOSO 首名漂移） | 与样本档位关系较弱，反映连续分数仍未消除"不可区分臂被排序" | "连续分数未修复 EXP-009 的名次不稳定性"= `Supported`（screen 档） |
| **面板结构性缺陷** | P-A 门 11 恒 `applicable=false`→ 记 pass、门 12 "loser ∉ top3" 恒空、门 15 在 2 成员上退化 | 面板成员数与 k=3 / 真零对不匹配 | 后续任何选择器合同必须规定面板成员数下限与真零对构造方式 |
| **跨物理不可判** | "当前物理下能否选真实学习策略" | 层 C 只有固定探针 + zero，唯一真实策略对在层 A（旧哈希） | 合同 §3 已自述 `未测`；本审计维持 `未测`，**不得**写成"已证不可用"或"已证等价" |

`decision.diagnostic_contradiction_counts = {layer_A: 0, layer_B: 4}`、`diagnostics_layers_clean = false`：
层 B 有 4 次与冻结指标方向矛盾（属诊断层，不承载门 1–10），逐条记录、不升级为结论。

---

## 6. 处置建议（需用户确认；本审计未自行执行）

| 项 | 建议 | 理由 |
|---|---|---|
| R2 合同状态 | 视为 **`Stopped at screen` → 被路线图 WP0-A `Superseded`** | 分支 2 已由原始产物支持；正式档（阶段 4）不应运行，因为它只会把算术假象冻结成停线结论 |
| 是否原地编辑合同 .md | **不编辑** | 合同 SHA256 `5d4ede7a…` 已被 screen manifest `input_sha256.contract` 引用为契约哈希；任何原地编辑会使该归档的门 1/门 10 复核失败。状态由本文件作为权威指针承载。若用户坚持在合同内标状态，则须同时登记 before/after 哈希并声明原归档契约哈希不再可复核 |
| screen 结论上限 | **`Supported exploratory diagnostic`** | 预览档 200 trials/格、层 A/B 跨物理、门 1/10 未判 |
| 两级评测协议 | **不生成** `two_tier_protocol_ready` | §9 分支 5 未触发 |
| C1/C2/C3 | **不冻结**；`frozen_candidate = null` 保持不变 | 无任何门全过 |
| R3（状态条件残差） | 不 Draft 为合同；其研究问题由本路线图的 WP2/WP3 承接 | 路线图 §12 的 PPO 再入条件未满足 |
| PPO | 保持 `NO-GO` | 路线图 §0/§4.4 与状态页一致 |
| 保留产物 | `SCREEN_dev_offline_evaluator_refit/`、`SCREEN_..._v2/`、`20261119-0113_..._smoke/` 全部保留，不覆盖、不删除、不重跑 | AGENTS.md §6"保留旧证据" |

---

## 7. 对 `PROJECT_STATUS.md` 的建议补丁（未应用）

在 §3 末尾（EXP-009-R1 段之后）新增一段，并把 §6 的"唯一下一问题"整体替换：

```
### EXP-009-R2 离线评测器重构（收口记录，2026-11-19，0 episodes）

EXP-20261118-009-R2（v2）在 §8 阶段 3（screen 预览档）停止，判读分支 `no_candidate_qualifies`，
合同状态按 WP0-A 收口为 `Stopped at screen / Superseded`，结论上限 `Supported exploratory diagnostic`。
- 未跑正式档：门 11/12/13 在批准的工作档位 n=30/seed 下算术不可达（P-C 实测 |ΔS| 噪声半宽
  0.077–0.099 对门槛 0.01；门 13 值 0.8725 的 95% CI [0.70, 0.90] 整体低于限值 0.95）。
- 该路线唯一保留的实质线索（screen 档，Supported）：连续全-episode 分数**没有**修复名次不稳定
  ——门 5 Wilson 上界 0.0857 > 0.075、门 8 LOSO 首名在 zero_b/near_a 间漂移、Kendall τ ≤ 0.67；
  即把统计不可区分的臂排出名次的失效模式仍然存在。
- 层 A/B 被落地为硬门槛面板与用户"仅诊断"裁定不一致（E1），但经反事实核算不改变分支结论（§4）。
- 不生成两级协议、不冻结候选、R3 不 Draft；正式 PPO 保持 NO-GO。
证据：docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md；
     artifacts/drop_serve/ppo_center/evaluator_refit/SCREEN_dev_offline_evaluator_refit_v2/{manifest.json,metrics.json}

## 6'. 当前唯一下一问题（替换原 §6）

> 在 physical-grasp 当前物理、固定中心目标下，离手后、首次拍球前能够观测到的球/拍相对状态，
> 是否足以驱动一个小幅、受约束、可回退的显式反馈控制器，在不损害 Contact/Legal/Net 安全的前提下
> 改善 Hit@15、mean error 与 P90？

路线与阶段见 docs/research_agent/EXPLICIT_FEEDBACK_MPC_ROADMAP.md。WP1 接口审计结论：决策时刻可在
纯开环 phase 上唯一定义（离手后 78–85 ms，距接触 2–3 个控制周期），但当前 50D 观测不足以喂 MPC
（G1–G5 缺口），需 WP2 采集 + 6 项最小环境改动，均待用户批准。
baseline 配置边界仍有两项待裁定（swing_speed_ff_gain 0.0 vs −2.0），见
docs/research_agent/audits/BASELINE_CONFIG_ADJUDICATION_TABLE.md。
```

状态页 §5 表格建议追加一行：

| 旧结论 | 当前标签 | 原因 |
|---|---|---|
| 连续全-episode 分数可作为开发期策略组合选择器 | `Unsupported at approved n`（R2 screen 收口） | 门 5/8 实测失败；门 11/13 在 n=30/seed 算术不可达；未跑正式档，故不升级为"统计量被否证" |

---

## 8. 已测 / 未测

- **已测（只读复算）**：批准记录与执行范围一致性；契约哈希一致性；分支归因；
  门 2–9 的 screen 数值；门 11–15 在三面板的逐单元格布尔与关键数值；面板 `panel_role` 与
  `gate_semantics.panel_rule` 文本；`protocol_tension_checks` 自述。
- **未测**：合同 §8 阶段 4（正式离线档，2 000 trials/格）从未运行 → 门 1/门 10 无判定值，
  门 5/6/13/15 的正式档数值不存在；层 C 真实学习策略对不存在（物理哈希限制）；
  MEIG 尺度（+5 pp / 0.020 m）差异的可检出性在三层面板上均未测；
  本审计**未**独立重算 `scores.json` 的每集分数（属 R2 工具自身产物，如需字节级复算应另立验收合同）。

## 9. 下一步是否需要用户批准

需要，三项：

1. 采纳 §6 的 R2 处置（含"不原地编辑合同 .md"）；
2. 裁定 baseline 配置臂（`BASELINE_CONFIG_ADJUDICATION_TABLE.md`）；
3. 批准 WP2 采集合同 `EXP-20261119-010`（含 6 项最小环境改动与 255–295 episodes 预算）——
   在其获批前，不启动任何新仿真。

> **2026-11-19 更新（合同起草后）**：第 3 项范围已收窄——`EXP-20261119-010` 只需 **D1+D6 两项**环境改动
> （决策快照写点 + gate 上升沿/late-gate 记录 + 严格 JSON 写出），**不动 `obs` 布局**；
> D2–D5（新增观测通道、修正 `obs[23:26]` 语义）推迟到 WP4 另批。预算精确化为 **295 episodes**
> （R-gate+smoke 15 @64101、screen 40 @64311、formal 240 @64301–64303）。批准范围分 A/B/C 三级，见该合同 §12。

---

## 10. 状态页补丁 v2（取代 §7 末段，未应用）

§7 建议文本中"WP1 接口审计结论"与"baseline 配置边界仍有两项待裁定"两处写成待定/未完成状态，
与 WP1/WP0-D 已交付的事实不符；WP2 合同也已从"待起草"变为 `Draft` 落盘。以下补丁与之冲突处以本节为准。

**(a) `PROJECT_STATUS.md` 头部"总体状态"行的追加内容**（在现有长串末尾接）：

```
; EXP-009-R2 收口为 Stopped at screen / Superseded（WP0-A）; WP0-A/B/C/D 与 WP1 只读审计全部完成;
显式释放状态反馈路线（ROADMAP-20261118-EXPLICIT-FEEDBACK-MPC）的合同 EXP-20261119-010 已 Draft，未获批、未执行
```

**(b) §3 末新增一段（取代 §7 的建议段落，把 WP0 与 WP1 一并收口）**：

```
### WP0–WP1 收口（显式反馈路线，2026-11-19，0 episodes）

EXP-20261118-009-R2（v2，development-time policy ensemble selector）在 §8 阶段 3 screen 档停止，
分支 `no_candidate_qualifies`，处置为 `Stopped at screen / Superseded`，结论上限
`Supported exploratory diagnostic`；门 11/12/13 在批准档位 n=30/seed 下算术不可达（P-C 实测 |ΔS|
噪声半宽 0.077–0.099 对门槛 0.01），正式档从未运行，不冻结候选、不做两级协议、R3 不 Draft。
证据：docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md；
artifacts/drop_serve/ppo_center/evaluator_refit/SCREEN_dev_offline_evaluator_refit_v2/

- near_b 触网 17 次逐 episode 事件链复核：原始记录内部自洽（12/12 桶 × 恰 100 集、0 违规、
  900/900 配对 release 三字段位级一致），"roll 探针安全退化"这一测量本身 `Supported`；
  R1 的 `protocol_invalid` 判定不变。证据：docs/research_agent/audits/R1_NEAR_B_EVENT_AUDIT.md
- 当前哈希硬证据归档单元：6（EXP-009 formal ×3 seed、R1 formal ×3 seed）；另 22 个单元哈希层 unknown；
  **无任何归档记录决策时刻（接触前）状态**，仅层 B/C 有逐步 commanded residual 日志。
  证据：artifacts/drop_serve/research_inventory/current_physics_archive_inventory.{json,md}
- baseline 配置裁定：46/46 个记录 `swing_speed_ff_gain` 的 manifest 全为 `-2.0`，状态页"默认补偿 0.0"
  指代码默认值而非任何采集臂（措辞需修正，待批 D-3）。
  证据：docs/research_agent/audits/BASELINE_CONFIG_ADJUDICATION_TABLE.md
- WP1 接口审计结论：决策时刻可**纯开环**唯一定义（`phase ∈ [0.45,0.55)` 内恰 1 个 policy step，
  400/400 episode；离手后 78–85 ms、距接触 2–3 个周期、距 late gate ≥1 个周期，9 % 情形恰为 1 个周期）；
  但当前 50D 观测不足以喂 MPC（G1–G6），且**不存在任何决策时刻快照字段**（`prestrike_*` 系接触后写入，
  已列入禁止输入清单）。结论 `PARTIAL / Blocking`：需 D1+D6（本合同范围）与 D2–D5（WP4 范围）。
  证据：docs/research_agent/audits/EXPLICIT_FEEDBACK_INTERFACE_AUDIT.md

正式 PPO 仍 NO-GO；G1 仍 In progress；held-out 65001–65003 未触碰。
```

**(c) §6"当前唯一下一问题"整体替换**：

```
> 在 physical-grasp 当前物理、固定中心目标、冻结零 residual 下，C1 决策时刻（离手后 78–85 ms、接触前
> 2–3 个控制周期）一次性记录的球/拍相对状态，能否在按 seed 留出的 3 折上把 landing XY RMSE 相对
> |release_velocity| 一元基线稳定降低 ≥20 %？

即 WP2 可观测性检验，合同 docs/research_agent/contracts/EXP-20261119-010-release-state-observability-v2.md
（状态 `Draft`，295 episodes，批准范围分 A/B/C 三级）。在其获批前不启动任何新仿真；
通过与否都不改变 G1、不授权 MPC 实现、不授权 PPO。
```

**(d) §5"失效或待复验结论"表追加两行**：

| 旧结论 | 当前标签 | 原因 |
|---|---|---|
| 连续全-episode 分数可作为开发期策略组合选择器 | `Unsupported at approved n`（R2 screen 收口） | 门 5/8 实测失败；门 11/13 在 n=30/seed 算术不可达；正式档未运行，故不升级为"统计量被否证" |
| "extras 现有字段即可训练决策时刻模型" | `Invalidated`（WP1 §6/§11） | `prestrike_*`/`landing_*`/`failure_reason`/事件位全部晚于决策时刻；须新增一次性快照字段（D1）后才可能有训练输入 |
