# EXP-20261119-010-P1　协议文字修正与哈希重绑（0 episodes）

- **合同类型**：Amendment / protocol correction（**不含任何新的科学问题**）
- **状态**：`Approved (0-episode correction only)` —— 用户 2026-11-19 裁定批准本修订；**C 级未批准**
- **父合同**：`EXP-20261119-010-release-state-observability-v2.md`
  SHA256 `93e4a42d238afe3eb37e52b2c50f09beced4ec3a86989a5257bde6b3a7155397`（保持原样，不修改、不覆盖、不删除）
- **生效范围**：自本合同哈希重绑完成之时起，对 **S2b 及以后** 的所有采样与分析生效（见 §4 前瞻性绑定）
- **研究 episode 预算**：**0**。本修订不采样，也**不需要重采** S2a 的 15 集
- **主要问题不变**：仍是父合同 §2 的"决策时刻状态相对 `|release_velocity|` 是否携带可归因预测增益"，
  其证据等级在本修订后仍为 `Hypothesis`

## 0. 为什么需要本合同

用户在 S2a 之后独立复算并裁定："**S2a 的核心工程事实可以保留，但我暂不放行 C 级。先做一次 0 episode 的
协议修订与重新绑定，否则 H-5 按合同字面会失败……必须在 C 级采样前正式修订，不能采样后再解释。**"

执行者对同一原始数据独立复算，结果与用户一致（`episodes.json`，seed 64101，15 集，0 新 episode）：

| 候选公式 | 与 `steps_to_late_gate_start`（恒为 2）一致的 episode 数 |
|---|---|
| `late_gate_start_step − gate_rising_edge_step`（父合同 §6.3 执行期措辞修正段，第 272 行） | **0 / 15**（取值为 4（11 集）或 5（4 集）） |
| `late_gate_start_step − decision_snapshot.step_index`（分析器 `gate_h5`、S2a 报告采用） | **15 / 15** |
| `ceil((0.60 − phase) / (0.020/0.17))`（字段自身的定义式） | **15 / 15** |

父合同 §7.3 的 H-5 门槛行本身只写"与 `decision_timing` 反推的周期数逐 episode 严格相等"，未指定锚点；
把它钉成 `gate_rising_edge_step` 的是 §6.3 那段"执行期措辞修正"，而同一段落内 `steps_to_late_gate_start`
的字段定义又明写"**决策步** → `[0.60,0.85)` 首授权步的周期数"。因此这是**父合同内部自相矛盾**，
且按字面（rising edge 锚点）会判 15/15 失败。实测 `step_index − gate_rising_edge_step` = 2（11 集）或 3（4 集），
即决策步本身就落在 gate 开启之后 2–3 步，所以两个锚点度量的不是同一个量；
`late_gate_start_step − step_index`（=2，恒定）才与"决策步 → 首授权步"的定义以及字段自身的推导式一致。

## 1. 修正项（封闭集，共 3 条，全部为文字/口径，不改任何数值语义）

### E1　H-5 交叉校验的锚点

唯一有效形式（替换父合同 §6.3 第 272 行那句 `late_gate_start_step − gate_rising_edge_step`）：

```
ceil((late_gate_phase_start − decision_snapshot.phase) / (control_period / t_post))
  == decision_snapshot.steps_to_late_gate_start
  == decision_timing.late_gate_start_step − decision_snapshot.step_index
```

三式逐 episode 同时成立才算 H-5 通过；任一等式不成立记 `snapshot_write_defect` 并停止（父合同 §6.4 处置不变）。
`gate_rising_edge_step`、`authorized_step_count`、`decision_band_hit_count`、`terminal_phase` 仍**只作诊断**，
仍**禁止作为特征**，父合同对 `decision_timing` 的禁令一字不改。

### E2　快照 schema 为 26 个键，其中 2 个是诊断字段

决策快照的封闭键集（15/15 episode 实测键集唯一、宽度一致）：

| 类别 | 键 | 键数 / 标量位 |
|---|---|---|
| 决策步定位 | `decision_status`(str) `step_index` `t_abs_s` `t_rel_s` `phase` | 5 / 4 (+1 str) |
| 球状态 | `ball_pos_world`(3) `ball_vel_world`(3) | 2 / 6 |
| 拍面状态 | `racket_site_pos_world`(3) `racket_site_linvel_world`(3) `racket_site_angvel_site`(3) `racket_site_xmat_flat`(9) | 4 / 18 |
| 相对量（F14） | `ball_pos_rel_racket`(3) `ball_vel_rel_racket`(3) `face_normal_world`(3) `n_dot`(1) | 4 / 10 |
| 接触几何 | `tt_contact_est`(1) `tt_contact_status`(str) | 2 / 1 (+1 str) |
| 时序 | `steps_to_late_gate_start`(1) | 1 / 1 |
| 指令与参考 | `residual_gate`(bool) `commanded_action`(7) `q_ref_right_arm`(7) | 3 / 15 |
| release 副本 | `release_pos`(3) `release_vel`(3) `t_rel_at_decision`(1) | 3 / 7 |
| **诊断（非特征）** | **`racket_site_linvel_sensor_raw`(3)** **`racket_site_angvel_sensor_raw`(3)** | 2 / 6 |

**键数合计 = 26；标量位合计 = 68，另有 2 个字符串位**（实测自 `episodes.json`，15/15 episode 键集与宽度唯一）。两个 `*_sensor_raw` 是 T2 帧约定判定的现场证据保留位（`drop_serve.py:1372,1374`），
父合同 §6.3 的字段表**漏列**它们；它们已在分析器 `FORBIDDEN_FEATURES`
（`analyze_release_state_observability.py:130`）与单测的反例覆盖之内，**从未进入任何模型矩阵**，
因此不存在特征泄漏。本合同把它们**显式声明为诊断字段**，并要求键集封闭性由单测断言（不再是报告口述）。
`tt_contact_est` 的 D-4 语义边界（只称"确定性接触几何特征"，禁止解释为真实剩余碰撞时间）原样继承
`d4_ruling_a.json`，本合同不重开该裁定。

### E3　门槛措辞：S2a 证明了什么、没证明什么

S2a 的 15 集只能支撑"**工程子检查**"级别的表述，正式门槛的完整判定需要 C 级池。固定口径：

| 项 | S2a 已判定 | 仍需 C 级判定 | 允许的措辞 |
|---|---|---|---|
| H-1 覆盖 | 单 seed 64101 的 15 集覆盖（写入尝试率 1.0、`decision_missing` 0.0、结构性停止码 0） | 3 个 formal seed × 80 集齐全、每 fold `landing_coverage ≥ 0.90` | "**S2a 工程子检查通过**；正式 H-1 未测" |
| H-2 记录惰性 | §6.2 全部 15 字段 × 15 集位级零差（225 项，含第二进程复现） | — | "H-2 的 R-gate 部分通过" |
| H-3 无未来泄漏 & 零动作 | 快照内禁止键 0 例、`commanded_action` 最大 0.0 rad | 正式池上的特征矩阵列名封闭性断言 | 同 E3 表头口径 |
| H-4 快照唯一 | `decision_band_hit_count` 恒 `{1}` | 正式池同样本 | 同上 |
| H-5 时序分离 | 修正后公式 15/15 成立 | 正式池 | "**按 E1 修正式** 15/15 成立" |
| H-6/H-7/H-8/H-9 | 未测（无拟合池） | 全部 | `Hypothesis` |
| H-10 分层一致 | 采样前 `check_layer_d_binding()` 通过；父合同哈希当场匹配 | 正式 run 的 manifest ↔ 层 D ↔ 磁盘三方一致 | "S2a 时的绑定成立；**正式 H-10 未测**" |

**不得**写"H-1～H-5、H-10 全部正式通过"。S2a 报告中"快照列名集合 == §6.3 规定的 25 项"与任何把
H-1/H-10 记为"通过"的措辞，由 append-only 更正文件 `report_P1-AMENDMENT.md` 作废并纠正；
原 `report.md`（SHA256 `70231dcfa667cf1e46b09ee68376134422a5f25716c49f9e8f87d19938060edf`）**保留不改写**，
符合 AGENTS.md §6"保留旧证据，不删除或改写历史报告"。

## 2. 明确不变的量

seed 与 seed 角色（64101 R-gate 参照、64311 screen、64301–64303 formal、65001–65003 禁触碰）、
预算（S2b 40、S2c 3×80，累计 295，已消费 15）、白名单与 `M4_DIM=42`、ridge/LOSO/placebo/消融协议与随机流、
所有阈值（`Δ(f) ≥ 0.20` ≥2/3 fold、`≤ 0.05`、`1.05×`、`≤2 %`、`≥0.90`）、
D-1a 冻结操作点、`decision_phase_band=[0.45,0.55)`、`late_gate_phase_start=0.60`、
**`drop_serve.py` 与 `drop_serve_cfg.py` 两个文件一字不改**（保持层 D 冻结值
`93b5261a…` / `9355fc42…`，因此物理、obs、事件链、奖励、指标分母与本修订前完全同一）。

## 3. 允许与禁止

允许（均 0 ep）：新建本文件；编辑 4 个 EXP-010 工具文件中的 `CONTRACT_PATH` 常量、
H-5 文档字符串与相关自测夹具；新建 `p1_test_report.json` / `p1_selftest.json` /
`s2a_recompute_p1.json` / `report_P1-AMENDMENT.md` / `protocol_correction_p1.json`；
改名保留被替换的旧 `hash_layer_d.json`；更新 `PROJECT_STATUS.md`（用户第 3 项指令）。
禁止：任何仿真采样（含 S2b/S2c）、修改父合同或任何历史产物、修改两个环境文件、
修改 §2 的任何不变量、修改门槛或预算（只有用户可改）、据本修订宣称科学结论。

## 4. 重绑规则与前瞻性绑定（关键设计，写死在此）

层 D 记录重建为修订版 `hash_layer_d.json`，同时保留 `parent_contract_sha256`、`contract_sha256`（= 本合同）、
改前/改后工具哈希，并新增两条校验：(i) 两个环境文件仍等于父合同冻结的层 D 值（证明本修订未触及物理接口）；
(ii) 父合同与 `frozen_feature_manifest.json` 逐字节未变（证明白名单没被顺手改）。

**前瞻性绑定**：`manifest.input_sha256.contract` 记录采样当时的合同文本哈希。修订前的 S2a manifest
绑定的是父合同哈希，它**不是**缺陷也不是漂移——重绑后要求它等于本合同哈希在物理上不可能（文本已定稿不可回退），
且强行改写它只会摧毁父合同 §12.3"层 D 记录的自绑定"那条保证（`contract_sha256` 必须是**生成时**的文本哈希，
从而 manifest 能证明它采样时绑的是哪份文本）。
因此：本合同只约束 **S2b 及以后**；S2a 以**确定性复算**（§5 P1-4）处置，不重采、不改写 manifest。
分析器的 `gate_h10` 只遍历 formal run 目录，其正式 H-10 判定不受 S2a 影响。
本节流程本身就是父合同 §12.3 预写的处置方式："若必须改，须先改名保留旧记录、再重跑 `--selftest` 与单测、重新生成"。

## 5. 本合同的验收项（全部 0 ep）

- **P1-1** 父合同、两个环境文件、`frozen_feature_manifest.json` 四个哈希与父合同 §12.3 冻结值逐一相等；
- **P1-2** 修订后的 `hash_layer_d.json` 由 `freeze_exp010_layer_d.py` 可确定性重建，且旧记录改名保留（不覆盖）；
- **P1-3** `test_decision_snapshot_interface.py` 新增并通过：26 键封闭集断言、E1 三式恒等断言、
  以及反例（人为把 `steps_to_late_gate_start` 或锚点改错时 H-5 检查必须失败）；
  新套件 + 既有回归 + driver selftest 全绿，`research_episodes == 0`；
- **P1-4** 对既有 S2a `episodes.json` 用修正后口径确定性复算：E1 三式 15/15、26 键 15/15、
  严格 JSON 0 个裸 token、R-gate 225 项零差可离线复现，结果写 `s2a_recompute_p1.json`；
- **P1-5** `report_P1-AMENDMENT.md` 记录"25 项"与"正式通过"两处措辞的作废与更正，引用原报告哈希；
- **P1-6** `PROJECT_STATUS.md` 更新：B 级已执行并通过、C 级暂缓、本修订入档；不写任何路线决策。

## 6. 判读

父合同 §9 分支 1（"协议或记录无效 ⇒ 新建 `EXP-20261119-010-R1`、重新采样、不混合新旧池"）**不触发**：
失效的是合同文字而非记录，记录本身位级无侵入、schema 封闭、无未来信息。
分支 1 的名称与权力**继续保留**给 C 级真出问题的情形；本合同因此命名为 `-P1`（protocol correction），
以与 `-R1`（重采样修订）区分，避免两个语义共用一个编号。

## 7. 批准记录

- 用户 2026-11-19 裁定（原文摘录）："结论：S2a 的核心工程事实可以保留，但我暂不放行 C 级。
  先做一次 **0 episode 的协议修订与重新绑定**，否则 H-5 按合同字面会失败"；
  "建立协议修订版，保留旧合同、旧 hash 和 S2a 工件不覆盖；只修正 H-5 公式、26 键 schema 和门槛措辞，
  不改 seed、预算、白名单或科学阈值"；"重新绑定哈希，重跑 0-episode 单测/selftest，
  并对现有 S2a 原始数据确定性复算；无需重采 15 episodes"；
  "更新 PROJECT_STATUS.md。它目前仍写着'B 未批准、S2a 未执行'，已经过时"；
  "因此当前裁定是：**C 级暂缓，不否决；先批准并完成上述 0-episode 修订**"。
- 用户给出的结论标签（本合同承继）：R-gate/覆盖/零动作/哈希事实 = `Verified`；
  S2a 整体按当前合同字面 = `Needs protocol correction`；科学问题 = `Hypothesis`；
  §9 科学分支尚未进入（按修订前的 H-5 字面解释则会落入分支 1）。
- 用户建议（**非批准**）："修订验收通过后，我建议批准 C 级：先跑 S2b 40 ep @64311；
  只有预门全部通过才进入 S2c 3×80 ep @64301–64303。任一预门失败立即停止，不在同批数据上改协议。"
  ⇒ **C 级在本修订交付并获验收后才可审议；P1 执行期间不得启动任何采样。**
