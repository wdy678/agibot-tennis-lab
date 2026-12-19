# EXP-20261119-010：决策状态可观测性与可预测性（v2）

```yaml
contract_id: EXP-20261119-010
title: 动作生效前采集的球/拍状态是否比 |release_velocity| 标量更能预测零动作下的落点与合法性
status: Approved (A level only)   # A 级=S1a+S1b（0 ep）已批；B/C 级未批，见 §12
created: 2026-11-19
supersedes: EXP-20261115-001-ball-state-observability.md   # 旧草案不得执行（见 §0.3）
plan_id: ROADMAP-20261118-EXPLICIT-FEEDBACK-MPC           # 本合同实现 roadmap §6（WP2）
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
new_simulator_episodes_if_approved: 295   # smoke 15 + screen 40 + formal 240；单测步数另计（§6.6）
git_available: false
```

---

## 0. 依据、移交与本合同行使的裁定权

### 0.1 输入（全部只读复核，未重跑）

| 输入 | 用途 |
|---|---|
| `docs/research_agent/EXPLICIT_FEEDBACK_MPC_ROADMAP.md` §5–§6、§14–§15、§17 | 问题、预算上限、合同序列 |
| `docs/research_agent/audits/EXPLICIT_FEEDBACK_INTERFACE_AUDIT.md`（WP1） | 决策时刻候选 C1–C4、缺口 G1–G6、改动清单 D1–D6、单测清单 T1–T11、必须冻结值 F1–F15、禁止输入清单 |
| `docs/research_agent/audits/R1_NEAR_B_EVENT_AUDIT.md`（WP0-B） | 事件链可信度、`landing_xy` 裸 `NaN` 写出问题（§6.5） |
| `docs/research_agent/audits/BASELINE_CONFIG_ADJUDICATION_TABLE.md`（WP0-D） | 基准臂逐字段冻结输入（D-1 待用户确认） |
| `docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md`（WP0-A） | "门槛可达性必须在正式运行前核算"的教训（§7.5） |
| `artifacts/drop_serve/research_inventory/current_physics_archive_inventory.{json,md}`（WP0-C） | 哈希分层，禁止跨层混判 |

### 0.2 本合同对 WP1 遗留三问的裁定（合同职权，非审计职权）

WP1 §4.4 把 O1/O2/O3 交给合同。本条在**查看任何 WP2 结果之前**写死：

- **O1（选哪个候选）：选 C1**——"落在 `phase ∈ [0.45, 0.55)` 内的那个唯一授权步"。
  理由（结构性，不依赖表现）：C1 距接触步 2–3 个周期（控制余量确定）、距 late gate 起点 ≥1 个周期、
  且 phase 网格步长 0.117647 > 区间宽度 0.10 ⇒ 区间内**恒为 1 个 policy step**，不存在"再挑一个更好相位"的自由度。
  C3（最早授权步）会让"完整状态模型 vs release 标量"的对照退化（球仅离手 1 个周期，相对状态几乎只由 `release_*` 决定）。
  **本合同的正式结论只适用于 C1；改带 = 判读分支 2 的预注册修订，需新合同。**
- **O2（实现形式）：三种等价实现中固定第 3 种**——
  `decision_step := 满足 (residual_gate 开) ∧ (0.45 ≤ phase_at_action < 0.55) 的那一个 policy step`；
  不存在则记 `decision_status = "missing:<reason>"`（reason code 见 §6.4），**不得**改用邻近步填补。
- **O3（9 % 尾部）：接受判据 6 的"≥1 个控制周期"，不要求">1 周期"**。
  代价如实写明：36/400（9 %）episode 的决策步与 late gate 起点只差 1 个周期；
  这 9 % 必须作为独立分层（`steps_to_late_gate_start == 1` vs `>= 2`）在 §7.4 辅助诊断中分别报告，
  不得被全局均值掩盖（AGENTS.md §5）。

### 0.3 与旧合同 `EXP-20261115-001` 的关系

旧草案的 baseline（`physical-grasp-v1`）、代码哈希（早于层 B/层 C）、事件字段与已积累证据均已变化，
且其 §5 的"预注册的击球前决策时刻"从未被实现（WP1 证明：**不存在任何决策时刻快照字段**，G5）。
本合同 **supersede** 该草案：旧文件保留不删、不改、不执行；其 20 % / 5 % 工程判据由本合同 §7.2 直接继承并具体化。

### 0.4 本合同不解决的问题（避免与 WP1/WP3/WP4 混淆）

不实现控制器（WP4/WP5）、不辨识动作响应（WP3）、不评测任何策略性能（不碰 Hit@15/P6 门）、
不做 held-out 验证（WP6）、不改物理参数与 reference。

---

## 1. 研究问题（唯一）

在**冻结零 residual** 条件下，用 C1 决策时刻（离手后 78–85 ms、接触前 2–3 个控制周期）一次性记录的球/拍状态，
相对 `|release_velocity|` 一元标量基线，能否在**按 seed 留出的 3 折**上把 landing XY RMSE 稳定降低 ≥20 %？

本问题只回答"**信息是否足够**"。它不回答"控制器能否改善落点"——后者需要 WP3 的动作响应辨识。

## 2. 假设与机制

- **假设**：C1 快照含有 `|release_velocity|` 之外的、与接触后弹道同向变化的可观测信息；
  即零动作落点散布中有一部分在动作生效前已经**可读**，不只是事后随机。
- **预期机制**：真实握持释放的速率与方向差异改变球到达拍面时的相对位置/速度（WP1 实测 C1 时刻球速 0.987–1.138 m/s、
  拍面 site 速度 0.275–0.386 m/s，相对速度量级可观），而标量 `|v|` 只保留一阶幅度信息，
  丢掉了方向、相对几何与剩余时间。
- **能推翻该假设的结果**：M4（完整快照）相对 B1（`|release_velocity|` 一元）在 ≤1/3 held-out fold 上达到 ≥20 % 降幅，
  或达到降幅但**置换安慰剂**（§7.3 H-8）同样能达到 ⇒ 信息不在状态里，而在拟合自由度或运行身份里。
- **诚实的对照方向**（基准臂选择带来的偏差方向，来自 WP0-D §3）：基准臂带 `swing_speed_ff_gain=-2.0`
  时，标量前馈已在执行器里吃掉 `corr(release_speed, land_x) = −0.753` 的一部分，
  剩余可预测性才是状态模型的功劳 ⇒ 本检验比在 `0.0` 臂上**更难、更保守**。

## 3. 结论边界

**本实验能回答**

1. C1 快照相对 release 标量在预测零动作落点/合法性上的**增量信息量**（按 seed 留出）；
2. 快照里哪一类通道（相对位置 / 相对速度 / 绝对状态 / 拍面运动 / 剩余时间）承载该增量（§7.4 预注册消融，不作通过判据）；
3. `decision_snapshot` 记录协议本身是否完备、惰性、无未来信息（工程结论）。

**本实验不能回答**

- 显式反馈/MPC 能否提高发球精度或恢复 G1（需 WP3+WP5+WP6）；
- 任何动作幅度/窗口的控制权或安全性（WP3）；
- 在线计算时间是否满足 20 ms 周期（WP4/WP5）；
- 球自旋的作用（WP1 E6：球 geom `condim="3"` ⇒ 自旋既不可观测也不可控，本合同不为其设计特征）；
- 真机可用性；多目标（P7/P8）可预测性。

**适用范围（结论必须携带）**：中心目标 `[2.47, 0.0]`、零 residual、C1 决策时刻、
层 D 哈希（= 层 C 代码 + 本合同 D1/D6 改动，§4.1）、`num_envs=1` 独立进程、
本列出的 seed 集。**任何一项变化都触发 AGENTS.md §6 的结论失效审查。**

---

## 4. 冻结 baseline

### 4.1 F1：代码/资源六件套（层 C，本合同执行前实测 `sha256sum` 于 2026-11-19）

| 文件 | SHA256（改动前） | 本合同是否修改 |
|---|---|---|
| `source/.../mujoco_envs/tasks/drop_serve.py` | `3b0a1b9697250087272d332ffb44ab5239c905e038753cf0f4f681dc193a9180` | **是（仅 D1+D6，§10）** |
| `source/.../mujoco_envs/tasks/drop_serve_cfg.py` | `eb24371a6c62a016c9303cee30245791d1ce90114d90e7b60a1a51964f0be726` | **是（仅新增旗标与 schema 常量）** |
| `deploy/.../a3_omnihand_drop_serve_physical_grasp_scene.xml` | `580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3` | 否 |
| `deploy/.../a3_omnihand_body.xml` | `4bedbedaed21d5528b05d3672e360862acd4aedeb641160500e60a4ac5340282` | 否 |
| `deploy/.../pingpong_ball_toss.xml` | `9bee340d42eedec6dfebce8d51957c9e0f0e37b2221dd604ae0c34ce46c1e099` | 否 |
| `artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json` | `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246` | 否 |
| `scripts/mujoco_rl/center_residual_baseline.py` | `5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948` | 否（只被调用） |
| `source/.../mujoco_envs/base_env.py` | `3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47` | 否 |
| `source/.../mujoco_envs/adapters.py` | `5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018` | 否 |
| `source/.../serve_metrics.py` | `70f3a53d4347474094eb91f6dcd275155410b1bff0190d2942dbeba20c101de2` | 否 |

**层 D 规则**：S1 改动落地后，立即对新 `drop_serve.py` / `drop_serve_cfg.py` 取 SHA256，写入
`artifacts/drop_serve/release_state_observability/EXP-20261119-010/hash_layer_d.json`（含改动前哈希）。
**本合同全部采样 run 必须共享同一层 D 哈希；不同哈希的 run 禁止混池。**
`git_available=false`（本目录不是 git worktree），故只用 SHA256，禁止伪造 commit。

### 4.2 F2–F15 逐条数值（不得以"当前默认值"或 baseline ID 代替）

| # | 量 | 冻结值 | 来源/说明 |
|---|---|---|---|
| F2 | `decimation` / 有效 `timestep` | **80 / 0.00025 s**（以 scene XML `opt.timestep` 编译期实测为准，cfg 仅用于换算） | WP1 §3 |
| F2b | 控制周期 / 频率 / episode 上限 | 0.020 s / 50 Hz / **162 步（3.25 s）** | WP1 §3 |
| F3 | `release_contact_free_s` | **0.020 s** ⇒ 离手确认滞后恰为 1 个控制周期 | WP1 §3 |
| F4 | `t_post` / `t_hit` | **0.17 s / 0.11 s**（reference JSON `parameters`） | 相位→秒换算；`t_hit` 仅作事后诊断，禁止进特征 |
| F5 | 决策时刻 | **C1**，O2 形式见 §0.2；缺失记 `missing:<reason>` | 本合同裁定 |
| F6 | `residual_scale` / `clip_residual` | **0.015 rad / 1.0**（**不是** dataclass 的 0.08/3.0） | WP1 F6/C7；本合同零动作臂不施加 residual，仅要求 commanded residual 恒 `== 0.0` |
| F7 | `residual_gating` / `residual_phase_window` | **True / None（全窗）** | 决策谓词依赖 gate 通道 |
| F8 | 前馈与 nominal | **`swing_speed_ff_gain=-2.0`**、`release_speed_ff_gain=0.0`、`release_speed_ff_nominal=0.45`（op 点，由 `build_center_cfg` 钉值；dataclass 默认 0.0/0.0/0.29 不使用） | WP0-D D-1；**待用户确认**（§12） |
| F8b | reference 几何 | `swing_y=-0.0358, hit_x=-0.0545`（文件哈希即 F1 第 6 行） | 同上 |
| F9 | 目标与噪声 | `target_mode="fixed"`、`fixed_target=(2.47, 0.00)`、噪声 `(root_pos=0, root_rot=0, root_vel=0.01, joint_pos=0.005, joint_vel=0.01)`、`perturb_joint_init=perturb_ball_pos=perturb_release_time=0.0`；释放方差来自真实握持涌现，非注入 | `drop_serve_cfg.py:190-194, 264-266` |
| F10 | 进程/并行 | **每 seed 独立进程 + `num_envs=1`** | 全局 `np.random` 竞争；禁止同 seed 并行 |
| F11 | 观测 schema 版本 | **`obs` 完全不动**：维度 50、索引表、`obs[23:26]` 语义全部原样（schema 版本记 `physical-grasp-v1-obs50`）。D2–D5（新增 obs 通道）**不在本合同范围**（§10 禁止项） | 避免静默改变既有策略输入；WP1 F11 的命名裁决推迟到 WP4 |
| F12 | 快照写点语义 | `step()` 内、`for _ in range(cfg.decimation)`（`drop_serve.py:1185`）**之前**，按 F5 谓词**每 episode 恰好写一次**；float64 原始值；新旗标默认 `False` | WP1 D1 |
| F13 | 覆盖/泄漏验收 | `decision_snapshot` 写入率 100 %（缺失须计数并带 reason code）；窗外/全程 commanded residual **严格 `== 0.0`**（不是 `<1e-6`） | 见 §7.3 H-1/H-3 |
| F14 | 法向与相对速度符号 | `v_rel := v_ball − v_site`，`n̂_face := site_xmat[:,1]`（site **+Y**）；**符号朝向由新单测 T10 在实现时判定并写入 manifest**，判定前不得用于任何反射式模型；若 T10 结果为 `n̂_face` 指向球，则 `n_dot` 定义为 `dot(p_ball − p_site, n̂_face) − r_ball`（`r_ball = 0.02`，`pingpong_ball_toss.xml:35`） | WP1 G6/U1/F14 |
| F15 | 指标分母 | 覆盖率/合法性/触网类比例的分母 = **全部完整 episode**；落点回归分母 = 该 fold 内有效落点子集，**且必须同步报告该子集覆盖率** | AGENTS.md §5；本合同**不**改动 `net_contact_rate` 门（0.05/0.08 之争属 WP0-A 提案，与本合同无关） |

### 4.3 冻结的既有参照（只读，不进入训练池）

层 C `zero_a`（900 ep pooled）：Hit@15 **47.0 %**、mean error **0.17525 m**、P90 **0.31486 m**、
legal **97.33 %**、net **2.00 %**、landing coverage **97.33 %**、`corr(release_speed, land_x) = −0.753`。
来源：`artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-2203_EXP-20261118-009_aggregate_recomputed/metrics.json`。
用途：WP2 各率的事先期望区间。**禁止把这批 episode 与 WP2 数据混池拟合**（哈希层不同 + 无快照字段）。

---

## 5. 变量设计

### 5.1 物理/协议层：唯一干预是"记录"

| 组 | 配置 | 目的 |
|---|---|---|
| 对照 C-phys | 层 C 代码（F1 改动前哈希），零 residual，无快照字段 | 提供位级回归参照（§6.2 R-gate 用既有归档，不新跑） |
| 干预 T-phys | 层 D 代码（+D1/D6），同一配置，零 residual，快照旗标 `True` | 验证"记录本身惰性"并产出 WP2 数据 |

**要求**：T-phys 与 C-phys 之间除新增只读记录字段外**无任何差异**，且由 §7.3 H-2 位级门禁证明。

### 5.2 分析层：四个模型（复杂度阶梯，正式运行后不得增删）

| 模型 | 输入（白名单见附录 A） | 拟合 |
|---|---|---|
| M1 = `const` | 无 | 训练 fold 均值 / 多数类+基率 |
| M2 = `release_speed_lin` | `release_speed`（1 维，`‖release_vel‖`） | 带截距一元线性（主对照基线，即 §7.2 的 "B1"） |
| M3 = `release_state_ridge` | `release_pos`(3) + `release_vel`(3) | 岭回归（α 内层 CV） |
| M4 = `decision_snapshot_ridge` | C1 快照全量（附录 A 块 R/S，共 **42** 维） | 岭回归（α 内层 CV） |

命名等价：roadmap §6.5 的 1–4 号 = 本表 M1–M4。合同内其余处引用回归基线时写作 **B1 ≡ M2**、**B2 ≡ M3**。

**特征选择**：本合同**不做数据驱动特征选择**（无 LASSO/前向选择）。白名单在采样前冻结并哈希（附录 A +
`frozen_feature_manifest.json`），任何特征变动 = 新合同修订。这满足 roadmap §6.5 的"特征选择只在训练 fold 拟合"
（此处退化为"无选择"，更严格）。

**标准化/α 选择**：只用训练 fold（内层按 20 集连续块分折，**禁止打散同 run episode**）。

### 5.3 保持不变（不变量）

物理场景/碰撞/摩擦/`solref`/`condim`、`opt.timestep`、控制频率与 162 步上限、reference 文件与 `t_hit/t_post`、
目标与噪声口径（F9）、事件状态机与成功语义、指标分母（F15）、`obs` 布局与维度（F11）、
`num_envs=1` 与每 seed 独立进程（F10）、`build_center_cfg` op 点数值（F6/F8）。

---

## 6. 数据与样本

### 6.1 阶段与 seed（全部开发 seed；**65001–65003 禁止触碰**）

| 阶段 | seed | episodes | 用途 | 是否进入模型池 |
|---|---|---:|---|---|
| S2a R-gate + schema smoke | **64101**（复用层 C 已有 dev seed） | **15** | 位级回归 + 字段完整性 | **否** |
| S2b quick screen | **64311** | **40** | 明显预测增益的粗筛 | 否（仅预览） |
| S2c formal feasibility | **64301 / 64302 / 64303** | **80 × 3 = 240** | LOSO 验收 | **是（全部，且仅此）** |
| 合计 | | **295** | roadmap §6.3 上限 295 | |

- 三批各用独立进程、独立 run 目录；同 seed 不得并行。
- **64101 的 15 集只做回归与字段检查，绝不进入训练或测试池**（避免与 EXP-009/R1 的 dev seed 混用带来的解释污染）。
- 正式池只用 64301–64303 ⇒ 3 折 LOSO（训练 160 / 测试 80）。

### 6.2 R-gate（位级回归，S2a 内完成，先于任何 screen/formal）

参照归档结构（已实测核对）：`episodes.json` 是 **dict**，键为条件标签
（`zero_a` / `zero_b` / `positive_late`，各 100 条记录），且记录**没有** `episode_index` 字段
⇒ 比对一律按**列表位置**（新跑第 i 条 ↔ 归档 `zero_a` 第 i 条，i = 0…14）。

用层 D 代码（快照旗标 `True`）在 seed 64101 跑 15 集 `zero_a`，与既有归档
`artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json`
的 `zero_a` 前 15 条逐条比对 **15 个字段**：
`release_time`、`release_position`、`release_velocity`、`landing_xy`、`landing_error`、
`contact`、`near_side_bounce`、`net_contact`、`net_cross`、`far_side_bounce`、`landed`、`legal_serve`、
`serve_state`、`failure_reason`、`residual_cmd_outside_authorized_max_rad`。

**判据：数值差严格 `== 0.0`（布尔与字符串完全相等）**；`landing_xy` / `landing_error` 在归档侧为裸 `NaN` 时，
按 §6.5 的 `null ↔ NaN` 等价映射比对（两侧必须同为缺失）。
任一字段出现非零差 ⇒ R-gate 失败 ⇒ **停止，不采样**，按 §9 分支 1 处理（说明 D1/D6 改动并非惰性，须修订实现）。

**该设计的有效性依据（不是假设）**：
`artifacts/drop_serve/ppo_center/paired_sensitivity/20261118-2300_EXP-20261118-009-R1_determinism/seed64101/metrics.json`
已用**不同 driver、同 seed 的 10 集短跑**与同一归档前缀比对，得
`max_release_delta.{release_position,release_velocity,release_time} = 0.0`、`max_landing_delta = 0.0`、
`mismatched_episodes = 0`、`bit_identical_across_processes = true`，且该短跑的
`residual_cmd_outside_authorized_max_rad = 0.0` ⇒ 前缀位级比对在 `num_envs=1` + 每 seed 独立进程下是可执行的既有判据，
泄漏判据字段也已在归档中可用。

### 6.3 每 episode 记录 schema（roadmap §6.4 的具体化）

顶层既有字段（沿用，已核对存在于层 C 归档记录中）：
`release_time` / `release_position` / `release_velocity`、事件字段
（`contact`、`near_side_bounce`、`net_contact`、`net_cross`、`far_side_bounce`、`landed`、`legal_serve`、
`serve_state`、`success`、`physical_grasp`）、`landing_xy`、`landing_error`、`failure_reason`、`target_xy`、
`prestrike_ball_pos/vel`（**只作标签与事后诊断，禁止作特征**）、`hand_contact_count`、
`post_release_hand_contacts`、`residual_authorized_steps[*]`、`residual_cmd_outside_authorized_max_rad`、
`residual_ctrl_minus_reference_outside_authorized_max_rad`。

顶层**新增**字段（本合同要求，属 D1/D6 写出改动；层 C 归档中不存在，故 R-gate 不参与比对）：
`seed`、`run_id`、`condition`、`episode_index`、`episode_length_steps`、`episode_termination_reason`。

新增 `decision_snapshot`（dict，float64；缺失时为 `null` + `decision_status="missing:<reason>"`）：

| 字段 | 维 | 含义/坐标系 | 写入时刻 |
|---|---:|---|---|
| `decision_status` | str | `"recorded"` 或 `missing:<reason>` | 决策步周期开头 |
| `step_index` / `t_abs_s` / `t_rel_s` / `phase` | 1 each | 决策步号；绝对时间；`t_abs − effective_release_time`；`phase_at_action` | 同上 |
| `ball_pos_world`(3) `ball_vel_world`(3) | 6 | 球绝对状态，世界系 | 同上（周期开头，接触前） |
| `racket_site_pos_world`(3) `racket_site_linvel_world`(3) `racket_site_angvel_site`(3) | 9 | 拍面 site 状态（`right_racket` site；两个 frame 传感器按**名字**解析 `sensor_adr`，运行时缺失即抛错，不写死 108/111——实测 `framelinvel`=108、`frameangvel`=111 一致。T2 判定二者**均为世界系**，故 `*_angvel_site` 是 `site_xmat.T` 旋转后的值，见 §12.1 第 1 条） | 同上 |
| `racket_site_xmat_flat`(9) | 9 | 姿态矩阵（行主序展开） | 同上 |
| `ball_pos_rel_racket`(3) `ball_vel_rel_racket`(3) | 6 | `Rᵀ(p_ball−p_site)` / `Rᵀ(v_ball−v_site)`（F14） | 同上 |
| `face_normal_world`(3) | 3 | 拍面法向 = `site_xmat[:,1]`（site **+Y** 轴在世界系的表示） | 同上 |
| `n_dot`(1) | 1 | 球心到拍面沿法向的带符号距离 − `r_ball` | 同上 |
| `tt_contact_est`(1) | 1 | 附录 B 弹道根（拍面冻结近似，**只用当前与过去**，不含 `t_hit`）；无正根 ⇒ `null` + `tt_contact_status="no_positive_root"` | 同上 |
| `steps_to_late_gate_start`(1) | 1 | 决策步 → `[0.60,0.85)` 首授权步的**周期数**（D6，由 `phase` 开环推导，不依赖未来） | 同上 |
| `residual_gate` (bool) / `commanded_action`(7) | 8 | 决策步谓词与该步下发指令（本臂必须全 0，见 H-3） | 同上 |
| `q_ref_right_arm`(7) | 7 | 决策步的参考关节态（E3，`drop_serve.py:1164-1166` 已算出） | 同上 |
| `release_*` 副本：`release_pos`(3) `release_vel`(3) `t_rel_at_decision`(1) | 7 | 与顶层同值，便于单表拉取；一致性由 H-3 断言 | 同上 |

**执行期措辞修正（2026-11-19，S1a 前；不改门槛、预算、白名单或结论口径）**：
初稿把 `gate_rising_edge_step / late_gate_start_step / authorized_step_count` 三项列为快照字段，
但它们是**episode 结束才可观测**的累计量，放入"决策步写入"的快照会违反本节自身的写入时刻定义。
现改为顶层新增 **`decision_timing`**（dict，D6，episode 结束时写），字段为
`gate_rising_edge_step`、`late_gate_start_step`、`authorized_step_count`、`decision_band_hit_count`
（落入 `[0.45,0.55)` 的授权步数，须恒为 1，见 §6.4 `gate_window_absent`）、
`terminal_phase`（episode 结束时的 `phase`，即 §6.4 区分 `terminated_before_decision` 与
`gate_window_absent` 的判据输入）。
`decision_timing` **一律禁止作为特征**（附录 A 白名单不含；H-3 黑名单显式列出），
只用于 H-5 的交叉校验：`late_gate_start_step − gate_rising_edge_step` 反推的周期数必须与快照的
`steps_to_late_gate_start` 完全相等，不等即记 `snapshot_write_defect`。

新增顶层 `decision_status`（str，`"recorded"` 或 `missing:<reason>`）与 `decision_missing_reason`（str|null）。

### 6.4 `decision_missing` 的 reason code（封闭集）

- `release_not_confirmed`：本 episode 从未确认离手（⇒ 无授权步）。
- `terminated_before_decision`：在决策带之前已终止（`robot_fall` 等）。
- `gate_window_absent`：有授权步但**没有任何一步落入 `[0.45,0.55)`** ⇒ **结构性异常**（WP1 在 400/400 上证明唯一存在）。
- `snapshot_write_defect`：实现缺陷（计数器 ≠ 1、写点在 `mj_step` 之后）。

处置：`release_not_confirmed` / `terminated_before_decision` 计入 `decision_missing` 率（§7.3 H-1 阈值）；
`gate_window_absent` 或 `snapshot_write_defect` **任意一例出现即判 `protocol_incomplete`** 并停止，不折算为"缺失样本"。

### 6.5 写出格式修正（本合同附带，属 D1 代码改动的一部分）

WP1/R1 审计发现既有正式产物中 `landing_xy` 对未落台 episode 写为裸 `NaN`
（本审计在 `20261118-1910/seed64101/episodes.json` 实测 8 处；`jq-1.7` 与 Python `json` 可容忍，
但裸 `NaN` **不是 RFC 8259 合法 token**，严格解析器（ECMAScript `JSON.parse`、`serde_json`）会整体拒绝）。
本合同规定：**WP2 新产物**中缺失量一律写 `null` + 伴随 `*_status` 字符串字段；
分析脚本读旧归档时显式 `parse_constant` 归一化为 `NaN`。
**不重写、不覆盖任何既有产物**；此改动不改变任何数值语义（R-gate 用 `landing_xy` 时按 `null↔NaN` 等价映射比对）。

### 6.6 episode 记账规则（防 EXP-008/009 式偏差）

- 每个 run 目录的 `manifest.json` 必须同时写 `declared_episode_total`（本合同数）与
  `simulated_episode_total`（实际数，含所有失败重试）；二者不等必须在 `report.md` 单列"预算记账偏差"。
- 失败桶重跑 = 新目录 `attempt=2`，计数入 `simulated_episode_total`；**禁止**用新样本填进旧目录或跨 seed 弥补。
- **单测步数与研究 episode 分开记账**：单元测试（含 §8 S1a 列出的 T 集条目）产生的短 episode 记录为
  `test_step_total`，不占 295 预算，但必须在 manifest 中给出数量与测试通过状态。

---

## 7. 指标与验收

### 7.1 硬门槛与结论上限

任一硬门槛（H-1…H-10）失败 ⇒ **不得宣布"信息足够"**，按 §9 分支处理。
全部通过 ⇒ 结论上限为 `Supported: decision-time state carries predictive information beyond |release_velocity|`
（**不**是 G1 相关结论，**不**授权 PPO，**不**授权 MPC 实现）。

### 7.2 主要指标（预注册）

对每个 held-out fold `f ∈ {64301, 64302, 64303}`（训练集 = 另两 seed 160 集）：

- `RMSE_XY(model, f) = sqrt( mean( (x̂−x)² + (ŷ−y)² ) )`，均值取该 fold 内**有效落点** episode，
  同时记录 `n_valid(f)` 与 `landing_coverage(f) = n_valid / 80`（分母 = 全部完整 episode，F15）。
- **主要判据** `Δ(f) = 1 − RMSE_XY(M4, f) / RMSE_XY(M2, f)`。
- 次要对同样本比较：`Δ_vs_M3(f) = 1 − RMSE(M4)/RMSE(M3)`、`Δ_vs_M1(f)`。
- 逐轴另报 `RMSE_X`、`RMSE_Y` 与 `RMSE(landing_error)`（辅助，不作门槛）。

### 7.3 硬门槛（全部预先固定）

| # | 判据 | 失败含义 |
|---|---|---|
| **H-1 覆盖** | 每 seed 恰 80 集、3 个 formal seed 齐全；每 fold `decision_snapshot` 写入尝试率 100 %、`decision_missing` 率 ≤2 %/fold 且每条带 §6.4 reason code；`gate_window_absent`/`snapshot_write_defect` = 0；每 fold `landing_coverage ≥ 0.90` | 协议无效（不能用幸存样本宣布通过） |
| **H-2 记录惰性（位级回归）** | §6.2 R-gate **15** 字段差严格 `== 0.0`（按 §6.2 的 `null↔NaN` 映射），且 `residual_step_log`/`decision_snapshot_log` 开关对比下 `qpos/qvel/ctrl` 位级相同 | 新增记录改变了物理轨迹 ⇒ 数据不可比 |
| **H-3 无未来泄漏 & 零动作** | 分析器断言：特征矩阵列名 ∈ 附录 A 白名单 ∧ 与 WP1 §6 禁止清单交为空 ∧ `decision_timing.*` 任何字段未出现在特征中 ∧ 快照内 `commanded_action` 全 `== 0.0` ∧ 全程 commanded residual `== 0.0` ∧ `release_*` 副本与顶层一致（差 `== 0.0`） | 预测增益可能是标签泄漏 |
| **H-4 快照唯一** | 每个 `recorded` episode 的快照计数器 `== 1`；写点在任何 `mj_step` 之前（单测 T6 必须通过且实现有断言） | 决策时刻语义被污染 |
| **H-5 时序分离** | 分析集中 100 % episode 的 `steps_to_late_gate_start ≥ 1`（等于 1 的分层另报）；且与 `decision_timing` 反推的周期数逐 episode 严格相等 | 决策时刻与动作生效混叠 |
| **H-6 主要增益** | `Δ(f) ≥ 0.20` 在 **≥2/3** fold 成立 | 状态相对标量无足够增量信息 |
| **H-7 无 fold 恶化** | 全部 3 fold 满足 `RMSE(M4,f) ≤ 1.05 × RMSE(M2,f)` | 增益跨 seed 不稳定 |
| **H-8 安慰剂** | 快照特征做 **fold 内行置换**（随机种子固定 20261119）后重训：`Δ_perm(f) ≤ 0.05` 在 ≥2/3 fold；若置换后仍达 20 % ⇒ 判增益来自拟合自由度/全局均值而非状态 | 假增益 |
| **H-9 非身份依赖** | 白名单内**不含**任何 `seed`/`run_id`/`condition` 标识（H-3 已断言）；另在同一 seed 内做"块留出"（train/test 同 seed，连续 20 集块交替）：若同 seed 内的 `Δ_within` 比跨 seed 的 `Δ(f)` 高出 >10 pp ⇒ 判定增益部分来自运行身份记忆，H-9 失败 | roadmap §6.6"增益不只来自 seed/run 标识" |
| **H-10 分层一致** | 所有 WP2 run 的 `drop_serve.py`/`cfg` 哈希 == `hash_layer_d.json`；未与层 B/C/更早数据混池；每 seed 独立进程且 `num_envs=1`；`git_available=false` 已记录 | 证据不可复核 |

### 7.4 辅助诊断（不得取代 H-6/H-7）

1. **预注册消融阶梯**（同一 ridge 流程、同一 fold）：`M2` → `M3` → `M4` → `M4∖S_block`（去掉相对位/速）→
   `M4∖(S4,S5)`（去掉拍面运动）→ `M4∖S12`（去掉 `steps_to_late_gate_start`）。
   用途：指出信息承载通道，供 WP3/WP4 设计；**不用于宣布通过**。
2. 分类（`legal_serve` / `net_contact` / `landed`）：分母 = 全部完整 episode，
   报告 ECE（10 bin，预注册）、Brier、`recall@0.5`、PR-AUC 与混淆矩阵；跨 seed 逐 fold。
   **报告制，无门槛**；任何"分类器可用于安全预筛"的说法必须另立合同。
3. 分层：`steps_to_late_gate_start == 1` vs `≥ 2`（对应 §0.2 O3 的 9 % 尾部）分别的 `Δ(f)`。
4. 尾部：`landing_error` P90、`n_valid` 少的 fold 的失败原因分布。
5. 快照字段自身分布：`tt_contact_est`、`n_dot`、`‖ball_vel_rel_racket‖`（回答 WP1 U4——首次给出 C1 时刻球/拍几何，
   这是本合同对 WP1 未测项的直接补齐）。

### 7.5 门槛可达性核算（正式运行前完成，写入分析 manifest）

成对逐 episode 平方误差差的 bootstrap（2 000 次，种子固定 20261119）给出每 fold `Δ(f)` 的 95 % CI；
同时按近似式 `SE_rel[RMSE 比] ≈ 1/√(2 n_valid)` 给出抽样 sd 的先验估计
（`n_valid ≈ 78` ⇒ ≈ **8.0 %**）。据此在报告中明确写出：
H-6（20 %、≥2/3 fold）在真实降幅 30 % 时约为可达事件，在真实降幅 ≈20 % 时接近抛硬币；
**该数值不因此调整**——灰区结果走 §9 分支 2（一次预注册修订），不做事后重解释。
（这是 WP0-A 从 EXP-009-R2 学到的教训的制度化：先算可达性，再决定是否落盘正式结论。）

---

## 8. 执行阶段与预算

| 阶段 | 内容 | episodes | 上限/预计墙钟 |
|---|---|---:|---|
| **S1a 实现**（0 ep） | D1 + D6 + §6.5 写出修正 + 新单测 `test_decision_snapshot_interface.py`（覆盖 T2/T3/T4/T6/T7/T9/T10/T11）；既有 22 个相关测试全部重跑并记录 | 0 研究 ep（`test_step_total` 另记） | 2.0 h |
| **S1b 冻结物**（0 ep） | `hash_layer_d.json`、`frozen_feature_manifest.json`（附录 A 哈希）、分析脚本 `analyze_release_state_observability.py`（先写死再采样） | 0 | 0.5 h |
| **S2a** | R-gate + schema smoke，seed 64101 | **15** | 5 min |
| **S2b** | quick screen，seed 64311 | **40** | 5 min |
| **S2c** | formal 3 seed × 80（3 并行进程） | **240** | ≈10 min（吞吐实测 2.5 s/ep/进程） |
| **S3** | 离线 LOSO 分析 + 报告（确定性复算，0 ep） | 0 | 0.5 h |
| 合计 | | **295** | **40 min（采样）** / **总预算 3.0 h** |

- **提前停止**：NaN/inf 未定义字段、单测失败、R-gate 非零差、`gate_window_absent`>0、覆盖缺桶、
  H-3 断言失败、进程崩溃无法在 `attempt=2` 内恢复。
- 到时间/算力上限时：交付已有原始结果 + 未完成原因，不追加未批准运行。
- S2a/S2b 未通过 ⇒ **不得进入 S2c**（不做"边采边改协议"）。

## 9. 判读分支（先命中先定）

1. **协议或记录无效**（H-1/H-2/H-3/H-4/H-5/H-10 任一失败）：停止，本批数据整体不沿用；
   修订实现/协议后新建 `EXP-20261119-010-R1`，重新采样；**不**混合新旧池。
2. **有增益但不足或不稳**（H-6 或 H-7 未达，且 H-8/H-9 通过）：进入 roadmap §6.7"改善但不稳定"档，
   **只允许一次预注册修订**，且必须新合同获批。修订内容预先固定为二选一（不得临场发明）：
   (a) 决策带改为 `[0.35, 0.45)`（即 C3/C4 家族，O3 尾部归零）；或 (b) M4 改为 M4 的线性+二阶低阶项形式（不含交互项）。
   修订只重跑 S2b+S2c（新 seed 64304–64306），预算另计并需再批准。
3. **无改善**（`Δ(f)` pooled < 0.05，或 H-8 失败 ⇒ 增益不可归因于状态）：按 roadmap §11.3/§18 终局 3，
   **停止 MPC/PPO 控制器路线**（回到释放源物理或可观测状态本身），WP3 不 Draft，PPO 保持 `NO-GO`。
4. **全部硬门槛通过**：结论 `Supported`（§3 边界内），产出 WP3 合同 `EXP-20261119-011` 的 `Draft`
   （单关节 shoulder yaw 小幅响应辨识，roadmap §7.3），**不自动进入 WP3 执行**；
   PPO 重入条件（roadmap §12）不因本合同通过而满足。

## 10. 允许与禁止

### 允许（若获批）

- 修改文件（仅 S1a）：`source/.../tasks/drop_serve.py`（D1 快照写点、D6 gate 上升沿/late-gate 记录、
  §6.5 严格 JSON 写出）、`source/.../tasks/drop_serve_cfg.py`（新增旗标默认 `False` + 快照 schema 常量）。
- 新建文件：`scripts/mujoco_rl/test_decision_snapshot_interface.py`、
  `scripts/mujoco_rl/collect_release_state_observability.py`、
  `scripts/mujoco_rl/analyze_release_state_observability.py`、本合同产物目录
  `artifacts/drop_serve/release_state_observability/EXP-20261119-010/**`。
- 命令类型：单测、只读哈希与统计、采样 driver、离线分析。
- 并发规则（roadmap §13.3）：S1a 期间**只有一个 Agent** 可编辑上述两个环境文件；
  S2 采样期间**禁止**修改任何被 manifest hash 绑定的文件；不同 run 目录不得共享写入。

### 禁止

- 任何 PPO 训练/checkpoint 选择；任何 WP3 动作探针；任何 MPC 闭环；任何 held-out seed（65001–65003）。
- **D2–D5（新增 obs 通道、修正 `obs[23:26]` 语义）**——本合同明确不做，属 WP4 前置，需另行批准。
- 修改物理参数（摩擦/`solref`/`condim`/kp/kv）、事件状态机、reward/termination 语义、指标分母口径。
- 覆盖或改写正式 reference bank、任何既有 `episodes.json`/报告/合同（含其 SHA256）。
- 增加模型（>4）、数据驱动特征选择、事后移动决策时刻、用 screen/64101 数据参与拟合或选参。
- 用 `residual_authorized_steps[*]`、`prestrike_*`、`landing_*`、`failure_reason`、`episode_length`、
  `run_id`/`seed`/条件标签作为特征（WP1 §6 禁止清单为唯一权威）。
- 修改本合同验收门槛或预算（**只有用户可改**）。
- 采到结果后自动进入 WP3/WP4，或据本结果宣布 G1/精度改善。

## 11. 交付物

1. `hash_layer_d.json`（层 D 双哈希 + 层 C 原哈希）；`frozen_feature_manifest.json`（附录 A 哈希，先于采样）；
2. 各 run 目录：`manifest.json`（合同 ID、命令、代码/资产哈希、seed、`declared` vs `simulated` episode 记账、
   `test_step_total`、`git_available=false`）、`episodes.json`（严格 JSON，缺失写 `null`）、`metrics.json`、`run.log`；
3. `analysis/{metrics.json, per_fold.csv, placebo.csv, ablations.csv, calibration.csv}`；
4. `report.md`（`RUN_REPORT_TEMPLATE.md` 格式，含 §16 九项）；
5. 对 `docs/research_agent/PROJECT_STATUS.md` 的**建议补丁文本**（不直接改状态页，不写研究路线决策）；
6. 对 WP1 未测项 U4/U5 的直接回答（C1 时刻球/拍几何分布、`decision_missing` 真实率）。

## 12. 批准记录

- **当前状态：`Approved (A level only)`。B/C 级未批准。** S1a/S1b 已获用户明确指令执行；
  **S2a 及任何仿真采样、WP3、MPC、PPO 均未获批准，不得启动。**
- 批准范围分三级，用户可只批前两级：
  - **A 级（0 ep）**：S1a+S1b，即 D1/D6/严格 JSON 实现与单测（**涉及两个禁止编辑文件，必须单独授权**）；
  - **B 级**：S2a R-gate + schema smoke（15 ep，seed 64101）；
  - **C 级**：S2b+S2c 采样与分析（280 ep）。
- **批准日期：2026-11-19**　**批准范围：A 级（S1a + S1b，0 个研究 episode）**
- 用户批准原话（逐字，2026-11-19）：

  > 批准 `EXP-20261119-010-release-state-observability-v2` 的 A 级范围，不批准 B/C 级。
  > 1. D-1 采用方案 (a)：`swing_speed_ff_gain=-2.0`、`release_speed_ff_gain=0.0`、reference SHA256 `17166c30…`、中心目标 `[2.47, 0.0]`。
  > 2. D-2 采用方案 (c)：未来 WP5 先让 MPC residual 叠加在 `-2.0` 前馈之上，WP6 前再决定是否测试 MPC-only。
  > 3. 批准 D-3 状态页措辞修正，并按 `R2_SCREEN_CLOSEOUT_AUDIT.md` §10 的补丁更新 `PROJECT_STATUS.md`。
  > 4. 同意将 D2–D5 推迟到 WP4；EXP-010 只实现 D1 决策快照、D6 gate/late-gate 步号、严格 JSON 写出和对应单元测试。
  > 执行 S1a/S1b，保持 0 个研究 episode。完成后停止并提交：代码及资产 SHA256、测试结果、`hash_layer_d.json`、冻结特征清单、分析脚本、改动前后零动作等价性的静态说明。不得启动 S2a、任何仿真采样、WP3、MPC 或 PPO。

- **三项确认的裁定结果**：
  1. **D-1 基准臂：方案 (a) 确认** ⇒ §4.2 F8/F8b、§4.3、§7.5 全部按 `swing_speed_ff_gain=-2.0` +
     `release_speed_ff_gain=0.0` + reference `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246`
     + `fixed_target=(2.47, 0.00)` 冻结，无需重写。
  2. **D-2：方案 (c) 分阶段确认**（WP5 的 MPC residual 叠加在 `-2.0` 前馈之上；WP6 前再决定是否测 MPC-only）。
     本合同不实现控制器，此裁定只约束 WP4 建模目标与后续合同。
  3. **D2–D5 推迟到 WP4 确认** ⇒ 本合同只动记录，`obs`（50 维）逐位不变，既有策略输入零风险。
- **用户同时裁定的验收要点（A 级）**：只改两个合同允许的环境文件与新建工具文件；原 50 维 observation 完全不变；
  不改物理、reference、奖励、事件链、终止逻辑；决策快照每 episode 最多写一次；快照发生在接触前且不含
  `prestrike_*`、落点、失败原因等未来信息；新增测试与既有相关回归全部通过；JSON 不再输出裸 `NaN`；
  产出层 D 代码哈希与冻结特征清单；研究 episode 计数必须为 0。**当前 PPO 继续保持 `NO-GO`。**
- **执行期文本修正（2026-11-19，A 级执行中登记；不移动任何门槛、阈值、预算、白名单或结论口径）**：
  1. §6.3：`gate_rising_edge_step / late_gate_start_step / authorized_step_count` 从"决策步写入"的
     `decision_snapshot` 移到 episode 结束时写的顶层 `decision_timing`，并显式列入特征黑名单（附录 A、H-3）。
     理由：这三项在决策步尚不可知，放在快照字段表里与同表的"写入时刻"列自相矛盾。
     快照仍保留开环可推导的 `steps_to_late_gate_start`（S12，白名单不变）。
  2. §7.3 H-2：R-gate 字段数笔误 `12` → `15`，与 §6.2 已核实的字段清单一致。
  3. §7.3 H-3/H-5：新增"`decision_timing` 不入特征"与"`steps_to_late_gate_start` 与 `decision_timing`
     反推周期数逐 episode 严格相等"两条断言——属把已有门槛写清，不设新数值阈值。
  4. §6.3：顶层 `decision_timing` 增加 `terminal_phase`。理由：§6.4 的 reason code 需要一个"该
     episode 是否走到过决策带"的判据，而它只能在 episode 结束时确定；本项属**分类输入**，
     已随 `decision_timing` 一并列入特征黑名单（附录 A、H-3），不新增任何数值门槛。
  5. §6.3：传感器地址改为"按 **name** 运行时解析"。原文写死 `108/111`，但地址依赖传感器拼装顺序，
     写死是隐性失效点。实测 `right_racket_framelinvel`=108、`right_racket_frameangvel`=111，与原文一致；
     代码只按名字取址，地址仅作为实测记录保留。**门槛、阈值、预算、白名单、结论口径均未移动。**
  这些修正须在层 D 哈希生成之前完成，使 `hash_layer_d.json` 与本文件文本一致。

### 12.1 S1a 实测结论（2026-11-19，0 个研究 episode）

证据：`artifacts/drop_serve/release_state_observability/EXP-20261119-010/s1a_test_report.json`
（`stage="S1a"`、`research_episodes=0`、`test_step_total=899` 个测试控制窗口，seed 20261119）；
测试：`scripts/mujoco_rl/test_decision_snapshot_interface.py`，**29 条全部通过**；
既有相关回归 `pytest tests scripts/tests`：**283 passed + 7 subtests passed**。
`scripts/mujoco_rl/test_drop_serve_env.py` 与 `tests/test_drop_serve_env.py` 同名，两个目录不能在
同一次 pytest 收集中共存（pre-existing 命名冲突，非本合同引入），已分别单独运行确认。

1. **传感器坐标系（附录 A 末尾遗留问题）已由 T2 判定**：MuJoCo 3.1.6 下
   `framelinvel` 与 `frameangvel` **两者都是世界系**。判据是把决策步的 `qpos/qvel/ctrl`
   复制到一块临时 `mjData`、`mj_forward` + `mj_jacSite` 求独立真值：
   世界系真值差 `1.39e-16 / 4.44e-16`（容差 1e-12 内），site 系真值差 `0.2526 / 1.8463`。
   ⇒ 附录 A 中 S5 `racket_site_angvel_site` 的"site 系"语义**不变**，但其实现是
   `site_xmat.T @ 原始读数`，即"由世界系读数旋转到 site 系"。按附录 A 末尾的规定，
   **只改文档表述、不改语义**，S4/S5 定义与白名单保持原样。
2. **一拍子步滞后（T2 新断言）**：`mj_step` 之后 `site_xpos/site_xmat/sensordata` 相对积分后的
   `qpos/qvel` 滞后一个物理子步（实测 Δpos 2.6e-6 m、Δxmat 2.1e-5、Δsensordata 5.7e-5）。
   快照**刻意保留**该滞后，因为层 C 的 50 维 `obs` 正是由同一滞后后的缓冲构造，
   记录与策略所见状态因此逐位同源；不做"提前半拍"的修正（那会引入策略未看过的状态）。
3. **F14 条件式 `n_dot` 的**前件不成立****：三个 episode 的 `n̂·(p_ball − p_site)` 符号恒为 **−1**
   （`n_dot` = −0.1630 / −0.1541 / −0.1549 m），即决策步球在 `n̂`（site **+Y**）指向的**背面**。
   ⇒ 保留带符号原值，不取绝对值、不做符号翻转（F14 的条件分支未被触发）。
4. **附录 B 字面实现，其实测含义见 D-4**：`tt_contact_est` = 0.13264 / 0.12261 / 0.12184 s，
   而实测接触窗为决策步后 `(0.060, 0.080]` s（reference `t_hit=0.14` ⇒ 名义剩余 0.0603 s）。
   冻结拍面公式**一致高估剩余时间**，中位超出 +0.0426 s（跨 episode 散布 0.0108 s），0/3 落入区间。
5. **严格 JSON（§6.5）已落地并被测试覆盖**：`json_safe` 递归把非有限浮点写为 `null`；
   `write_strict_json` 用 `allow_nan=False` 且**目标存在即抛错**，从不覆盖既有产物；
   R-gate 比对把 `null`、裸 `NaN`、全 `NaN` 向量一律归一为"同一种缺失"（`_rgate_missing`），
   避免旧归档 `[nan, nan]` 与新产物 `[null, null]` 被误判为一致——原实现经此路径产生过**假通过**。
6. **写出尝试率改为实测**：`decision_accounting` 的 `snapshot_write_attempt_rate` 不再硬编码 1.0，
   而是 `attempts/total` 实测；空列表、无 `decision_status` 的 episode、开集 reason code 全部 raise。
7. **驱动缺陷由单测暴露并修复**（三条，均不改变研究语义）：`max_steps` 曾被当成"每 episode 步数"
   （预算实为总窗口数，已改 `max(400, episodes × 200)`）；`run_rgate` 曾在归档侧也缺字段时静默跳过；
   `_rgate_delta` 的向量分支曾把 `[nan,nan]` 与 `[nan,nan]` 判为相等。

### 12.2 D-4（新增，**待用户裁定**，S2a 之前必须定稿）

- **发现**：附录 B 预注册的冻结拍面公式在实测上是**撞击剩余时间的高估**，且高估方向一致、幅度
  大于 2 个控制周期。原因在物理上明确：公式忽略拍面**加速度**，而挥拍段拍面正是加速迎向球；
  决策步 site 速度仅 0.285–0.381 m/s，到接触时远大于此。球法向接近速度
  `v_ball·n̂` = 0.768–0.851 m/s，加入 site 速度后 `（v_ball − v_site)·n̂` = 1.006–1.022 m/s，
  仍不足以解释剩余 0.06 s 的接触。
- **可选修正已量化**（同一套只读诊断，均在测试侧，未改动环境语义）：

  | 变体 | 中位超出上界 | 散布 | 落入实测区间 |
  |---|---:|---:|---:|
  | `literal`（附录 B 原样，已实现） | **+0.0426 s** | 0.0108 s | 0/3 |
  | `site_velocity`（把 `v_ball` 换成 `(v_ball − v_site)`） | +0.0310 s | 0.0042 s | 0/3 |
  | `plane_no_radius`（再加去掉 `r_ball` 偏置） | +0.0195 s | 0.0045 s | 0/3 |

  后两个变体只用到**已录制且在白名单内**的量（S4 `racket_site_linvel_world`），不需要新传感器。
  **但没有任何变体能把剩余时间压进实测区间** ⇒ 冻结拍面类公式本质上不能当倒计时用。
- **本合同不擅自改附录 B**：当前层 D 实现即字面预注册式，`tt_contact_est`（S10）仍在 42 维白名单内，
  H-3/H-6 口径不变。
- **裁定选项（请选一）**：
  - **(a) 保持原样 + 记入语义边界（推荐）**：`tt_contact_est` 只称"决策时刻可算的确定性接触几何量"，
    WP3 报告与分析脚本**禁止**把它解释或打印成 "time to impact"；其近常量偏差由回归系数吸收，
    因此 H-6 的增益**不得**归因为"模型知道了撞击时刻"。零代码改动，层 D 哈希与本文一致。
  - **(b) 换成 `site_velocity` 变体**：偏差从 0.043 s 降到 0.031 s、散布降到 0.004 s（更适合作特征），
    但属 S10 语义变更 ⇒ 需重冻附录 A/B、重跑 S1a、重生成层 D 哈希，且仍不是倒计时。
  - **(c) 交给 WP4/WP5**：WP3 按 (a) 走，建模阶段用拍面加速度/整条挥拍参考拟合剩余时间，
    届时再决定 MPC 是否使用显式撞击时刻。
- **未定稿前的处置**：S2a 之前若 (a) 被采纳或用户明示，则本合同无需改动；若选 (b)，
  须以修订合同（v3）承载，不得在执行中顺带改公式（AGENTS.md §4）。

### 12.3 S1b 冻结物（2026-11-19，0 ep）

`artifacts/drop_serve/release_state_observability/EXP-20261119-010/`：

| 文件 | 作用 |
|---|---|
| `hash_layer_d.json` | 层 C 改动前哈希、层 D 改动后哈希、§12.1 三项实测结论、S1b selftest 摘要与 11 条反向控制、D-3 状态页补丁登记、待裁定项 D-4 |
| `frozen_feature_manifest.json` | 附录 A 42 维白名单的**唯一机读真源**（由分析器 `FEATURE_BLOCKS` 生成）、`whitelist_sha256`、M1–M4 定义、拟合口径、H-3 黑名单 |
| `s1b_selftest.json` | 分析器合成数据自检（**0 个仿真 episode**）：全部 10 个门槛在合成"有信息"世界上通过并落到 branch 4，11 条反向控制全部可失败 |
| `freeze_exp010_layer_d.py`（`scripts/mujoco_rl/`） | `hash_layer_d.json` 的**可复算生成器**：只读证据文件 + 磁盘实时哈希 + 合同文本哈希，不开仿真；`write_strict_json` 拒绝覆盖，旧记录一律改名保留 |
| `s1b_hash_layer_d_draft1.json` | 第一次生成的层 D 记录（其 `contract_sha256` 对应 §12.4 之前的合同文本），保留不删 |

- **白名单 SHA256**：`8000f7ff9dd88f3fceb1b339a97de2d6765e0f6ded99c31d3a2db9cd9e9480e6`
  （`FEATURE_BLOCKS` 16 块 / 42 维的规范化 JSON 串）。任何特征增删改都会改变此值 ⇒ 必须走修订合同。
- **层 D 记录的自绑定**：`post_change_sha256` 含生成器自身的哈希；`contract_sha256` 是**生成时**的合同文本哈希。
  因此本合同在层 D 冻结之后不得再改正文——若必须改，须先改名保留旧记录、再重跑 `--selftest` 与单测、重新生成。
  `check_layer_d_binding()` 在任何采样前比对磁盘与冻结值，漂移即拒绝采样。
- **分析器预注册口径**（写在代码头，采样后不得再调）：原始列不标准化、截距不被惩罚、
  ridge α 由 **5 段连续内折**在固定 `logspace(-6,6,25)` 网格上按联合 SSE 选取、
  bootstrap 2000 次、置换与 bootstrap 随机种子 `20261119`、H-8 置换**整行 42 维**（含 R 块，
  否则安慰剂仍保留 M3 的真信息，测的就不是"H-6 的增量"）、H-9 用同 seed 内 20 集连续块交替。
- **§11 交付物 3 已实现**：`analysis/{metrics.json, per_fold.csv, placebo.csv, ablations.csv,
  calibration.csv}` 由 `write_analysis_artifacts()` 产生；selftest 用临时目录跑通同一路径并校验
  表头宽度与行完整性（CSV 单元格内逗号一律替换为 `;`，不允许出现 ragged row）。
- **H-2/H-4 的执行位置**：这两项的"物理位级一致"与"写点在 `mj_step` 之前"由单测 T3/T6 承担，
  分析器只复核 S2a 归档的 R-gate 结果与 `decision_band_hit_count`，**不重跑任何物理**。
- **分层一致性核验**：`base_env.py / adapters.py / serve_metrics.py / center_residual_baseline.py /
  三个 XML / reference bank` 的 SHA256 与 §4.1 逐一致（见 `hash_layer_d.json` 的
  `layer_c_unchanged_verified`），即 A 级改动面严格限于 §10 允许的两个文件。

### 12.4 D-3 状态页修正已应用（2026-11-19）

按批准项 3，`docs/research_agent/PROJECT_STATUS.md` 已按
`docs/research_agent/audits/R2_SCREEN_CLOSEOUT_AUDIT.md` §10 补丁 (a)(b)(c)(d) 更新，并在两处**只向当前事实对齐**、
不放宽任何限制的偏差（如实登记）：

1. 补丁 (a)/(b)/(c) 原文写"EXP-20261119-010 已 Draft，未获批、未执行"。该措辞撰写于批准之前，
   现改为**实际状态**：仅 A 级获批且 S1a/S1b 已执行（0 ep），B/C 与 S2a 未获批准。
2. 补丁 (b) 的 baseline 条目原文写"措辞需修正，待批 D-3"。D-3 已批准，故改为"措辞已按 D-3 修正，见 §2"，
   并同步改写 §2 的"默认补偿"行（代码默认值 `-2.0`/`0.0` 的区分 + 冻结工作点）。
3. 补丁 (c) 为"整体替换 §6"，原文未保留 §6 末尾的"不启动以下工作"清单。**清单全部保留**（不删除既有禁止项），
   并按本次裁定补入"MPC 实现（WP4/WP5，需另批）、WP3、任何 S2a 及以后的仿真采样"两行。
4. §3 新增一段 `EXP-20261119-010 A 级执行（S1a/S1b，0 个研究 episode）`，记录 A 级交付物、
   `test_step_total=899` / `research_episodes=0`、29 条新测 + 283 条既有回归、冻结物路径，
   并显式声明：**以上均为测量器械层交付，不构成 H1–H10 的任何判定**。
5. §5 表在补丁 (d) 两行之外未增删条目；G1 仍 `In progress`，正式 PPO 仍 `NO-GO`，held-out 65001–65003 仍未触碰。

---

## 附录 A　M4 特征白名单（42 维，采样前冻结）

| 块 | 字段 | 维 | 坐标系/单位 |
|---|---|---:|---|
| R1 | `release_pos` | 3 | world, m |
| R2 | `release_vel` | 3 | world, m/s |
| R3 | `t_rel_at_decision` | 1 | s |
| S1 | `ball_pos_world` | 3 | world, m |
| S2 | `ball_vel_world` | 3 | world, m/s |
| S3 | `racket_site_pos_world` | 3 | world, m |
| S4 | `racket_site_linvel_world` | 3 | world, m/s |
| S5 | `racket_site_angvel_site` | 3 | site, rad/s |
| S6 | `ball_pos_rel_racket` | 3 | racket site frame, m |
| S7 | `ball_vel_rel_racket` | 3 | racket site frame, m/s |
| S8 | `face_normal_world` | 3 | world, 单位向量（= `site_xmat[:,1]`） |
| S9 | `n_dot` | 1 | world, m（带符号） |
| S10 | `tt_contact_est` | 1 | s |
| S11 | `phase` | 1 | 无量纲 |
| S12 | `steps_to_late_gate_start` | 1 | 控制周期数 |
| S13 | `q_ref_right_arm` | 7 | rad |
| — | **合计** | **42** | + 截距 |

白名单不含：`seed`、`run_id`、`condition`、`episode_index`、任何事件/落点/失败字段、`prestrike_*`、
`t_hit`、`residual_authorized_steps[*]`、`episode_length`、`decision_timing.*`（含 `gate_rising_edge_step`、
`late_gate_start_step`、`authorized_step_count`、`decision_band_hit_count`——episode 结束才可知，见 §6.3 修正）。
传感器读数的坐标系（site 系 vs world）
由新单测 T2 在已知 `site_xmat` 旋转下断言确定，并把结论写入 `hash_layer_d.json`；
若与 S4/S5 假定不符，**改 schema 文档而非改语义**，且必须在 S2a 之前定稿。

## 附录 B　`tt_contact_est` 的预注册公式

拍面在决策步冻结（一阶近似），求最小正根 `τ`：
`n̂ · (p_ball + v_ball τ + ½ g τ² − p_site) = r_ball`，`g = (0, 0, −9.81)`（`cfg:109`，编译期已核对）。
闭式：`a = ½ g·n̂`，`b = v_ball·n̂`，`c = (p_ball − p_site)·n̂ − r_ball`；
`a ≈ 0` 时退化为一元；判别式 < 0 或无正根 ⇒ `null` + `tt_contact_status="no_positive_root"`。
仅使用当前状态与常量；不使用 `t_hit`、不使用未来步状态 ⇒ 满足 WP1 §6。
**实测含义（S1a T10，见 §12.1 第 4 条与 §12.2 D-4）**：本式一致**高估**剩余时间，中位
`+0.0426 s`（>2 个控制周期），因为冻结拍面忽略了挥拍段的拍面加速度。在用户对 D-4 作出裁定前，
本式按字面实现与使用，`tt_contact_est` **不得**被解释或表述为"到撞击的时间"。

## 附录 C　与 roadmap §6.6 的对应及本合同的具体化/偏离声明

| roadmap §6.6 原文 | 本合同落点 | 是否偏离 |
|---|---|---|
| 字段覆盖 100 %，无未来信息泄漏 | H-1 + H-3 | **具体化**：`decision_snapshot` 的"写入尝试率 100 %"，允许 ≤2 %/fold 的 `decision_missing`（带封闭 reason code）。理由：接触前终止/未离手在物理上合法，roadmap 字面 100 % 会把合法病态 episode 记成协议失败 |
| 决策时刻距 late gate ≥1 控制周期 | H-5（100 %）+ 分层报告 | 无偏离（`>1` 会引入带位移，违反 §5.3"不得事后移动"） |
| 完整状态模型在 ≥2/3 held-out folds 上相对 release-speed 基线把 landing XY RMSE 降 ≥20 % | H-6，基线 = **M2**，指标 = `RMSE_XY` 定义于 §7.2 | 无偏离 |
| 任一 fold 不得恶化 >5 % | H-7 | 无偏离 |
| Legal/Net 校准与召回同时报告 | §7.4.2（报告制，无门槛） | 无偏离；分类器不得单独用于安全预筛结论 |
| landed-only 回归须同报全 episode 落台覆盖 | H-1（`landing_coverage ≥ 0.90`）+ §7.2 逐 fold 报告 | **加强**：覆盖 <0.90 视为协议问题而非仅备注 |
| 消融证明增益不只来自 seed/run 标识 | H-8（置换安慰剂）+ H-9（同 seed 块留出） | **加强**：roadmap 只要求"排除 ID"，本合同加两个可失败的安慰剂检验 |
| 正式样本不足或字段缺失 ⇒ 协议失败 | H-1 + §9 分支 1 | 无偏离 |

## 附录 D　可复算命令（只读）

```bash
# 层 C 基准哈希（改动前必须与 §4.1 完全一致）
sha256sum source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py \
          source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py \
          artifacts/drop_serve/physical_grasp/center_reference_natural_arm_swingy_n00358_hitx_n00545.json

# R-gate 参照存在性与裸 NaN 现状（§6.5）
python3 - <<'PY'
import re
p='artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json'
s=open(p).read(); print('bare NaN tokens:', len(re.findall(r'\bNaN\b', s)))
PY

# S1a 单测（0 研究 episode；会重写 s1a_test_report.json，该文件由测试集拥有）
python -m pytest scripts/mujoco_rl/test_decision_snapshot_interface.py -q

# 既有相关回归（注意 tests/ 与 scripts/mujoco_rl/ 有同名 test_drop_serve_env.py，须分开收集）
python -m pytest tests scripts/tests -q

# S1b 分析器自检（纯合成数据，0 仿真 episode）与冻结清单生成
python scripts/mujoco_rl/analyze_release_state_observability.py --selftest
python scripts/mujoco_rl/analyze_release_state_observability.py --emit-manifest

# 层 D 一致性与白名单哈希（采样前必须与 hash_layer_d.json 完全一致，否则 driver 拒绝采样）
python - <<'PY'
import json, sys
sys.path.insert(0, "scripts/mujoco_rl")
from collect_release_state_observability import layer_d_hashes, RUN_ROOT
frozen = json.loads((RUN_ROOT / "hash_layer_d.json").read_text())["post_change_sha256"]
now = layer_d_hashes()
print("layer D matches:", all(frozen[k] == v for k, v in now.items() if k in frozen))
manifest = json.loads((RUN_ROOT / "frozen_feature_manifest.json").read_text())
print("whitelist sha256:", manifest["whitelist_sha256"], "m4_dim:", manifest["m4_dim"])
PY

# 重新生成层 D 记录（只读证据 + 磁盘哈希 + 合同文本哈希；0 episode）
# 注意：write_strict_json 拒绝覆盖 ⇒ 必须先把旧记录改名保留，再运行本命令。
mv artifacts/drop_serve/release_state_observability/EXP-20261119-010/hash_layer_d.json \
   artifacts/drop_serve/release_state_observability/EXP-20261119-010/s1b_hash_layer_d_draftN.json
python scripts/mujoco_rl/freeze_exp010_layer_d.py
```

`check_layer_d_binding()` 的跟踪集是 §10 允许改动的两个环境文件加四个新建工具文件（生成器自身
只在 `post_change_sha256` 里留档，不参与采样前比对）；合同文本哈希与状态页哈希由生成器逐次记录，
用于验证"冻结后文本未再变动"。
