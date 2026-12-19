# EXP-20261119-010-B：预注册修订 (b) —— 决策快照的线性 + 固定二阶平方项状态模型

```yaml
contract_id: EXP-20261119-010-B
title: 在父合同唯一一次预注册修订授权下，把 M4 从 42 维纯线性改为 42 维线性 + 35 维预先固定的二阶平方项（77 维，无交互项），检验决策时刻状态能否把 landing XY RMSE 相对 |release_velocity| 一元基线稳定降低 >=20 %
status: Draft          # 仅"起草"已获批准；采样未获批准，见 §12
created: 2026-11-19
parent_contract: EXP-20261119-010（§9 分支 2 授权的一次性预注册修订，选项 (b)）
protocol_amendment: EXP-20261119-010-P1（E1/E2/E3 口径继续生效）
supersedes: null       # 不取代任何合同；父批数据保留但不进入本批池
plan_id: ROADMAP-20261118-EXPLICIT-FEEDBACK-MPC
baseline_id: physical-grasp-v1-exp006-r4
decision_owner: user
execution_owner: agent
new_simulator_episodes_if_approved: 280   # 见 §6.1 与 §13 D-1（用户上限 280）
git_available: false
one_shot_revision: true                   # 本批失败即自动执行用户"选择 3"，不得有第三次修订
```

---

## 0. 依据、授权来源与本合同不做的事

### 0.1 授权原文（逐字，2026-11-19）

> 裁定：选择 **2——修订 (b)**。不选 (a)，暂不关闭该路线。
> 授权边界：仅批准起草新合同，暂不批准采样。保持 decision band `[0.45,0.55)`、H-6/H-7 门槛及其他协议不变。
> M4 只增加预先写死的二阶平方项，不允许交互项；合同必须列明字段和最终维数，禁止依据旧 fold 结果挑特征。
> formal seeds 固定为 `64304–64306`，总预算不超过 280 episodes；held-out seeds 继续封存。
> 这是唯一一次修订。若仍未完整通过门槛，自动执行选择 3，关闭路线，不再追加修订。
> 不授权 WP3、PPO、MPC 或其他旁路实验。

### 0.2 触发事实（只读引用，不重跑）

| 依据 | 内容 |
|---|---|
| 父合同 §9 分支 2 | "有增益但不足或不稳（H-6 或 H-7 未达，且 H-8/H-9 通过）……只允许一次预注册修订……(b) M4 改为 M4 的线性+二阶低阶项形式（不含交互项）。修订只重跑 S2b+S2c（新 seed），预算另计并需再批准。" |
| `artifacts/drop_serve/release_state_observability/EXP-20261119-010/20261119-093652_EXP-20261119-010_S3/gates.json`（SHA256 `1ff5f64d…`） | `branch: 2`；`protocol_pass: true`；H-1…H-5/H-7…H-10 `true`，H-6 `false` |
| 同目录 `report_S3.md`（SHA256 `9059da27…`） | `Δ vs M2` = 0.1811 / 0.0347 / 0.0319；`Δ vs M3` = 0.1229 / −0.0396 / 0.0052；pooled Δ = 0.0730，95 % CI [−0.0058, +0.1365] |
| `.../EXP-20261119-010/c_preflight.json`（`108344d1…`）、`c_level_approval.json`（`feef7119…`） | 上一批的三方哈希一致性与授权链模板；本合同沿用其记录格式并**加强为 fail-closed**（§8 S1a′-3） |
| `.../EXP-20261119-010/hash_layer_d.json`（文件 SHA256 `fbb3d08e…`） | 层 D 冻结哈希；本批**采样侧物理文件必须逐字节不变**（§4.2） |

### 0.3 科学理由（先验，不依赖本批任何结果）

父批 H-8（行置换安慰剂，置换后 Δ = −0.462/−0.493/−0.226）与 H-9（同 seed 块留出不高于跨 seed）通过，
说明 7.3 % 的合并增益不是拟合自由度或运行身份记忆；H-5 亦通过，说明时间裕量不是瓶颈。
剩下的直接可证伪假设是**模型形式**：弹道落点是释放/球状态的非线性函数
（`x_land = x + v_x · t_fly`，`t_fly` 由二次方程解出），接触几何量 `n_dot` 亦随间隙二次变化；
严格 42 维线性 Ridge 在结构上无法表示该类映射。修订 (b) 检验的正是这一条。

### 0.4 本合同不解决

不实现控制器（WP4/WP5）、不做动作响应辨识（WP3）、不评测策略性能（不碰 Hit@15/P6 门）、
不做 held-out 验证（WP6）、不改物理/reference/reward/事件链/`obs`、不改任何已冻结合同与产物。

---

## 1. 研究问题（唯一）

在父合同完全相同的物理、目标、噪声、决策带 `phase ∈ [0.45,0.55)`、episode 生命周期与分母口径下，
把状态模型从 M4（42 维线性）替换为 **M4b（42 维线性 + 35 维预先固定的二阶平方项 = 77 维，无交互项）** 之后，
在三个**全新** formal seed 的 LOSO 折上，`Δ(f) = 1 − RMSE_XY(M4b,f)/RMSE_XY(M2,f)` 能否在 **≥2/3** 折达到 **≥ 0.20**？

## 2. 假设与机制

- **假设 H-b**：父批 H-6 未达源于线性模型对弹道/接触几何二次结构的设定不足；补齐平方项后 `Δ(f)` 在 ≥2/3 折 ≥0.20。
- **预期机制**：落点对释放速度大小与高度/角度的依赖是二次的；`n_dot²`、相对速度平方给出接触能量类量，线性项无法合成。
- **能推翻该假设的结果**：本批 H-6 仍未达（或 H-7 恶化），且 H-8/H-9 通过 ⇒ 设定不足的解释被削弱，按 §9 分支 2 关闭路线。
- **不可由本批区分**：状态信息本身是否足够（分支 2 与分支 3 之外的情形）；控制器是否可实现；真机可迁移性。

## 3. 结论边界

- 能回答：在 `physical-grasp-v1-exp006-r4` + 中心目标 `[2.47, 0.0]` + 零 residual + C1 决策时刻，**M4b 的预测力**是否越过预注册增益门槛。
- 不能回答：任何控制律有效性、G1、精度改善、真机迁移；不能把 M4b 的增益解释为"某个物理通道起作用"（消融只作诊断）。
- 结论上限（全过时）：`Supported: decision-time state with a pre-fixed quadratic expansion carries predictive information beyond |release_velocity|`；**不**授权 WP3 执行、**不**授权 MPC、**不**满足 PPO 重入条件。

## 4. 冻结 baseline

### 4.1 继承父合同的冻结输入（逐字不变）

`docs/research_agent/contracts/EXP-20261119-010-release-state-observability-v2.md` §4 全节：
D-1 方案 (a) 操作点（`swing_speed_ff_gain=-2.0`、`release_speed_ff_gain=0.0`）、
reference bank SHA256 `17166c30ccd15af0b82543bf98cc2de80d18f4027e6dc2d9bfd7ef8dea45c246`、
`fixed_target=(2.47, 0.00)`、`opt.timestep=0.00025`、decimation 80（50 Hz 控制）、`t_post=0.17`、
late gate `[0.60,0.85)`、事件状态机与成功语义、指标分母（F15）、`obs` 50 维布局（F11）、`num_envs=1`（F10）。
快照 schema 仍为 P1 E2 的**唯一 26 键**集合；白名单产物 `frozen_feature_manifest.json`（`6211be4c…` / 白名单 `8000f7ff…`）**不变**。

### 4.2 采样侧必须逐字节不变的文件（层 D 现值）

```
source/.../tasks/drop_serve.py      93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60
source/.../tasks/drop_serve_cfg.py  9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca
source/.../mujoco_envs/base_env.py  3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47
scripts/mujoco_rl/center_residual_baseline.py 5f86d500c365c3da031974d8d77dd807b0b87afbb98bb81f0f41b78b92adc948
```

上述四个文件的哈希若与本批 manifest 记录不一致 ⇒ H-10′ 失败 ⇒ 停止，不分析。
**本批不允许修改它们**（父合同 §10 允许的编辑面在此收窄为零）。

### 4.3 本批必然改变的文件（且只改这些）

| 文件 | 现值（层 D 注册） | 允许改动内容（穷举） |
|---|---|---|
| `scripts/mujoco_rl/collect_release_state_observability.py` | `f3d3621d…` | (1) seed↔mode 允许集加入 `64304/64305/64306`（formal）、`64312`（screen）、`64101`（smoke）；(2) `CONTRACT_PATH` 指向本合同、`PARENT_CONTRACT_PATH` 指向 P1 合同；(3) 把 §8 S1a′-3 的 fail-closed 绑定检查加进**采样门禁**；(4) run 目录根改指 `EXP-20261119-010-B/`。**不得**改动观测提取、快照字段、写点、事件链、residual 逻辑。 |
| `scripts/mujoco_rl/analyze_release_state_observability.py` | `5d3b3208…` | 新增 `SQUARED_NAMES`/`M4B_NAMES`(77) 与 `design(..., "M4b")`；`FORMAL_SEEDS=(64304,64305,64306)`；安慰剂改为"先置换 42 维快照行、再展开平方"；bootstrap/置换随机种子换成 `20261120`/`20261121`；其余判据、门槛、分母、fold 结构不变。 |
| `scripts/mujoco_rl/test_decision_snapshot_interface.py` | `4ba74511…` | 只允许新增针对"平方列可导性/单位判据/无交互项"的 0-ep 断言（append-only 测试）。 |
| 新建 | — | `scripts/mujoco_rl/freeze_exp010b_revision.py`、`scripts/mujoco_rl/test_model_space_revision_b.py`（新 0-ep 单测）、`artifacts/drop_serve/release_state_observability/EXP-20261119-010-B/**` |

## 5. 变量设计

### 5.1 唯一科学干预

| 组 | 配置 | 目的 |
|---|---|---|
| 对照 B1 ≡ M2 | `release_speed` 一元线性（带截距） | 与父批完全相同的基准，本批**重新采样后重算**（不复用父批数值） |
| 干预 M4b | 附录 A 的 42 个线性列 **+** 附录 A′ 的 35 个平方列 = **77 列** | 检验设定不足假设 H-b |
| 阶梯（报告制） | M1 `const`、M3 `release_pos+release_vel`、M4 线性 42 | M4 仍计算并并列报告；**判定只用 M4b** |

**特征选择：无。** 77 列由 §5.2 的机械判据一次性给出，采样前冻结哈希；本批与父批的所有分析结果都不得参与选列。

### 5.2 平方列的选取判据（机械、只看附录 A 的"单位"列，不看任何数据）

**包含**：附录 A 中单位属于 `{m, m/s, rad/s, rad}` 的**全部**列，逐分量取平方。
**排除**（并写明理由，理由全部是协议/结构性质，与结果无关）：

| 排除列 | 单位 | 排除理由（结构性） |
|---|---|---|
| `R3 t_rel_at_decision` | `s` | 时间标量：决策带宽 0.10 且相内网格步长 0.117647 ⇒ 由协议本身钉在 ±3 % 窗口内，`x²` 与 `x` 仿射冗余 |
| `S10 tt_contact_est` | `s` | 时间标量，且附录 B 已是对同批白名单量的二次求根（非独立物理量）；按 D-4 只称"确定性接触几何特征" |
| `S11 phase` | `unit` | 无量纲且被决策带钉为窄窗 |
| `S12 steps_to_late_gate_start` | `control periods` | 无量纲离散计数；在实测支撑 `{1,2}` 上 `x² = 3x − 2` 精确共线 |
| `S8 face_normal_world` | `unit` | 单位法向：`Σ n_i² = 1` 闭合恒等式使任一平方列与其余两列仿射相关（秩退化），且方向余弦本身非幅值量 |

### 5.3 最终模型空间（合同规定，采样前冻结；**77 维**）

线性块（42，附录 A 原序）：`release_pos`(3) `release_vel`(3) `t_rel_at_decision`(1) `ball_pos_world`(3)
`ball_vel_world`(3) `racket_site_pos_world`(3) `racket_site_linvel_world`(3) `racket_site_angvel_site`(3)
`ball_pos_rel_racket`(3) `ball_vel_rel_racket`(3) `face_normal_world`(3) `n_dot`(1) `tt_contact_est`(1)
`phase`(1) `steps_to_late_gate_start`(1) `q_ref_right_arm`(7)

平方块（35，按下列固定顺序，命名 `sq_<block>_<axis>`）：

| # | 源块（单位） | 维 | 列名 |
|---:|---|---:|---|
| 1 | `release_pos` (m) | 3 | `sq_release_pos_{x,y,z}` |
| 2 | `release_vel` (m/s) | 3 | `sq_release_vel_{x,y,z}` |
| 3 | `ball_pos_world` (m) | 3 | `sq_ball_pos_world_{x,y,z}` |
| 4 | `ball_vel_world` (m/s) | 3 | `sq_ball_vel_world_{x,y,z}` |
| 5 | `racket_site_pos_world` (m) | 3 | `sq_racket_site_pos_world_{x,y,z}` |
| 6 | `racket_site_linvel_world` (m/s) | 3 | `sq_racket_site_linvel_world_{x,y,z}` |
| 7 | `racket_site_angvel_site` (rad/s) | 3 | `sq_racket_site_angvel_site_{x,y,z}` |
| 8 | `ball_pos_rel_racket` (m) | 3 | `sq_ball_pos_rel_racket_{x,y,z}` |
| 9 | `ball_vel_rel_racket` (m/s) | 3 | `sq_ball_vel_rel_racket_{x,y,z}` |
| 10 | `n_dot` (m) | 1 | `sq_n_dot` |
| 11 | `q_ref_right_arm` (rad) | 7 | `sq_q_ref_right_arm_{1..7}` |
| | **合计** | **35** | |

**42 + 35 = 77。** 设计矩阵列序 = 42 个线性列（附录 A 原序）后接 35 个平方列（上表序）。
该表在 S1b′ 落盘为 `frozen_model_space_revision_b.json`（含每列的源块、轴、单位、变换 `x→x²`）并记 SHA256；
分析器必须能由该文件重建设计矩阵，且断言"77 列每一列要么是附录 A 白名单列，要么是其逐分量平方"，
违反即抛错停止（这是 H-3′ 的加强形式）。

### 5.4 必须如实披露的一处张性（不据此改设计）

`S6/S7`（拍系相对量）由 `Rᵀ(p_ball − p_site)` 等**差值**定义，故
`(S6_x)² = a² − 2ab + b²` 在线性列 `a`、`b` 已存在的前提下，**张成空间中确实携带了 `a·b` 型交叉项**。
用户裁定禁止的是**显式交互列** `x_i x_j (i ≠ j)`；本合同不新增任何显式交互列，因此 (b) 的字面约束得到遵守。
但"完全避免平方差项带来的隐式交叉结构"必须去掉 `sq_S6/sq_S7`（6 列，77→71），
而该取舍只能依据模型表现判断 ⇒ 属结果驱动的特征选择 ⇒ **本合同禁止**，故保留 `S6/S7` 的平方并在此披露。
H-8′ 的行置换安慰剂（§7.3）正是针对"新增自由度可能带来假增益"而设的控制。

### 5.5 保持不变（不变量清单）

决策带 `[0.45,0.55)`（C1）；late gate `[0.60,0.85)`；H-1/H-2/H-3/H-4/H-5/H-7/H-8/H-9/H-10 的**数值阈值**与结构；
分母 = 全部完整 episode；LOSO 折定义；ridge α 网格 `logspace(-6,6,25)` 与 5 段连续内折；
每 seed 80 集 × 3 seed；bootstrap 2000 次；块留出 `BLOCK_EPISODES=20`；
`tt_contact_est` 的 D-4 措辞边界；严格 JSON/`null` 写出规则；P1 E1 三式与 E2 26 键、E3 措辞规则。

## 6. 数据与样本

### 6.1 阶段与 seed（全部开发 seed；`65001–65003` 继续封存）

| 阶段 | seed | episodes | 用途 | 进入模型池 |
|---|---|---:|---|---|
| S2a′ R-gate 重验 | **64101**（复用 dev seed，比对既有层 C 归档前缀） | **15** | 证明 §4.3 采集器改动仍惰性 | **否** |
| S2b′ quick screen | **64312**（新，未使用过） | **25** | 工程预门 + 增益预览（**只预览**，不设阈值、不选特征） | 否 |
| S2c′ formal | **64304 / 64305 / 64306** | **80 × 3 = 240** | LOSO 验收 | **是（全部且仅此）** |
| 合计 | | **280** | 用户上限 280 | |

- 为什么必须有 S2a′：本批必须修改采集器（seed 允许集/合同绑定/门禁 fail-closed），
  因此父批"层 D 采集器相对层 C 惰性"的位级证据不再覆盖新的采集器字节 ⇒ 必须重新证明一次。
  15 集 R-gate 是这笔改动的**不可省成本**；§13 D-1 给出另一种分配供用户裁定。
- 旧批数据（64101/64301–64303/64311）一律不进入本批训练/测试池；新分析器只在
  `artifacts/drop_serve/release_state_observability/EXP-20261119-010-B/` 根目录下发现 run，
  并断言池内 seed 恰为 `{64304,64305,64306}`（H-10′）。

### 6.2 R-gate（S2a′）

沿用父合同 §6.2：与
`artifacts/drop_serve/ppo_center/evaluator_calibration/20261118-1910_EXP-20261118-009_formal/seed64101/episodes.json`
的 `zero_a` 前 15 条按**列表位置**逐条比对 15 个字段，判据仍是差**严格 `== 0.0`**（`null ↔ 裸 NaN` 等价映射）。
任一项非零 ⇒ 停止，本批不采样，按 §9 分支 1 处理。

### 6.3 记账规则

沿用父合同 §6.6：每 run 目录 `manifest.json` 同时写 `declared_episode_total` 与 `simulated_episode_total`；
失败桶重跑用新目录 `attempt=2` 并计入 `simulated`；单测短 episode 记 `test_step_total`，不占 280。
**缺桶、样本不足或 `declared ≠ simulated` ⇒ 正式验收直接失败。**

## 7. 指标与验收

### 7.1 主要指标（与父合同 §7.2 同式，仅把 M4 换成 M4b）

`RMSE_XY(model,f) = sqrt(mean((x̂−x)² + (ŷ−y)²))`，均值取该 fold 内有效落点 episode；
同报 `n_valid(f)` 与 `landing_coverage(f) = n_valid/80`（分母 = 全部完整 episode）。
**主要判据** `Δ(f) = 1 − RMSE_XY(M4b,f)/RMSE_XY(M2,f)`；次要 `Δ vs M3`、`Δ vs M1`、`Δ vs M4`（后者仅诊断）。

### 7.2 pooled 与不确定性（口径预先固定）

按 episode 的成对逐集平方误差差做 **2000 次 paired bootstrap，种子 `20261120`**（本批新种子，避免沿用已看过结果的旧随机流），
报告点估计、95 % CI、bootstrap sd 与 `positive_in_every_draw`；同时报告每折选定 α 与训练 Gram 条件数。
**若某折 α 落在网格端点（1e−6 或 1e6）必须红字披露**，但不得因此扩网格或改设计（那是事后调参）。

### 7.3 硬门槛（阈值全部继承父合同；下表右列是本批新增的判定对象）

| # | 判据（阈值不变） | 本批判定对象 |
|---|---|---|
| H-1′ 覆盖 | 恰 3 个 formal seed × 80；写入尝试率 100 %；`decision_missing` ≤2 %/fold 且带 reason code；`gate_window_absent`/`snapshot_write_defect` = 0；每 fold `landing_coverage ≥ 0.90` | 新批原始记录 |
| H-2′ 记录惰性 | §6.2 的 15 字段位级差严格 `== 0.0`（**用本批新采集器重跑**） | 采集器改动 |
| H-3′ 无泄漏 & 零动作 | 77 列全部可导自 26 键快照（§5.3 断言）；与禁止清单交为空；`commanded_action`/residual 全 `== 0.0`；`release_*` 副本与顶层一致；无显式交互列 | 新模型空间 |
| H-4′ 快照唯一 | `decision_band_hit_count ≡ 1` | 新批 |
| H-5′ 时序分离 | P1 E1 三式逐集成立（存储值 == `ceil((0.60−phase)/0.117647)` == `late_gate_start_step − step_index`），100 % | 新批 |
| **H-6′ 主要增益** | **`Δ(f) ≥ 0.20` 在 ≥2/3 fold**（用 M4b） | **主判据** |
| H-7′ 无折恶化 | `RMSE(M4b,f) ≤ 1.05 × RMSE(M2,f)` 全 3 fold | 主判据稳定性 |
| H-8′ 安慰剂 | **在 fold 内先置换 42 维快照整行（种子 `20261121`），再由置换后的行展开平方列**，重训 M4b：`Δ_perm(f) ≤ 0.05` 在 ≥2/3 fold。**禁止**先展开再逐列独立置换（那会破坏平方列与线性列的内部一致性，测的就不是本批的增量） | 新增自由度假增益 |
| H-9′ 非身份依赖 | 同 seed 20 集连续块留出的 `Δ_within` 不比跨 seed `Δ(f)` 高出 >10 pp | 运行身份记忆 |
| H-10′ 分层一致 | 采样侧四文件哈希 == §4.2；采集/分析器哈希 == S1b′ 冻结记录；池 seed 恰 `{64304,64305,64306}`；每 seed 独立进程、`num_envs=1`、`git_available=false` 已记录；**manifest 的 `contract` == 本合同磁盘 SHA256 == 冻结记录 `contract_sha256`（三方一致，fail-closed）** | 可复核性 |

### 7.4 辅助诊断（报告制，不得取代 H-6′/H-7′，不得用于选列）

1. 消融阶梯（只在 77 列内部做减法，全部预注册）：`M4b ∖ sq_S1,S2`、`∖ sq_S4,S5`、`∖ sq_S6,S7`、`∖ sq_S13`、`∖ 全部平方块（= M4）`。
2. `steps_to_late_gate_start == 1` vs `≥2` 分层 `Δ`。
3. 尾部：`landing_error` P50/P90/max、失败原因分布、`n_valid` 少的折单独说明。
4. 分类诊断（`legal_serve`/`net_contact`/`landed`）沿用父批口径与种子规则。
5. **禁止**：任何按列系数/显著性筛平方项、任何"去掉拖后腿的折"、任何事后移动决策带或阈值。

### 7.5 门槛可达性核算（正式采样前完成，写入 preflight）

用父合同 §7.5 已注册的近似式 `SE_rel[RMSE 比] ≈ 1/√(2 n_valid)`（`n_valid ≈ 78` ⇒ ≈ 8.0 %）在
**真实 Δ ∈ {0.20, 0.25, 0.30}** 三档下给出每折达标概率与"≥2/3 折达标"的联合概率。
该表只由公式产生，**不得引用父批实测 Δ** 作为先验。结论原样写入 `b_preflight.json`，
并在报告中声明：阈值不因可达性而调整；灰区一律走 §9 分支 2。

## 8. 执行阶段与预算（**全部未获批准**）

| 阶段 | 内容 | episodes | 墙钟上限 |
|---|---|---:|---|
| **S1a′ 实现**（0 ep） | (1) 分析器加 `M4b`/`SQUARED_NAMES`/新种子/新安慰剂；(2) 采集器按 §4.3 的四处常量改动；(3) **fail-closed 采样门禁**：`check_layer_d_binding()` 升级为同时比较 (a) 磁盘合同文本 SHA256、(b) 冻结记录 `contract_sha256`、(c) `manifest.input_sha256.contract` 三方，并把 8 个冻结文件全量纳入跟踪（补齐父批披露的 `freeze_*` 工具未跟踪缺口），任一不等即抛错停止；(4) 新单测 `test_model_space_revision_b.py`（断言 77 维、列序、无交互列、单位判据可复算、置换-展开顺序）+ 既有回归全跑 | 0 研究 ep | 2.0 h |
| **S1b′ 冻结物**（0 ep） | `freeze_exp010b_revision.py` 产 `hash_layer_revision_b.json` + `frozen_model_space_revision_b.json`（77 列清单）+ `b_preflight.json`（§7.5 可达性、seed↔mode 允许集、§4.2 文件零漂移、池目录不存在性） | 0 | 0.5 h |
| **S2a′** | R-gate 重验，seed 64101 | **15** | 1 min |
| **S2b′** | screen，seed 64312 | **25** | 1 min |
| **S2c′** | formal 3 × 80，三个独立进程（64304/64305/64306） | **240** | ≈6 min |
| **S3′** | LOSO 分析 + 报告（确定性复算，0 ep） | 0 | 0.5 h |
| 合计 | | **280** | **采样 ≈8 min / 总预算 3.0 h**（吞吐按实测 2.468 s/ep/进程，禁止沿用 9.2 s/ep） |

**提前停止**：单测失败、§4.2/§4.3 哈希漂移、preflight 任一项不过、R-gate 非零差、
`gate_window_absent`/`snapshot_write_defect` 出现、覆盖缺桶、H-3′ 断言失败、α 端点饱和且伴随 H-6′ 边界判定（只披露不改判）、
进程崩溃无法在 `attempt=2` 内恢复。**S2a′/S2b′ 未通过 ⇒ 不得进入 S2c′。**

## 9. 判读分支（先命中先定；`one_shot_revision = true`）

1. **协议或记录无效**（H-1′/H-2′/H-3′/H-4′/H-5′/H-10′ 任一失败）：停止，本批数据整体不沿用；
   由于唯一修订机会已由本合同消耗，**不新建第三次修订**——路线按用户"选择 3"关闭，
   本批记 `protocol invalid / not admissible`，并向用户上报实现缺陷清单。
2. **H-6′ 或 H-7′ 未达且 H-8′/H-9′ 通过**：**自动执行用户选择 3**——关闭该路线，
   roadmap §6.7/§11.3/§18 终局 3 生效：停止显式反馈/MPC 控制器路线，WP3 不 Draft，PPO 保持 `NO-GO`；
   状态页登记"线性+固定二阶的设定不足假设在本 n 下未获支持，且修订机会已用尽"。
3. **无改善**（pooled `Δ < 0.05`，或 H-8′ 失败 ⇒ 增益不可归因于状态，或 H-9′ 失败 ⇒ 依赖运行身份）：同样执行选择 3 关闭，
   并写明关闭的直接证据。
4. **全部硬门槛通过**：结论 `Supported`（§3 边界内）；产出 WP3 合同 `EXP-20261119-011` 的 `Draft`，
   **不自动进入执行**；PPO 重入条件不满足；下一切采样仍需用户批准。

任何分支下都**不得**：追加修订、扩大预算、动用 held-out、把本批与父批混池、据本批宣布 G1/精度改善。

## 10. 允许与禁止

### 允许（若获批）

- 编辑 §4.3 表中三个既有脚本（改动面逐项穷举）与新建其列出的文件；新建本批产物目录。
- 命令类型：单测、只读哈希与统计、采样 driver（`collect_release_state_observability.py` 的 `smoke/screen/formal`）、离线分析。
- 并发规则：采样期间禁止修改任何被冻结记录绑定的文件；不同 run 目录不共享写入。

### 禁止

- **任何交互列** `x_i x_j (i≠j)`、任何更高阶项、任何 log/exp/ratio 变换、任何按系数或旧 fold 结果的选列。
- 修改 §5.5 不变量清单中的任何项（含 decision band、H-6′/H-7′ 阈值、分母、fold 结构、α 网格）。
- 修改采样侧物理文件（§4.2）；修改已冻结的 `hash_layer_d.json`、P1 记录、父批 S2a/S2b/S2c/S3 产物。
- 编辑本合同文本后再采样（其 SHA256 必须已绑进 preflight、层修订记录与各 manifest）。
- held-out seed `65001–65003`；64301–64303/64311 进入本批池；任何 PPO/WP3/MPC/旁路实验。
- 把结果解释为控制器可实现性、真机可迁移性或 G1 进展。

## 11. 交付物

1. `hash_layer_revision_b.json`、`frozen_model_space_revision_b.json`（77 列）、`b_preflight.json`（含 §7.5 可达性表）；
2. 各 run 目录四件套（严格 JSON、`declared` vs `simulated`、`test_step_total`、`git_available=false`、三方一致哈希绑定字段）；
3. `approval_record_b.json`（用户批准原文 + 授权范围 + 取代关系）；
4. `analysis/{metrics.json, per_fold.csv, placebo.csv, ablations.csv, calibration.csv}` 与 `gates.json`、`gate_table.md`；
5. `report.md`（`RUN_REPORT_TEMPLATE.md` + ROADMAP §16 九项）；
6. 对 `docs/research_agent/PROJECT_STATUS.md` 的建议补丁文本（获批后由执行者应用并登记新哈希）。

## 12. 批准记录

- **当前状态：`Draft`。已获批准的只有"起草本合同"这一动作（用户 2026-11-19 裁定"仅批准起草新合同，暂不批准采样"）。**
- 未批准：S1a′/S1b′ 的任何代码改动（属采样前置，随采样一并批准）、S2a′/S2b′/S2c′ 共 280 个 episode、S3′ 分析、WP3/MPC/PPO。
- 批准生效条件：用户同时裁定 §13 D-1，并明确批准 §8 预算表。批准后本合同状态改为 `Approved`，**状态变更只以追加记录的方式登记，不改写已哈希的正文**。

## 13. 待用户裁定（唯一开放项）

**D-1：280 集预算的分配方式。** 本批必须重跑 15 集 R-gate（理由见 §6.1），因此 280 上限存在两种排法：

| 方案 | 分配 | 后果 |
|---|---|---|
| **(a) 推荐** | R-gate 15 + screen **25** + formal 240 = **280** | 采集器改动获得一次全新的位级惰性证明；screen 只缩到 25 集，而 screen 本就只作预览（不参与任何判定），科学代价为零 |
| (b) | R-gate 15 + screen 40 + formal 240 = **295** | 与父批 screen 规模一致，但**超出用户设定的 280 上限**，需用户显式放宽到 295 |

建议 (a)。**用户裁定并批准采样之前，本合同不产生任何 episode、不改动任何脚本。**

---

### 附录 A′　与父合同的差异表（唯一差异一览）

| 项 | 父批 EXP-20261119-010（+P1） | 本批 EXP-20261119-010-B | 是否改变科学口径 |
|---|---|---|---|
| 决策带 | `phase ∈ [0.45,0.55)`（C1） | **完全相同** | 否 |
| 状态模型 | M4 = 42 维线性 | **M4b = 42 线性 + 35 固定平方 = 77 维** | **是（唯一干预）** |
| H-6 / H-7 阈值 | ≥0.20 且 ≥2/3 fold；≤1.05× 全折 | **数值相同**，判定对象换成 M4b | 否 |
| H-8 安慰剂 | 置换 42 维整行 | 语义相同，但置换后**再展开**平方 | 否（顺序修正，防止测错对象） |
| formal seeds | 64301–64303 | **64304–64306**（全新，父批未用） | 否 |
| screen seed | 64311 | **64312**（全新） | 否 |
| R-gate seed | 64101（15 ep） | 64101（15 ep，重跑以覆盖新采集器字节） | 否 |
| bootstrap/置换随机种子 | 20261119 | **20261120 / 20261121** | 否 |
| episode 预算 | 295 | **280** | 否 |
| 采样门禁 | fail-open（只比 7 个文件，不比合同文本哈希） | **fail-closed 三方一致 + 8 文件全跟踪** | 否（可复核性加强） |
| 修订次数 | — | **`one_shot_revision = true`**：失败即自动执行用户选择 3 关闭路线 | 是（授权边界，非科学量） |

### 附录 B　复算命令（获批后只读）

```bash
PY=/home/wdy/miniconda3/envs/env_isaaclab/bin/python
cd /data/wdy/Projects/agibot_tennis_lab
CUDA_VISIBLE_DEVICES="" $PY scripts/mujoco_rl/test_model_space_revision_b.py            # 77 维 / 无交互 / 顺序断言
CUDA_VISIBLE_DEVICES="" $PY scripts/mujoco_rl/freeze_exp010b_revision.py --verify       # 三方哈希与零漂移
CUDA_VISIBLE_DEVICES="" $PY scripts/mujoco_rl/analyze_release_state_observability.py formal \
    --run-root artifacts/drop_serve/release_state_observability/EXP-20261119-010-B      # 确定性复算
```
