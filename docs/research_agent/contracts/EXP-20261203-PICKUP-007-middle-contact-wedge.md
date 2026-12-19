```yaml
contract_id: EXP-20261203-PICKUP-007
title: 中指接触化的三指闭合（WRAP3B）——拇指+中指双下赤道承载对与预载保压起升
status: Approved  # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-12-03
baseline_id: R9 静态分支 C（`20261203-1529_A1-static-pose-r9`）+ R6 冻结候选族 + v9 计划结构（无闸门、预载保压起升、trim 连续）
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

把从未参与接触的中指（冻结设计间隙 +0.30 mm）通过其唯一活动关节 `L_middle_pip_joint`
确定性地"接触化"到与食指同级的微干涉量级（±0.02 mm 容差），使**实际接触集合**从
"拇指（赤道下 −9.5°）+ 食指（赤道上 +20.1°）"变为"拇指（下）+ 中指（下 −5.8°）
+ 食指（上）"三指实接触、且两枚承载垫（拇指+中指）都在赤道下方——能否通过 A1
预载静态度量（50 步持稳三指持续接触且逐指力达标），并在 ≤6 集 screen 中至少
1 集满足现有成功判据（≥50 mm 起升 + 0.5 s 持稳，口径冻结）？

## 2. 假设与机制

- 假设 H10：R7/R8/R9 链条中"起升即丢"与"持稳末断触"的共同结构原因是：冻结 WRAP3
  候选的实际接触对是"拇指（赤道下）+ 食指（赤道上）"两指斜捏；赤道上方（+20.1°）的
  食指垫在掌随臂上升的相对运动中几何上必然脱离球面（球面半径随 z 增大而减小），
  中指按设计留 +0.30 mm 间隙从未承力。把中指确定性接触化后，拇指+中指在赤道下
  （−9.5°/−5.8°）形成第二、第三接触垫：上升运动中下赤道垫与球面干涉加深（楔入方向），
  三指摩擦锥共同承载 2.7 g 球，静态持稳与 70 步慢升的承力条件成立。
- 事实依据（已验收原始记录与冻结行）：
  - R9 A1 预载扫描（`20261203-1529_A1-static-pose-r9`，6/6 行仅"持稳末接触"门失败）：
    每行 `hold_end` 中 middle 接触恒为 False（index 4/6 行 False）；而末 25 步平均
    法向力三指均 ≥0.01 N——接触在持稳窗内曾建立、末步丢失。intended gaps 显示
    α_preload 节点上 middle 为 **+0.067…+0.001 mm（正间隙=未接触设计）**，thumb/index
    为 −0.15…−0.30 / −0.14…−0.23 mm。
  - R6 冻结行（`20261202-1011_A0-pickup-static-r6/frozen_setup.json`）：
    `support_gaps_at_fraction_m` = {thumb +0.334, index +0.162, middle +0.300} mm；
    `elevations_achieved_deg` = {thumb −9.47, index **+20.11**, middle −5.84}。
    "两支撑位于赤道及以下"性质的达成者是 thumb 与 middle，而 middle 从未接触。
  - R8 screen-01 逐控制步原始记录（`20261203-1445_screen-pickup-r8`）：
    静态 α_stop 驻留段 index 法向力在 0 与 0.05–0.13 N 间逐拍闪断、middle 0 与
    0.16–0.17 N 间闪断、thumb 连续 0.08–0.33 N；起升开始后 2 个控制步内三指力全部
    归零、球未离桌（最大抬升 0.28 mm）。
- 2026-12-03 设计期运动学预检查（0 episode，无 env 步进，仅 `gim3`/`PickupKinematics`；
  冻结工具将确定性复跑）：
  a. 食指下赤道不可达：以冻结臂种子求目标 (thumb, index) = (−10°, −5°)，残差 0.809，
     实测仰角仍为 thumb −9.47°、**index +18.35°**、middle −5.84°（index 间隙被压到
     −0.338 mm）；把 index 目标继续下压只加深干涉、不改变仰角。⇒ "拇指+食指双下赤道"
     在冻结臂位下不可行；可行的下赤道承载对是 **拇指+中指**。
  b. 中指可达接触：在冻结 fraction 位姿上做 middle pip 一维稠密扫描（范围 [0, 1.4835] rad）：
     当前 pip 0.5580 rad → gate 口径间隙 +0.300 mm；pip ≈0.5689 rad（+0.011 rad）→
     −0.095 mm、桌面间隙 ≈6.80 mm（门 ≥5 mm）。间隙量测为顶点最小值口径、随 pip
     呈锯齿状（存在离散跳变），故接触化必须用预注册稠密扫描+选择规则，而非局部求解。
- 能推翻 H10 的结果（预注册，见 §8）：
  - 冻结阶段：无任何 WRAP3B 行能同时通过冻结闸门与"中指与食指间隙差 ≤0.02 mm"
    的接触化规则 → 几何杠杆闭合（分支 C-1），不进入 A1。
  - A1 预载扫描：全部候选×档位不合格（三指末步接触/力/漂移/桌面/穿透任一门失败）
    → 中指接触化不足以建立静态三指保持（分支 C-2），不进入 screen。
  - screen：0/6 且预载/起升段逐指力达到 A1 静态度量水平仍无 ≥50 mm 起升
    ⇒ 接触化成立但承载/几何仍不足（B1 机制判别），关闭本杠杆并转向力带闭环或另定。

## 3. 结论边界

- 本实验能回答：在冻结臂位/接近/闭合/预载保压/慢升链不变的前提下，中指接触化
  （三指实接触、拇指+中指双下赤道）能否通过 50 步静态度量并在 screen 口径下
  至少一集成功。
- 本实验不能回答：confirm 级成功率（6 集无统计功效）、±2 mm 之外鲁棒性、其他
  臂位/腕姿（index 下赤道属臂位受限，改臂位需另立合同与冻结）、力带闭环预载、
  升中限停、五指围合（R6 环指探针已证不可达）、真机迁移。
- 范围：冻结场景/资产/物理/判据；候选族 WRAP3B（两枚，仰角对同 R6）；
  dev seed 91001 + 两个 2 mm 偏移；固定底座局部拾球。

## 4. 冻结 baseline

- 机制 baseline：v9 计划结构（`EXP-20261203-PICKUP-006` 实现，teacher
  `pickup-teacher-v9-20261203`）——轻停闭合节点 + 闭合/驻留/粗蠕/细蠕 + 15 步预载
  斜坡（步 235–249）+ 5 步预载驻留（250–254）+ 70 步 quintic 慢升（80 mm，255–324）
  + 50 步持稳（325–374），n_steps=375，trim 连续 100–374，无 lift_gate；
  **教师代码不改**，v7/v8/v9 输出逐字节回归不变。
- 候选 baseline：R6 冻结 WRAP3（`20261202-1011_A0-pickup-static-r6`）两枚：
  WRAP3-Eneg10x15-C100 / WRAP3-Eneg5x15-C100（thumb −10/−5° × index +15°）。
- 认证 baseline：R7/R8 常值 trim（SHA `2c72dc07…`/`fd65a8e1…`）作 A1 初值；按 A1
  同一迭代协议重解并记录新 SHA。
- 历史对照（不重跑）：R8 screen-01（两指斜捏、起升 2 步丢球）与 R9 静态分支 C
  （中指设计正间隙、持稳末断触）构成两个已记录端点。
- 物理/判据/阈值（全部不改，与 R5–R9 一致）：SUCCESS_LIFT_HEIGHT_M=0.05、
  SUCCESS_HOLD_TIME_S=0.5、SUCCESS_BALL_PALM_VEL_MPS=0.05、IN_HAND_RADIUS_M=0.025、
  IN_HAND_CENTER_M、SUCCESS_MAX_PENETRATION_M=0.002、GATE_TABLE_MIN_M=0.005、
  预载扫描门（漂移 ≤1.0 mm、三指末步接触且末 25 步均值力各 ≥0.01 N、桌面 ≥5 mm、
  穿透 ≤2 mm）与 g* 档位 {−0.15, −0.22, −0.30} mm 全部沿用 R9 注册值。
- 代码状态：`git_available=false`；新模块 `wrap3b.py`（不触碰 `wrap3.py` 的 R6 代码
  路径）；关键文件 SHA256 记入 manifest。

## 5. 变量设计

### 对照组（历史，不重跑，省预算）

R8 screen-01 与 R9 静态扫描（同物理、同判据、同 α 节点规则）。本轮唯一自变量是
候选几何：middle 垫的接触量。

### 干预组（WRAP3B，单一机制）

- **家族与臂位不变**：`WRAPSEED-T05-DEEPEST`、7 臂关节、HAND_OPEN、ring/pinky 保持
  HAND_OPEN（冻结非支持间隙门 ≥3 mm 不变）。
- **拇指/食指求解不变**：沿用 `gim3.solve_three_finger_gap`（同残差/边界/拇指滚轴钉），
  仰角网格不变 ((−10, 15), (−5, 15))°、gap_target 0.3 mm。
- **中指接触化（唯一新求解）**：在 solved fraction 位姿上，对 `L_middle_pip_joint`
  做注册稠密扫描：窗口 [pip0 − 0.03, pip0 + 0.03] rad、201 点、步长 3e-4 rad；
  pip0 为冻结求解所得值。选择规则：取使 gate 口径
  `|gap_middle(pip) − gap_index(fraction)|` 最小者（即与食指同干涉量级）；
  并列时取 |pip − pip0| 最小者。准入约束（全部须满足，运行前注册）：
  - gap_middle ∈ [GATE_SUPPORT_MIN_M − 1e-4, GATE_SUPPORT_MAX_M]（冻结带）；
  - 与食指间隙差 ≤0.02 mm（接触化容差）；
  - `static_gates` 全过（含非支持间隙 ≥3 mm、桌面 ≥5 mm、关节余量、对立角、
    force_closure）；`closure_path` 全过；teacher-v9 预调 preflight 全过（零 trim）。
- 家族标签 `WRAP3B`；候选 id：`WRAP3B-Eneg10x15-C100`、`WRAP3B-Eneg5x15-C100`。
- α 节点（α_pre/a_fine/α_stop/α_preload）按 teacher v9 的既有规则在新候选上
  确定性重算，A1 重新认证；不得沿用 R6 数值。
- 预载选档：A1 预载静态扫描协议、三档 g* 与选择门与 R9 **完全相同**（阈值不变）。

### 保持不变

接近段/闭合/驻留/粗蠕/细蠕/预载/起升/持稳时序与 v9 计划结构、α_stop 规则、
trim 连续规则、预载扫描协议与全部门、判据/阈值/分母、物理/资产/摩擦/恢复系数、
dev seed 91001 与偏移 (0,0)/(2,0)/(0,2) mm、视频与记录口径、run_screen 指标口径。

## 6. 冻结与认证流程（全部 0 episode，任何 episode 之前完成）

1. 单元测试：WRAP3B 家族注册（家族/网格/pip 窗口/容差常量）；冻结扫描确定性与
   选择规则单测；`wrap3.py`/`teacher.py` 回归（v7/v8/v9 计划 digest 与 R6 冻结行
   逐字节不变）；A1 工具 `--family` 参数化；run_screen R10 注册。
2. 冻结 run（`freeze_wrap3b.py`，新 run 目录如 `YYYYMMDD-HHMM_A0-pickup-static-r10`）：
   逐候选重放：seed → gim3 求解（T/I）→ 中指稠密扫描 → 准入约束 → 冻结闸门与
   preflight 复核 → 选择规则 → 写 `frozen_setup.json`（含 `wrap3b_candidates` 行、
   扫描表、工具 SHA、`git_available=false`）。若无可入选项 → 分支 C-1，停止。
3. A1 v9（`calibrate_static_pose_r7.py --teacher-version v9 --family wrap3b
   --r6-freeze <r10 冻结目录> --contract-id EXP-20261203-PICKUP-007`）：
   a. 自由空间计量与 trim 认证：协议不变（计量门 0.5 mm、检查点门 1.0 mm、窗口
      时移 ≤2 步、桌面最小 ≥5 mm、停止深度 ≥−1.0 mm、预载节点检查点步 254）；
   b. 预载静态度量扫描：协议、三档 g*、选档门与 R9 逐字相同（见 §4）；
   c. 写 `teacher_plan.json`、`static_cert.json`（schema `pickup-static-cert-r10-1`）、
      `preload_scan.json`，先于任何 episode；若扫描全不合格 → 分支 C-2。
4. 回归保护：`wrap3.py`、`teacher.py` 不改；R6/R7/R8/R9 全部历史 run 不受影响
   （新模块 + 新 schema + 新 run 目录）。

## 7. 运行协议与验收

- Screen R10（仅当 A1 选档成功）：2 候选 × 3 dev 初始化 = 6 集，逐控制步记录 + 视频；
  运行器硬门 = R5–R9 已注册全部结构门（冻结 population 绑定新冻结、preflight、
  cert/plan 先于 episode、digest 逐字节复建、trim/α_stop/预载绑定、plan 预载 schema
  与 trim 连续、预算 ≤6）逐项生效。
- 主要指标（分母 = 全部完整 episode = 6）：screen 口径成功集数（判据冻结）；
  每集最大球抬升、持稳时长、in-hand 最大距离、起升/持稳段相对速度。
- 辅助诊断（不取代主要指标）：预载段与起升/持稳段逐指法向力（与 A1 静态度量同量
  对比）、三指接触 duty、首次失去支持的时刻、逃逸方向（与 R9 漂移表对比）、
  非支持指接触。
- 覆盖检查：2 候选 × 3 初始化齐全；缺集、协议偏差或硬门失败直接失败。

## 8. 判读分支

- **A（≥1/6 成功）**：screen 口径 `Supported` 正结果；下一步另行起草 confirm 合同
  （seed 91101–91103 × 30）并等待用户批准，不自动执行。
- **B（0/6）细分（预注册，同 R9 定义）**：
  - **B1** 无任何集达到 ≥50 mm 抬升：按逐集预载段实际法向力 vs A1 静态度量分流——
    ≥50 % ⇒ 接触化成立但几何/开放弧逃逸仍是约束（下一杠杆=围合/弧形闭合或改臂位，
    需新合同）；<50 % ⇒ 伺服/接触跟踪问题（下一杠杆=力带闭环预载或更慢斜坡）。
  - **B2** 有集 ≥50 mm 抬升但持稳判据失败：保压保持问题；报告首失支持时刻、
    段内支持率与逐指力。
  - **B3** 有集抬升+0.5 s 持稳达标但其他判据失败（穿透/桌面等）：逐条列出失败项。
- **C（协议/认证/静态度量失败）**：
  - **C-1** 冻结阶段无可入选项：交付候选行拒绝原因表，关闭"中指接触化"杠杆。
  - **C-2** A1 预载扫描全部不合格：交付漂移/力/逃逸方向表，关闭该杠杆；
    不得据此调阈值。
- 任何分支都不得基于本轮数值修改判据/阈值；H10 按 §2 的条件记录推翻/修正。

## 9. 预算、停止与协议错误

- 冻结 + A1 + 扫描：0 episode，wall ≤5 min；screen：≤6 episode，wall ≤10 min；本机
  运行，无外部算力；GPU 训练 0。
- 提前停止：NaN、单测失败、任一硬门失败、预算超限、任何协议偏差。
- 不重跑：同一 run_id 不重建、不覆盖；确需重跑须新 run_id 并在合同中说明。
- 协议错误：停止并按 §8-C 交付，修订合同前不沿用结果。

## 10. 禁止事项

- 不改物理/资产/碰撞/摩擦/恢复系数/判据/阈值/成功口径/分母；
- 不使用 v8 lift_gate 闸门；不在 screen 内加任何闭合力控（力带闭环属另一合同）；
- 不焊接/传送/隐藏外力/回合内重置球状态；
- 不改臂位/腕姿/接近路径；不改 `wrap3.py` 与 `teacher.py` 的既有行为；
- 不用 screen 数值调参或决定是否 formal；
- 不启动 confirm、训练、PPO、参数搜索、真机；
- 不触碰 held-out seeds 65001–65003 与 confirm seeds 91101–91103。

## 11. 允许修改的文件范围

- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/wrap3b.py`（新模块：
  WRAP3B 家族、pip 扫描、选择规则、验证；不触碰 `wrap3.py`）
- `scripts/mujoco_rl/pickup/freeze_wrap3b.py`（新冻结工具）
- `scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py`（`--family wrap3b`、
  schema `pickup-static-cert-r10-1`；v7/v8/v9 认证路径回归不变）
- `scripts/mujoco_rl/pickup/run_screen.py`（R10 注册、population 绑定、硬门、指标、报告）
- `tests/test_pickup_teacher.py`（WRAP3B 测试 + R10 注册 + 既有回归）
- 本合同；`artifacts/left_hand_pickup/` 下新 run 目录；
  `docs/research_agent/PROJECT_STATUS.md`（仅 screen 完成且通过验收后按结论更新）

## 12. 记录与交付

- run manifest（`git_available=false` + 关键文件 SHA256）；
- 冻结 `frozen_setup.json`；`preload_scan.json`、`static_cert.json`、
  `teacher_plan.json`（先于 episode）；
- `episodes.json`、`metrics.json`、`run.log`、`report.md`（RUN_REPORT_TEMPLATE）、
  `videos/`（辅助视图）；
- 合同 §14 执行记录；`PROJECT_STATUS.md` 建议更新。

## 13. 批准记录

- 用户方向原话（2026-12-03）："那就还是没有成功呗，再继续新的尝试咯"。
- 用户批准原话（2026-12-03）："批准，跑"。
- 候选方向依据：R9 静态分支 C 交付（中指设计正间隙 + 食指赤道上不可承力）；
  用户既有指令"抓下半部分"（2026-12-02）与"五根手指/至少三根手指"稳定性要求。
- 批准范围：§1–§12 全部；单测 → 冻结 → A1 v9（0 episode，含预载静态扫描）
  → screen R10（≤6 episode）。不含 confirm、训练、PPO、参数搜索、真机。
- 状态：Approved（2026-12-03）。

## 14. 执行记录

（2026-12-03 执行完毕：单测 → 冻结（0 episode）→ A1 v9（0 episode，含预载静态扫描）
→ **静态分支 C（认证失败）**，screen 未执行。§R10 的 ≤6 episode 预算 0 消耗；
无 confirm/训练/PPO/参数搜索。）

### 14.1 运行清单（单测 + 冻结 + A1 = 0 个新 episode；screen 未运行）

| 阶段 | run_id | episode | 结果 | 关键 SHA256 |
|---|---|---:|---|---|
| 单测（§6.1） | —（本地 pytest） | 0 | 396 passed + 7 subtests（480.1 s；含 8 项 R10 新测：WRAP3B 注册/扫描确定性/选择验证、A1 `--family` 参数化、冻结工具注册、`test_run_screen_r10_registration`；wrap3/teacher v7/v8/v9 回归不变） | — |
| R10 冻结（§6.2） | `20261203-1724_A0-pickup-static-r10` | 0 | `PASS`：2/2 WRAP3B 行准入，population 2，选择验证 PASS | frozen_setup `4fe05bffa8a62b7cb9aebffc2ef68fb6c36e0feb1f6231b82e6d14d7f32a8a52`；metrics `667b4e9c72e15a3d47870e8fad1adaf90549b7f35358a5448727ccdeced44303`；manifest `78dd9fb830263e6c28af1f66fe39828d252a0984908afce02123209f560da86a` |
| A1 v9 认证 + 预载静态扫描（§6.3） | `20261203-1725_A1-static-pose-r10` | 0 | `pass=false`（schema `pickup-static-cert-r10-1`）；**静态分支 C（认证失败）**：Eneg10 扫描 0/3，Eneg5 选档 g*=0.30 mm，族聚合 `every_candidate_pass=false` | cert `bfb8ec5756f0a7f0322574a5392c72497ce7146cbadad37c27de09fdd83f8a6f`；scan `6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf`；teacher_plan `5c885dae4a84353f508d86e6875203010bfc4e7c18ba28f78612a437c38ae8ed`；manifest `477d1318d0729a55a73e31cb52e89e82adcf27cf7dbd0a7e7fea45ecf4279db9`；run.log `8f7895f0f1d21cb95c67ff5d0de464e66c6ef6588f8edf48535671cd87778672` |
| Screen R10 | —（未创建） | 0 | 未执行：§7"A1 选档成功"按族聚合不成立，运行器硬门 `a1_static_cert_pass`（`--a1-run` must be a PASS）拦截；按 §9 提前停止 | — |

- 命令：单测 `MUJOCO_GL=egl python -m pytest tests/ -q`；
  冻结 `python scripts/mujoco_rl/pickup/freeze_wrap3b.py --run-id 20261203-1724_A0-pickup-static-r10`；
  A1 `python scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py --run-id 20261203-1725_A1-static-pose-r10 --teacher-version v9 --family wrap3b --r6-freeze 20261203-1724_A0-pickup-static-r10 --contract-id EXP-20261203-PICKUP-007`。
- 冻结完整性：R6 冻结文件 12/12（冻结）/13/13（A1，含 `wrap3b.py`）SHA256 未变；
  `git_available=false`；GPU 时间 0。
- 时间预算：冻结 43.4 s + A1/扫描 64.4 s（门 ≤5 min）✓；screen 未运行（≤10 min 未动用）。
- 次序：`frozen_setup.json` → `preload_scan.json`（`[6c]` 记录 sha）→
  `teacher_plan.json`（`[7]`）→ `static_cert.json`（`[8]`），全部先于任何 episode。

### 14.2 R10 冻结（0 episode，wall 43.4 s）

- 父冻结 R6 `20261202-1011_A0-pickup-static-r6` 12/12 文件未漂移；审计
  sources/model/runtime 全 True；判据合成 16/16；WRAP3B 扫描 41.9 s。
- 两行均准入（中指与食指间隙差 ≤0.02 mm、冻结带、static_gates、closure_path、
  teacher-v9 零-trim preflight 三档全过）；ranked = population =
  [`WRAP3B-Eneg10x15-C100`, `WRAP3B-Eneg5x15-C100`]；选择验证 PASS。

| 候选 | pip0 (rad) | pip* (rad) | gap_M / gap_I (mm) | \|Δ\| (mm) | 静态间隙 T/I/M (mm) | 仰角 T/I/M (°) | 方位 T/I/M (°) | 静桌隙 (mm) | 窗口 n/首步/桌最小 (mm) |
|---|---:|---:|---|---:|---|---|---|---:|---|
| Eneg10x15 | 0.558040 | 0.561640 | 0.1648 / 0.1618 | 0.003 | 0.334/0.162/0.165 | −9.5/+20.1/−5.9 | −159.6/+25.8/+80.1 | 6.91 | 42 / 213 / 6.78 |
| Eneg5x15 | 0.558039 | 0.561639 | 0.1648 / 0.1618 | 0.003 | 0.337/0.162/0.165 | −4.5/+20.1/−5.9 | −153.0/+25.8/+80.1 | 6.91 | 41 / 214 / 6.81 |

（pip* − pip0 = +0.0036 rad；中指与食指同干涉量级 ⇒ 三指实接触设计成立。两行中指
量测几乎相同——中指链对拇指仰角不敏感，族内差异全在拇指。）

### 14.3 A1 v9 认证与预载静态扫描（0 episode，wall 64.4 s）

- 计量自检 PASS（GIM3-E40x30-C100 三指偏差 −0.0001 mm，门 0.5 mm）。
- 自由空间 trim 认证逐候选通过：4 次固定点迭代收敛（max|q_err| 1.11e-4 / 1.22e-4 rad）；
  窗口首步 213 / 214（时移 0.65 / 0.66 步，门 2）；窗口桌面最小 6.81 / 6.83 mm（门 5）；
  停止深度 −0.055 / −0.047 mm ≥ −1.0 mm；trim 为 constant、命令在关节范围内；
  trim SHA `11476b319fa225c99df44c1598992b3b9abf40d6fcc95ca8a82d29a4f7869ee0`（Eneg10）/
  `6e614ba49c3e1f3694962de756a1bdd920845d5dae0b39c447957d618ff4263e`（Eneg5，of record）。
  步 0–234 跨三档 g* 逐字节一致（v9 build additivity PASS）。设计停止间隙 Eneg10
  {+0.027, −0.027, +0.022} mm、Eneg5 {−0.028, −0.018, +0.028} mm（max|gap| ≤0.028 mm）。
- **预载静态扫描（§6.3b）：2/6 行通过 → 族认证失败。** Eneg10 三档全部不合格：球在
  步 234 锚点后的 15 步斜坡 + 5 步驻留内被挤出 67.6–68.3 mm，驻留末三指全部无接触、
  末 25 步平均力全为 0；其余门（桌面 ≥6.79 mm、穿透 ≤0.001 mm）通过。Eneg5 在
  g*=0.22/0.30 通过（驻留末三指全接触；末 25 步均值力 T/I/M 0.216/0.040/0.054 与
  0.301/0.057/0.061 N；漂移 0.123/0.144 mm；穿透 ≤0.338 mm），选最深通过档
  g*=0.30 mm；g*=0.15 仅"驻留末 index+middle 断触"失败（漂移 0.095 mm）。预载节点
  检查点（步 254）PASS：三指间隙与意图偏差 ≤0.029 mm（门 1.0 mm），桌面 6.81 mm。
- 漂移/力/逃逸方向表（保压 50 步；漂移向量 = 持稳末 − 斜坡起点球心，mm）：

| 候选 | g* (mm) | 漂移 (mm) | 逃逸方向单位向量 (x,y,z) | 末 25 步均值力 T/I/M (N) | 持稳末接触 T/I/M | 失败项 |
|---|---:|---:|---|---|---|---|
| Eneg10 | 0.15 | 68.301 | (+0.418, −0.908, −0.000) | 0 / 0 / 0 | ✗ / ✗ / ✗ | 漂移 + 三指全部断触 |
| Eneg10 | 0.22 | 68.010 | (+0.420, −0.907, −0.000) | 0 / 0 / 0 | ✗ / ✗ / ✗ | 同上 |
| Eneg10 | 0.30 | 67.643 | (+0.423, −0.906, −0.000) | 0 / 0 / 0 | ✗ / ✗ / ✗ | 同上 |
| Eneg5 | 0.15 | 0.095 | (−0.601, −0.749, −0.279) | 0.203 / 0.040 / 0.056 | ✓ / ✗ / ✗ | index + middle 断触 |
| Eneg5 | 0.22 | 0.123 | (+0.314, −0.945, −0.092) | 0.216 / 0.040 / 0.054 | ✓ / ✓ / ✓ | 无（PASS） |
| Eneg5 | 0.30 | 0.144 | (−0.141, −0.923, +0.359) | 0.301 / 0.057 / 0.061 | ✓ / ✓ / ✓ | 无（PASS，选档） |

- 与 R9 同候选直接对照（协议逐字相同，R9 run `20261203-1529_A1-static-pose-r9`）：
  WRAP3-Eneg10（中指设计 +0.30 mm 正间隙、未接触化）三档漂移 0.081–0.144 mm、拇指
  全程保持、仅中指门失败；WRAP3B 把中指 pip 加深 0.0036 rad 后，同一候选的球被
  68 mm 挤出。⇒ 中指接触化在 −10° 拇指几何上**使保压失稳**（机制支持：开放弧/
  非对称闭合在预载加深时产生净侧向挤出）；Eneg5x15 则从 R9 的"中指断触"转为三指
  实接触保持。H10 判定：**部分修正**——对 Eneg5x15 静态成立，对 Eneg10x15 被推翻
  （未达到合同 §2 预注册的"全部候选×档位不合格"全量推翻条件）。
- `teacher_plan.json` 仅含通过候选的计划 of record：Eneg5x15，g*=0.30 mm，plan digest
  `564fd70b53f4f54cd3a2ba0aaa9392c778331fda98965f79ae46bc8f96b80b30`，preflight PASS
  （n_steps=375，无 lift_gate，trim 连续 100–374）。
- 证书聚合：`pass=false`（`frozen_ok=true`、`every_candidate_pass=false`）。

### 14.4 Screen R10：未执行（静态分支 C 触发提前停止）

- 认证协议要求 population 两候选均通过（`every_candidate_pass`）；Eneg10 全部档位
  不合格 ⇒ A1 非 PASS。§7 只允许"A1 选档成功"进入 screen，运行器硬门
  `a1_static_cert_pass` 再次拦截。未创建 screen run 目录，§R10 的 ≤6 episode 预算
  0 消耗；confirm seeds 91101–91103 未使用，held-out seeds 65001–65003 未触碰。
- 按 §8-C：交付上表（漂移/力/逃逸方向），**关闭"中指接触化"杠杆（冻结两候选族
  整体）**；不得基于本轮数值修改阈值/判据/几何。事实注记（不构成行动授权）：
  单候选 WRAP3B-Eneg5x15-C100 × g*=0.30 mm 已通过 A1 全部门（含三指驻留末接触与
  预载检查点）；合同没有"部分候选通过即缩族"分支——缩族重跑或单候选 screen 属
  协议变更，须修订合同并经用户批准。
- `PROJECT_STATUS.md` 未更新：§11 仅允许"screen 完成且通过验收后"按结论更新；
  本分支 screen 未执行。
- run_screen R10 接线已就绪并通过单测（新硬门 `episode_budget_r10_within_6`、
  `r10_population_frozen`、`r10_middle_contact_binding`、
  `static_cert_r10_before_episodes` 均在源码；R9 六门对 R10 生效），本轮未运行。
