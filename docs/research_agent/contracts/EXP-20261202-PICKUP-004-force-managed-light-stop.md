# A3 左手桌面拾球：力管理轻停闭合（v7）能否在冻结 WRAP3 几何下抓起并持稳（R7）

> 定位：本文件是 `EXP-20261202-PICKUP-003`（R6，已执行完毕，screen 0/6，分支 B1：三指接触建立但球在蠕合中被挤出）之后的单问题合同。用户 2026-12-02 授权开本轮（"授权开这一轮"；范围：候选几何/教师时序，0-episode A1 认证 + ≤6 episode screen）。本轮最初拟议的"重分配三指方位角、让中指覆盖 −y 开放弧"已被 0-episode 几何探针证伪（§5 设计依据）；在同一授权范围内，干预重新瞄准为**教师时序**：保留 R6 冻结候选几何逐字节不变，把 v5"越过接触后继续蠕合挤到 α=1.0（最坏间隙 −1.58 mm）"替换为 v7"粗蠕合 → 细蠕合 → 在 α_stop 轻停驻留 → 抬升/持稳全程保持 α_stop"。本合同不改变旧合同、旧 run 或 `PROJECT_STATUS.md` 的历史结论。

```yaml
contract_id: EXP-20261202-PICKUP-004
title: 力管理轻停闭合（v7）能否在冻结 WRAP3 几何与阈值下抓起并持稳（screen 口径）
status: Approved
approved: 2026-12-02 用户指示"授权开这一轮"（候选几何/教师时序；0-ep A1 + ≤6-ep screen；无 confirm/训练/PPO）
created: 2026-12-02
baseline_id: pickup-screen-r6-negative
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结物理/判据/阈值、冻结 R6 候选几何（WRAP3 两行逐字节不变）与 A1 静态命令补偿机制不变的前提下，
把教师 v5 的闭合时序替换为**力管理轻停闭合**（v7：粗蠕合 75 步到设计间隙 +0.30 mm 的
`alpha_fine_start`，细蠕合 15 步到 minimax 停止节点 `alpha_stop`，驻留 20 步，抬升/持稳全程保持
`alpha_stop` 不再加深），能否让三指支持在物理到达空间内不再把球挤出、并把球抬升 ≥50 mm 且持稳
≥0.5 s（≤6 个 screen episode 中 ≥1 个成功）？

## 2. 假设与机制

- `Hypothesis`（H-R7）：R6 的失败是**动态挤压逃逸**，不是接触缺失。证据（探针 run
  `20261202-1058_A0-pickup-probe-r7b` 的确定性复算）：球在 v5 蠕合段早期（步 176–186，α≈0.88–0.97）
  即开始移动，方向集中于 −94°..−26°（−y 弧）；接触期采样三指法向力峰值 0.51/1.01/0.81/0.16/1.60 N，
  对 2.7 g 球而言是巨大过载；而在接触发生的同一构型上，三指 force-closure LP 的摩擦需求比仅
  0.167/0.070（冻结 `GATE_FRICTION_MU=1.5`，静态余量 ≥9 倍）。即静态几何足以夹住，问题在于闭合
  **过程**继续挤压：v5 从 α_pre=0.612 一路挤到 α=1.0，越过三指零间隙点（α≈0.959–0.968）后把支持
  间隙压到 −1.58/−1.075/−0.555 mm，蠕合穿越接触的速率约 235 µm/step。
- 预期机制：把闭合限制在"三指几乎同时触球"的 minimax 节点（α_stop，实测设计间隙
  (−0.086,−0.098,+0.098)/(−0.123,−0.066,+0.123) mm，全部 |gap|≤0.13 mm），并把穿越接触的最后
  0.4 mm 分摊到 15 步（≈27 µm/step，约 9 倍减速）+ 20 步驻留，使接触建立时法向力保持在
  摩擦锁定的轻载区间；抬升段不再加力（v5 抬升期命令 α=1.0，v7 保持 α_stop）。预期法向力从
  R6 的 0.5–1.6 N 量级降到 ≤0.5 N 量级，球不再被滚动/楔出，三指支持在抬升/持稳段保持。
- 为什么不是方位角重分配（本轮拟议干预被证伪的记录）：探针 [C] 在冻结门上逐关节扫描显示——
  中指在 2 mm 近接触带内的方位角窗仅 +74.7°..+129.9°（距逃逸弧最近仍差 94.7°），其 1 自由度窗口
  无法进入 −y 弧；拇指在"仰角 ≤0°（赤道以下）且水平对置 ≥150°"双门内只剩方位角
  −168°..−159° 的 9° 细条（两候选），同样不在逃逸弧内；食指窗 +6°..+30°。即在冻结对置门
  （`GATE_OPPOSITION_MIN_DEG=150`）与"支持面在赤道以下"的用户要求下，R6 静态几何已处于结构最优，
  方位角重分配不能改变逃逸方向；唯一剩余的教师可控量是**力/速率**。
- 能推翻该假设的结果：
  1. A1 v7 认证失败：45 节点扫描的检查点间隙误差 >1.0 mm、窗口时移 >2 步、窗口桌净空 <5 mm，
     或新增深度帽门失败（α_stop 处实测支持间隙 <−1.0 mm）；
  2. A1 通过但 screen 仍 0/6（按 §9 分支 B/C 细分：轻停后仍挤出、抬升滑移、或仍未接触）；
  3. 补偿执行路径与认证记录不一致（协议错误，直接停止）。

## 3. 结论边界

- 能回答：固定底座、标称球位 ±2 mm 三个固定开发初始化、程序教师 v7（R6 几何 + 轻停时序）+
  A1 静态命令补偿下，**三指轻停夹持**能否完成 5 cm 抬升/0.5 s 持稳（screen 口径）。
- 不能回答：更大球位范围、随机扰动、25 cm 完整举起、自由站立、学习策略、sim-to-real、动作效率；
  也不能分辨"轻停"收益中力幅值与速率的各自贡献（两者同属一个注册干预）。
- v7 不改变任何冻结门：预检仍认证未裁剪设计几何的接触窗口（窗口规则只可能拒绝计划）；
  A1 深度帽门是**新增的拒绝型工具门**，不能替代或放宽任何 screen 判据。

## 4. 冻结 baseline

- baseline ID：`pickup-screen-r6-negative` = run
  `artifacts/left_hand_pickup/20261202-1030_screen-pickup-r6`（teacher v5 + A1 trim，0/6，
  分支 B1：三指接触建立、球被挤出 −y，抬升 ≤5 mm，hold=0 s）。历史基线，不重跑。
- 冻结候选几何：R6 freeze `artifacts/left_hand_pickup/20261202-1011_A0-pickup-static-r6/frozen_setup.json`
  （SHA256 `d4b875d2736ab86479a0ef22728ab76af00e0f2d7da73dd7af2638f975fce4eb`，逐字节不变）：
  population `WRAP3-Eneg10x15-C100`、`WRAP3-Eneg5x15-C100`，`q_arm`/`q_hand_closed` 原样使用；
  父 A0 v4 `20261201-1609_A0-pickup-static-r3` 的 11 个冻结文件与 R6 freeze `hashes` 全部重验不变。
- 保持不变：物理/资产/碰撞/摩擦/恢复系数、成功判据 `pickup.criteria`、全部阈值
  （`GATE_TABLE_MIN_M=0.005`、支持间隙带 [0, 2 mm]、`SUCCESS_MAX_PENETRATION_M=0.002`、
  `GATE_OTHER_BALL_MIN_M=0.003`、`GATE_JOINT_MARGIN_MIN_RAD=0.02`、`GATE_OPPOSITION_MIN_DEG=150`、
  `GATE_FRICTION_MU=1.5`、5 cm 抬升、0.5 s 持稳、in-hand 25 mm）、PD/动作空间/控制频率（50 Hz）/
  episode 8 s、教师 v2/v3/v4/v5 的构建路径（计划字典与摘要逐字节不变，回归测试锁定）、
  §15.5 接触窗口规则、A1 算法与限幅（±0.02 rad/迭代、≤10 迭代、收敛 5e-4 rad、0.3 s 过渡 +
  0.2 s 平均）、开发 seed 91001、初始化偏移 (0,0)/(+2,0)/(0,+2) mm、渲染与分母。
- 代码状态：`git_available=false`；执行前记录本合同、`teacher.py`、`calibrate_static_pose_r7.py`、
  `run_screen.py`、`probe_r7_geometry.py`、`wrap3.py`、cfg 与冻结文件的 SHA256 到全部 manifest。
  不得使用"当前默认值"代替快照。

## 5. 变量设计

### 干预（本轮唯一变化：教师 v7 时序）

- 新增教师版本 `pickup-teacher-v7-20261202`，与 v5 相同的候选/几何/预检/trim 机制，仅闭合时序
  与停止深度不同：
  - `STEPS_BY_VERSION[v7] = (100, 45, 110, 40, 50)`：approach 100（不变）+ closure 45
    （30 quintic + 15 dwell，不变）+ **squeeze 110 = 粗蠕合 75 + 细蠕合 15 + 驻留 20** +
    lift 40 + hold 50，共 345 步（6.9 s，仍在冻结 8.0 s episode 与各阶段 timeout 内）。
  - `alpha_pre = _preclose_alpha(...)` 与 v5 完全相同（模型最坏间隙 9 mm 驻留点；
    实测两候选均 0.612273）。
  - `alpha_fine_start`：在 [α_pre, c] 上确定性二分得到"最坏（最小）支持间隙 = +0.30 mm"的 α
    （实测 0.946997，两候选相同）。
  - `alpha_stop`：在 [alpha_fine_start, alpha_floor] 上最小化 `max_n |support_gap_n(α)|`
    （241 节点扫描 + 60 次黄金分割；alpha_floor = 最坏间隙 = −0.5 mm 的 α）。实测
    `alpha_stop` = 0.962526（Eneg10）/ 0.961251（Eneg5），该处三指设计间隙
    (−0.086, −0.098, +0.098) / (−0.123, −0.066, +0.123) mm。**v7 在此停止加深**，
    不再命令 α=c=1.0。
  - α 路径：粗蠕合 75 步线性 α_pre→alpha_fine_start（≈116 µm/step）；细蠕合 15 步线性
    alpha_fine_start→alpha_stop（≈27 µm/step）；驻留 20 步定格 alpha_stop；lift/hold 的
    支持指 α 命令 = **alpha_stop**（v5 为 c）。
  - trim 窗口：步 100–254（closure 30 + dwell 15 + squeeze 110 步，共 155 步；窗口内臂命令
    必须逐字节等于设计位形 `q_arm`）。trim 值原样沿用 A1 v7 证书；approach（0–99）、
    lift（255–294）、hold（295–344）不加 trim（与 v5 同语义）。
  - 计划新增字段：`alpha_fine_start`、`alpha_stop`、`gaps_at_stop_mm`、`preclose`
    扩充（coarse/fine/settle 步数）；闭合语义字段按 v7 实际值如实填写：
    `alpha_env_final = alpha_stop`、`effective_closure_final = OVERSHOOT_FACTOR*alpha_stop`、
    `effective_closure_final_non_support = alpha_stop`。预检仍认证**未裁剪设计几何**，
    轨迹窗口规则（§15.5）作用于设计位形，与 v5 一致。

### 设计依据（0-episode 探针，读-only）

- run `20261202-1058_A0-pickup-probe-r7b`，schema `pickup-geometry-probe-r7-2`，
  `geometry_probe.json` SHA256 `169e3c85e865662ca0441c0217d9444a37ca278071bb36a11d21c495f33792d8`，
  0 episode、0 状态写。内容：[A] 冻结位形复现（挤压间隙与 R6 freeze 逐指一致）；[B] v5 闭合路径
  α 扫描与 v7 节点（α_pre/α_fine_start/α_stop、零间隙交叉 α≈0.9591–0.9677、速率
  235→116→27 µm/step）；[C] 冻结门上逐关节近接触窗（中指/拇指/食指/拇指 roll 方位角窗与
  对置副作用，见 §2）；[D] R6 screen 逐 episode 逃逸方向 vs 采样力网复算。
- 诚实记录：本探针的第一次运行 `20261202-1053_A0-pickup-probe-r7` 的 [B] 段有扫描区间错误
  （扫到 α=c/OVERSHOOT=0.952 的静态位形而非 v5 蠕合终点 c=1.0，导致停止节点缺失），该 run 为
  0-episode 设计迭代，未注册任何数值；本合同只引用 1058 run。

### 对照组

- R6 screen run（历史，不重跑）：同一冻结 population、同一 3 个固定初始化、v5 时序，0/6（分支 B1）。

### 本轮不改变

- 候选几何（q_arm/q_hand_closed/closure_fraction=1.0 逐字节）、A1 补偿算法与限幅、开发 seed 91001、
  初始化偏移、分母（全 episode）、全部阈值与判据、教师 v2–v5 计划字典字节。

## 6. 冻结与认证流程（全部 0 episode）

1. **几何探针**（`probe_r7_geometry.py`，0 episode，只读，已执行）：见 §5 设计依据；
   该 run 是 v7 节点数值的注册来源，不是研究 episode。
2. **A1 v7 静态认证**（`calibrate_static_pose_r7.py`，0 episode）：与 R5/R6 相同的定点算法与门：
   - 前缀回放：计划步 0–254（步 100–254 含候选 trim），固定点仍在驻留锚点 α_pre（步 144 末）；
   - 45 节点扫描：节点步 = 145 + floor(k·110/45)，k=0..44（覆盖粗/细/驻留段），静态保持
     0.3 s 过渡 + 0.2 s 平均，实测三指间隙归约到腰-0 17 自由度模型位形；
   - 检查点（全部必须）：α_pre、α_mid=(α_pre+alpha_stop)/2、α_stop，逐指 |实测 − 设计| ≤1.0 mm；
   - 实现窗口：实测三指间隙进入 [−2, +2] mm 带的步区间相对设计窗口时移 ≤2 步；
     窗口桌面净空 ≥5 mm；裁剪后命令在关节范围内；`command_trim_sha256` 与计划执行字节一致；
   - **新增拒绝型深度帽门**：α_stop 处实测支持间隙必须 ≥ −1.0 mm（设计 −0.13 mm；允许建模漂移
     ~0.9 mm，仍远轻于 R6 的 −1.58 mm 挤压）；此门只可能拒绝证书，不能放宽任何 screen 判据；
   - 单锚点未通过时启用与 R5/R6 相同的 ≤3 锚点 α 线性回退（锚点 α_pre、α_mid、α_stop），
     回退同样须通过上述全部门；回退只是测量机制，不是研究变量；
   - 计量自检（工具门）：A1 开始前用同一工具、零裁剪复算 R6 已认证 GIM3 驻留间隙
     （14.414/2.327/3.914 mm，R6 认证值），偏差 ≤0.5 mm 才继续；否则视为工具错误（协议错误）；
   - 球在认证期间停放在 `(1.6, 2.0, 1.0) m`（同 R5/R6 先例的测量写），不创建 episode；
   - A1 在写证书的同一进程内用 `teacher.build_plan(v7)` 生成两候选正式计划并写
     `teacher_plan.json`（含逐候选 SHA256 摘要），**先于任何 episode**；screen 重建计划并要求
     摘要逐字节一致。
   - 证书 schema：`pickup-static-cert-r7-1`。
3. **Screen**（`run_screen.py --revision R7`，≤6 episode）：2 候选 × 3 固定初始化，seed 91001；
   只有 A1 v7 证书 PASS、计划摘要匹配、裁剪与证书逐字节绑定才允许采样。

## 7. 运行协议

- 每个 episode：同一冻结场景/初始化、`teacher.run_plan` 345 步、`criteria.evaluate_episode` 判定；
  视频仅辅助显示，永不作为判据。
- 硬门（采样前/采样中强制，任一失败即退出码 3，不得重试）：
  `frozen_files_unchanged`、`r6_population_frozen`（population 取自 R6 freeze 且字节一致）、
  `a1_static_cert_pass`（r7 schema + 深度帽门）、`plan_digest_matches_a1_teacher_plan`、
  `plan_carries_certified_trim`、`static_cert_recorded_before_episodes`、
  `episode_budget_r7_within_6`、`teacher_plan_written_before_episodes`、
  `preflight_pass_for_every_plan`、`plan_closure_semantics_v7`
  （effective = OVERSHOOT·alpha_stop、non_support = alpha_stop、alpha_stop ∈ 证书范围）。

## 8. 验收与判据

- A1 门（全部必须）：每候选 `final.pass`、三检查点最大间隙误差 ≤1.0 mm、窗口非空且时移 ≤2 步、
  窗口与驻留桌面 ≥5 mm、深度帽门（α_stop 实测支持间隙 ≥ −1.0 mm）、裁剪后命令在关节范围内、
  `command_trim_sha256` 与计划执行字节一致、计量自检 ≤0.5 mm。
- Screen 主指标（分母 = 全部 6 个完整 episode）：`criteria` 成功数、三指支持首次/最长区间、
  抬升高度、持稳时长、滑移、穿透、桌面接触、挤出方向；逐 episode 原始记录 + 确定性汇总。
- 成功定义**不重新解释**：`pickup.criteria` 原文（3/3 支持、in-hand ≤25 mm、相对速度 ≤0.05 m/s、
  抬升 ≥50 mm、持稳 ≥0.5 s、无穿透 >2 mm、无禁止接触）。

## 9. 判读分支

- **A（≥1/6 成功）**：轻停闭合成立 → 结论 `Supported`（screen 口径）；下一步另行起草 confirm 合同
  （held-out seeds 65001–65003 保持未触碰，需单独授权）。
- **B（0/6，但有 episode 出现三指同时支持）**：按失败阶段细分并报告：
  B1 接触后仍挤出（球心水平位移 >20 mm 且抬升 <5 mm）；B2 抬升中滑移/掉落（抬升 ≥5 mm 后滑移
  >10 mm 或持稳 <0.5 s）；B3 抬升失败（臂 IK/关节限位/桌面接触）。记录三指法向力峰值、逃逸方向
  与首次运动时刻作为机制证据。若 B1 再现 ⇒ 结论 `Supported` negative：在冻结几何/门上，
  轻停时序不足以阻止挤压逃逸；**本轮即为该候选族的收口轮**，下一轮只能另立单问题合同
  （例如接触柔度/阻抗或掌心漏斗几何），不得本轮内加试。
- **C（0/6，无任何三指同时支持）**：轻停位形在动力学下不可达 → 结论 `Supported` negative，
  下一轮只允许改候选几何/教师时序，不得动阈值。
- **D（协议错误）**：冻结漂移、证书/计划不绑定、预算越界、A1 工具自检失败 → 立即停止，按 §10
  处理，本轮不产生研究结论。

## 10. 预算、停止与协议错误

- 研究 episode 预算：A1 0 + screen ≤6（全新 §R7 预算，不复用任何既往余额）。
- 无 confirm、无训练/PPO、无大规模参数搜索、无新 seed 扫描；6 个 episode 跑完即停，
  不因中间结果加跑。
- 任何硬门失败或 manifest/证书不一致 = 协议错误：停止、保留现场、写清失败点；
  不得边改协议边累计结果。

## 11. 禁止事项

- 不焊接/传送/隐藏外力/回合内重置球状态；不修改冻结物理、判据、阈值、分母。
- 不改变 A1 限幅/迭代/容差；不把 screen 数值用于提前停止、选列、调参或决定是否 formal。
- 不动 held-out seeds 65001–65003；不启动 confirm seeds 91101–91103。
- 视频/截图不作为验收证据；不得用"当前默认值"代替冻结快照。
- 不在本轮内改变候选几何（q_arm/q_hand_closed 逐字节冻结）；α_stop 规则、粗/细/驻留步数
  一经注册不得运行中调整。

## 12. 允许修改的文件范围

- 新增：`scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py`、本文件、R7 报告。
  （`scripts/mujoco_rl/pickup/probe_r7_geometry.py` 已于本轮授权内创建并运行。）
- 修改：`source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/teacher.py`
  （仅新增 v7 版本/时序/节点/计划分支；v2–v5 计划字典与摘要逐字节不变，回归测试锁定）、
  `scripts/mujoco_rl/pickup/run_screen.py`（仅新增 R7 分支与共用条件扩展）、tests（新增 v7/R7 测试）。
- 不允许修改：A0 冻结文件（cfg/env/solver/criteria/audit/a0_freeze 与场景 XML）、
  `wrap3.py`（R6 freeze 已锁哈希）、`criteria.py`、`grasp_candidates.py`、`gim3.py`、
  `teacher.py` 的任何既有阈值/时序/门。

## 13. 记录与交付

- 产物目录：`artifacts/left_hand_pickup/<run_id>/`，每次运行独立 `run_id`，禁止覆盖。
- 探针：`geometry_probe.json`（schema `pickup-geometry-probe-r7-2`）、`manifest.json`、`run.log`。
- A1：`static_cert.json`（schema `pickup-static-cert-r7-1`）、`teacher_plan.json`（v7 计划 + 摘要，
  先于任何 episode）、`manifest.json`、`run.log`。
- Screen：`manifest.json`、`episodes.json`、`metrics.json`、`teacher_plan.json`、`run.log`、
  `report.md`、`videos/`。
- 交付汇报（中文）：先结论后证据；列出实际修改/运行、原始证据绝对路径、通过/失败门、
  已测/未测、结论标签与适用范围、命中的判读分支、是否需要更新 `PROJECT_STATUS.md`。

## 14. 执行记录

（执行后填写；每次运行独立 run_id，不覆盖。）

### 14.1 运行清单（2026-12-02，0 + 6 = 6/6 个新 §R7 预算；无 confirm/训练/PPO）

| 阶段 | run_id | episode | 结果 | 关键 SHA256 |
|---|---|---:|---|---|
| A1 v7 静态认证 | `20261202-0320_A1-static-pose-r7` | 0 | `pass=true`（schema `pickup-static-cert-r7-1`） | cert `8851899866157fe79a231056b1abdb28a5576ecb0525c7f88204ded71e621b01`；teacher_plan `15b0fbd83a21366ad5691ac2a157a1aa53f1f233d33f6c23765a3144ab2bc7c6` |
| Screen R7 | `20261202-0321_screen-pickup-r7` | 6 | 0/6 成功；`protocol_valid=true`；分支 B（B1=0，B2=2，B3=0） | teacher_plan `803857d8a15b84db3abf82d0f00b7b7babc8c9cc8654c91930c3f1802e4ddc21` |

- 命令：A1 `python scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py --run-id 20261202-0320_A1-static-pose-r7`；
  screen `python scripts/mujoco_rl/pickup/run_screen.py --run-id 20261202-0321_screen-pickup-r7 --a0-run 20261202-1011_A0-pickup-static-r6 --revision R7 --a1-run 20261202-0320_A1-static-pose-r7`。
- 冻结完整性：12/12 冻结文件（经 R6 freeze）未变；`git_available=false` + SHA256；GPU 时间 0。
- 计划绑定：screen 逐候选重建 v7 计划，`plan_digest` 与 A1 `teacher_plan.json` 逐字节一致
  （`f9cebd1d966e5f50…` / `d902f4f0f6bbad24…`，硬门 `plan_digest_matches_a1_teacher_plan`），
  trim 为 A1 证书的同 SHA（`2c72dc07…` / `fd65a8e1…`），`alpha_stop` 与证书相等（Δ=0.00e+00）。
- 硬门命名映射（§7 名称 → 代码名，其余 26 项为继承门且逐一 PASS）：
  `frozen_files_unchanged` = `frozen_hash_unchanged`；
  `teacher_plan_written_before_episodes` = `plan_frozen_before_episodes`；
  `preflight_pass_for_every_plan` = `plan_preflight_passed`。

### 14.2 A1 v7 认证（0 episode，wall 39.7 s）

- 计量自检 PASS：GIM3-E40x30-C100 以零 trim 的 v5 计划回放至步 144，实测驻留间隙
  14.414/2.327/3.914 mm 与 R5 认证值逐指偏差 −0.0001 mm（门 0.5 mm）。
- 逐候选：4 次固定点迭代收敛；三检查点（α_pre/α_mid/α_stop）最大间隙误差
  0.053/0.043/0.028 mm（Eneg10）、0.053/0.043/0.029 mm（Eneg5），门 1.0 mm；
  45 节点扫描实测窗口首步 212.09（设计 212，时移 0.09 步）与 213.07（设计 213，时移 0.07 步，
  门 2 步）；窗口长 17/16 节点、窗口桌面最小 6.89/6.90 mm（门 5 mm）；
  深度帽 α_stop 实测最小支持间隙 −0.127/−0.108 mm ≥ −1.0 mm；单锚点即过全部门，
  `alpha_linear` 回退未触发；trim 为 constant、命令在关节范围内。
- 证书记录的正式计划摘要即 14.1 的 f9cebd…/d902f4…；设计（零 trim）计划摘要 98a44683…/322c854a…。

### 14.3 Screen R7（6 episode，wall 42.3 s，seed 91001，偏移 (0,0)/(+2,0)/(0,+2) mm）

- 结果 0/6，`protocol_valid=true`，无 top1、无 confirm。全部 29 项硬门 PASS。
- 命中 §9 **分支 B**（0/6，但出现三指同时支持）：三指同时支持步 screen-01 3 个采样（247–258）、
  screen-04 2 个采样（243–257）；**B1=0，B2=2（screen-01、screen-04），B3=0**。
  B1 未再现 ⇒ §9 的"该候选族收口轮"条款**未触发**。
- 机制证据（原始逐控制步记录 + `pickup.criteria`；第 k 控制步 = 记录下标 k+1）：
  - screen-01（Eneg10，标称球位）：contact 事件记录 235；细蠕合/驻留期三指轻托（相对速度
    0.005–0.07 m/s）；抬升段球随 80 mm 手部抬升被托起，球底最高 82.2 mm（首次 ≥50 mm 于记录 282），
    水平漂移仅 16 mm；但抬升/持稳段相对速度多次超出 0.05 m/s 门限（峰值 0.26 m/s）、
    in-hand 距离最后 31.5 mm > 25 mm 球域，
    抬升区拇指+对指共同支持占比仅 6.2 %（4/64 采样）、持稳区 8.0 %；三指法向力峰值
    0.42/0.13/0.16 N（R6 同候选为 1.8–4.5 N）；无禁止接触。逃逸方位 159°（水平面 +x 起算），
    首次水平运动记录 256 / 5.12 s（= 抬升起点）。
  - screen-04（Eneg5，标称球位）：三指轻托后仅抬升 6.5 mm，球沿方位 159° 在桌面上滚离 371 mm
    并滚出桌沿（记录 299 球底已低于桌面上平面 168 mm），无 ≥50 mm 抬升区；峰值力 0.62/0.17/0.25 N；
    无禁止接触。
  - 偏移初始化（4 集）：均未建立拇指+对指支持；食指仅在记录 212 短暂触球，球被轻碰后滚动
    50–105 mm；screen-05/06 各有 1 个禁止接触采样（记录 260，穿透 0.0023 mm，球位于桌面高度、
    与"球在抬升相回弹触桌"一致的形态；记录未分项类别）。
- 与 R6 对照（只陈述两次实测，不作统计推断）：R6 B1=4、球被挤出 123–358 mm、接触载荷 1.8–4.5 N；
  R7 B1=0、标称球位两集球均未被挤飞（16 / 371 mm，后者是滚离而非挤出）、载荷降一个量级，
  并首次出现 ≥50 mm 完整抬升（82.2 mm）。残余卡点从"闭合期挤压逃逸"转移为
  "抬升期保持（retention）：相对速度超限 + in-hand 球域漂出"。
- 偏差与备注：无协议偏差、无重跑、未改任何冻结物理/判据/阈值/候选几何；`report.md` 由运行末尾
  一次生成，未做事后重建。产物：`episodes.json`、`metrics.json`、`manifest.json`、
  `teacher_plan.json`、`run.log`、`report.md`、6 条完整回合 MP4（`videos/`，画面标注 FAIL）。
- 结论标签与适用范围：`Supported`（负结果，screen 口径：固定底座、seed 91001 三个毫米级开发
  初始化、教师 v7 + A1 trim；**未 confirm**）。"轻停闭合消除 R6 挤压逃逸并实现首次 ≥50 mm 抬升"
  为 `Supported within screen scope`；"该几何族可稳定持球 ≥0.5 s"未获支持。
- 后续：不进入 confirm；任何下一轮（例如抬升期保持/接触刚度时序、掌心漏斗几何）需另立
  **单问题新合同**并经用户批准；不得基于本轮数值调阈值。`PROJECT_STATUS.md` 已在 §3 追加
  R7 小节（负结果 + 机制事实），未改变 G1/PPO 等发球路线状态。
