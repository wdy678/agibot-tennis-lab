# A3 左手桌面拾球：低位包覆三指抓取（WRAP3）能否抓起并持稳（R6）

> 定位：本文件是 `EXP-20261202-PICKUP-002`（R5，已执行完毕，screen 0/6，分支 B：三指接触建立但抓持/摩擦根因未解）之后的单问题合同。R5 的失败模式是拇指/食指在球赤道**上方**（仰角 +37°/+29°）对捏，8–9 N 的挤压力把球沿 −y 方向挤出；本轮按用户 2026-12-02 的指示（“只包上半球抓不起来，把抓取面移到下面，至少三根手指抓起来，不怎么掉了，再汇报”）把支持接触面移到球赤道**以下**，其余一切冻结不变。本合同不改变旧合同、旧 run 或 `PROJECT_STATUS.md` 的历史结论。

```yaml
contract_id: EXP-20261202-PICKUP-003
title: 低位包覆三指抓取（WRAP3）能否在冻结物理/判据/阈值下抓起并持稳（screen 口径）
status: Approved
approved: 2026-12-02 用户指示（有界重设计 + ≤6 episode screen；无 confirm/训练/PPO）
created: 2026-12-02
baseline_id: pickup-screen-r5-negative
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结物理/判据/阈值、教师 v5 时序（静置 + 45 步慢速蠕合）与 A1 静态命令补偿机制不变的前提下，
把三根支持指（拇指/食指/中指）的接触点从球赤道上方移到**赤道以下**的包覆位形（WRAP3 族：
拇指仰角 −9.5°、中指 −5.8°、食指 +20.1°，环指/小指在闭合位保持张开），能否让三指在物理到达空间
同时承载、并把球抬升 ≥50 mm 且持稳 ≥0.5 s（≤6 个 screen episode 中 ≥1 个成功）？

## 2. 假设与机制

- `Hypothesis`（H-R6）：R5 的三指接触已建立，失败发生在接触**之后**——上盖式对捏的接触法向都指向
  球心上方，挤压力把球压向无指尖一侧的 −y 逃逸孔；抬升阶段拇指/食指 7.3–9.3 N / 8.2–8.9 N 的
  法向力与仅 1.1–1.5 N 的中指载荷即为证据（R5 §13 已记录）。
- 预期机制：把拇指与中指降到赤道以下后，球在重力方向上落进“指尖—掌心”凹槽：任何逃逸都必须先把
  球抬过低的指尖弧（对抗重力），而掌心在上方封顶；静态力闭合 LP 的摩擦需求比从 GIM3 的 0.446 降到
  0.070（同一冻结阈值 `GATE_FRICTION_MU=1.5` 下余量 ~21 倍），且 A1 命令补偿把 R5 已标定的静态
  到达偏移（≈±5 mm 量级）在标定锚点处抵消。预期三指在慢速蠕合中同时到球（接触窗口 10 步，
  计划步 180–189），随后在抬升段保持三指支持、无滑移、无桌面接触。
- 环指无法参与闭合 −y 逃逸孔：0-episode 静态探测（2026-12-02，读-only）显示环指 dip 面最近只能
  到 16.8 mm（阈值 0.3 mm 目标的 56 倍），且其最近构型把桌面净空压到 3.4 mm（<5 mm 门）；环指/小指
  在闭合位保持 `HAND_OPEN`。同时冻结的非支持净空门 `GATE_OTHER_BALL_MIN_M=3 mm` 本身禁止任何
  非支持指接触球。本设计因此是三指包覆，不引入第四指。
- 能推翻该假设的结果：
  1. A1 静态认证在 ≤10 次不动点迭代内无法把三指间隙误差压到 ≤1.0 mm，或同时窗口不存在/时移 >2 步；
  2. A1 通过但 screen 仍 0/6（分支 B/C 按 §9 细分：包覆后仍挤出、抬升滑移、或仍未接触）；
  3. 补偿执行路径与认证记录不一致（协议错误，直接停止）。

## 3. 结论边界

- 能回答：固定底座、标称球位 ±2 mm 三个固定开发初始化、程序教师 v5 + A1 静态命令补偿下，
  **低位包覆三指**位形能否完成 5 cm 抬升/0.5 s 持稳（screen 口径）。
- 不能回答：更大球位范围、随机扰动、25 cm 完整举起、自由站立、学习策略、sim-to-real、动作效率；
  也不能回答接触载荷下的动态柔度残差（只能由 screen 结果界定）。
- “包覆”在此是**几何包覆**（支持接触的仰角分布 + 冻结静态门/闭合路径门），不是全封闭手掌；
  环指缺席是结构事实（见 §2），不是判据放宽。

## 4. 冻结 baseline

- baseline ID：`pickup-screen-r5-negative` = run
  `artifacts/left_hand_pickup/20261202-0928_screen-pickup-r5`（teacher v5 + A1 trim，0/6，
  分支 B：三指接触建立、球被挤出 −y，抬升 ≤0.1 mm）。历史基线，不重跑。
- 冻结设置：A0 v4 `artifacts/left_hand_pickup/20261201-1609_A0-pickup-static-r3/frozen_setup.json`
  的 11 个冻结文件字节全部保持不变（`hashes` 逐项复验）。
- 保持不变：物理/资产/碰撞/摩擦/恢复系数、成功判据 `pickup.criteria`、全部阈值
  （`GATE_TABLE_MIN_M=0.005`、支持间隙带 [0, 2 mm]、`SUCCESS_MAX_PENETRATION_M=0.002`、
  `GATE_OTHER_BALL_MIN_M=0.003`、`GATE_JOINT_MARGIN_MIN_RAD=0.02`、`GATE_OPPOSITION_MIN_DEG=150`、
  `GATE_FRICTION_MU=1.5`、5 cm 抬升、0.5 s 持稳、in-hand 25 mm）、PD/动作空间/控制频率（50 Hz）/
  episode 8 s、教师 v2/v3/v4 路径、§15.5 接触窗口规则、渲染与分母。
- 代码状态：`git_available=false`；执行前记录本合同、`wrap3.py`、`freeze_wrap3.py`、
  `calibrate_static_pose_r6.py`、`run_screen.py`、`teacher.py`、cfg 与冻结文件的 SHA256 到 manifest。
  不得使用“当前默认值”代替快照。

## 5. 变量设计

### 干预（本轮唯一变化）

- 新候选族 `WRAP3`（新非冻结模块 `pickup/wrap3.py`，SHA256 记入 R6 freeze 与全部 manifest）：
  - 臂位形 = 冻结 cfg 的 `WRAPSEED-T05-DEEPEST` 的 7 个臂关节（q17 前 7 维，字节取自 cfg）；
  - 闭合位 = 该 seed 的手部 10 维，其中环指/小指（`NON_SUPPORT_ACTIVE_IDX`）替换为 `HAND_OPEN` 值；
  - 求解器 = 冻结 `gim3.solve_three_finger_gap`（同一确定性最小二乘、同一关节边界、拇指 roll 软钉扎），
    支持间隙目标 0.3 mm；
  - 注册网格（预注册，执行前冻结）：拇指向仰角 ∈ {−10°, −5°} × 食指仰角 15° → 2 个候选：
    `WRAP3-Eneg10x15-C100`、`WRAP3-Eneg5x15-C100`；
  - 可采性/排序规则（与 R3 §15.6 相同的预注册规则）：admissible = 冻结 `static_gates` +
    `closure_path`（含 5% 过冲样本）+ 教师 v5 计划预检（含非空接触窗口与窗口桌面 ≥5 mm）；
    排序：最坏静态支持间隙升序（更深者先）→ 接触窗口最小桌面净空降序 →
    `force_closure.required_mu_ratio` 升序 → id。取前 2 个（网格恰好 2 个）。
  - 门族键：WRAP3 与 WRAP 共享拇指/食指/中指支持集，冻结门以 `"WRAP"` 键评估
    （`support_names_for()` 冻结不可改；同 R3 的“等价族键”先例）。
  - `teacher.WINDOW_SUPPORTS_BY_FAMILY` 增加 `"WRAP3": ("thumb", "index", "middle")`（规划器代码，
    非 A0 冻结文件；R3 已有同样先例地增加 `"GIM3"`）。该条目只用于窗口规则查表，不改变任何阈值。

### 对照组

- R5 run（历史，不重跑）：同一冻结 GIM3 population、teacher v5 + A1、同一 3 个固定初始化，0/6。

### 本轮不改变

- 粒子/接触参数、判据代码、阈值、episode 结构、教师分段时序、A1 补偿算法与限幅（±0.02 rad/迭代、
  ≤10 迭代、收敛 5e-4 rad）、开发 seed 91001、初始化偏移 (0,0)/(+2,0)/(0,+2) mm、分母（全 episode）。

## 6. 冻结与认证流程（全部 0 episode）

1. **R6 冻结**（`freeze_wrap3.py`，0 episode）：读 A0 v4 setup、复验其 `hashes`、运行 `wrap3.scan_wrap3`
   全网格、按 §5 规则定 population、`verify_wrap3_selection` 复算全部记录值、对 population 首行做
   运行时审计；写 `frozen_setup.json`（父 setup 全部顶层字段前向携带 + `wrap3_candidates` +
   `r6_candidate_parameterization` + 计量自检参考）。任何一项失败 → 协议错误，退出码 3。
2. **A1 静态认证**（`calibrate_static_pose_r6.py`，0 episode）：与 R5 完全相同的定点算法与门：
   对每个候选在 α_pre 锚点做静态保持（0.3 s 过渡 + 0.2 s 平均），把物理到达状态归约为腰-0 17 自由度
   模型位形（掌位姿匹配），命令增量 = clip(q_design − q_fit, ±0.02 rad)，≤10 迭代，收敛 5e-4 rad；
   随后认证 45 个蠕合 α 的静态扫描：检查点间隙误差 ≤1.0 mm（α_pre、中间、1.0）、实现窗口相对设计
   窗口时移 ≤2 步、窗口桌面 ≥5 mm、裁剪后命令在关节范围内；单锚点缺席时启用 ≤3 锚点 α 线性回退。
   **计量自检（工具门）**：A1 开始前用同一工具、零裁剪复算 GIM3-E40x30-C100 的 R4 驻留间隙
   （14.414/2.327/3.914 mm，R5 已认证值），偏差 ≤0.5 mm 才继续；否则视为工具错误（协议错误）。
   球在认证期间停放在 `(1.6, 2.0, 1.0) m`（自由体、正常重力与接触、距手与桌面 >0.3 m），
   这是 R6 管线唯一的球状态写且仅为测量（同 R5 §6/§10 先例），不创建 episode。
3. **Screen**（`run_screen.py --revision R6`，≤6 episode）：2 候选 × 3 固定初始化，seed 91001；
   只有 A1 证书 PASS 且计划裁剪与证书逐字节绑定才允许采样。

## 7. 运行协议

- 每个 episode：同一冻结场景/初始化、`teacher.run_plan` 280 步、`criteria.evaluate_episode` 判定；
  视频仅辅助显示，永不作为判据。
- 硬门（采样前/采样中强制，任一失败即退出码 3，不得重试）：
  `frozen_files_unchanged`、`r6_population_frozen`、`a1_static_cert_pass`、
  `plan_carries_certified_trim`、`static_cert_recorded_before_episodes`、
  `episode_budget_r6_within_6`、`teacher_plan_written_before_episodes`、
  `preflight_pass_for_every_plan`。

## 8. 验收与判据

- A1 门（全部必须）：每候选 `final.pass`、检查点最大间隙误差 ≤1.0 mm、窗口非空且时移 ≤2 步、
  窗口与驻留桌面 ≥5 mm、裁剪后命令在关节范围内、`command_trim_sha256` 与计划执行字节一致。
- Screen 主指标（分母 = 全部 6 个完整 episode）：`criteria` 成功数、三指支持首次/最长区间、
  抬升高度、持稳时长、滑移、穿透、桌面接触、挤出方向；逐 episode 原始记录 + 确定性汇总。
- 成功定义**不重新解释**：`pickup.criteria` 原文（3/3 支持、in-hand ≤25 mm、相对速度 ≤0.05 m/s、
  抬升 ≥50 mm、持稳 ≥0.5 s、无穿透 >2 mm、无禁止接触）。

## 9. 判读分支

- **A（≥1/6 成功）**：低位包覆成立 → 结论 `Supported`（screen 口径）；下一步另行起草 confirm 合同
  （held-out seeds 65001–65003 保持未触碰，需单独授权）。
- **B（0/6，但有 episode 出现三指同时支持）**：按失败阶段细分并报告：
  B1 接触后挤出（球心水平位移 >20 mm 且抬升 <5 mm）；B2 抬升中滑移/掉落（抬升 ≥5 mm 后滑移 >10 mm
  或持稳 <0.5 s）；B3 抬升失败（臂 IK/关节限位/桌面接触）。记录三指法向力峰值与方向作为机制证据。
- **C（0/6，无任何三指同时支持）**：包覆位形在动力学下仍不可达 → 结论 `Supported` negative，
  下一轮只允许改候选几何/教师时序，不得动阈值。
- **D（协议错误）**：冻结漂移、证书/计划不绑定、预算越界、A1 工具自检失败 → 立即停止，按 §10 处理，
  本轮不产生研究结论。

## 10. 预算、停止与协议错误

- 研究 episode 预算：A1 0 + screen ≤6（全新 §R6 预算，不复用 §14.6/§15/§16/§17 余额）。
- 无 confirm、无训练/PPO、无大规模参数搜索、无新 seed 扫描；6 个 episode 跑完即停，不因中间结果加跑。
- 任何硬门失败或 manifest/证书不一致 = 协议错误：停止、保留现场、写清失败点；不得边改协议边累计结果。

## 11. 禁止事项

- 不焊接/传送/隐藏外力/回合内重置球状态；不修改冻结物理、判据、阈值、分母。
- 不改变 A1 限幅/迭代/容差；不把 screen 数值用于提前停止、选列、调参或决定是否 formal。
- 不动 held-out seeds 65001–65003；不启动 confirm seeds 91101–91103。
- 视频/截图不作为验收证据；不得用“当前默认值”代替冻结快照。

## 12. 允许修改的文件范围

- 新增：`source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/wrap3.py`、
  `scripts/mujoco_rl/pickup/freeze_wrap3.py`、
  `scripts/mujoco_rl/pickup/calibrate_static_pose_r6.py`、本文件、R6 报告。
- 修改：`scripts/mujoco_rl/pickup/run_screen.py`（仅新增 R6 分支与共用条件扩展）、
  `teacher.py`（仅 `WINDOW_SUPPORTS_BY_FAMILY` 增加 `"WRAP3"` 条目）、tests（新增 WRAP3/R6 测试）。
- 不允许修改：A0 冻结文件（cfg/env/solver/criteria/audit/a0_freeze 与场景 XML）、
  `teacher.py` 的任何阈值/时序/门、`criteria.py`、`grasp_candidates.py`、`gim3.py`。

## 13. 记录与交付

- 产物目录：`artifacts/left_hand_pickup/<run_id>/`，每次运行独立 `run_id`，禁止覆盖。
- R6 freeze：`frozen_setup.json`、`manifest.json`（`git_available=false` + 关键文件 SHA256）、
  `metrics.json`、`run.log`。
- A1：`static_cert.json`（schema `pickup-static-cert-r6-1`）、`manifest.json`、`run.log`。
- Screen：`manifest.json`、`episodes.json`、`metrics.json`、`teacher_plan.json`、`run.log`、
  `report.md`、`videos/`。
- 交付汇报（中文）：先结论后证据；列出实际修改/运行、原始证据绝对路径、通过/失败门、
  已测/未测、结论标签与适用范围、命中的判读分支、是否需要更新 `PROJECT_STATUS.md`。

## 14. 执行记录

（2026-12-02 执行；0 + 0 + 6 episode；全部协议门通过。）

- **R6 冻结（`20261202-1011_A0-pickup-static-r6`，0 episode）**：父 A0 v4
  `20261201-1609_A0-pickup-static-r3`；12/12 冻结文件重验不变；WRAP3 注册网格 2 行全部
  admissible；`verify_wrap3_selection` 全项通过；population
  `WRAP3-Eneg10x15-C100`、`WRAP3-Eneg5x15-C100`；`frozen_setup.json` SHA256
  `d4b875d2736ab86479a0ef22728ab76af00e0f2d7da73dd7af2638f975fce4eb`。

- **A1 首次尝试 `20261202-1014_A1-static-pose-r6`（0 episode，66.7 s，证书 FAIL，保留不覆盖）**：
  固定点迭代本身收敛（`max|q_err|` ≤ 2.3e-4 rad），但静态保持从关键帧直接跳入 WRAP3 位形：
  低位手指穿过桌面（桌面间隙 −75.77 mm），扫描首行（α=0.621，步 145）实测间隙
  146.77/80.11/84.11 mm，而设计意图为 20.6/8.77/9.54 mm ⇒ 证书 FAIL
  （SHA256 `cea52cd361d2c5bc…`）。判定为**测量路径缺陷**（与本合同 §6 "dwell 落点测量"的
  注册口径不符），不是候选不可行；0 episode，未消耗任何研究预算。

- **A1 修复与重跑**：`calibrate_static_pose_r6.py` 的 `certify()` 在每次静态保持前先执行与
  固定点相同的前缀回放（计划步 0–144，含候选 trim），再测 45 个 α；限幅/迭代/容差/门全部
  未变（R5 工具与证书未动）。重跑 `20261202-1020_A1-static-pose-r6b`（0 episode，38.0 s）
  **PASS**：证书 SHA256 `b41f2341ce7bfc35a5fb6e011b2f12f9528e2bcd1db02fb806ea37a3516fcf1a`；
  两候选均为 constant trim（SHA256 `2c72dc0720670a79…` / `fd65a8e18ed274e3…`）；
  检查点最大间隙误差 0.053 mm（门 1.0 mm）；窗口首步 180（设计 180，时移 0）、10 步、
  窗口桌面最小 6.60 mm；计量自检复算 R5 已认证 GIM3 驻留间隙，逐指偏差 −0.0001 mm
  （门 0.5 mm）；球停放在 (1.6, 2.0, 1.0) m 仅为测量。

- **Screen `20261202-1030_screen-pickup-r6`（6/6 episode，wall 33.9 s，seed 91001，
  偏移 (0,0)/(+2,0)/(0,+2) mm，无重试）**：`frozen_files_unchanged`、
  `r6_population_frozen`、`a1_static_cert_pass`、`plan_carries_certified_trim`、
  `static_cert_recorded_before_episodes`、`episode_budget_r6_within_6`、
  `plan_preflight_passed`、`plan_frozen_before_episodes` 及全部共享门 PASS，
  `protocol_valid=true`；**0/6 成功**，命中 §9 **分支 B**（B1=4，B2=0，B3=0；2 个
  episode 无任何支持接触）。
  - 三指同时支持（`aux_contact_flags` 原始逐控制步）：screen-01 步 187–190、screen-03
    步 207、screen-04 步 187–190、screen-06 步 187–190 三指同时接触；但中指法向力峰值
    仅 0.15/0.29/0.15/0.03 N，承载者为拇指+食指（1.8–4.5 N）。
  - 失败机制（`Supported`）：球仍从 −y 方向（含 +x 分量）被挤出——四条有接触 episode 的
    球 XY 位移 0.123/0.358/0.184/0.132 m，最大抬升仅 0.8–5.0 mm，hold = 0 s；
    `(+2,0) mm` 两个 episode 支持接触为 0，**步 179（蠕合末段，α≈0.9）球即开始移动**
    （位移 0.143/0.198 m）；screen-05 在步 195 抬升段出现 `forbidden_contact`
    （球已被推出后被手臂扫到）。
  - 冻结几何支撑的解释（`Supported`）：食指/中指方位角相邻（+25.8°/+79.2°），拇指在对侧
    （−159.6°/−153.0°），拇指—食指之间存在约 185° 的开放弧（−y/+x 区域），球从该弧挤出；
    中指虽接触但基本不承载，三向 force closure 未形成。
  - 交付：`teacher_plan.json`（SHA256
    `a2b59a91deef6624299c68314d21860d2184c1a835051cf11fdc0232291970c3`）、
    `episodes.json`、`metrics.json`、`manifest.json`、`run.log`、`report.md`、
    6 条完整回合 MP4（`videos/`，画面标注 FAIL；诊断视频
    `screen-03_WRAP3-Eneg10x15-C100_i2.mp4`）。

- **视图修正（不涉及原始数据）**：运行后修正 `report.md` 两处生成器措辞
  （`support_contact_samples` 实为"拇+对指"采样而原表头写作"三指"；§10 原按通用模板建议
  confirm，与本合同 §9 分支 B 冲突）与 §6 首接触数字格式；`run_screen.py` 模板同步修正。
  `episodes.json`、`metrics.json`、`manifest.json`、`teacher_plan.json` 与视频未改写。
  `metrics.json` 的 `r6_b_subbranch` 为 null（生成顺序在 `build_report` 之前），细分可由
  `episodes.json` 按 §9 阈值确定性复算，`report.md` §4f 已列出。

- **预算与边界**：A1 0 + screen 6（§R6 新预算恰好 6/6）；未进入 confirm；未使用
  seeds 91101–91103；未触碰 held-out 65001–65003；未改任何阈值/判据/物理/教师门；
  无训练/PPO/参数搜索。

- **判读**：合同 §9 分支 B ⇒ `Supported` 负结果（仅 screen 范围），不进入 confirm；
  下一轮仅允许另立**单问题合同**（候选几何/教师时序，例如重分配三指方位角），
  不得在本次结果上调阈值，需用户批准后执行。
