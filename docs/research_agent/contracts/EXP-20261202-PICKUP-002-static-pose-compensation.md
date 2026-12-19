# A3 左手桌面拾球：命令层静态位姿补偿合同（R5）

> 定位：本文件是 `EXP-20261130-PICKUP-001`（已 Complete，screen 0/24 负结果收口）之后的新一轮单问题合同草案，承接其 §16.8 的卡点归属（命令层位姿与物理到达位姿之间的静态不对称偏移）与 §17 的轮次结束决定。本文件不改变旧合同、旧 run 或 `PROJECT_STATUS.md` 的历史结论；未获用户批准前保持 `Draft`，不执行任何采样。

```yaml
contract_id: EXP-20261202-PICKUP-002
title: 命令层静态位姿补偿能否恢复三指同时到达并把球真实抓起（screen 口径）
status: Approved
created: 2026-12-02
baseline_id: pickup-screen-r4-negative
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结 GIM3 候选、冻结物理/判据/阈值、教师 v4 闭合曲线（静置 + 45 步慢速蠕合）不变的前提下，
把计划目标位姿在**命令层**做静态逆补偿（以实测到达位姿离线求命令修正、采样前冻结），能否让三指在
**物理到达空间**恢复设计同时性（各指间隙与冻结 17 自由度模型的差 ≤1.0 mm、同时窗口存在且时移
≤2 个控制步），并在其后 ≤6 个 screen episode 中出现 ≥1 个候选 3/3 完成抓取—抬升—持稳？

## 2. 假设与机制

- `Hypothesis`（H-R5）：R4 的残余卡点主体是**静态、可测、可补偿**的确定性偏移——臂伺服稳态误差
  ≈ [+2.8, −5.6, −4.9] mm 与 `waist_pitch` 柔度追加 ≈ [+2.6, −6.2, −4.9] mm（T/I/M，§16.8）。
  若在命令层把这两部分抵消，物理到达几何将回到设计几何：拇指从命令空间最近的 9.0 mm 出发、
  食指/中指 12.1–14.1 mm，蠕合中三指以 0.2–0.3 mm/步 的速度在 ~2–4 个控制步内相继到球
  （拇指先、对向指几乎同时），球被“笼住”而非单边推出。
- 预期机制：手臂命令修正量在静置位姿上收敛为常值（或 α 上的缓变插值），不改变动力学、不添加外力、
  不写球状态；接触后的残余柔度（接触载荷引起的额外偏转）不在补偿范围内，计入残差。
- 能推翻该假设的结果：
  1. A1 静态认证在 ≤10 次不动点迭代内无法把三指间隙误差压到 ≤1.0 mm，或同时窗口不存在/时移 >2 步；
  2. A1 通过但 B 阶段仍无任何三指同时支持或抬升（§9 分支 C）；
  3. 补偿执行路径与认证记录不一致（协议错误，直接停止）。

## 3. 结论边界

- 能回答：固定底座、标称球位 ±2 mm 三个固定开发初始化、程序教师 + 静态命令补偿下，物理到达几何能否
  恢复设计同时性并完成 5 cm 微抬/0.5 s 持稳（screen 口径）。
- 不能回答：更大球位范围、随机扰动、25 cm 完整举起、自由站立、学习策略、sim-to-real、动作效率；
  也不能回答接触载荷下的动态柔度是否仍构成残余卡点（只能由 B 阶段结果界定）。
- 本合同的“同时性”是**间隙同时性**（三指支持间隙同时进入冻结 ±2 mm 带），不是力/摩擦意义上的同时接触。

## 4. 冻结 baseline

- baseline ID：`pickup-screen-r4-negative` = run `artifacts/left_hand_pickup/20261201-1703_screen-pickup-r4`
  （teacher v4，0/6，分支 C；计划摘要 SHA256 `e31a547daa2d514c…`）。历史基线，不重跑。
- 冻结设置：A0 v4 `artifacts/left_hand_pickup/20261201-1609_A0-pickup-static-r3/frozen_setup.json`
  （11 个冻结文件 + 候选表 `['GIM3-E40x30-C100', 'GIM3-E35x30-C100']`）全部字节不变。
- 保持不变：物理/资产/碰撞/摩擦/恢复系数、成功判据 `pickup.criteria`、全部阈值
  （`GATE_TABLE_MIN_M=0.005`、±2 mm 间隙带、`SUCCESS_MAX_PENETRATION_M=0.002`、5 cm 抬升、0.5 s 持稳）、
  PD/动作空间/控制频率（50 Hz）/episode 8 s、教师 v2/v3/v4 路径、§15.5 窗口规则、渲染与分母。
- 代码状态：`git_available=false`；执行前记录本合同、`teacher.py`、`run_screen.py`、
  `calibrate_static_pose.py`、`gim3.py`、cfg 与冻结文件的 SHA256 到 manifest。不得使用“当前默认值”代替快照。

## 5. 变量设计

### 对照组

- R4 run（历史，不重跑）：同一 population × 3 固定初始化、teacher v4、无命令补偿，0/6。

### 干预组（单一变量：命令层的静态手臂位姿修正）

- 教师 v5 = v4 计划 + **每候选一个 7 维手臂命令修正**（作用于 v4 中手臂命令恒为 `q_arm` 的
  闭合+静置+蠕合阶段，即命令步 100–189）：
  - A1 静态标定（0 episode，采样前完成）：对 dwell 位姿（α = α_pre）做不动点迭代——
    实测到达 q17（臂 7 关节）与目标 q17 的关节误差回加到命令，≤10 次迭代、每迭代每关节限幅 0.02 rad；
    目标 = 冻结 17 自由度模型在 `waist_*=0` 下的设计位姿。
  - 修正自闭合段起点（步 100）即生效，使手臂在 dwell 前有 30 步（0.6 s）+ 15 步（0.3 s）稳定时间；
    避免在 dwell 中途阶跃命令破坏静态认证所假设的稳态。
  - 若单点修正在 A1 的 45 点 α 扫描上超差，允许 α 上 ≤3 个锚点的线性插值修正；仍须整体通过 A1 后冻结。
  - 计划字典同时记录 `arm_intended`（设计位姿）与 `command_trim`（修正量）；执行命令 = intended + trim。
  - **冻结 §15.5 预检继续作用于设计位姿**（与 R4 逐位相同，必须通过）；修正后的执行命令另由 A1
    静态认证在“物理到达空间”检查（见 §7）。不把修正后的命令几何塞进冻结预检来改判语义。
- 接近段（0–99）、抬升段（190–229）与保持段（230–279）命令不变；α 时序不变；接触语义不变。

### 保持不变

- 球为自由刚体：无 welding、无状态传送、无隐藏外力、无回合内重置；A1 标定期间的球移除只用于测量
  （见 §6），不属于任何 episode，不产生成功/失败判定。
- 采样、渲染、判据、分母、硬门、population、种子与预算口径不变。

## 6. 数据与样本

- **A1 静态认证（0 episode）**：每候选新建 env；把球心置于 `(1.6, 2.0, 1.0)` m 的远置区域
  （与手/桌最近距离 >0.3 m，自由体、正常重力与接触），对 dwell 位姿与 45 个蠕合 α 逐一做静态保持
  （0.3 s 过渡 + 0.2 s 取均值），记录到达 q17、腰关节、解析三指间隙与桌面间隙。A1 为工程认证，
  不进入 episode 分母，不改变 `PROJECT_STATUS.md` 结论。
- **B screen（≤6 episodes）**：2 候选 × 3 固定开发初始化（seed 91001；球 XY 偏移 `(0,0)`、`(2,0)`、
  `(0,2)` mm），teacher v5；无重试、无补跑。
- 不触碰 confirm seeds 91101–91103 与发球 held-out seeds 65001–65003。

## 7. 指标与验收

### 硬门槛

- A1（全部满足才允许进入 B；0 episode）：
  1. 不动点收敛：三指间隙误差 `max|achieved − intended| ≤ 1.0 mm`，检查点 α ∈ {α_pre, (α_pre+1)/2, 1.0}。
  2. 同时窗口：45 点扫描中存在 ≥1 个 α 使三指到达间隙全部 ∈ [−2, +2] mm；且窗口首步与冻结预检的
     设计窗口首步相差 ≤2 个控制步（E40 设计 178、E35 设计 177）。
  3. 桌面：窗口内与 dwell 位姿的到达几何桌面间隙 ≥ `GATE_TABLE_MIN_M`。
  4. 计量学交叉校验：未补偿的 dwell 到达间隙必须复现 R4 复算值（E40 [+14.4, +2.3, +3.9]、
     E35 [+14.3, +0.8, +2.4] mm）±0.5 mm，否则判为标定工具错误（协议错误，停止）。
- B（除既有协议门外）：`r5_population_frozen`、`episode_budget_r5_within_6`、
  `static_cert_recorded_before_episodes`（`static_cert.json` 与 `command_trim` 的 SHA256 一致）、
  `executed_plan_digests_match_frozen`、`plan_preflight_passed`（设计位姿）、`records_complete`、
  `ball_reset_nominal`、`no_nan`。

### 主要指标

- 成功 = 冻结 `pickup.criteria` 完整判据（抬升 ≥0.05 m、持稳 ≥0.5 s 等）；分母 = 全部 6 个完整 episode；
  每候选 3/3 才冻结 top1。A1 结果不进入成功率分母。

### 辅助诊断

- 首触步与顺序、三指峰值法向力、球位移、dwell/窗口到达间隙、`command_trim` 幅度与迭代轨迹、
  腰关节轨迹。辅助诊断不得替代主要指标。

### 覆盖检查

- candidate × init 六桶齐全；缺桶、协议错误或硬门失败 → 直接失败，不补跑。

## 8. 执行阶段与预算

1. 静态检查/单元测试：v5 形状测试、v2–v4 逐位回归、A1 工具测试。
2. A1 静态认证：0 episode，CPU ≤15 min；认证产物先于任何 episode 冻结并记 SHA256。
3. B screen：≤6 episodes（本合同新预算，与 §14.6/§15/§16 无关），wall ≈1 min 量级 + 视频渲染。
4. 不做正式评测/confirm；不训练。

- 提前停止条件：A1 超差或工具校验失败、测试失败、冻结文件哈希漂移、NaN、协议错误、任何未预算重跑。
- 截止交付：已完成阶段的原始结果、未完成原因与卡点。

## 9. 判读分支

- **分支 A（A1 通过 + 3/3 成功）**：screen 口径 `Supported`；冻结 top1 并交付完整拾球视频；
  confirm 90 需用户另行批准。
- **分支 B（A1 通过 + 有接触/部分抬升或持稳，未 3/3）**：`Supported` 负结果；用量化记录区分
  “同时性已修复但摩擦/夹持不足”与“残余动态偏移”，不进入 confirm。
- **分支 C（A1 通过 + 仍无任何抬升/持稳）**：静态偏移假设不足以解释残余；转入新的单问题合同
  （候选方向：接触载荷下的动态柔度/摩擦、接触反馈闭环），不得直接调阈值。
- **分支 D（A1 失败）**：静态可补偿性被证伪；**不消耗任何 episode**，停止并向用户提交：
  是否转向 waist 3 DOF 纳入运动学/gate（需重冻结）或更换抓型几何。
- 协议/证据无效：停止，修订合同，不沿用结果。

## 10. 允许和禁止

### 允许

- 可修改文件：`source/agibot_tennis_lab/.../pickup/teacher.py`（追加 v5 层）、
  `scripts/mujoco_rl/pickup/run_screen.py`（新增 R5 revision 与硬门）、
  新增 `scripts/mujoco_rl/pickup/calibrate_static_pose.py`、`tests/test_pickup_teacher.py`（追加）、
  本合同与 run 产物目录。
- 可运行命令类型：静态检查、单元测试、A1 静态标定、≤6 episode screen、报告生成。
- 可创建产物：A1 `static_cert.json`、`teacher_plan.json`（含 trim）、`episodes.json`、`metrics.json`、
  `manifest.json`、`run.log`、`report.md`、`videos/`。

### 禁止

- 不改物理/资产/碰撞/摩擦/判据/阈值/分母；不改 A0 冻结候选表与 17 自由度模型（含 `grasp_candidates.py`）。
- 不按 episode 结果回调 trim 或 α；trim 只允许由 A1 采样前确定并冻结。
- 不焊接/传送/隐藏外力/回合内重置球状态；A1 的球远置仅限测量，且必须记录。
- 不进入 confirm、不训练、不 PPO、不跑 held-out、不做未预算重跑。
- 视频只是辅助视图，判定只来自逐控制步记录与 `pickup.criteria`。

## 11. 交付物

- A1：`static_cert.json`（每候选的迭代轨迹、检查点间隙 intended vs achieved、45 点窗口扫描、腰轨迹、
  工具与计划的 SHA256）。
- B：`teacher_plan.json`（intended + trim，采样前）、`episodes.json`、`metrics.json`、`manifest.json`、
  `run.log`、`videos/`、按 `RUN_REPORT_TEMPLATE.md` 的 `report.md`。
- 对 `PROJECT_STATUS.md` 的更新建议（按判读分支；不直接改研究路线）。

## 12. 批准记录

- 用户批准原话或引用：“直接批准所有，看这次能不能把球平稳的拿起来好吧”
- 批准日期：2026-12-02
- 批准范围：A1 静态认证（0 episode）与（A1 通过后）B ≤6 episode screen 的全范围；
  不含 confirm（seeds 91101–91103）、训练/PPO、held-out 与任何未预算重跑。

---

**工具注意事项（预注册）**：`PickupKinematics.apply()` 只写 17 个臂/手关节、不重置腰 qpos
（PICKUP-001 §16.8）。A1 标定脚本与任何离线复算必须在每次 `apply()` 前显式把 kin 的腰关节置 0；
runner 本身不写腰，历史计划均在腰=0 下认证。若违反本注意导致预检异常，按协议错误停止，不得带腰重试。

**与 R4 的差异清单（单一变量核对）**：仅新增“命令层静态手臂修正”和“A1 认证门”；
population、种子、初始化、α 时序、教师 v4 其余阶段、判据、阈值、分母、渲染全部不变。

## 13. 执行记录（2026-12-02）

### 13.1 A1 静态认证（0 episode，批准范围内）

- run：`artifacts/left_hand_pickup/20261202-0927_A1-static-pose-r5/`，退出码 0，wall 32.7 s
  （预算 CPU ≤15 min），`research_episodes = 0`；`static_cert.json` SHA256
  `6dae70debb6495ca03c76bc4d6fc8da56c7a770a3babeb85e35f7ed90066c120`。
- 测量球位：(1.6, 2.0, 1.0) m，与手/桌最近距离 1.912 / 1.261 m（>0.3 m），自由体、
  正常重力与接触；每候选认证会话结束时球均落到地面（z≈0.02 m），与手/桌的
  forbidden contact 计数为 0。
- A1.4 计量学：未补偿 dwell 物理间隙复现 R4 复算值——E40 Δ = [−0.0001, −0.0001, −0.0001] mm、
  E35 Δ = [+0.0002, +0.0002, −0.0003] mm（容差 ±0.5 mm）⇒ 标定工具与 R4 复算一致，
  非工具错误。
- A1.1–A1.3（每候选 4 次不动点迭代收敛，`max|q_err| = 7e-6 rad`；检查点按
  α ∈ {α_pre, (α_pre+1)/2, 1.0} 计 `max|achieved − intended|`）：

| 候选 | α_pre | trim 模式 | trim SHA256 | 检查点误差 α_pre / mid / 1.0 (mm) | 窗口首步（设计） | 窗口步数 | 窗口桌面最小 (mm) |
|---|---:|---|---|---:|---:|---:|---:|
| GIM3-E40x30-C100 | 0.638538 | constant | `9cc3e80873a0a10a…` | 0.884 / 0.065 / 0.046 | 178（178） | 12 | 22.68 |
| GIM3-E35x30-C100 | 0.670584 | constant | `fb4e239407c779a2…` | 0.928 / 0.032 / 0.064 | 177（177） | 13 | 22.67 |

- `cert.pass=true`，`every_candidate_pass=true`；trim 于首个 episode 前冻结，后续 screen
  只执行该值（§5 禁止按 episode 回调）。

### 13.2 B screen（≤6 episode，批准范围内）

- run：`artifacts/left_hand_pickup/20261202-0928_screen-pickup-r5/`，退出码 0，wall 32.8 s；
  `protocol_valid=true`（24 项硬门全 PASS）；2 候选 × 3 固定初始化 = 6/6 预算，seed 91001，
  无重试；confirm seeds 91101–91103 与 held-out 65001–65003 未触碰。
- `teacher_plan.json` SHA256 `0fbe494a873ca8e89458bf58edf653fa20fb543bcc63fcc54862f7db0db624f4`；
  逐候选计划摘要 `b67683c0…`（E40）/ `3de53e78…`（E35）；
  `executed_plan_digests_match_frozen=true`；`static_cert_recorded_before_episodes=true`
  （计划内 `command_trim` SHA 与 A1 证书逐候选一致）。
- **结果：0/6 成功；命中 §9 分支 B**（A1 通过 + 三指接触已建立、未 3/3、无抬升/持稳）：
  - 三指首触步（T/I/M）：E40 init0/1/2 = 186/187/188、181/185/188、184/187/181；
    E35 init0/1/2 = 185/186/188、184/186/187、186/185/186。三指首触跨度 1–7 个控制步，
    全部落在设计蠕合窗口（178/177 起）内；R4 的单侧提前弹出（食指/中指先贴球）未再出现。
  - 每 episode 支持接触采样 14–17（逐 episode 14/15/14/17/17/17）；`separation` 与 `lift`
    事件全部为 null；max lift ≤0.1 mm；hold = 0 s。
  - 抬升阶段（190–229）球心 z 恒为 0.780 m（球底始终贴桌），拇指/食指峰值法向力
    7.3–9.3 N / 8.2–8.9 N，中指仅 1.1–1.5 N；球被推向 −y，lift 段内 XY 位移 6.6–11.3 cm，
    随后脱离手指在桌面上滚动（单 episode 轨迹到 y≈−0.139 m）；全 6 episode 球 XY 位移
    最大 0.23–0.29 m。
  - 卡点归属（`Supported`）：静态同时性已修复并被动态执行证实；残余卡点为**夹持/摩擦
    （force closure）不足**——中指几乎不加载，拇指-食指夹持在抬升时把球侧向挤出，
    球从未离开桌面。
- 结论标签：`Supported`（负结果，screen 口径：固定底座、±2 mm 三个固定初始化、
  程序教师 + A1 静态补偿；未 confirm）。
- 偏差记录（不影响原始证据）：报告视图在 run 完成后做了一次确定性重建。触发原因：
  R5 分支文字最初按“仅 lift/hold”判定落到 C，与 §9 分支 B 的“有接触”口径不符；
  修正仅改 `run_screen.py` 的 R5 报告分支文字与文档串，不涉及计划、物理、判据或硬门。
  采样时 `run_screen.py` SHA256 `f775c8e1b8f5…`，重建视图时 `e0a0732a…`；
  `episodes.json`、`metrics.json`、`manifest.json`、`teacher_plan.json` 与视频未被改写。
- 判读后果：不进入 confirm；`PROJECT_STATUS.md` 记录本轮结论与唯一残余卡点；
  下一步需新的单问题合同（夹持力/摩擦或接触反馈闭环），不得在本次结果上调阈值。

