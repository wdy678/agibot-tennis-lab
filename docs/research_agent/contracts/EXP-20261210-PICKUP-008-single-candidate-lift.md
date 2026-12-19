# EXP-20261210-PICKUP-008 — R11 单候选 WRAP3B-Eneg5x15 预载起升 screen

```yaml
contract_id: EXP-20261210-PICKUP-008
title: 单候选 WRAP3B-Eneg5x15-C100（中指接触化，A1 g*=0.30 mm）的 screen 起升验证
status: Approved  # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-12-10
baseline_id: R10 freeze 20261203-1724_A0-pickup-static-r10 / R10 A1 20261203-1725_A1-static-pose-r10（Eneg5x15-C100 行）
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结场景/资产/物理/臂位/接近/闭合/预载链与 teacher v9 全部不变、WRAP3B 中指
接触化机制不变的前提下，唯一通过 R10 A1 全部静态门的候选
**WRAP3B-Eneg5x15-C100**（g*=0.30 mm）能否在 screen 口径（1 候选 × 3 个 dev
初始化 = 3 集）中至少 1 集把球从桌面抬升 ≥50 mm 并持稳 0.5 s？

## 2. 假设与机制

- 假设 H11：R10 已验证的三指静态保持（预载 20 步后三指实接触、末 25 步均值力
  T/I/M 0.301/0.057/0.061 N、漂移 0.144 mm、预载检查点最大偏差 0.029 mm）在
  v9 的 70 步 quintic 慢升（80 mm）与 50 步持稳中至少部分保持 ⇒ screen ≥1/3
  成功。
- 预期机制：中指 pip 加深 +0.0036 rad 后，中指与食指进入同干涉量级
  （0.1648 vs 0.1618 mm），三指实接触为球提供额外的切向摩擦与侧向约束，从而
  克服 R8 两指斜捏"起升 2 步内丢球"的失效模式。
- 能推翻该假设的结果（预注册）：
  - 0/3 且无任何集达到 ≥50 mm 抬升，且逐集预载段实测法向力达到 A1 静态度量的
    ≥50 % ⇒ 接触化成立但承载/几何/开放弧逃逸仍是约束（B1-geometry）；
  - 0/3 且预载段实测力 <50 % A1 静态度量 ⇒ 伺服/接触跟踪问题（B1-servo）；
  - 有集 ≥50 mm 但持稳 0.5 s 判据失败 ⇒ 保压保持问题（B2）；
  - 抬升 + 0.5 s 持稳达标但其他判据失败 ⇒ B3（逐条列出失败项）；
  - 若 Eneg5 在 R11 A1 重放中不再通过静态扫描（与 R10 矛盾）⇒ 协议错误 C-2，
    停止，不得基于本轮数值调阈值。

## 3. 结论边界

- 本实验能回答：R10 唯一静态合格行（单候选人口）在 3 个 dev 初始化下能否按
  screen 口径把球抬起并持稳。
- 本实验不能回答：confirm 级成功率（3 集无统计功效）、±2 mm 之外鲁棒性、
  其他候选/臂位/腕姿（Eneg10 已被 R10 证伪，不得复入）、力带闭环预载、
  升中限停、五指围合、真机迁移。
- 范围：冻结场景/资产/物理/判据；WRAP3B 单候选 Eneg5x15-C100；dev seed 91001
  + 两个 2 mm 偏移；固定底座局部拾球。

## 4. 冻结 baseline

- 机制 baseline：teacher v9（`pickup-teacher-v9-20261203`，PICKUP-006 结构）
  **不改**——预载斜坡 15 步（235–249）+ 5 步驻留（250–254）+ 70 步 quintic
  慢升 80 mm（255–324）+ 50 步持稳（325–374），n_steps=375，trim 连续 100–374，
  无 lift_gate。教师代码不改，v7/v8/v9 输出逐字节回归不变。
- 候选 baseline（R10 冻结行 Eneg5x15，`20261203-1724_A0-pickup-static-r10`）：
  pip0 0.558039 → pip* 0.561639 rad（+0.0036 rad）；gapM/gapI 0.1648/0.1618 mm
  （|Δ| 0.003 mm）；静态间隙 T/I/M 0.337/0.162/0.165 mm；仰角 T/I/M
  −4.5/+20.1/−5.9°；方位 T/I/M −153.0/+25.8/+80.1°；静桌隙 6.91 mm；接触窗口
  41 步 / 首步 214 / 窗口桌面最小 6.81 mm。父冻结 R6
  `20261202-1011_A0-pickup-static-r6`；R10 frozen_setup SHA
  `4fe05bffa8a62b7cb9aebffc2ef68fb6c36e0feb1f6231b82e6d14d7f32a8a52`。
- 认证 baseline（R10 A1 `20261203-1725_A1-static-pose-r10`，Eneg5 行）：
  自由空间 trim 认证通过，trim SHA
  `6e614ba49c3e1f3694962de756a1bdd920845d5dae0b39c447957d618ff4263e`
  （of record，constant trim）；预载扫描三档 g*：0.15 失败（驻留末 index+middle
  断触，漂移 0.095 mm）、0.22 通过（力 0.216/0.040/0.054 N，漂移 0.123 mm）、
  0.30 通过（力 0.301/0.057/0.061 N，漂移 0.144 mm），选择最深通过档
  g*=0.30 mm；预载节点检查点（步 254）最大间隙偏差 0.029 mm（门 1.0）、
  桌面 6.81 mm（门 5）；驻留末三指全接触。计划 of record：
  `teacher_plan.json`，plan digest
  `564fd70b53f4f54cd3a2ba0aaa9392c778331fda98965f79ae46bc8f96b80b30`，
  preflight PASS。R10 A1 预载扫描 `preload_scan.json` SHA
  `6e082d251a7c8bc4a57c5f14a534b3a41c6584cca083aac07d03b4011cb3bccf`。
- 历史对照（不重跑）：R6/R7/R8/R9 全部 run；R8 screen-01（两指斜捏、起升 2 步
  丢球）；R9 静态分支 C（中指设计正间隙、持稳末断触）；R10 A1 分支 C
  （Eneg10 预载期被挤出 68 mm、族认证失败）。三者构成已记录端点。
- 物理/判据/阈值（全部不改，与 R5–R10 一致）：SUCCESS_LIFT_HEIGHT_M=0.05、
  SUCCESS_HOLD_TIME_S=0.5、SUCCESS_BALL_PALM_VEL_MPS=0.05、
  IN_HAND_RADIUS_M=0.025、IN_HAND_CENTER_M、SUCCESS_MAX_PENETRATION_M=0.002、
  GATE_TABLE_MIN_M=0.005、预载扫描门（漂移 ≤1.0 mm、三指末步接触且末 25 步
  均值力各 ≥0.01 N、桌面 ≥5 mm、穿透 ≤2 mm）与 g* 档位
  {−0.15, −0.22, −0.30} mm 全部沿用 R9 注册值。
- 代码状态：`git_available=false`；关键文件 SHA256 记入 manifest。
  `wrap3.py`、`teacher.py`、`wrap3b.py`、env/cfg/criteria/physics/assets 不改。

## 5. 变量设计

### 对照组（历史，不重跑）

R8 screen-01、R9 静态分支 C、R10 A1 分支 C。同物理、同判据、同 α 节点规则。

### 干预组（R11：唯一变化 = 候选人口从 2 缩为 1）

- 家族 WRAP3B 与求解链不变；R11 冻结必须逐位复现 R10 §14.2 的 Eneg5 行
  （pip*、gapM/gapI、静态间隙、仰角、方位、桌面间隙、接触窗口、preflight）。
- **人口规则（新，预注册，本合同的唯一协议变化）**：population = 在父 R10 A1
  预载扫描中至少 1 档 g* 通过的候选。冻结工具读取父 A1
  `preload_scan.json`，重算每候选的 pass 行数并校验：Eneg5x15 pass ≥1 档，
  Eneg10x15 pass = 0 档，缩族后 population 恰为 1（否则协议错误停止）；
  并把父 A1 run_id 与该文件 SHA256（须等于
  `6e082d25…`，见 §4）写入冻结。
- g*：A1 R11 在同一候选上重新扫描三档（0.15/0.22/0.30 mm）并选择最深通过档；
  必须复现 R10 Eneg5 三档行（漂移/力/接触/失败项逐位一致），预期
  g*=0.30 mm。
- α 节点（α_pre/a_fine/α_stop/α_preload）：按 teacher v9 既有规则在新候选上
  确定性重算（应与 R10 一致）；不得沿用 R6 数值。
- 3 集 = dev seed 91001 × 偏移 (0,0)/(2,0)/(0,2) mm。

### 保持不变

接近段/闭合/驻留/粗蠕/细蠕/预载/起升/持稳时序与 v9 计划结构、α_stop 规则、
trim 连续规则、预载扫描协议与全部门、判据/阈值/分母、物理/资产/摩擦/恢复
系数、dev seed 与偏移、视频与记录口径、run_screen 指标口径。

## 6. 冻结与认证流程（全部 0 episode，任何 episode 之前完成）

1. 单元测试：R11 注册（家族/population 规则/预算 3/teacher v9/contract id/
   schema）；freeze 单候选过滤与"父 R10 A1 扫描 + SHA 绑定"校验；calibrate 的
   R11 映射（contract id → `pickup-static-cert-r11-1`，population 读 R11 块）；
   v7/v8/v9 计划 digest 与 R6/R10 冻结行逐字节回归不变；run_screen R11 新硬门
   注册。
2. 冻结 run（`freeze_wrap3b.py --run-id <YYYYMMDD-HHMM_A0-pickup-static-r11>
   --parent-r10-run 20261203-1724_A0-pickup-static-r10 --parent-r10-a1
   20261203-1725_A1-static-pose-r10 --candidates WRAP3B-Eneg5x15-C100`）：
   - 父 R6/R10 冻结文件 SHA256 全过的前提下，重放 WRAP3B 扫描（确定性）；
   - 校验父 A1 扫描 SHA 与缩族规则（§5）；Eneg5 行必须与 R10 §14.2 逐位一致
     （否则协议错误，停止）；
   - 写 `r11_candidate_parameterization`（population 单 id、ranked 仍 2、
     selection_basis、parent_r10 / parent_r10_a1 引用与 SHA）与
     `wrap3b_candidates`（2 行，population 取 1 行）；静态审计、判据合成、
     0 episode。
3. A1 v9（`calibrate_static_pose_r7.py --teacher-version v9 --family wrap3b
   --r6-freeze <r11 冻结目录名> --contract-id EXP-20261210-PICKUP-008`）：
   协议与 R10 逐字相同（计量门 0.5 mm、检查点门 1.0 mm、窗口时移 ≤2 步、
   桌面 ≥5 mm、停止深度 ≥−1.0 mm、预载节点检查点步 254）；population 读 R11
   单 id；证书 schema `pickup-static-cert-r11-1`；必须复现自由空间 trim SHA
   `6e614b…`、三档扫描行（漂移/力/接触/失败项）与计划 digest
   `564fd70b…`，并选 g*=0.30 mm；`pass = every_candidate_pass`（单候选 =
   Eneg5 通过）。任何复现不一致 → 协议错误停止；扫描门对 Eneg5 失败 →
   分支 C-2（与 R10 矛盾，停止，不调阈值）。
4. 回归保护：`wrap3.py`、`teacher.py`、`wrap3b.py` 不改；R6–R10 全部历史 run
   及其 JSON/视频不重写、不覆盖（本修订只新增模块接线与新 run 目录）。

## 7. 运行协议与验收

- Screen R11（仅当 A1 pass）：1 候选 × 3 dev 初始化 = 3 集，逐控制步记录 +
  视频；运行器硬门 = R5–R10 已注册全部结构门（冻结 population 绑定 R11 冻结、
  preflight、cert/plan 先于 episode、digest 逐字节复建、trim/α_stop/预载
  绑定、`a1_static_cert_pass`）逐项生效，另加 R11 门：预算 ≤3、population
  恰为单候选、g* 与 trim 绑定 R11 证书。
- 主要指标（分母 = 全部完整 episode = 3）：screen 口径成功集数（判据冻结）；
  每集最大球抬升、持稳时长、in-hand 最大距离、起升/持稳段相对速度。
- 辅助诊断（不取代主要指标）：预载段与起升/持稳段逐指法向力（与 A1 静态度量
  同量对比）、三指接触 duty、首次失去支持的时刻、逃逸方向（与 R10 漂移表
  对比）、非支持指接触。
- 覆盖检查：1 候选 × 3 初始化齐全；缺集、协议偏差或硬门失败直接失败。

## 8. 执行阶段与预算

1. 静态检查/单测：0 episode，wall ≤10 min。
2. 冻结 + A1（含预载静态扫描）：0 episode，wall ≤5 min。
3. Screen R11：≤3 episode，wall ≤10 min。

- 本机运行，无外部算力；GPU 训练 0。
- 提前停止：NaN、单测失败、任一硬门失败、预算超限、任何协议偏差。
- 不重跑：同一 run_id 不重建、不覆盖；确需重跑须新 run_id 并在合同中说明。

## 9. 判读分支

- **A（≥1/3 成功）**：screen 口径 `Supported` 正结果；下一步另行起草 confirm
  合同（seed 91101–91103 × 30）并等待用户批准，不自动执行。
- **B（0/3）细分（预注册）**：
  - **B1** 无任何集达到 ≥50 mm 抬升：按逐集预载段实际法向力 vs A1 静态度量
    分流——≥50 % ⇒ 接触化成立但几何/开放弧逃逸仍是约束（下一杠杆=围合/
    弧形闭合或改臂位，需新合同）；<50 % ⇒ 伺服/接触跟踪问题（下一杠杆=
    力带闭环预载或更慢斜坡）。
  - **B2** 有集 ≥50 mm 抬升但持稳判据失败：保压保持问题；报告首失支持
    时刻、段内支持率与逐指力。
  - **B3** 有集抬升 + 0.5 s 持稳达标但其他判据失败（穿透/桌面等）：逐条
    列出失败项。
- **C（协议/认证/复现失败）**：
  - **C-1** 冻结复现不一致（Eneg5 行与 R10 不符、父 A1 绑定校验失败）：
    停止并交付差异表。
  - **C-2** A1 扫描对 Eneg5 全档不合格（与 R10 矛盾）：停止，交付漂移/力/
    逃逸方向表，不调阈值。
- 任何分支都不得基于本轮数值修改判据/阈值/成功口径/分母；缩族是本合同
  唯一协议变化，已在此预注册并绑定 R10 原始证据。

## 10. 允许和禁止

### 允许

- 可修改文件：
  - `scripts/mujoco_rl/pickup/freeze_wrap3b.py`（新增 `--candidates`、
    `--parent-r10-run`、`--parent-r10-a1` 与 R11 population 块、缩族规则校验；
    R10 既有输出路径行为不变）；
  - `scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py`（R11 contract id →
    schema `pickup-static-cert-r11-1`、读 R11 population；R7–R10 输入下行为
    逐字节不变）；
  - `scripts/mujoco_rl/pickup/run_screen.py`（R11 注册：预算 3、teacher v9、
    contract id、cert schema、population 规则、新硬门）；
  - `tests/test_pickup_teacher.py`（R11 测试 + 既有回归）；
  - 本合同；`artifacts/left_hand_pickup/` 下新 run 目录与报告；
    `docs/research_agent/PROJECT_STATUS.md`（仅 screen 完成且通过验收后按
    结论更新）。
- 可运行命令类型：pytest；与合同一致的冻结/A1/screen；0-episode 可视化
  （仅辅助视图，需复现登记行）。
- 可创建产物：新 run 目录、manifest、JSON、日志、视频、报告。

### 禁止

- 不改物理/资产/碰撞/摩擦/恢复系数/判据/阈值/成功口径/分母；
- 不改 `wrap3.py`、`teacher.py`、`wrap3b.py`、env/cfg/criteria；
- 不改候选求解、不新增候选、不改 g* 选择规则、不覆盖 R6–R10 历史 run/JSON；
- 不做未预算重跑；不启动 confirm/训练/PPO/参数搜索/真机；
- 不触碰 held-out seeds 65001–65003 与 confirm seeds 91101–91103；
- 视频与图表仅为视图，不得替代原始逐控制步记录做验收。

## 11. 记录与交付

- run manifest（`git_available=false` + 关键文件 SHA256）；
- 冻结 `frozen_setup.json`（含 `r11_candidate_parameterization`）；
  `preload_scan.json`、`static_cert.json`、`teacher_plan.json`（先于任何
  episode）；screen 的 `episodes.json`、`metrics.json`、`run.log`、
  `report.md`（RUN_REPORT_TEMPLATE）、`videos/`（辅助视图）；
- 本合同 §13 执行记录；`PROJECT_STATUS.md` 建议更新（仅通过验收后）。

## 12. 批准记录

- 用户方向原话（2026-12-10）："那抓住了就把球举起来了呗"。
- 依据：R10 A1 静态分支 C——Eneg5x15-C100 是唯一通过预载静态全门的候选
  （2/3 档，g*=0.30 mm）；R10 §14.4 注记"缩族重跑或单候选 screen 属协议
  变更，须修订合同并经用户批准"。
- 批准原话（2026-12-10）："批准，跑"。
- 批准范围：§1–§11 全部；单测 → 冻结（0 episode）→ A1 v9（0 episode，含
  预载静态扫描）→ screen R11（≤3 episode）。不含 confirm、训练、PPO、
  参数搜索、真机。
- 状态：Approved（2026-12-10 起草，同日经用户"批准，跑"转 Approved 并开始
  执行）。

## 13. 执行记录

（2026-12-10 执行完毕；按批准范围"单测 → 冻结（0 ep）→ A1 v9（0 ep）→ screen R11
（≤3 ep）"；未进入 confirm/训练/参数搜索/真机；confirm seeds 91101–91103 与
held-out 65001–65003 未触碰。）

1. 单测（0 episode）：`MUJOCO_GL=egl python -m pytest tests/ -q` →
   **400 passed + 7 subtests**（含 R11 新测 4 项；R7–R10 回归不变）。
2. 冻结 R11（0 episode）：run `20261210-1509_A0-pickup-static-r11` → **PASS**。
   父 R10 冻结 SHA `4fe05bff…` 一致；父 R10 A1 预载扫描 SHA `6e082d25…` 一致；
   population 规则复算通过（Eneg10 0 行 / Eneg5 2 行 → passing = registered =
   `WRAP3B-Eneg5x15-C100`）；冻结行对 R10 A1 证据逐字段复现 MATCH
   （718 字段 / 486 浮点，tol 1e-12）。`frozen_setup.json` SHA
   `47954f269108906ae9ed435f8fbb554e92d73245bed48d0e8621a7f353f7dff5`。
3. A1 v9（0 episode）：run `20261210-1509_A1-static-pose-r11` → **PASS**
   （schema `pickup-static-cert-r11-1`，`cert.pass=true`）。
   复现 `rows=MATCH trim=MATCH plan=MATCH g*=0.300 mm pass-map=MATCH`；
   预载扫描三档 0.15 FAIL（持稳末 index/middle 断触）/ 0.22 PASS / 0.30 PASS，
   选 g*=0.30 mm（漂移 0.144 mm、力 T/I/M 0.301/0.057/0.061 N、桌面 6.84 mm、
   穿透 0.338 mm）；预载节点检查点（步 254）PASS（最差 0.029 mm）。
   `static_cert.json` SHA `32a3679cc7ae3901dac1a33c46b5f4fde4f0e45ee4825f6baee465b61358008a`；
   `preload_scan.json` SHA `8ad691f3560d29db584b14d81c5c314810dd29bc6de032649c0017764f33af5c`；
   A1 `teacher_plan.json` SHA `7a6fc121a9fc4cffc9792236f2571b9b03748df3d96cb9c47aff851a84113496`。
4. Screen R11（3 episode）：run `20261210-1510_screen-pickup-r11` → 预算 3/3 用尽，
   47 项硬门全 PASS、`protocol_valid=true`、**0/3 成功**，命中 §9 **分支 B1**
   （无任何集达到 ≥50 mm 抬升；机制判定 `servo/contact-tracking`）。
   - screen-01（init 0，偏移 (0,0)）：三指首触步 234/234/235，预载段均值力
     T/I/M 0.212/0.042/0.085 N（力比 0.70/0.74/1.40，预载已建立），球首动
     step 265（起升第 10 步、az −58°），仅抬升 0.32 mm 后掉落；XY 位移 0.172 m；
     support 采样 27；reasons `hold_too_short,no_separation_event`。
   - screen-02（init 1，偏移 (+2,0) mm）：食指 step 208 短暂接触，球随后被推走
     （XY 位移 0.352 m），预载段三指力为 0；reasons `hold_too_short,no_contact_event`。
   - screen-03（init 2，偏移 (0,+2) mm）：无任何接触，球 XY 位移 0.161 m；
     reasons `hold_too_short,no_contact_event`。
   - 偏差记录：episode 与三件 JSON/教师计划/视频全部完成后，报告渲染在既有
     "机制判定"段落触发 `%`/`⇒` 格式化缺陷（R9/R10 遗留的未执行代码路径），
     `report.md` 未生成；随后修复渲染（仅报告文字转义，不涉及计划/物理/判据/
     硬门/数据），并以 `run_screen.py --report-only` 从同 run 的原始产物重建
     `report.md`。`episodes.json`（SHA `4539b6e3…`）、`metrics.json`
     （SHA `387a51f1…`）、`manifest.json`（SHA `0eaf59d8…`）、`teacher_plan.json`
     （SHA `c711e69d…`）、`run.log`（SHA `ad2dbacc…`）与 3 条视频未改写，
     未新增 episode、未新建 run。
5. 结论：按 §9 分支 B1，本轮为负结果（`Supported`，screen 口径 n=3）；不进入
   confirm，不因本轮数值修改任何判据/阈值/成功口径/分母；下一杠杆（力带闭环
   预载或更慢斜坡/扰动补偿）需另立单问题合同并获用户批准。`PROJECT_STATUS.md`
   已按 §11 条件（screen 完成且通过验收）登记本轮结果。

证据（绝对路径，均含 `git_available=false` + SHA256 清单）：
`artifacts/left_hand_pickup/20261210-1509_A0-pickup-static-r11/`、
`artifacts/left_hand_pickup/20261210-1509_A1-static-pose-r11/`、
`artifacts/left_hand_pickup/20261210-1510_screen-pickup-r11/`。
运行报告：`docs/research_agent/reports/20261210_A3-pickup-R11-run.md`。
