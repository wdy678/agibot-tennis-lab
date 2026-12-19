```yaml
contract_id: EXP-20261203-PICKUP-006
title: 预载保压起升（教师 v9）——去掉起升闸门、轻停即慢升 + 预载节点选档
status: Approved  # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-12-03
baseline_id: R8-screen（v8 机制去闸门 = v9）+ R6 冻结候选族 + R7/R8 认证 trim
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

把轻停节点加深为"预载保压"——支撑三指最坏设计间隙加深到预注册档位
（−0.15 / −0.22 / −0.30 mm 三档，由 A1 静态度量选一档）、驻留与 80 mm 慢升及持稳
全程保持该预载、且**不设起升闸门**（轻停后立即起升）——能否让两个冻结 WRAP3 候选
在 6 集 screen 中至少 1 集满足现有成功判据（≥50 mm 起升 + 0.5 s 持稳，口径冻结）？

## 2. 假设与机制

- 假设 H9：R7/R8 的"轻停位静态合格但起升不承力"是因为闭合停在 ±0.1 mm 微间隙节点，
  法向力只有 0.1–0.4 N 的瞬态；把闭合以受控慢斜坡加深到 −0.15…−0.30 mm 并在
  驻留/起升/持稳全程保压，可建立持续法向力（预计 ≥0.2 N/指），摩擦锥足以携带
  2.7 g 球随 70 步慢升运动并保持在 in-hand 球域内。
- 依据（已验收证据）：
  - R7（`20261202-0321_screen-pickup-r7`）：Eneg10 名义集球底升起 82.2 mm，但伴随
    trim 在步 255 的 0.0377 rad 命令跳变（瞬态冲击把球带起）；起升/持稳段相对速度
    峰值 0.26 m/s、拇指+对指支持率仅 6.2 %、in-hand 距离漂出球域 25 mm 域 31.5 mm；
    Eneg5 名义集仅抬 6.5 mm 即滚离 371 mm。
  - R8（`20261203-1445_screen-pickup-r8`）：trim 连续后 screen-01 闸门通过并执行起升，
    球**完全未离桌**（最大抬升 0.28 mm、record 278 失去支持、滚离 150.9 mm、
    法向力峰值 0.33/0.13/0.17 N）；screen-04 球近静止（XY 0.43 mm、110 个双支持采样、
    力 0.35/0.16/0.25 N）但相对速度在 0.05 m/s 阈值附近振荡未能过闸。
  - R8 §2 预注册条件已触发：H8（起升起点 trim 跳变是根因）被推翻；残余卡点=轻停接触
    不承力。合同 §14 记录的下一杠杆：预载（更深干涉）或升中限停。本合同取预载。
- 预期机制：预载斜坡慢于快闭合、深于轻停，完成时支撑三指持续接触且法向力显著高于
  0.1 N 级瞬态；起升加速极小（80 mm/1.4 s quintic），摩擦需求远低于容量。
- 能推翻 H9 的结果（预注册，见 §8）：
  - A1 静态度量：三档全部不合格（漂移 >1 mm 或指力 <0.01 N/指）→ 开环预载静态即
    不可行（静态分支 C）；
  - screen：0/6 且逐集记录显示预载段法向力达到静态度量水平却仍无 ≥50 mm 起升 ⇒
    力机制在、几何/开放弧逃逸是约束（预载力非充分条件）；
  - screen：预载段法向力远低于静态度量（<50 %）⇒ 伺服/接触跟踪问题，开环保压不成立。

## 3. 结论边界

- 本实验能回答：开环预载保压能否替代起升闸门/跳变瞬态成为起升承载来源；冻结构型下
  轻停→预载→慢升链能否在 screen 口径下至少一集成功。
- 本实验不能回答：confirm 级成功率（6 集无统计功效）、随机 ±2 mm 球位之外的鲁棒性、
  其他候选族/抓型/倾角、力带闭环预载、升中限停、真机迁移。
- 范围：冻结场景/资产/物理/判据；候选 WRAP3-Eneg10x15-C100 与 WRAP3-Eneg5x15-C100；
  dev seed 91001 + 两个 2 mm 偏移；固定底座局部拾球。

## 4. 冻结 baseline

- 机制 baseline：R8（`EXP-20261203-PICKUP-005`）机制去掉闸门 = v9：v7 轻停闭合节点
  （α_stop 由 R7 规则确定性重建：Eneg10 0.962526 / Eneg5 0.961251，设计间隙
  −0.086/−0.098/+0.098 与 −0.123/−0.066/+0.123 mm）+ 闭合/驻留/粗蠕/细蠕不变 +
  v8 的 trim 连续（常值 trim 从第 100 步覆盖到最后一步）+ 70 步 quintic 慢升
  （R8_LIFT_STEPS=70，高度 80 mm）+ 50 步持稳。
- 历史对照（不重跑，引用原始记录）：
  - R7 Eneg10 名义集（trim 跳变 + 40 步快升）：82.2 mm 抬升、支持率 6.2 %（"起升不稳"端点）；
  - R8 screen-01（同候选同名义初始化、trim 连续、轻停驻留 ~30 步后 70 步慢升）：
    球未离桌（"起升失败"端点）。
- 候选族与求解：R6 冻结 `artifacts/left_hand_pickup/20261202-1011_A0-pickup-static-r6/frozen_setup.json`。
- A1 认证 trim：R7/R8 认证常值 trim（SHA `2c72dc07…`/`fd65a8e1…`）作初值；若新增的
  预载节点检查点误差 >1.0 mm，按 A1 同一迭代协议（MAX_ITERS 10、CONVERGE 5e-4 rad）
  重解并记录新 SHA。只认 A1 证书，不在 screen 内做任何补偿。
- 物理/判据/阈值（全部不改）：SUCCESS_LIFT_HEIGHT_M=0.05、SUCCESS_HOLD_TIME_S=0.5、
  SUCCESS_BALL_PALM_VEL_MPS=0.05、IN_HAND_RADIUS_M=0.025、IN_HAND_CENTER_M、
  SUCCESS_MAX_PENETRATION_M=0.002、GATE_TABLE_MIN_M=0.005。
- 代码状态：`git_available=false`；教师 v9 新增，v7/v8 输出逐字节不变（回归门）。

## 5. 变量设计

### 对照组（历史，不重跑，省预算）

R7 Eneg10 名义集与 R8 screen-01 构成两个已记录端点（见 §4）；两轮与本轮共享同一物理、
候选、α_stop、trim、判据。差别仅在教师结构（跳变+快升 / 连续+驻留+慢升）。

### 干预组（6 集全部采用，单一机制）

- **回退点**：删除 v8 的起升前闸门窗口与等待（那让 screen-01 在轻停位驻留 ~30 步、
  球在起升前已滑到球域边缘），恢复 v7 的"轻停后立即起升"结构；保留 v8 的两项正确修复：
  trim 连续（无跳变）与 70 步慢升。
- **预载段**：v7 的 20 步轻停驻留（R7_SETTLE_STEPS）替换为 15 步线性预载斜坡
  （α_stop → α_preload，步 235–249）+ 5 步预载驻留（α_preload，步 250–254）；
  起升（步 255–324）与持稳（步 325–374）全程 α = α_preload 保压；预载段相位记为
  "contact"（判据相位集不变）。总步数 375。
- **α_preload 选档**：α_preload 取使支撑三指最坏设计间隙为 −g* 的闭含量
  （`_bisect_gap_alpha`，确定性 40 次二分，区间 [α_stop, c]）；g* ∈ {0.15, 0.22, 0.30} mm
  由 A1 静态度量（§6.2）按预注册规则选定，两个候选各自独立选档。
- **非支持指**：沿用 v7/v8 的单一 α 语义（支撑 1.05α、非支持 1.0α）；预载同时把
  非支持指加深，A1 扫描记录其接触/力（是否闭合开放弧属诊断项，不是本轮干预变量）。

### 保持不变

候选几何/倾角/候选族、α_stop 节点、接近段与闭合/驻留/粗蠕/细蠕、起升目标位姿 q_lift
与 80 mm 高度、70 步起升、50 步持稳、判据/阈值/分母、物理/资产/摩擦/恢复系数、
seed 91001 与偏移 (0,0)/(2,0)/(0,2) mm、视频与记录口径。

## 6. 冻结与认证流程（全部 0 episode，任何 episode 之前完成）

1. 单元测试：v9 注册/时序、计划布局（预载斜坡单调、保压常量、无 lift_gate、
   n_steps=375）、trim 连续（步 100→374、步 254→255 命令差 ≤2e-3 rad）、确定性、
   v7/v8 计划 digest 回归不变、选档规则单测、执行器走 v7 型立即起升路径、
   run_screen R9 注册。
2. A1 v9（`--teacher-version v9 --contract-id EXP-20261203-PICKUP-006`）：
   a. **自由空间计量与 trim 认证**：协议与 R7/R8 相同（计量门 0.5 mm、窗口检查点门
      1.0 mm、窗口时移 ≤2 步、桌面最小 ≥5 mm、停止深度 ≥−1.0 mm）；新增预载节点
      检查点（步 254，α_preload，门 1.0 mm）。
   b. **预载静态度量扫描**（新测量，非 episode）：对两候选 × 三档 g，球按 dev seed
      91001 偏移 (0,0) 名义位形按场景初始化放置一次（无回滚、无随机化、无判据、
      不计预算）；执行计划步 0–254 后在 (q_arm+trim, α_preload) 持稳 50 步；
      记录球漂移、逐指接触/法向力、桌面间隙、穿透。
      选档门：漂移（斜坡起点→持稳末）≤1.0 mm；持稳末支撑三指全部接触且末 25 步
      平均法向力各 ≥0.01 N；桌面最小间隙 ≥5 mm；穿透 ≤2 mm。
      规则：取通过门的最深 g*；全部不过 → 静态分支 C（不进入 screen）。
   c. 以 g* 重建最终计划（两候选各自），写 `teacher_plan.json`（SHA256）、
      `static_cert.json`（schema `pickup-static-cert-r9-1`）、`preload_scan.json`；
      先于任何 episode 写入并记录。
3. Screen R9（≤6 episode）：2 候选 × 3 dev 初始化；逐控制步记录 + 视频；运行器硬门
   新增 v9 结构门（计划预载 schema、斜坡单调、保压常量、trim 连续、无闸门、
   cert/scan 先于 episode、digest 逐字节复建一致、episode 预算 ≤6）。

## 7. 运行协议与验收

### 硬门槛（任何一项失败 → `protocol_valid=false`，不得解释）

- R5–R8 已注册的全部结构门继续生效（冻结 population、preflight、cert/plan 先于
  episode、digest 匹配、预算等）。
- 新增：`plan_preload_schema_v9`（每候选：ramp 15 步、hold 5 步、α_stop<α_preload<c、
  步 235–249 单调、250–254 常量、255–374 常量 α_preload、无 lift_gate 键）；
  `plan_trim_carry_continuous_v9`（trim 覆盖 100–374，步 254→255 最大命令差
  ≤2e-3 rad）；`preload_scan_recorded_and_selected`（A1 目录存在 scan 文件、选档与
  计划目标一致到 1e-12）；`static_cert_r9_before_episodes`。

### 主要指标（分母 = 全部完整 episode = 6）

screen 口径成功集数（判据冻结）；每集最大球抬升、持稳时长、in-hand 最大距离、
起升/持稳段相对速度。

### 辅助诊断（不取代主要指标）

预载段与起升/持稳段逐指法向力、支持接触采样率、球漂移轨迹、首次失去支持的时刻、
非支持指接触；与 A1 静态度量同量对比（漂移、力）——用于 H9 的机制判别。

### 覆盖检查

2 候选 × 3 初始化必须齐全；缺集、协议偏差或硬门失败直接失败。

## 8. 判读分支

- **A（≥1/6 成功）**：screen 口径 `Supported` 正结果；下一步另行起草 confirm 合同
  （seed 91101–91103 × 30）并等待用户批准，不自动执行。
- **B（0/6）细分（预注册）**：
  - **B1** 无任何集达到 ≥50 mm 抬升：预载开环动态不足。若逐集预载段实际法向力达到
    A1 静态度量的 ≥50 % ⇒ 力机制在、几何/开放弧逃逸是约束，下一杠杆=非支持指围合/
    弧形闭合；若 <50 % ⇒ 伺服/接触跟踪问题，下一杠杆=力带闭环预载或更慢斜坡。
    均需新的单问题合同，不进入 confirm。
  - **B2** 有集达到 ≥50 mm 抬升但持稳判据失败（球域/相对速度/时长）：保压保持问题；
    报告首失支持时刻、段内支持率与力，不进入 confirm。
  - **B3** 有集达到 ≥50 mm 且 0.5 s 持稳达标但其他判据失败（如穿透/桌面）：逐条列出
    失败项，不进入 confirm。
- **C（协议/认证/静态度量失败）**：停止，不解释物理。静态分支 C（三档全不合格）直接
  交付漂移/力/逃逸方向表并关闭"开环预载"杠杆；不得据此调阈值。
- 任何分支都不得基于本轮数值修改判据/阈值；H9 按 §2 的条件记录推翻/修正。

## 9. 预算、停止与协议错误

- A1 + 扫描：0 episode，wall ≤5 min；screen：≤6 episode，wall ≤10 min；本机运行，
  无外部算力。
- 提前停止：NaN、单测失败、任一硬门失败、预算超限、任何协议偏差。
- 不重跑：同一 run_id 不重建、不覆盖；确需重跑须新 run_id 并在合同中说明。
- 协议错误：停止并按 §8-C 交付，修订合同前不沿用结果。

## 10. 禁止事项

- 不改物理/资产/碰撞/摩擦/恢复系数/判据/阈值/成功口径/分母；
- 不使用 v8 lift_gate 闸门；不在 screen 内加任何闭合力控；
- 不焊接/传送/隐藏外力/回合内重置球状态；
- 不用 screen 数值调参或决定是否 formal；
- 不启动 confirm、训练、PPO、参数搜索、真机；
- 不触碰 held-out seeds 65001–65003 与 confirm seeds 91101–91103。

## 11. 允许修改的文件范围

- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/teacher.py`
  （v9：去闸门 + 预载段；v7/v8 输出逐字节不变）
- `scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py`
  （`--teacher-version v9`、预载节点检查点、预载静态扫描、cert schema r9-1）
- `scripts/mujoco_rl/pickup/run_screen.py`（R9 接线、硬门、指标与报告）
- `tests/test_pickup_teacher.py`（v9 测试 + v7/v8 回归）
- 本合同；`artifacts/left_hand_pickup/` 下新 run 目录；
  `docs/research_agent/PROJECT_STATUS.md`（仅 screen 完成且通过验收后按结论更新）

## 12. 记录与交付

- run manifest（`git_available=false` + 关键文件 SHA256）；
- `preload_scan.json`、`static_cert.json`、`teacher_plan.json`（先于 episode）；
- `episodes.json`、`metrics.json`、`run.log`、`report.md`（RUN_REPORT_TEMPLATE）、
  `videos/`（辅助视图）；
- 合同 §14 执行记录；`PROJECT_STATUS.md` 建议更新。

## 13. 批准记录

- 用户方向原话（2026-12-03）："那就是现在越改越差了，那还是回退一步，尝试抓起后抬高的稳定性"。
- 用户批准原话（2026-12-03）："批准执行 PICKUP-006：单测 → A1 v9（0 ep）→ screen（≤6 ep）"。
- 批准范围：本合同 §1–§12 全部；单测、A1 v9（0 episode，含预载静态扫描）、
  screen R9（≤6 episode）。不含 confirm、训练、PPO、参数搜索、真机。
- 状态：Approved。

## 14. 执行记录

（2026-12-03 执行完毕：单测 → A1 v9（0 episode，含预载静态扫描）→ **静态分支 C，
screen 未执行**。§R9 的 ≤6 episode 预算 0 消耗；无 confirm/训练/PPO/参数搜索。）

### 14.1 运行清单（单测 + A1 = 0 个新 episode；screen 未运行）

| 阶段 | run_id | episode | 结果 | 关键 SHA256 |
|---|---|---:|---|---|
| 单测（§6.1） | —（本地 pytest） | 0 | 387 passed + 7 subtests（402.6 s；含新增 `test_run_screen_r9_registration`；v7/v8 计划摘要回归不变） | — |
| A1 v9 静态认证 + 预载扫描 | `20261203-1529_A1-static-pose-r9` | 0 | `pass=false`（schema `pickup-static-cert-r9-1`）；**静态分支 C**：6/6 扫描行不合格 | cert `23e03c77d36568da3db3d2cde45ef42b62ae024a09e9f9062f8aeac9a3bf066b`；scan `6e93290463861e7ce21e7c632287ab7aa4b741e0da58879af7a45258882fa53a`；manifest `4da6f1d8559b4eb06a1d305ef8a88e31a827375db6354cb6764b7945700da3d7`；run.log `1b8921234701c6d2c1e722cd4e665d7aac8006b4e97ac7de374349075cc7a42b` |
| Screen R9 | —（未创建） | 0 | 未执行：§6.2b"全部不过 → 静态分支 C（不进入 screen）"命中，按 §9 提前停止 | — |

- 命令：单测 `MUJOCO_GL=egl python -m pytest tests/ -q`；
  A1 `python scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py --run-id 20261203-1529_A1-static-pose-r9 --teacher-version v9 --contract-id EXP-20261203-PICKUP-006`。
- 冻结完整性：12/12 冻结文件（经 R6 freeze）未变；`git_available=false` + SHA256；GPU 时间 0。
- 时间预算：A1 + 扫描 62.2 s（门 ≤5 min）✓；screen 未运行（≤10 min 预算未动用）。
- 依 §6.2c：无 g* 通过 ⇒ 不重建最终计划，`teacher_plan.json` 未生成（无计划 of record）；
  `static_cert.json`（pass=false）与 `preload_scan.json` 在"先于任何 episode"的次序内写入。

### 14.2 A1 v9 认证与预载静态扫描（0 episode，wall 62.2 s）

- 计量自检 PASS：GIM3-E40x30-C100 实测驻留间隙 14.414/2.327/3.914 mm，与 R5 认证值
  逐指偏差 −0.0001 mm（门 0.5 mm）。
- 自由空间 trim 认证逐候选通过：4 次固定点迭代收敛；检查点（α_pre/α_mid/α_stop）最大
  间隙误差 0.053/0.043/0.028 mm（Eneg10）、0.053/0.043/0.029 mm（Eneg5），门 1.0 mm；
  窗口首步 212.09 / 213.06（设计 212/213，时移 0.09/0.06 步，门 2 步）；窗口桌面最小
  6.87/6.89 mm（门 5 mm）；停止深度 −0.127/−0.107 mm ≥ −1.0 mm；trim 为 constant、
  命令在关节范围内，**trim SHA 与 R7/R8 证书逐字节相同**（`2c72dc07…` / `fd65a8e1…`）。
  计划步 0–234 跨三档 g* 逐字节一致（v9 build additivity PASS）。
- **预载静态扫描（§6.2b）：6/6 行不合格 → 静态分支 C。** 每行仅"持稳末三指全部接触"
  门失败；其余选档门全部通过——漂移 0.081–0.367 mm（门 1.0 mm）、末 25 步平均法向力
  三指各 ≥0.01 N（最小 0.0262 N）、桌面最小 6.86 mm（门 5 mm）、穿透 ≤0.387 mm（门 2 mm）。
- 漂移/力/逃逸方向表（保压 50 步；漂移向量 = 持稳末 − 斜坡起点球心，mm）：

| 候选 | g* (mm) | 漂移 (mm) | 逃逸方向单位向量 (x,y,z) | 末 25 步均值力 T/I/M (N) | 持稳末接触 T/I/M | 失败项 |
|---|---:|---:|---|---|---|---|
| Eneg10 | 0.15 | 0.081 | (−0.42, +0.18, +0.89) | 0.264 / 0.057 / 0.026 | ✓ / ✓ / ✗ | middle 断触 |
| Eneg10 | 0.22 | 0.144 | (−0.86, +0.43, +0.29) | 0.250 / 0.037 / 0.042 | ✓ / ✗ / ✗ | index + middle 断触 |
| Eneg10 | 0.30 | 0.084 | (−0.97, +0.24, +0.02) | 0.352 / 0.091 / 0.030 | ✓ / ✓ / ✗ | middle 断触 |
| Eneg5 | 0.15 | 0.367 | (+0.74, −0.37, −0.57) | 0.196 / 0.033 / 0.044 | ✓ / ✓ / ✗ | middle 断触 |
| Eneg5 | 0.22 | 0.301 | (+0.65, −0.41, −0.63) | 0.223 / 0.044 / 0.056 | ✓ / ✗ / ✗ | index + middle 断触 |
| Eneg5 | 0.30 | 0.338 | (+0.61, −0.49, −0.62) | 0.275 / 0.054 / 0.054 | ✓ / ✗ / ✗ | index + middle 断触 |

- 事实备注（不构成物理解释）：每行末 25 步平均法向力均高于 0.01 N 门（表明该窗口内
  有力记录），而末步瞬时接触标志为 False；按合同不据此调阈、不外推。
- 逃逸方向为候选特异：Eneg10 偏向 (−x, +y)，Eneg5 偏向 (+x, −y, −z)；量级 0.08–0.37 mm。

### 14.3 Screen R9：未执行（静态分支 C 触发提前停止）

- §6.2b 规则"全部不过 → 静态分支 C（不进入 screen）"命中；按 §9 提前停止，
  未创建 screen run 目录，§R9 的 ≤6 episode 预算 0 消耗；未触碰 confirm seeds
  91101–91103 与 held-out seeds 65001–65003。
- 按 §8-C：交付上表并**关闭"开环预载"杠杆**；不得基于本轮数值修改阈值/判据/几何；
  下一杠杆须由新的 Approved 单问题合同界定（本合同未授权）。
- `PROJECT_STATUS.md` 未更新：合同 §11 仅允许"screen 完成且通过验收后"按结论更新，
  本分支 screen 未执行。
- run_screen R9 接线已就绪并通过单测（注册表 + 六个 R9 硬门名称在源码中存在：
  `plan_preload_schema_v9`、`plan_closure_semantics_v9`、`plan_trim_carry_continuous_v9`、
  `preload_scan_recorded_and_selected`、`static_cert_r9_before_episodes`、
  `episode_budget_r9_within_6`），但未被执行分支激活。

### 14.4 偏差与备注

- 无协议偏差；无重跑；未改物理/资产/判据/阈值/候选几何/α_stop/预载目标
  （0.15/0.22/0.30 mm 三档均按注册值测试）；未使用 v8 lift_gate；无回合内球状态重置。
- teacher v9 与 v7/v8 的逐字节回归在单测中通过；R9 实现（teacher v9、A1 工具与扫描、
  run_screen R9 接线、测试）保留在仓库中未回退，供后续新合同复用或另行评估。
