# A3 左手桌面拾球：起升前抓稳闸门 + trim 连续 + 准静态慢升（R8）

```yaml
contract_id: EXP-20261203-PICKUP-005
title: 抓稳闸门 + trim 连续 + 准静态慢升（教师 v8）能否首次达成 criteria 级稳定持球
status: Approved         # Draft | Approved | Running | Complete | Rejected | Superseded
created: 2026-12-03
baseline_id: left-hand-pickup-R7-light-stop (teacher pickup-teacher-v7-20261202)
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在冻结 WRAP3 低包三指族与 v7 轻停闭合（`α_stop`、A1 认证 trim）之上，把三项只作用于起升瞬态的改动——(i) trim 在 lift/hold 全程连续、(ii) settle 后新增"抓稳闸门"（不达标不起升）、(iii) lift 40→70 步准静态——组合为教师 v8，能否在 ≤6 个开发 episode（2 候选 × 3 个冻结 init）中**至少 1 次**被 `pickup.criteria` 判定为通过（球底 ≥50 mm 且 ≥0.5 s 稳定持球、球心距掌参考 ≤25 mm、ball–palm 相对速度 ≤0.05 m/s、无禁止接触、无穿透超限）？

## 2. 假设与机制

- **假设 H8**：R7 起升失稳的主因是**起升瞬态的指令不连续与速度过高**，而不是 `α_stop` 下的抓姿几何本身。
  - 原始记录链条（R7 screen-01 集，读-only 复算）：
    - v7 的 trim 只在步 100–254 施加（`teacher.py:883-884` 文档串），步 254 的 arm 命令 = `q_arm + 施用偏移`，步 255（首个 lift 步）= `q_arm + s1·(q_lift−q_arm)`，施用偏移被**一步撤除**，差 0.0377 rad（2.16°，见 §5 设计依据）。
    - 该步 achieved 手臂跳变 0.0121 rad；由 `ball_center − ball_palm_rel_pos` 反推掌速 0.079 m/s；`ball_palm_rel_vel` 0.047 → 0.155 m/s；随后 4 步内球心距掌参考 22.6 → 32.0 mm、index 接触丢失。
  - 若 trim 连续并放慢到 70 步（quintic 峰值掌速 0.1875→0.107 m/s、峰值加速度 0.72→0.235 m/s²，按 80 mm/40→70 步折算），球应在整个起升段与掌近平移。
- **闸门的机制作用**：只凭"起升前看起来稳"不足以保证起升稳定（R7 settle 期间 rel-vel p50 0.030、最长支持连续仅 8 步，起升瞬态仍失稳）；闸门必须与 (i)(iii) 同时生效。闸门的独立作用是把"掌中状态已偏离"的 init（dc 31–45 mm）排除在起升之外，避免带病起升。
- **能推翻假设的结果**：若 trim 连续 + 慢升 + 闸门仍 0/6，且失败仍为起升中丢球/滑移（§9 的 B2/B3），则残余上限在预载/力闭合（轻停接触力 0.13–0.42 N 且 index 断续），H8 被推翻，下一杠杆须改为预载。

## 3. 结论边界

- 本实验能回答：在该 2 候选 × 3 init 开发面上，去瞬态 + 准静态起升能否**首次**通过冻结 criteria。
- 本实验不能回答：其它 init/seed 的成功率与鲁棒性；confirm/正式验收；更高起升高度或移动搬运；真机迁移。
- 结果适用域：冻结场景、左手、20 mm/2.7 g 乒乓球、桌面拾取、nominal 附近 init。
- 结论标签上限：即便 1/6 通过，也只到 `Supported`（screen 范围）；`Verified` 需独立 confirm 轮。

## 4. 冻结 baseline

- baseline：R7（teacher `pickup-teacher-v7-20261202`；A1 run `20261202-0320_A1-static-pose-r7`，cert SHA256 `88518998…`；screen run `20261202-0321_screen-pickup-r7`，0/6，分支 B2）。
- 冻结设置：A0 R6 freeze `artifacts/left_hand_pickup/20261202-1011_A0-pickup-static-r6/frozen_setup.json`，12 个文件（6 个 XML、cfg、env、solver、criteria、audit、a0_freeze、wrap3）；每次运行前逐文件复核 12/12 不变。
- 群体：`WRAP3-Eneg10x15-C100`、`WRAP3-Eneg5x15-C100`；3 个开发 init，球偏移 (0,0)/(+2,0)/(0,+2) mm，dev seed 91001；held-out seeds 65001–65003 不触碰。
- 评测：`pickup.criteria` 冻结口径（`SUCCESS_LIFT_HEIGHT_M=0.05`、`SUCCESS_HOLD_TIME_S=0.5`、`SUCCESS_BALL_PALM_VEL_MPS=0.05`、`IN_HAND_RADIUS_M=0.025`）；episode 上限 400 control steps（`left_hand_pickup_cfg.py:50`）；record 逐 control step。
- 控制器：冻结 env/controller 不动；v8 只改教师计划与其执行方式（§11）。

## 5. 变量设计

### 干预（本轮唯一变化：教师 v8 起升瞬态，plan 中显式冻结）

1. **trim 连续**：v8 plan 的 lift/hold arm 命令 = 设计轨迹 + 施用于 trim 窗口末尾的同一偏移（constant 模式取 `step[254] − q_arm`；alpha_linear 模式取 `α_stop` 锚点值并沿用到 hold）。不再在步 254→255 撤除。
2. **抓稳闸门（新增窗口）**：settle（235–254）之后追加闸门窗口 W=20 步（`α=a_stop`、arm=trim 后姿态）：
   - 闸门条件（逐 control step）：`thumb_support ∧ opposing_support`、`‖ball_palm_rel_vel‖ ≤ 0.05 m/s`、`‖ball_in_palm − IN_HAND_CENTER_M‖ ≤ 0.025 m`；
   - 连续 K=5 步满足 → 提前进入 lift，跳过剩余闸门步；
   - W=20 步内未达成 → **不起升**，α_stop 保持到 plan 结束（`gate_timeout`，报告中单独计数，属 criteria 失败）。
3. **慢升**：`n_lift` 40→70（quintic `10s³−15s⁴+6s⁵` 不变，target = `q_lift + 同偏移`）；hold 保持 50 步（1.0 s ≥ 0.5 s）。
4. **预算**：255 + ≤20 + 70 + 50 = **≤395 ≤ 400**（MAX_EPISODE_STEPS）；闸门提前通过则更短。
5. **记录语义**：闸门步与 settle 同记 `phase="contact"`（不改 criteria 的 PHASES 封闭集），plan 新增 `lift_gate` 字段（`window_steps/W`、`k_consecutive/K`、`rel_vel_max`、`in_hand_radius`、`on_timeout="no_lift"`）与 `trim_carry` 声明字段。

### 设计依据（0-episode，读-only，R7 原始记录）

- `artifacts/left_hand_pickup/20261202-0321_screen-pickup-r7/teacher_plan.json`：`step[254]−q_arm` 最大分量 0.037788 rad；`step[255]−q_arm` 最大分量 1.2e-4 rad（= quintic s1·span，trim 已消失）。
- 同上目录 `episodes.json`（screen-01）：settle 20 步 both-support 15/20；最长连续支持 8 步（rec 236–243，rel≤0.05 且 dc≤25 mm）；rel-vel p50 0.030 / max 0.072 m/s；dc 22.5–22.7 mm。init 1/2 的 dc 在 rec 254 为 31.2–44.6 mm（闸门将判不起升）。
- 40 步 quintic 起升峰值掌速 0.1875 m/s（80 mm/0.8 s），70 步骤降为 0.107 m/s。

### 对照组

- 不新增对照 episode；R7 screen 原始 6 集（`20261202-0321_screen-pickup-r7`）作为历史对照，逐字段引用。

### 本轮不改变

12 个冻结文件、criteria/cfg/env/model、`α` 节点与 stop 规则、群体、seed/offsets、事件链、评测器、视频编码；不引入预载、不改 `α_stop`。

## 6. 冻结与认证流程（全部 0 episode）

1. **单测**：v8 注册/时序/`lift_gate`/trim 连续语义（plan 在 254→255 无跳变、闸门字段 schema、gate 执行器行为）；v2–v7 plan digest 回归不变（含 R5/R6 归档 digest 复算）。
2. **A1 v8 静态标定**（0 episode）：`calibrate_static_pose_r7.py` 参数化 teacher 版本（或等价 r8 派生脚本），cert schema `pickup-static-cert-r7-1` 不变，检查项/gap 门槛与 R7 相同；`teacher_plan.json` 先于任何 episode 写盘并记 SHA256。
3. **Screen R8**：`run_screen.py` 新 revision `R8`（`EPISODE_BUDGET["R8"]=6`、`DEFAULT_TEACHER["R8"]="v8"`、A1 cert 链、per-candidate plan digest 绑定、trim 常数一致性），绑定 §7 全部门槛。

## 7. 运行协议与验收

- 顺序：单测 → A1（0 ep）→ screen（≤6 ep：2 候选 × 3 inits 各 1 集，seed 91001）→ 报告。
- **硬门槛**（任一失败不得宣布通过）：
  - frozen 12/12 不变；audit sources/model/runtime 全过；
  - A1 cert PASS 且先于 episodes；plan 先写并记录 SHA256；executed plan digest 与冻结一致；preflight 全过；
  - `episode_budget_R8 ≤ 6`；2 候选 × 3 inits 全覆盖；dev seed only；records complete（含 `lift_gate` 字段长度一致）；
  - no NaN；ball reset nominal；无 joint limit 记录超限；
  - plan 中 `lift_gate` schema 与 trim-carry 声明存在且被 run_screen 校验。
- **主指标**：`pickup.criteria.passed == true` 的 episode 数，分母 6。
- **辅助诊断**（不取代主指标）：闸门等待步数/是否 gate_timeout、both-support duty、rel-vel max、dc max、hold 窗口时长、peak forces、逐集视频。

## 8. 判读分支

- **A：≥1/6 通过** → 首次 criteria 级成功；标签 `Supported`（screen 范围）；confirm 轮（独立 seed、≥80 ep 或 3 seed 口径）另立合同，不自动扩轮。
- **B：0/6**：
  - **B1**：闸门 0/6 通过（全部 `gate_timeout`）→ 轻停闭合的掌中状态达不到闸门；下一杠杆 = 预载（更深干涉/力目标），需新合同。
  - **B2**：≥1 次通过闸门并起升，但丢球/滑移（slip>10 mm 或 rel-vel 超限）→ trim 连续 + 慢升不足；下一杠杆 = 预载或升中限停。
  - **B3**：起升 ≥50 mm 但 hold <0.5 s（振动/滑移）→ 同上。
- **C：协议错误**（冻结漂移、计划未先写、digest 不匹配、审计失败、NaN、预算超支）→ 停止，修订合同，不沿用本批结果。
- 本轮不因 B 分支自动扩轮；不动 held-out。

## 9. 预算、停止与协议错误

- A1：0 episode（≤2 min 墙钟）；screen：≤6 episode（≤1 min/ep，R7 实测 5.4–5.7 s/ep）；新增研究 episode 总数 ≤6。
- 提前停止：单测失败、preflight 失败、冻结漂移、审计失败、NaN。
- 协议错误处理：立即停止，按 AGENTS.md §6 处理失效范围；不得在同批数据上改协议；失败桶重试仅限协议性失败且计入 6 集预算。

## 10. 禁止事项

- 不焊接/传送/隐藏外力/回合内重置球状态；不改球物理或资产。
- 不改 criteria/cfg/env/model/population/seeds/offsets；不改 `α_stop` 与 A1 检查门槛。
- 不做未预算重跑或参数扫描；不启动 confirm/训练/PPO。
- held-out seeds 65001–65003 不触碰；视频仅辅助，判定只从原始逐 step 记录 + `pickup.criteria`。

## 11. 允许修改的文件范围

- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/teacher.py`（v8 注册、`build_plan`、`run_plan` 闸门执行；v2–v7 路径字节级不变）。
- `scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py`（参数化 teacher 版本，cert schema 不变）或等价的 r8 派生脚本。
- `scripts/mujoco_rl/pickup/run_screen.py`（R8 注册与分支）。
- `tests/` 内相关测试（v8 单测 + 既有回归）。
- 新 run 目录与产物；本合同 §14 执行记录。

## 12. 记录与交付

- A1 run：`static_cert.json`、`teacher_plan.json`、`manifest.json`、`run.log`；
- screen run：`manifest.json`、`episodes.json`、`metrics.json`、`teacher_plan.json`、`run.log`、`report.md`、`videos/`；
- 合同 §14 执行记录；`PROJECT_STATUS.md` 建议更新（不直接改研究路线）。

## 13. 批准记录

- 状态：`Approved`（2026-12-03）。
- 批准范围：v8 实现与单测 + A1 v8（0 ep）+ screen R8（≤6 ep）；**不含** confirm 轮、训练、参数扫描。
- 用户批准原话（2026-12-03）："执行合同：单测 → A1 v8（0 ep）→ screen"。
- 合同设计来源用户原话（2026-12-03）："那现在就是可以拿起来了，然后拿起来不稳，那你在抓起之前是不是可以判断一下有没有抓稳，然后再起来，然后抓起来到一个高度了保持不动"。

## 14. 执行记录

（执行后填写；每次运行独立 run_id，不覆盖。）

### 14.1 运行清单（2026-12-03，单测 + 0 + 6 = 6/6 个新 §R8 预算；无 confirm/训练/PPO）

| 阶段 | run_id | episode | 结果 | 关键 SHA256 |
|---|---|---:|---|---|
| 单测（§6.1） | —（本地 pytest） | 0 | 377 passed + 7 subtests（含 11 项 R8 新测；v5/v7 归档计划摘要回归不变） | — |
| A1 v8 静态认证 | `20261203-1441_A1-static-pose-r8` | 0 | `pass=true`（schema `pickup-static-cert-r7-1`） | cert `293e4f339c92109d6124a5e1a033ae10b1f16775ff77d11bd4b6a9511ecc14d6`；teacher_plan `c66b91f4006bb6be0f75a66084f9b71dd5391d45d719831ff77d06dda35618a5` |
| Screen R8 | `20261203-1445_screen-pickup-r8` | 6 | 0/6 成功；`protocol_valid=true`；分支 B2（B1=5，B2=1，B3=0） | screen teacher_plan `1b064eca2fdede61d5b42b3d9d81b755a69cff48c20a2c9862acdad041d25f91` |

- 命令：单测 `MUJOCO_GL=egl python -m pytest tests/ -x -q`；
  A1 `python scripts/mujoco_rl/pickup/calibrate_static_pose_r7.py --run-id 20261203-1441_A1-static-pose-r8 --teacher-version v8 --contract-id EXP-20261203-PICKUP-005`；
  screen `python scripts/mujoco_rl/pickup/run_screen.py --run-id 20261203-1445_screen-pickup-r8 --a0-run 20261202-1011_A0-pickup-static-r6 --revision R8 --a1-run 20261203-1441_A1-static-pose-r8`。
- 冻结完整性：12/12 冻结文件（经 R6 freeze）未变；`git_available=false` + SHA256；GPU 时间 0。
- 计划绑定：screen 逐候选重建 v8 计划，`plan_digest` 与 A1 `teacher_plan.json` 逐字节一致
  （`1a3236a0…` / `cecc8194…`，硬门 `plan_digest_matches_a1_teacher_plan`），
  trim 为 A1 证书的同 SHA（`2c72dc07…` / `fd65a8e1…`，与 R7 证书逐字节相同），
  `alpha_stop` 与证书相等（Δ=0.00e+00）；v8 新增字段 `lift_gate`/`trim_carry` 由
  `plan_lift_gate_schema_r8`、`plan_trim_carry_continuous_r8`、`gate_diagnostics_present` 硬门校验。
- 硬门命名映射（§7 名称 → 代码名，其余 28 项为继承门且逐一 PASS）：
  `frozen_files_unchanged` = `frozen_hash_unchanged`；
  `teacher_plan_written_before_episodes` = `plan_frozen_before_episodes`；
  `preflight_pass_for_every_plan` = `plan_preflight_passed`；
  `episode_budget_R8 ≤ 6` = `episode_budget_r8_within_6`；
  `plan_lift_gate_schema` = `plan_lift_gate_schema_r8`；
  `plan_trim_carry_declared` = `plan_trim_carry_continuous_r8`。

### 14.2 A1 v8 认证（0 episode，wall 38.3 s；测量协议与 R7 完全相同）

- 计量自检 PASS：GIM3-E40x30-C100 以零 trim 的 v5 计划回放至步 144，实测驻留间隙
  14.414/2.327/3.914 mm 与 R5 认证值逐指偏差 −0.0001 mm（门 0.5 mm）。
- 逐候选：4 次固定点迭代收敛；三检查点（α_pre/α_mid/α_stop）最大间隙误差
  0.053/0.043/0.028 mm（Eneg10）、0.053/0.043/0.029 mm（Eneg5），门 1.0 mm；
  45 节点扫描实测窗口首步 212.09（设计 212，时移 0.09 步）与 213.06（设计 213，时移 0.06 步，
  门 2 步）；窗口长 17/16 节点、窗口桌面最小 6.89/6.90 mm（门 5 mm）；
  深度帽 α_stop 实测最小支持间隙 −0.127/−0.108 mm ≥ −1.0 mm；`alpha_linear` 回退未触发；
  trim 为 constant、命令在关节范围内。**trim SHA 与 R7 证书逐字节相同**（见 14.1）。
- 证书记录的正式（trim 后）计划摘要即 14.1 的 `1a3236a0…`/`cecc8194…`；
  设计（零 trim）计划摘要 `8064790a…`/`717f69cc…`。
- v8 计划结构（采样前写入 `teacher_plan.json`）：n_steps=395（145+110+20+70+50）；
  闸门窗口 255–274（W=20、K=5、rel≤0.05 m/s、dc≤25 mm、`on_timeout="no_lift"`、
  hold_alpha=α_stop）；trim 连续步 100–394（n=295）；settle 末步→首 lift 步
  max|Δarm|=2.22e-05 rad（v7 为 0.0377 rad；硬门限 2.0e-03）。

### 14.3 Screen R8（6 episode，wall 43.7 s，seed 91001，偏移 (0,0)/(+2,0)/(0,+2) mm）

- 结果 0/6，`protocol_valid=true`，无 top1、无 confirm。全部 31 项硬门 PASS。
- 命中 §8 **分支 B2**（≥1 次通过闸门并起升，但丢球/滑移）：B1=5（gate_timeout），
  B2=1（screen-01），B3=0。**注意 B1 未全灭 ⇒ "全部 gate_timeout" 的 B1 总体分支未触发**。
- 闸门结果（原始 `episodes.json`，`diag["gate"]`）：
  - screen-01（Eneg10，init 0）：**pass**，wait=10（pass_step 264；记录 261–265 连续 5 步
    both-support ∧ rel≤0.05 ∧ dc≈22.6 mm≤25 mm），起升执行；
  - screen-04（Eneg5，init 0）：timeout，streak_max=3（dc 22.6 mm 达标、both-support 13/20，
    但 rel-vel 断续从未凑满 5 连步）；未起升，α_stop 保持到 plan 结束；
  - screen-02/03/05/06（init 1/2）：timeout，streak_max=0——settle 期 dc 31.7–59.7 mm > 25 mm，
    闸门按设计把这些"掌中已偏离"的 init 排除在起升之外（与 §2 预期一致）。
- 机制证据（原始逐控制步记录 + `pickup.criteria`；第 k 控制步 = 记录下标 k+1）：
  - screen-01：闸门通过后起升自 plan 步 275（记录 266）执行，但**球从未离开桌面**
    （球底最大抬升 0.28 mm，separation 事件不出现，判据 `hold_too_short` +
    `no_separation_event`）；掌相对球心距 dc 随掌上升单调增大 22.6→164.6 mm，
    记录 278 起三指支持全部丢失，其后球在桌面滚离累计 150.9 mm；
    接触期峰值力 T/I/M = 0.33/0.13/0.17 N。
  - screen-04（Eneg5，init 0）：**球几乎不动**（XY 位移 0.43 mm，both-support 采样 110 个，
    峰值力 T/I/M = 0.35/0.16/0.25 N），但 rel-vel 在 0.05 m/s 门限附近上下抖动
    （窗口内 12/20 步达标、组合 6/20），从未凑满 K=5 连步 ⇒ timeout，未起升。
    闸门判定独立于接触力大小与球的整体位移，仅由三条件连步决定；K=5 为采样前注册参数，
    本轮不事后调整。
  - 对照 R7 screen-01（同一候选/init）：v7 的 40 步起升 + trim 撤除瞬态把球撞托起
    82.2 mm 后才丢失；v8 去除瞬态后球连桌面都不离开 ⇒ **轻停闭合的掌中"静态合格"
    不等于可承力夹持**（载重 2.7 g 亦无法随掌移动）。
  - 偏移 init（screen-02/03/05/06，gate timeout）：settle 期 dc 31.7–59.7 mm > 25 mm，
    闸门按设计拒绝起升；但闭合自身已把球轻推滚离 60.2–144.7 mm，未建立支持采样。
- **H8 判定**：按 §2 预注册的反证条件（"trim 连续 + 慢升 + 闸门仍 0/6，且失败仍为起升中
  丢球/滑移（B2/B3）"）——条件全部命中 ⇒ **H8 被推翻**：v7 起升失稳的主因不是起升瞬态的
  指令不连续与速度过高；去除瞬态与减速后残余上限在**预载/力闭合**（轻停接触 0.1–0.35 N、
  index/middle 断续）。下一杠杆按 §2/§8 须改为预载（更深干涉/力目标）或升中限停，
  需新的 Approved 单问题合同。
- 偏差与备注：无协议偏差、无重跑、未改任何冻结物理/判据/阈值/候选几何/α_stop/闸门参数；
  `report.md` 由运行末尾一次生成，未做事后重建。产物：`episodes.json`、`metrics.json`、
  `manifest.json`（含 `r8` 块与 design_basis：R7 screen 原始记录 SHA256）、
  `teacher_plan.json`、`run.log`、`report.md`、6 条完整回合 MP4（`videos/`，画面标注 FAIL）。
- 结论标签与适用范围：`Supported`（负结果，screen 口径：固定底座、seed 91001 三个毫米级开发
  初始化、教师 v8 + A1 trim；**未 confirm**）。"闸门 + trim 连续 + 慢升可在该开发面通过
  冻结 criteria"未获支持；"闸门能把掌中已偏离的 init 排除在起升之外"获得支持（4 集
  timeout 均为 dc 超限，符合设计）。
- 后续：不进入 confirm；任何下一轮（按 §2 反证结论：预载/力目标或升中限停）需另立
  **单问题新合同**并经用户批准；不得基于本轮数值调阈值。`PROJECT_STATUS.md` 已追加
  R8 小节（负结果 + 机制事实），未改变 G1/PPO 等发球路线状态。
