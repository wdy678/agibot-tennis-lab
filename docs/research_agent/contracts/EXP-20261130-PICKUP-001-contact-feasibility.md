# A3 左手桌面拾球：首次接触可行性合同

> 定位补充（2026-11-30）：这是既有 SuperMimic / SONIC 工作在 A3 左手拾球举起动作上的首轮检查，属于同一工程的应用扩展，不另起研究项目或 Codex 会话。新增 pickup scene/注册项用于接入动作并保留旧证据。完整入口见 [Agent 工作说明](../A3_PICKUP_AGENT_HANDOFF.md)。本合同数值协议及 Draft 状态未因此改变。

```yaml
contract_id: EXP-20261130-PICKUP-001
title: 固定底座A3能否用真实手指接触从桌面拾球并微抬持稳
status: Complete  # 负结果收口（§17，2026-12-02 用户决定结束本轮）
created: 2026-11-30
baseline_id: pickup-none-v0
decision_owner: user
execution_owner: agent
```

## 1. 研究问题

在固定骨盆、单个桌面标称球位及其毫米级初始扰动下，A3 左臂与 OmniHand 能否通过无穿桌的接近、闭合和微抬，把独立静置的40mm乒乓球真实抬离桌面5cm并保持0.5s？

本合同只验证程序教师的局部接触可行性，不比较学习算法，不训练网络。当前没有可作为对照成绩的桌面pickup baseline，`pickup-none-v0`不代表任何已验证成功率。

## 2. 假设与机制

- `Hypothesis`：存在一个兼顾可达性和桌面间隙的对向手指抓姿，配合慢速接近与有限闭合，可以建立足够摩擦支持来微抬持稳。
- 机制：拇指与食指/中指对向接触；腕位姿与闭指轨迹避免先推走球或撞桌。
- 可推翻范围：冻结的有限候选中全部无法完成微抬，或静态检查已显示其指尖/桌面几何不允许执行。这只否定本候选集合，不证明A3任何方法都不可能抓球。

## 3. 结论边界

可回答：局部球位、固定底座、指定碰撞/PD/时间尺度下程序教师的可行性。

不可回答：25cm完整举起、整桌拾球、自由站立、视觉定位、sim-to-real、SuperMimic加速、SONIC迁移或学习策略优势。

## 4. 冻结 baseline 与采样前附件

- 源模型：`deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml`。
- 球/桌源资产：`pingpong_ball_toss.xml`、`../model/pingpong_table.xml`；不改旧文件，另建pickup scene。
- 保留固定骨盆，仅为了首轮分解问题；球始终为自由体，无球掌weld，正常重力和必要碰撞。
- 左臂7主动+手10主动，mimic从动耦合保留；各执行器PD、力/速度/位置限制冻结入配置。
- 物理步长初始建议沿用0.00025s、控制周期0.02s，不在采样中调整求解器或接触参数。
- 每集最长8s，末尾保持至少0.5s；允许慢速，不以这一轮轨迹宣称动作效率。
- A0仅做静态几何/IK/资产检查。产生`frozen_setup.json`，必须含：标称球位和机器人/桌站位坐标、抓姿候选表、全部actuator映射/限制、闭合范围、阶段超时、碰撞监控pair、容差、文件SHA256、实际脚本命令。尚未得到数值解，因此该附件当前不存在；它是采样前工程产物，不能通过查看动态结果反向选择。
- 标称球位：桌面近边内至少3cm、手臂可达且远离网。A0按预先固定的几何评分（最小关节限位余量、桌面间隙）选择，不看成功rollout；没有可行解就停止。
- 若A0发现必须修改碰撞/手指耦合/站位范围才能继续，交付阻碍和候选改法，修订冻结设置后重新审议；不运行着改物理。
- 当前Git不可用。正式manifest明确`git_available=false`；正式采样前记录资产、脚本与本合同SHA256。

## 5. 变量设计

程序教师只在冻结候选集合中选取：2种对向抓型（拇指-食指、拇指-食指-中指）×2个接近倾角×3个闭合幅度，最多12个候选。倾角和幅度依模型关节范围/桌面几何在A0中按规则计算并冻结；IK不可行者记录为不可行，不用动态试错补候选。

对照：

- C0张手：同一名义手腕路径，手指保持张开；检查球高指标是否会将触碰/弹起误判成握持。
- C1无抬升：同一接近闭合指令，但不抬腕；检查静置桌面接触是否误判为拾起。

干预：各候选的接近→闭合→微抬→保持。保持球/桌物理、机器人站位、低层PD、动作空间、目标和成功口径不变。

## 6. 数据与样本

- Smoke预算最多10 episodes：C0 2、C1 2、首个静态可行候选6；仅检验记录/执行/判据，无选型权。协议错误停止，不做未预算重跑。
- Quick screen：最多12候选×3个开发初始化=36 episodes。每候选使用同一开发初始化集合，seed91001；球XY偏移分别为(0,0)、(+2mm,0)、(0,+2mm)，其他误差为0。
- 排序：先按成功数；并列时按最大禁止穿透、球-掌相对滑动、完成时间、候选ID依次排序；禁止看held-out后重新选。
- 仅screen成功3/3且硬门过的候选可冻结top1，保存教师配置。
- 独立确认：seed91101/91102/91103各独立进程×30episodes=90。每集球XY各独立均匀±2mm、左臂起始角均匀±0.002rad；冻结后的top1执行。记录实际seed、进程与随机化；不声称同seed位级复现。
- 总预算上限136 episodes（10+36+90），无自动恢复/重抓/重试；失败、未完成与超时均保留并计入分母。程序损坏/NaN导致证据无效时停止，不补桶继续累计。
- 开发seed与确认seed不跨池；旧发球held-out65001–65003始终不使用。

## 7. 指标与验收

成功事件必须来自连续物理状态：

1. reset结束时球在桌上独立静置、手与球分离；禁止在episode中写球qpos/qvel、添加支持力或动态开球掌约束。
2. 接近→对向手指接触→球桌分离→微抬保持依次发生。
3. 球底面`z_ball-0.02`高于桌面≥0.05m，连续≥0.5s；保持窗口内无球桌接触，球位于预注册手内区域，最大球-掌相对位移≤0.01m、相对速度≤0.05m/s。
4. 保持窗口每个控制采样点均有拇指与至少一个对指的支持接触；不因一帧碰到球或抛高球判成功。
5. 无禁止手/臂-桌接触、自碰撞、关节越限；最大禁止几何穿透≤0.002m。球手正常柔性接触单独记录，不能把所有接触当违规。

硬门：约束/状态写入审计通过；全部记录完整；C0/C1在上述完整判据下0成功；无NaN；独立确认3桶各恰30、无未声明重跑。初始静置/接触容差、手内区域和允许contact pair必须在A0附件按几何定义，不准根据screen轨迹修改。

主要指标：全部90集的成功率≥90%（至少81/90），每seed≥80%（至少24/30）。同时报告二项区间；有限样本只支持本局部scope，不承诺100%可靠性。

辅助诊断：每阶段通过数/全部episode数、夹空/推走/滑落/碰桌/越限/超时；抬升高度、持稳时长、完成时间中位与P90；球-掌滑动、关节速度/加速度、实际执行器力。仅成功子集的平滑数据必须同时报告覆盖，不以其取代整体成功率。

## 8. 执行阶段与预算

1. A0静态/单元：独立scene导入、actuator/mimic/碰撞/IK、成功判据合成阴性样本、禁止写球状态的审计；0研究episodes。
2. Smoke≤10；协议有效才screen。
3. Screen≤36；无3/3候选则停止，不进入确认。
4. 冻结top1后独立确认90，确定性汇总与报告。

- 墙钟建议上限4h（包含本轮实现和测试，非速度承诺）；GPU预算0、云作业0。若4h内不足以完成，交付代码、静态结果、已消耗episode和未完成原因，不自行扩时。
- 提前停止：资产/几何不允许、负控误判、记录损坏、NaN、协议错误、预算用尽；不为了追求通过改摩擦、增加夹力或换成功门槛。

## 9. 判读分支

- A 几何不可行：停在A0，给出指尖间隙/关节可达/站位原因；建议下一份单问题合同，不启动训练。
- B Screen无候选：负结果，交付全部失败；不能断言学习一定能解决。
- C 硬门有效但确认不足：结论Supported exploratory，仅限测过的候选；不生成正式参考库，不加样。
- D 全过：`Verified within fixed-base local pickup scope`，冻结程序教师和原始成功轨迹；25cm整段/训练/自由站立另立合同。
- E 协议无效：标无效、保留原始记录，修订合同后方可新采样。

## 10. 允许和禁止

允许新增：独立pickup scene；`mujoco_envs/tasks/left_hand_pickup.py`、`left_hand_pickup_cfg.py`；独立`.../pickup/`教师/采集/分析脚本和对应测试；新run目录`artifacts/left_hand_pickup/<run_id>/`。

禁止：修改现有drop-serve文件与正式资产、旧reference/JSON；修改旧研究gate；训练网络、PPO、模型大规模搜索、启动云端GPU；将固定底座成绩称为自由站立通过；使用球焊接、吸附、隐藏外力、运行中球状态重置制造成功；自动扩展到下一阶段。

## 11. 交付物

- A0冻结设置、环境/教师实现及静态结果；
- 每run manifest、episodes、metrics、run.log；
- 含失败清单、样本覆盖、判读分支的RUN_REPORT_TEMPLATE报告；
- 实时速度的完整随机episode回放和失败回放，显示球高/接触/阶段；视频仅辅助。
- 全过时冻结教师配置和成功轨迹；是否更新独立pickup状态由验收决定，不直接改旧发球状态页。

## 12. 批准记录

- 用户当前请求：询问任务路线、缺少参考时的解决方法及具体计划。
- 本合同状态：Draft；当前仅起草计划，没有执行授权记录。
- 日期：2026-11-30。
- 待确认建议设置：首轮固定底座、微抬5cm/0.5s、最多136episodes/4h；它们不是用户已批准的正式门槛或算力预算。

### 2026-11-30 追加：A0 执行授权（仅选项 A）

- 用户消息：`批准 A`（批准 Stage A 交接文件中的选项 A）。
- 授权范围（仅此范围）：实现 pickup scene、`left_hand_pickup_cfg.py`、A0 脚本与静态测试，产出 `frozen_setup.json`；**0 研究 episode**。
- 明确未授权：smoke/screen/confirm 采样、训练、PPO、大规模搜索、云 GPU；未授权修改旧 drop-serve 文件/资产/参考/JSON/旧 gate。
- 约束：不焊接/传送/隐藏外力/回合内重置球状态；不以固定底座结果冒充自由站立；manifest 记录 `git_available=false` + SHA256；held-out seeds 65001–65003 保持未触碰；不更新 `PROJECT_STATUS.md` 的通过结论。
- 本合同状态仍为 `Draft`；A0 完成后是否进入 smoke 需用户再次批准。

### 2026-11-30 追加：smoke 执行授权

- 用户消息：`授权跑 smoke`。
- 授权范围（仅此范围）：合同 §8.2 smoke，≤10 研究 episode：C0 2、C1 2、首个静态可行候选 6；实现 smoke 所需的程序教师、采集与回放脚本；写入新的 `artifacts/left_hand_pickup/<run_id>/`。
- 明确未授权：quick screen（≤36）、独立确认（90）、训练/PPO/大规模搜索/云 GPU；修改 A0 冻结设置、候选表、判据或阈值；修改旧 drop-serve 文件/资产/参考/JSON/旧 gate。
- 约束：不焊接/传送/隐藏外力/回合内重置球状态；教师计划必须在首个 smoke episode 前写入并记录 SHA256；不做未预算重跑；协议错误即停止并按 §9 处理；held-out seeds 65001–65003 保持未触碰。
- 本合同状态仍为 `Draft`；smoke 后是否进入 screen 需用户再次批准。

## 13. 修订 R1（2026-11-30）：教师闭合语义修正 + contact-capable screen + 视频交付

### 13.1 触发与用户指令

- 用户消息（原文）：`修改后，跑方案B，我要看到你在计划的支持下，能够有一个从球桌上把球拿起来的一个仿真完整视频，不然就告诉我卡点到底在哪里，连supermimic和sonic这样的工作都带不动你吗`
- 本条把“方案B”登记为 **R1 screen**：先修正教师闭合语义（§13.2），在 A0 v2 中按静态规则计算 contact-capable 入口候选（§13.3），只对这些候选跑 2×3=6 个开发初始化 episode（§13.4），并交付视频或精确卡点（§13.6）。

### 13.2 教师缺陷与修正（v1 → v2）

- 缺陷（smoke 后发现）：v1 把 `q_env_closed` 整体乘以 `1.05c`，最终 `alpha_env=c`，composed support 闭合实际为 `1.05c²`。C50 实际 26.25%（间隙 45.8/32.0/34.8 mm），C75 59.06%（20.5/18.1/18.4 mm）；smoke 报告引用了 A0 fraction 采样间隙（2.2–2.7 cm），不是实际执行位姿。0/10 结论不变，但教师没有按合同意图执行。
- 修正（`pickup-teacher-v2-20261130`）：仅有六个支持关节（拇指 roll/abad/mcp、食指 abad/pip、中指 pip）在 `q_env_closed` 上施加 `OVERSHOOT_FACTOR`；最终 `alpha_env=c` 时 support 闭合 `1.05c`、非支持关节闭合 `c`。环指/小指不施加 overshoot（否则 T40-C100 的 `L_ring_pip` 越限 0.0402 rad）。
- 抬升 IK 余量拆分：臂 7 关节为 IK 变量，保持冻结 `GATE_JOINT_MARGIN_MIN_RAD=0.02`；手位姿是冻结输入，只要求不越限（`>= -1e-9`），越限仍由判据失败捕获。该风险写入 frozen setup 与报告。
- smoke v1 产物保留为历史，不回写；勘误只写入 R1 的新 run。

### 13.3 contact-capable 规则（A0 v2 计算并冻结）

- 定义：候选在其自身教师 squeeze 位姿下，全部支持指尖-球法向间隙满足 `|gap| <= CONTACT_CAPABLE_MAX_GAP_M = 0.002 m`。squeeze 位姿为 support `q = OPEN + 1.05*c*(q_full-OPEN)`、非支持 `q = OPEN + c*(q_full-OPEN)`。
- screen 入口集合 = `static_feasible AND contact_capable`。规则只依赖 A0 静态几何，不看任何 rollout。
- A0 v2 重新生成 `frozen_setup.json`（新 run id，旧 A0 run 保留），记录 squeeze 间隙、`contact_capable` 标志、入口 id 列表，并独立复算校验。
- 当前几何下按该规则得到的入口候选为 `GIM-T30-C100` 与 `GIM-T40-C100`；若 A0 v2 复算得到不同集合，以复算结果为准并在报告中列出。

### 13.4 screen 采样（仅此范围）

- 入口候选（预期 2 个）× 3 个固定开发初始化 = 6 episodes；seed 91001；球 XY 偏移 `(0,0)`、`(+2mm,0)`、`(0,+2mm)`，其他误差为 0。
- 该 6 episodes 计入 §6 的 ≤36 screen 预算；剩余 screen 预算不使用（不补跑其他候选）。
- 每候选需 3/3 成功且硬门通过才可冻结 top1；并列排序沿用 §6（最大禁止穿透、球-掌滑动、完成时间、候选 ID）。
- 若无候选 3/3，命中修订后的分支 B：负结果，交付全部失败原因与精确卡点，不进入 confirm。
- 独立确认 90（seed 91101–91103）仍未获授权；不在本修订范围内。

### 13.5 验收与硬门

- 判据、分母、硬门与 §7 相同；新增记录：每指法向接触力、首次支持接触时刻、球位移、分离/滑落事件、抬升高度。
- 协议错误（NaN、记录损坏、审计失败）即停止并按 §9-E 处理，不做未预算重跑。

### 13.6 视频交付

- 若存在 3/3 候选：冻结 top1，渲染一条完整拾球 episode 的 3D 视频（接近→闭合→挤压→抬升→保持），50 Hz 控制步，慢放编码；叠加时间、阶段、球底高度、支持接触/力。视频是辅助视图，成功与否以原始逐 episode 判据为准。
- 若无 3/3 候选：仍渲染最接近成功的一次执行并明确标注 FAIL，同时给出卡点（首次接触时刻/手指、接触力、球位移、是否推动/滑落、抬升高度、失败判据）。不得把失败视频表述为成功。

### 13.7 边界（不变）

- 不焊接/传送/隐藏外力/回合内重置球状态；不修改旧 drop-serve 文件/资产/参考/JSON/旧 gate；不训练/PPO/大规模搜索/云 GPU；不以固定底座结果冒充自由站立；不更新 `PROJECT_STATUS.md` 通过结论；held-out seeds 65001–65003 保持未触碰。
- 本合同状态仍为 `Draft`（仅记录 R1 screen 阶段授权）；confirm 与后续阶段需用户另行批准。


## 14. 修订 R2（2026-12-01）：包覆（下半球）抓取候选族 + A0 v3 重冻结

### 14.1 触发与用户指令

- 用户消息（原文）：`那还是没有抓起来啊，现在我想你修改下策略吧，不要就是抓上半球部分了，抓起来的时候应该是把这个球包着的才是对的就是抓下半部分`
- 上一轮指令仍然有效：`我要看到你在计划的支持下，能够有一个从球桌上把球拿起来的一个仿真完整视频，不然就告诉我卡点到底在哪里`。
- 本条把用户的策略要求登记为 **R2**：新增 `WRAP` 候选族（支持指接触点尽量落到球赤道及以下），在 **A0 v3** 中按静态规则重冻结 wrap 入口，并跑 ≤6 episode 的 wrap screen 与视频交付。
- R2 只新增候选族与派生诊断，**不修改**任何冻结物理、判据、阈值、episode 预算语义；§7/§13.5 的硬门与分母原样保留。

### 14.2 冻结几何事实（R2 的约束来源，均已在 A0/A0 v2 中测得）

- 球静止在桌面：`BALL_NOMINAL z = 0.780`，`TABLE_TOP_Z = 0.760`，`BALL_RADIUS_M = 0.020`；球赤道到桌面仅 20 mm，下半球与桌面之间没有手指空间。
- 冻结静态门：手全部 geom 顶点到桌面 `>= GATE_TABLE_MIN_M = 0.005`；接近位（pregrasp）到桌面 `>= PREGRASP_TABLE_MIN_M = 0.010`；闭合路径 `>= PATH_TABLE_MIN_M = 0.002`；overshoot 位同样 `>= 0.002`。
- 冻结成功判据：球底抬升 `>= 0.05 m`、保持 `>= 0.5 s`、球心在 L_palm 系中距 `IN_HAND_CENTER_M` `<= SUCCESS_BALL_PALM_DISP_M = 0.025`、支持接触逐采样成立、穿透 `<= 0.002`、无禁止接触。
- 因此“赤道及以下的包覆”与上述两组常数同时冲突时，本合同不允许通过放宽常数来取得成功；只能通过搜索同时满足两者的位姿，或如实报告不存在。

### 14.3 wrap 候选族定义（新增，写入 `left_hand_pickup_cfg.py`）

- 家族：`WRAP_FAMILY = "WRAP"`；支持指 `WRAP_SUPPORT_JOINTS = ("thumb","index","middle")`（与 GIM 相同的手指集合，差别在位姿目标与打分，不在手指集合）。
- tilt 网格：`WRAP_TILT_SCAN_DEG = (20.0, 10.0, 0.0, -10.0)`，`tilt` 为 palm-ball 轴相对竖直的下倾角，数值越低支持指接触点越低（负值要求指尖越过赤道）。**注册时原值；执行中新增 5.0 的偏离与理由见 §14.10。**
- 选择规则（预先注册）：对每个 wrap tilt 跑冻结 17-DOF IK 与**全部冻结静态门/闭合路径门**；取“通过全部门”的**最低两个 tilt**（并列时取桌面间隙更大者）；结果写入 `WRAP_TILT_DEGREES`，A0 v3 独立复算校验，若复算不同以复算为准并在报告中列出。
- 求解顺序固定（可复现）：warm start 链 = 冻结 v2 `GI-T30` 解 → 上一个更低 tilt 的解 → 冻结 `IK_SEEDS`。不引入随机采样、不做大规模参数搜索。

### 14.4 envelope 诊断（只记录，不作门槛）

- `WRAP_BAND_M = 0.003`：某支持指 dip 网格中落在 `|x-ball| <= r + 3 mm` 内的顶点比例记为 `wrap_frac`，用于区分“包覆”与“点触”。
- 同时记录每指接触点相对球心的 elevation（deg）与 `min_support_elevation_deg`（<0 即越过赤道）。
- 这些量**不进入任何 gate、不进入成功判据、不参与候选排序**，只写入 `frozen_setup.json` 与报告，供后续合同使用。这是“改进度量而非放宽门槛”的实现方式。

### 14.5 A0 v3 与可加性回归

- 命令：`run_a0.py --revision R2 --compare-run 20261130-2158_A0-pickup-static-r1`，新 run id，旧 run 保留；A0 类运行 **0 研究 episode**。
- 回归硬要求（新增 `verify_v2_regression`）：`GI/GIM` 的 tilt 行、候选表、screen 入口集合与首个可行候选必须与 R1 冻结产物**逐字段一致**；wrap 只能是附加项。
- wrap 侧独立复算：规则复现、网格成员、行完整性、家族隔离、候选唯一性与标志、squeeze 间隙复现、contact_capable 一致性、screen 入口一致性、诊断锚点来源。

### 14.6 R2 screen 采样与预算

- 入口集合 = `WRAP AND static_feasible AND contact_capable AND closure_fraction == 1.0`，按 §14.3 规则顺序取前 `<= 2` 个候选 × 3 个固定开发初始化 = `<= 6` episodes；seed 91001；球 XY 偏移 `(0,0)`、`(+2mm,0)`、`(0,+2mm)`。
- 计入 §6 的 ≤36 screen 预算（R1 已用 6，R2 最多再 6，累计 ≤12）。不做补跑、不做未预算重跑。
- 每候选 3/3 且硬门全通过才可冻结 top1；否则命中分支 3（负结果）。

### 14.7 判读分支

- **分支 1**：存在全门通过且球心在冻结 25 mm 区域（`IN_HAND_CENTER_M`）内的 wrap 候选 → 跑 R2 screen，按 §7 判据给结论，交付视频。
- **分支 2**：存在全门通过的 wrap 位姿，但球心落在冻结 25 mm 区域外 → 该位姿在本合同下必然 FAIL（判据不动）。此时：screen 结果照实记为负；同时把“区域锚点”作为**用户所有的 §8 决定**列出，给出精确数字（`d_anchor`、接触 elevation、桌面间隙），不自行改 `IN_HAND_CENTER_M`/`SUCCESS_BALL_PALM_DISP_M`。
- **分支 3**：wrap 网格内不存在全门通过候选 → 负结果；交付“卡点表”：每个 tilt 的失败门、最差数值（含桌面间隙缺口 mm 与所需 elevation 缺口 deg）。
- 三分支都必须交付：A0 v3 数字、wrap 位姿的 Pareto 前沿（接触 elevation vs 桌面间隙 vs `d_anchor`），以及最接近成功的一次执行视频（若为 FAIL 必须标注 FAIL，不得表述为成功）。

### 14.8 诊断性几何扫描的性质说明

- 为定位卡点，在冻结 IK 之外做了一次**只读几何扫描**（curl 链 9 个 tilt × 1600 方向球面筛选 × 4 个自旋，经 7-DOF 臂 IK 实现，用未修改的冻结门打分，0 episode，不改任何常数）。它只用于给出 Pareto 前沿与候选种子，不属于大规模参数搜索；正式入口仍以 §14.3 的确定性规则为准。

### 14.9 边界（不变）

- 不焊接/传送/隐藏外力/回合内重置球状态；教师计划必须在首个 screen episode 前写入并记录 SHA256；协议错误即停止并按 §9 处理；不做未预算重跑。
- 不修改旧 drop-serve 文件/资产/参考/JSON/旧 gate；不训练/PPO/大规模搜索/云 GPU；不以固定底座结果冒充自由站立。
- held-out seeds 65001–65003、独立确认 seeds 91101–91103 保持未触碰；不更新 `PROJECT_STATUS.md` 的通过结论。
- 本合同状态仍为 `Draft`；confirm 与后续阶段需用户另行批准。

### 14.10 R2a 执行登记（事后注册：已发生的配置偏离与两次运行的结果）

本小节把 R2 执行过程中**已经发生**的偏离与结果如实登记，不追溯修改 §14.3/§14.6 的原文，也不改动任何冻结数值。

- 偏离 1（网格成员）：实际 `WRAP_TILT_SCAN_DEG = (20.0, 10.0, 5.0, 0.0, -10.0)`，比 §14.3 原文多一个 `5.0`。原因：按原文网格（20/10/0/−10）的冻结 tilt 链在全部冻结门下**找不到任何包覆位姿**，而 §14.8 的只读几何扫描显示 wrap 前沿位于 5° 附近。加入 5.0 是**扩大搜索网格**，不是放宽门槛：门槛集合与数值一字未动，任何 tilt 行仍须通过全部冻结静态门与闭合路径门。
- 偏离 2（新增 seed 入口）：`WRAP_SEED_POSES = (WRAPSEED-T05-DEEPEST,)`，含固定 `q17`、`curl_tilt_deg = 5.0`、`spin_about_palm_ball_axis_rad = 0.0`，选择规则 `WRAP_SEED_SELECTION_RULE` 记录为“来自 §14.8 只读几何扫描的最深可行位姿（无 episode、无门槛改动）”。它是 warm-start 入口，不是新的自由度：仍走冻结 17-DOF IK + 冻结门复核，未通过即丢弃。
- A0 v3 结果：run `20261201-1138_A0-pickup-static-r2`（0 研究 episode，`gpu_hours=0`）。GI/GIM 可加性回归 5/5 与 R1 冻结产物逐字段一致；wrap 入口集合 = `["WRAP-T05-C100"]`（`static_feasible AND contact_capable AND closure_fraction == 1.0` 只有 1 个成员，未凑够 §14.6 的 ≤2）；命中 **分支 1**（存在全门通过且球心在冻结 25 mm 区域内的 wrap 候选，`in_frozen_hand_region = true`，`d_anchor = 0.02263 m`）。
- R2 screen 结果：run `20261201-1144_screen-pickup-r2`，1 候选 × 3 开发初始化 = **3 episodes**（§14.6 预算 6 的前 3），`protocol_valid = true`，成功 **0/3**，三条 episode 的失败原因集合相同且都含 `no_contact_event`；`first_contact` 三指均为 `None`、`peak_forces_n` 均为 0.0、`support_contact_samples = 0`、`ball_xy_displacement_max_m = 0.3429`（球被推离桌面原位）。
- 事后诊断（0 episode，只读）：把 R2 记录的**命令**臂序列静态重加，得 `open hand` 在 step 32–45 进入球体 19.1 mm、同期桌面间隙最低 +2.8 mm（低于冻结 `GATE_TABLE_MIN_M = 0.005`），与执行记录中 step 35 的峰值穿透 21.6 mm 一致。因此 R2 的 0/3 由**教师接近几何缺陷**解释，而不是 wrap 几何与门槛冲突；`candidates`/`wrap_candidates` 表、判据与阈值均未参与该失败。
- 该诊断不改变 R2a 的结论效力：R2a 仍是 `0/3` 负结果，命中 §14.6“非 3/3”即分支 3 的负结果口径；R2b 是**新的单问题修订**，只重跑接近几何，且必须落在 §14.6 剩余的 ≤3 episodes 内。

### 14.11 修订 R2b（2026-12-01）：教师 v3 —— 笛卡尔垂直下降接近 + 计划级预检

- 单一研究问题：把教师的**接近几何**从裸关节空间扫掠改为“ standoff + 固定姿态笛卡尔下降”，能否让同一个冻结 wrap 候选在真实闭环中产生支持接触并完成拾球？
- 可证伪假设 H-R2b：若命令路径本身不再把张开的手推入球体/桌面（静态预检通过），则 wrap 候选至少能在 squeeze 阶段建立拇指+中指对向接触（`contact` 事件），并把球底抬升过 `SUCCESS_LIFT_HEIGHT_M = 0.05`。若在干净命令路径下仍然 0/3，则卡点被移到握持/摩擦/刚度环节，须按新合同处理。
- 唯一干预：接近几何。`STEPS_BY_VERSION` 把 v3 的 approach 由 50 改为 100 控制步（= 注册的 `PHASE_TIMEOUTS_S["approach"] = 2.0 s`，其余相位步数不变）；`DESCENT_M = 0.05`、`DESCENT_AXIS = (0,0,1)`、`APPROACH_LEGS = (68, 22, 10)`、`DESCENT_IK_SAMPLES = 60`、`IK_POS_TOL_M = 1e-3`、`IK_ROT_TOL_DEG = 0.5`。
- 选择规则（预先注册，已在扫描后固定）：在 5 个 standoff × 6 个腿切分共 30 个组合中（0 episode 静态扫描），要求计划级预检通过，取**命令率峰值 `command_rate_peak_rad_per_step` 最小**者，并列时取开手球间隙更大者 → `(L=0.05, legs=(68,22,10))`，峰值 0.0532 rad/step，低于 v2 的 0.0643 rad/step。standoff 与腿切分本身不作为待检验变量。
- 计划级预检 `verify_plan_path`：对**每一条命令** (arm, α) 静态重加，按抓握状态分桶（`pre` α=0 球自由 / `closing` α>0 / `carried` lift+hold 视为随掌运动），阈值直接取自冻结常量——`pre`：桌面间隙 ≥ `GATE_TABLE_MIN_M`、手–球间隙 ≥ 0；`closing`：桌面间隙 ≥ `PATH_TABLE_MIN_M`、穿透 ≤ `SUCCESS_MAX_PENETRATION_M`；`carried`：持球底部不低于桌面；任何步：关节余量 ≥ 0。**预检只能拒绝计划，永远不能放宽判据**；未通过的计划在写第一个 episode 之前 raise 并终止运行，不消耗预算。
- 常量位置：上述数值定义在 `mujoco_envs/pickup/teacher.py`，**没有**写进 `left_hand_pickup_cfg.py`。原因：A0 冻结记录包含 cfg 的 SHA256，而 screen 硬门 `frozen_hash_unchanged` 检查该哈希；把只影响计划生成的数值放进 planner 模块，使 cfg 与 A0 v3 冻结字节完全一致（`48cb30909ae615f7…`），教师改动则由 manifest 的 `new_file_hashes.teacher` 记录。
- v2 可复现性：`build_plan(..., teacher_version="pickup-teacher-v2-20261130", enforce_preflight=False)` 重建的命令序列与 `20261201-1144_screen-pickup-r2` 记录的 `steps`/`q_env_closed`/`q_arm` **逐元素相等**；plan 字典只多出 `approach`/`timing`/`preflight` 三个报告字段，因此历史 `plan_digest` 不再相等（差异只在元数据，不在命令），由 `tests/test_pickup_teacher.py` 锁定。
- 采样与预算：与 R2a 完全相同的入口集合（`WRAP-T05-C100`）、seed 91001、三个固定球 XY 偏移；**≤3 episodes**，并且脚本必须回读 R2a 的 `metrics.json` 断言 `prior + this <= 6`（§14.6）。不新增候选、不做补跑、不做未预算重跑、不碰 confirm seeds。
- 新增硬门（在原 §7/§13.5 之上，只增加不放松）：`plan_preflight_passed`、`shared_r2_budget_within_6`、`executed_plan_digests_match_frozen`；`episode_budget` 上限按 revision 取（R1/R2 = 6，R2b = 3）。
- 判读分支：
  - **分支 A**：3/3 且硬门全通过 → 冻结 top1 与其完整拾球视频，进入 §8 的 confirm 授权请求（需用户批准）。
  - **分支 B**：出现 `contact` 事件但未 3/3 → 接近几何缺陷已被证实并修复，剩余卡点在握持/摩擦/刚度；报告量化缺口（首次接触步、峰值法向力、滑移、抬升），不得声称成功。
  - **分支 C**：仍全为 `no_contact_event` → 卡点不在接近几何；给出逐阶段量化证据（命令 vs 实现臂滞后、支持间隙 vs `CONTACT_CAPABLE_MAX_GAP_M`）并停止，另立单问题合同。
- 交付物：新 run 目录（`teacher_plan.json` / `episodes.json` / `metrics.json` / `manifest.json` / `run.log` / `report.md`）+ 每 episode 的完整 MP4；成功与否都必须交付“最接近成功”的整回合视频，FAIL 须在画面与报告中显式标注。
- 执行授权：来自用户在当前请求中的明确指令（`修改后，跑方案B，我要看到你在计划的支持下，能够有一个从球桌上把球拿起来的一个仿真完整视频，不然就告诉我卡点到底在哪里` + `抓起来的时候应该是把这个球包着的才是对的`），范围即本小节的 ≤3 episodes + 视频；合同状态仍为 `Draft`，confirm 与任何后续阶段仍需另行批准。

### 14.12 R2b 执行登记与卡点量化（2026-12-01）

运行：`20261201-1221_screen-pickup-r2b`（stage=screen，revision=R2b，teacher `pickup-teacher-v3-20261201`，approach_mode=`cartesian_descent`，seed 91001，1 候选 × 3 初始化 = **3 episodes**，`gpu_hours=0`，wall 15.9 s）。
预算：回读 `20261201-1144_screen-pickup-r2` 的 `metrics.json` 得 prior=3，`3 + 3 = 6`，`shared_r2_budget_within_6 = true` ⇒ **§14.6 的 6-episode 预算已用尽，本合同不再有任何可用 episode**。
硬门：14/14 通过（含 `frozen_hash_unchanged`、`plan_preflight_passed`、`executed_plan_digests_match_frozen`），`protocol_valid = true`，成功 **0/3**，`three_of_three = []`，`top1 = null`。
命中 **分支 B**：screen-01 出现 `contact` 事件（step 138）且球底抬升超过 `SUCCESS_LIFT_HEIGHT_M`，但未 3/3 ⇒ 接近几何缺陷已被证实并修复，卡点移到握持/摩擦/刚度与桌面间隙环节。

**v3 相对 v2 的实际改变（同一候选、同一初始化，逐条对比记录）**

| 指标 | R2a（v2，step 35 附近） | R2b（v3，screen-01） |
| --- | --- | --- |
| `first_contact` 三指 | 全部 `None` | thumb 133 / index 119 / middle 139 |
| 支持接触样本 | 0 | thumb 19、opposing 11、对向同时 3 |
| 峰值法向力 N | 0.0 / 0.0 / 0.0 | 0.490 / 0.154 / 0.250 |
| 球底最大抬升 | 0.000 m | 0.0847 m（step 188，`height>=50 mm` 连续 28 样本 = 0.56 s） |
| 球 XY 位移 | 0.3429 m | 0.1925 m |

**剩余卡点（全部由已记录数据复算，0 episode）**

1. **桌面间隙被吃掉 ⇒ 致命 `forbidden_contact`**：三条 episode 各有 13/13/14 个控制步触发禁止接触，全部落在闭合与挤压窗口（t=2.24–2.98 s，step 112–149），最深禁止穿透仅 0.6 mm（均值 0.1 mm）。冻结 wrap 位姿本身给桌面间隙留的余量极小：计划级预检实测 `closing` 桶最小桌面间隙 **3.23 mm**（门槛 `PATH_TABLE_MIN_M = 2 mm`，余量 1.2 mm），`pre` 桶 11.0 mm；用记录中的**实现臂位形 + 命令指位**逐步复算，最小间隙 3.4 mm（`L_thumb_dip_link`，step 118），全程未低于 0。球与左臂 link 的最小距离 ≥109 mm，故 `ball_vs_robot_except_left_hand` 规则被排除；左手 geom 两两自碰在命令位形下不成立。因此触发的是 **robot-vs-table（手指/DIP 掠过桌面）** 类事件，其量级（≈3.4 mm）与执行偏差同量级：同一时刻记录的 `ball_hand_penetration_m` 为 0.2 mm，而命令指位形给出的拇指穿透为 5.0 mm，说明**实现指位形与命令指位形相差数毫米**，而记录未保存实现指关节，禁止对的精确身份无法仅凭记录钉死（属未测）。
2. **抬升不是握持**：screen-01 中“球在冻结 25 mm 区域内”与“拇指+对向指同时接触”两个条件**从未同时成立**（`inreg & support = 0` 样本）；峰值抬升步（188）球心距冻结锚点 34.6 mm、支持接触 0；hold 窗口（step 185–235）支持接触 0 样本、最小区域距离 24.5 mm。球是被闭合中的手“弹/甩”起来的自由球（`ball_xy_displacement = 0.1925 m`，落点偏移 (+150.8, −119.6) mm），不是被携带。
3. **闭合幅度已无余量**：冻结 `WRAP-T05-C100` 的 squeeze 位支持间隙为 thumb −0.99 mm、index −0.18 mm、middle +0.02 mm，已顶到 `SUCCESS_MAX_PENETRATION_M = 2 mm` 的边缘；`force_closure.required_mu_ratio = 0.0557`（静态可行），但动态可用法向力只有 0.15–0.49 N，且对向同时接触仅 3 个样本（0.06 s）。在不放宽穿透/力门槛的前提下，教师没有“再捏紧一点”的自由度。
4. **捕获窗口对 XY 偏移呈刀锋状**：+2 mm 偏移即完全失去对向接触（screen-02：支持样本 0、`no_contact_event`、球从未离桌，最大抬升 2.5 mm；screen-03：仅拇指 2 个样本、0.306 N，抬升 3.1 mm）。因此在本合同的 episode 口径下，增加 episode 数量不改变结论。

**结论标签**：`Verified` —— “R2b 0/3、协议有效、预算 6/6 用尽、接近几何缺陷（v2 裸关节扫掠穿球 19.1 mm）已被 v3 修复并使三指接触与 >50 mm 抬升首次出现”。`Inferred` —— “剩余禁止接触为手指掠过桌面”，依据是命令位形 3.4 mm 间隙与 0.6 mm 实测穿透的量级匹配，精确对身份待实现指关节记录才能钉死。`Hypothesis`（未测）—— “提高手指刚度/放慢闭合、或允许受控的桌面反作用接触，可把对向接触时间从 0.06 s 提升到 ≥0.5 s”。

**交付物**：`teacher_plan.json`（SHA256 `f7e49235620952bd…`，先于任何 episode 写入）、`episodes.json`、`metrics.json`、`manifest.json`、`run.log`、`report.md`，以及三条完整回合 MP4（1280×720，25 fps，10.4 s）：`videos/screen-01_WRAP-T05-C100_i0.mp4`（最接近成功，画面标注 FAIL）、`videos/screen-02_WRAP-T05-C100_i1.mp4`、`videos/screen-03_WRAP-T05-C100_i2.mp4`。视频是视图，判据只来自逐控制步记录与 `pickup.criteria`。

**边界不变**：未改任何冻结物理/判据/阈值（cfg 与 A0 v3 冻结字节哈希一致 `48cb30909ae615f7…`）；无焊接/传送/隐藏外力/回合内重置球；held-out seeds 65001–65003 与 confirm seeds 91101–91103 未触碰；无训练/PPO/大规模搜索/云 GPU；旧 drop-serve 产物未改。本合同状态仍为 `Draft`；下一步方向属 §8 用户决定，见 §14.13。



### 14.13 §8 用户决定项（R2b 之后，本合同预算已用尽）

物理事实决定了下一步不是“再多跑几条”能解决的：球半径 20 mm 且静止在桌面，赤道离桌面只有 20 mm，因此“支持指接触点落到赤道及以下”必然要求手指 DIP/tip 进入桌面 5 mm 邻域；而本合同把“任何机器人 geom 接触桌面”定为致命判据。四个条件（下半球包覆、`GATE_TABLE_MIN_M = 5 mm`、禁止桌面接触、`SUCCESS_MAX_PENETRATION_M = 2 mm`）同时成立的空间已经用尽，剩下的只是选哪一条放松。

- **决定 1（执行层，需新合同 + 新 episode 预算）**：只做“手指实现位形 vs 命令位形”的跟踪问题——提高手指 PD 刚度/阻尼，或把 closure 相位在注册超时 `PHASE_TIMEOUTS_S["closure"] = 1.0 s` 内放慢，使实现指位形偏差 < 1 mm。它不放宽任何判据，但属于控制器改动，按 AGENTS.md §4 必须另立单问题合同，且需要 ≥3 个新 episode。
- **决定 2（判据语义，会作废既有结论）**：允许“以桌面为反作用面”的受限接触（例如只允许左手 geom 对桌面的法向力 ≤ X N 且无水平推力），把 `forbidden_contact` 从“任何桌面接触”改为“破坏性桌面接触”。这会改变抓握语义 ⇒ 按 §6 必须把 A0/smoke/R1/R2/R2b 的下游 gate 标为 `Invalidated/Needs revalidation`，并重新冻结。
- **决定 3（任务前置，不动判据）**：把拾球改成两段——先用掌面/手指把球滚到可控位置或滚上桌沿再包覆，改变初始条件而不是放宽门槛；需要新场景设定与新合同。
- **决定 4（收口）**：把 A3 桌面拾球按负结果归档，明确“在该资产手部几何 + 该冻结判据下，从平桌面上包覆拾起 20 mm 球未被证实”，主线回到发球链路。

在用户选定之前：不启动任何新 episode、不改冻结常数、不动控制器、不新增候选族。

### 15 R3 修订（2026-12-01）：三指顶抓角度重搜（GIM3）——只动候选族与记录，判据/物理/阈值不变

本节回应用户在 §14.13 之后的选择（原话：“你的理解没有问题，手指是肯定不能接触到桌面的，所以完全包裹貌似也不太好实现，现在我更加建议的是找好这三个手指得角度，尝试能够稳定的把球抓起来到一定得高度，在这之前我想再向你确认一下这个球的建模是刚体没有问题的” 与 “那先按照你的想法试一下咯”）。授权范围即本节：A0 v4（0 episode）三指角度重搜 + R3 screen ≤6 episodes + 视频；confirm 与任何后续阶段仍需另行批准，合同状态仍为 `Draft`。

**15.1 单一研究问题与可证伪假设**

- 问题：在不接触桌面、不放宽任何冻结门槛的前提下，把三指（thumb/index/middle）的闭合角度重新选到“静态贴住 + 挤压用满合法穿透带”，能否让新候选族在真实闭环里把球稳定抓起到 ≥50 mm 并保持 ≥0.5 s？
- H-R3：若三指静态间隙从冻结的 +1.0/+1.0/+1.0 mm 收紧到 +0.3 mm（全部仍在 `GATE_SUPPORT_MAX_M = 2 mm` 内），冻结的 5% 过冲挤压会把挤压位间隙推到约 −0.4/−1.6/−1.2 mm（全部 ≥ `OVERSHOOT_SUPPORT_MIN_M = −2 mm`），吸收 R1 记录的“命令 −0.9 mm 而实现零接触”的跟踪滞后，使三指接触在 squeeze 窗口内出现并持续。
- 若在干净命令路径（接触窗口非空、窗口桌面间隙 ≥5 mm）下仍无法建立 ≥0.5 s 的三指接触+抬升，则“角度微调”这一自由度被证伪；卡点属于控制器跟踪（§14.13 决定 1）或任务前置（决定 3）。

**15.2 基线与被保持不变的变量**

- 基线：A0 v3 冻结集合（`20261201-1138_A0-pickup-static-r2/frozen_setup.json`）及其 11 个冻结文件 SHA256；GIM-T30-C100/GIM-T40-C100 的 R1 0/6、R2a/R2b 的 0/3 仍是历史证据。
- 不变：全部物理（资产、摩擦、恢复系数、PD、力限）、全部判据与阈值（`GATE_*`/`PATH_*`/`OVERSHOOT_*`/`CONTACT_CAPABLE_MAX_GAP_M`/`SUCCESS_*`/`IN_HAND_*`）、teacher v3 的接近几何（`cartesian_descent`，100 步 approach）、开发 seed 91001 与三个固定球 XY 偏移。
- 冻结文件字节不变：cfg（`48cb30909ae615f7…`）、grasp_candidates.py、criteria.py、left_hand_pickup.py、audit.py、a0_freeze.py 与全部场景/资产文件继续满足 A0 v3 记录的 11 个哈希（A0 v4 逐一复核）。

**15.3 干预 1：GIM3 候选族（0 episode 静态重搜）**

- 手臂冻结在 `GIM-T30-C100` 的 `q_arm`（不重解 17-DOF）；球心到掌心锚点关系不变 ⇒ `IN_HAND_CENTER_M`/`IN_HAND_RADIUS_M` 语义不变。
- 只解 6 个支持关节 `cfg.SUPPORT_ACTIVE_IDX`；三指间隙目标统一 `R3_STATIC_GAP_TARGET_M = 3e-4` m；拇指 roll 以权重 200 软钉在冻结值；拇指/食指额外对齐仰角目标 `h = (r + gap)·sin(elev)`；中指只跟间隙（其仰角结构上限 ~22.4°，不作仰角目标）。
- 仰角对网格 `R3_ELEVATION_GRID_DEG = ((30,30),(35,30),(40,30),(30,35),(35,35))`（拇指, 食指）；候选 id `GIM3-E{elev_t}x{elev_i}-C100`，`closure_fraction = 1.0`。
- 求解器以冻结门的罚函数形式工作（支持间隙/桌面间隙/中指–食指自间隙/关节余量/拇指 roll 钉扎），但**罚函数只是求解引导**；admissible 与否只由冻结的 `static_gates` 与 `closure_path`（含过冲样点）独立复核。
- 常量与代码位置：新模块 `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/gim3.py`（**非冻结**，原因同 §14.11：不触碰既有冻结字节）；其 SHA256 记入 A0 v4 `frozen_setup.json` 的 `r3_candidate_parameterization.solver_module` 与 run manifest 的 `new_file_hashes.gim3`。
- 设计动机（可复核、不参与判据）：§14.13 的几何分析 + 一次 0-episode 只读静态探针（同一网格与目标值）确认目标值落在合法带内；探针不产生 episode、不改任何门槛，只用于把“选目标值”变成可复核事实。

**15.4 干预 2（纯记录）：实现指关节**

- teacher 记录新增 `hand_q_achieved (10,)` 与 `hand_mimic_q_achieved (6,)`（`RECORD_KEYS` 13 → 15），取自 `LeftHandPickupEnv.get_full_state()` 已有的 `hand_q`/`hand_mimic_q`。
- `criteria.REQUIRED_KEYS` 与 `evaluate_episode` 不变（`_as_record` 只强制必需键子集，额外键被忽略）⇒ 判据语义零变化；新记录仅用于事后回答“实现指位形 vs 命令指位形差多少”（§14.12 的未测项）。

**15.5 干预 3（预检扩展，只能拒绝）：接触窗口**

- `verify_plan_path` 增加窗口规则：窗口 = closing 相位中三指间隙全部 ∈ [−`SUCCESS_MAX_PENETRATION_M`, +`CONTACT_CAPABLE_MAX_GAP_M`] 的命令步；要求 (a) 窗口非空，(b) 窗口内每一步 `table_clearance ≥ GATE_TABLE_MIN_M`。违反即在第一个 episode 前 raise，不消耗预算。
- 动机：R1 的接触只出现在单样本（命令在时间上是否真的闭到球从未被检查）；R2b 的桌面擦碰在命令几何上不可见——同日执行前实测：wrap 计划的窗口桌面间隙 6.85 mm（最差 3.2 mm 的步在窗口之外），其缺陷是执行跟踪误差，由 §15.4 的实现指关节记录度量。因此本规则不承诺拦截该缺陷；它只保证“命令确实闭到球且窗口内保留冻结桌面余量”，不新增任何物理自由度。
- 适用范围（同日、执行前登记）：该规则只对 `contact_capable = true` 的候选（拟接触目标）生效；C50/C75 等故意欠闭合的负对照与 C0 开手对照不受约束（`build_plan` 把候选的 `contact_capable` 写入计划的 `contact_target`）。此澄清只缩小适用面，不放宽任何门槛。

**15.6 A0 v4（0 episode）冻结**

- `run_a0.py --revision R3`：用**未改动**的 GIM/WRAP 求解代码重算全表（确定性），构建 GIM3 表与选择；additivity 回归对 A0 v2 run（`20261130-2158_A0-pickup-static-r1`）与 A0 v3 run（`20261201-1138_A0-pickup-static-r2`）：GIM 表与 WRAP 表逐字段一致，不一致即协议错误并停止。
- 选择规则（预注册，扫描后固定）：admissible = 冻结静态门全过 + 冻结路径/过冲门全过 + 窗口非空且窗口桌面间隙 ≥5 mm；排序 = 三指最大静态间隙升序（更深优先）→ 窗口桌面间隙降序 → `required_mu_ratio` 升序 → id；取前 2 行且仰角对各不相同；不足 2 行时如实报告并缩减 screen（同时说明原因），不补候选。

**15.7 预算与采样**

- ≤6 research episodes = 2 candidates × 3 固定开发初始化（seed 91001；球 XY 偏移 (0,0)、(2,0)、(0,2) mm），teacher v3；这是 §15 的新预算，与 §14.6 已用尽的 6/6 预算无关（GIM3 候选族从未被采样）。
- 不新增种子、不补跑、不做未预算重跑、不触 confirm seeds 91101–91103 与 held-out seeds 65001–65003。
- 每 episode 一条完整 MP4（1280×720，25 fps）；视频只是视图，判据只来自逐控制步记录与 `pickup.criteria`。

**15.8 硬门（只增不减）**

除既有协议门（`frozen_hash_unchanged`、audits、`records_complete`、`protocol_valid`）外：

- `r3_population_frozen`：screen 的 population 与 A0 v4 的 `r3_candidate_parameterization.screen_population.ids` 完全一致；
- `plan_preflight_passed`：含 15.5 的窗口规则；
- `executed_plan_digests_match_frozen`：执行的每个命令序列哈希等于 `teacher_plan.json` 冻结值；
- `episode_budget_r3_within_6`；
- `records_complete` 覆盖 15 个记录键（含两个实现指关节键）。

**15.9 判读分支**

- **分支 A**：3/3 成功且硬门全通过 → 冻结 top1，报告 `Supported`（screen 口径），交付拾球视频；进入 confirm 需用户另行批准（§8），seeds 91101–91103。
- **分支 B**：出现 `contact` 且某 episode 抬升 ≥50 mm 但未 3/3（或 hold <0.5 s）→ 角度微调买到接触但买不到稳定握持；用新增的实现指关节记录量化“实现−命令”滞后、峰值法向力、滑移、窗口时长，明确卡点归属（跟踪 vs 摩擦/刚度），不得声称成功；下一步按 §14.13 决定 1（需新合同）。
- **分支 C**：仍无任何 `contact` 事件 → “三指角度”自由度在冻结门槛下被证伪（含窗口预检通过的干净命令路径）；给出逐阶段量化证据后停止，角度路线收口，另立决定 1/3 的单问题合同。

**15.10 交付物与边界**

- A0 v4 run 目录（frozen_setup/static_results/metrics/episodes/manifest/run.log/report.md）；R3 screen run 目录（`teacher_plan.json` 先于任何 episode 写入并记 SHA256、episodes.json、metrics.json、manifest.json、run.log、report.md、每 episode MP4）。
- 边界：无焊接/传送/隐藏外力/回合内重置球；无训练/PPO/大规模搜索/云 GPU；旧 drop-serve 资产与产物、A0 v2/v3、smoke、R1、R2a、R2b 的历史产物不删除、不改写。

**15.11 与 §6 结论失效规则的关系**

- R3 不改变物理/判据/阈值，且 11 个冻结文件字节不变（A0 v4 逐一复核）⇒ 旧结论不需要 `Invalidated`；新增的只是候选族与记录。若 additivity 回归出现任何字段差异，A0 v4 立即按协议错误停止，本节失效并另立修订。

**15.12 A0 v4 执行记录（2026-12-01，0 研究 episode）**

- 有效运行：`artifacts/left_hand_pickup/20261201-1609_A0-pickup-static-r3/`（`--revision R3`，`--compare-run 20261130-2158_A0-pickup-static-r1`，`--compare-run-wrap 20261201-1138_A0-pickup-static-r2`；wall 403.7 s；`overall_pass=true`，17/17 检查通过，`counts.r3_rows=5`、`r3_admissible=5`、`r3_screen_population=2`）。
- 11 个冻结文件 SHA256 与 A0 v3 逐一相同（`frozen_hashes_equal_a0_v3=true`；cfg 仍为 `48cb30909ae615f7…`）；wrap 加性回归 4/4、v2 回归 5/5 通过；`gim3.py`、`run_a0.py`、`run_screen.py` 的新哈希记入 manifest。
- GIM3 网格 5 行全部 admissible（冻结 static/path 门 + teacher v3 preflight + §15.5 窗口规则）：静态支撑间隙 0.174–0.425 mm（band [0, 2] mm），5 % squeeze 后 −0.362…−1.662 mm（floor −2 mm），闭手桌面间隙 +23.07 mm，窗口 21 步、窗口内桌面最小间隙 +22.71 mm（≥ 5 mm 门）。预注册排序：`E40x30`（最差静态间隙 0.292 mm）> `E35x30`（0.333 mm）> `E35x35` > `E30x30` > `E30x35`；screen population = `['GIM3-E40x30-C100', 'GIM3-E35x30-C100']`；`verify_r3_selection` 14/14 通过。
- 协议偏差记录（均为**非冻结校验器的实现 bug**，不触碰物理/判据/阈值，0 episode）：
  1. 首次尝试 `20261201-1554_A0-pickup-static-r3` 在 wrap 加性回归处 `TypeError` 停止（比较器把 A0 v3 存档 `wrap_screen_population.ids` 中的字符串当候选字典索引）；未写任何冻结文件。修复：按存档结构改读 `ids` 列表，并补 `tests/test_pickup_gim3.py::test_wrap_additivity_compares_recorded_id_shape`。
  2. 第二次尝试 `20261201-1601_A0-pickup-static-r3` 在 R3 选择校验处按 §15.6 协议错误停止（`population_ids_match_candidates` 把“候选表序”与“排名序”按顺序比较）；未写任何冻结文件。修复：该检查改为集合存在性语义（顺序由 `ranking_reproduced` / `population_rule_reproduced` 两个检查单独证成），重跑通过。
  3. 两次中止的运行目录保留作证据（只含 run.log），不删除、不改写。
- 预检窗口与早期临时探针的差异说明：探针按“闭合姿态（无 overshoot）”估算窗口（(30x30) 行 12 步），而 §15.5 的权威窗口以 teacher 实际命令序列（含 5 % squeeze）计，为 21 步；两者 band 定义相同，仅“被测命令”不同，判据以 §15.5 实现为准。
- 下一步：R3 screen（§15.7 预算 ≤6 episodes）在本记录之后启动；执行记录另立 §15.13。

**15.13 R3 screen 执行记录（2026-12-01，6/6 §15.7 预算）**

- 有效运行：`artifacts/left_hand_pickup/20261201-1621_screen-pickup-r3/`（`--revision R3`，seed 91001，population `['GIM3-E40x30-C100', 'GIM3-E35x30-C100']` × 3 固定初始化，teacher v3；wall 28.9 s；`research_episodes=6`=`episode_budget`；17/17 硬门通过；`teacher_plan.json` SHA256 `3865ea26ebf0e6ba…`；solver `gim3.py` SHA256 `95b335dcb77810c0…`）。
- 结果：**0/6 成功**。全部 episode `hold_too_short, no_separation_event`；max lift 0.0000–0.0005 m，max hold 0.000 s；三指接触全部出现（screen-05 index 未接触，thumb/middle 峰值仅 0.78/0.52 N，被单侧擦出），其余 5 条峰值法向力 thumb 7.4–8.7 N / index 6.6–7.2 N / middle 2.6–8.7 N（球 2.7 g）；球最终 XY 位移 0.328–0.448 m。判读：命中 §15.9 **分支 B**（接触出现、hold < 0.5 s），不声称成功，不进入 confirm。
- §15.9 要求的量化（§15.4 实现指关节记录 + 执行后 0-episode 确定性复算）：
  - 实现−命令滞后：闭合段支撑关节 `max|ach−cmd|` 0.005–0.051 rad（典型 ≤0.015 rad）；接触时刻（第 117 控制步末）≤0.005 rad；mimic（equality）关节对 k·source 的偏差闭合段瞬态最大 0.033 rad、接触时刻 ≤1.2 mrad。⇒ 跟踪不是卡点。
  - 峰值法向力：如上；对 2.7 g 球为冲量级（加速度量级 10^3 m/s²），是"击打"而非"包裹"。
  - 滑移：无 hold 窗口 ⇒ `criteria` 的 slip 指标未定义；替代量：球在首次被击动的 1 个控制步内位移 0.4 mm（记录峰值球速 0.29 m/s），最终被击出 0.33–0.45 m。
  - 窗口时长：注册 §15.5 窗口 = 命令步 124–144（21 步，α_cmd 0.90→1.0，位于五阶闭合收敛段，闭合速度≈0）；物理上球在命令步 118 内（α_cmd≈0.65，五阶速度≈峰值的 92%；复算子步 118.68 首次接触 3.285 N）即被击动 ⇒ 有效窗口 = 0。
- 卡点归属（0-episode 复算的确定性重放）：**不是跟踪、不是手指摩擦/刚度、不是 mimic 软约束**。决定性证据：冻结运动学模型 `PickupKinematics`（以及全部冻结 gate 与 §15.5 窗口）假设腰关节 `waist_yaw/roll/pitch = 0`；实际 env 中 `waist_pitch` 在手臂负载下持续偏转 +0.0130…+0.0165 rad（约 0.75–0.95°），把手端整体压低 ~6.7 mm（手链位移 7.9 mm 中 z 分量 −6.7 mm）。把 env 实际腰关节 qpos 代入 kin 后：第 117 步 index dip 精确间隙由 +6.712 mm 变为 +0.031 mm，与 env 的 +0.034 mm 相差 0.003 mm（步 33–117 全采样段 ≤0.07 mm）。即物理接触比冻结模型预测**早开 ~6–7 个命令步**，三指以 ~135 mm/s 相对速度撞击球而非静息包裹，球从开放侧被击出。第 118 步首次接触为 index dip 垫（3.285 N），随后 forces 升至 7–9 N，球开始逃逸。
- 协议偏差：首次启动 `20261201-1620_screen-pickup-r3` 在 [2] 段日志处 `TypeError` 中止（窗口 `gap_min_m/gap_max_m` 为逐指字典，被当作标量乘 1000）；未产生任何 episode，未写 teacher_plan 之外的冻结产物；目录保留（run.log + videos/）。修复后 `20261201-1621` 通过。两目录均不删除、不改写。
- 结论标签与边界：screen 口径下 R3 角度重搜为负结果（`Verified`：协议有效、6/6 预算、17/17 门）；"躯干柔度导致 §15.5 窗口早期错位"为 `Supported`（确定性复算证据，单一实现）。冻结物理/判据/阈值与 17 自由度位形模型均未改动；腰柔度是 plant 属性而非 gate 属性。
- 下一步（分支 B，需用户决定）：若要继续，须新单问题合同。候选方向：(1) 把 waist 3 DOF 纳入运动学/gate 模型，在投影后的手位姿上重算 §15.5 窗口并重搜角度；(2) 在命令层用实测 q17+腰反馈补偿窗口时序（不隐藏外力、不改物理）。不得在本次结果上直接调阈值或进入 confirm。
- `PROJECT_STATUS.md`：验收通过后更新为非通过结论（R3 screen 0/6、分支 B、卡点归属），不写任何通过结论。
- 验收（2026-12-01）：`gim3.py`/`run_screen.py`/`teacher.py`/`render.py`/`run_a0.py`/cfg 的 SHA256 与 manifest 逐一相同（无执行后源码漂移）；`tests/` 全套 57/57 通过（`test_pickup_teacher.py` 的 WRAP 用例改为显式选择含 `wrap_candidates` 的最新冻结表——A0 v4 按设计只存 GIM 表与 `r3_candidates`，GIM 表跨 v2/v3/v4 已由加性回归证明逐字段一致）。manifest 中 `contract` 一项的 SHA256 为执行时版本，与运行后文件哈希的差异仅来自本节追加。

## §16 修订 R4：慢速笼合教师 v4（2026-12-01 预注册）

**16.1 研究问题与假设**

- 问题：在 GIM3（三指顶抓深挤）候选与全部冻结门槛不变的前提下，把教师闭合曲线改为"快速闭到模型余量 → 静置 → 慢速蠕合"，能否让 2.7 g 球在接触时相对速度足够低，从而被三指夹持住并随臂抬起 ≥50 mm、持稳 ≥0.5 s？
- 假设 H-R4：R3 的 0/6 由"接触发生在五阶闭合快速段（~135 mm/s）+ 2.7 g 自由球"造成（§15.13，`Supported`）；把物理接触挪到 ≤15 mm/s 的蠕合段即可恢复冻结 gate 所断言的可夹持性，而无需改动物理/判据/阈值/候选。
- 可证伪：若 v4 下 6 条 episode 仍无任何抬升或持稳（或仍以高速把球击出），则"接触时序是唯一卡点"被证伪，转入分支 B/C 的再归属。

**16.2 基线、干预与保持不变**

- 基线（对照，已执行，不重跑）：R3 screen `20261201-1621_screen-pickup-r3`（teacher v3，0/6，分支 B，§15.9）。
- 干预（单一变量）：教师计划曲线 v4（`pickup-teacher-v4-20261201`），仅改闭合/挤压段的时间参数化；接近段（68 关节 + 22 笛卡尔 + 10 静置）与 v3 逐位相同。
- 保持不变：全部 11 个冻结文件（物理、判据、阈值）、A0 v4 冻结候选表与 population `['GIM3-E40x30-C100', 'GIM3-E35x30-C100']`、`PickupKinematics`/全部 gate、§15.5 窗口规则、教师 v2/v3（历史可复现性）、判定分母与判据实现。

**16.3 v4 规格（数字预注册，扫描/执行前固定）**

- 计时（控制步）：approach 100（沿用 v3 三段 68+22+10）、closure 45（= 30 步五阶 α: 0→α_pre + 15 步静置 α=α_pre）、squeeze 45（线性 α: α_pre→c，恒速率）、lift 40、hold 50；总计 280 步 = 5.6 s ≤ 8.0 s episode。
- α_pre（逐候选确定性计算，二分 40 次）：最大 α ≤ c/1.05 使三指模型支撑间隙的最小值 ≥ `R4_PRECLOSE_GAP_M = 9e-3 m`；若 α_end 处已 ≥ 9 mm 则 α_pre=α_end；若 α=0 处 < 9 mm 则 α_pre=0（如实记录，不补）。
- 蠕合速度（预期量级）：α_pre→c 区间对应最小支撑间隙由 +9 mm 走到冻结 squeeze 位（约 −0.4…−1.7 mm），45 步线性 ⇒ 平均 ~0.23 mm/步 ≈ 12 mm/s，比 R3 物理接触点（~2.7 mm/步 ≈ 135 mm/s）低一个量级。
- 物理余量论证（§15.13 实测腰偏转 0.0130–0.0165 rad、index 垫最大贴近 6.68 mm）：9 mm 模型下限 ⇒ 蠕合起点物理最小间隙 ≥ 2.3 mm，球在静置段不被触碰。
- 实现位置：`teacher.py`（非冻结模块，逐 run 记 SHA256）；新增常量 `R4_CLOSURE_STEPS=30`、`R4_DWELL_STEPS=15`、`R4_PRECLOSE_GAP_M=9e-3`、`R4_CREEP_STEPS=45`；v2/v3 路径逐位不变（回归测试锁定）。

**16.4 预算与采样**

- ≤6 research episodes = 2 候选 × 3 固定开发初始化（seed 91001；球 XY 偏移 (0,0)、(2,0)、(0,2) mm），teacher v4。这是 §16 的新预算，与 §14.6（已用尽）和 §15.7（已用尽）无关。
- 不新增种子、不补跑、不做未预算重跑、不触 confirm seeds 91101–91103 与 held-out seeds 65001–65003。

**16.5 硬门（只增不减）**

除既有协议门（`frozen_hash_unchanged`、audits、`records_complete`、`protocol_valid`）外：`r4_population_frozen`（population 与 A0 v4 冻结 ids 一致）、`plan_preflight_passed`（含 §15.5 窗口规则）、`executed_plan_digests_match_frozen`、`episode_budget_r4_within_6`。

**16.6 判读分支**

- **分支 A**：3/3 成功且硬门全通过 → 冻结 top1，报告 `Supported`（screen 口径），交付拾球视频；confirm 需用户另行批准。
- **分支 B**：出现 contact 且（抬升 ≥50 mm 但未 3/3，或 hold <0.5 s）→ 用实现指关节记录量化接触时相对速度、峰值法向力、滑移、窗口时长，区分"接触时序已修复但夹持/摩擦不足" vs "其余卡点"，不得声称成功。
- **分支 C**：仍无任何抬升或持稳（球仍被击出/推走）→ "接触时序是唯一卡点"证伪；按 §14.13 决定 1 另立单问题合同。

**16.7 与冻结项/失效规则的关系**

- 本修订不改物理/判据/阈值，不重冻结候选表（A0 v4 继续有效）；旧 run 全部保留。若 v2/v3 回归出现任何字段差异，立即按协议错误停止。

**16.8 R4 screen 执行记录（2026-12-01，6/6 §16.4 预算）**

- 有效运行：`artifacts/left_hand_pickup/20261201-1703_screen-pickup-r4/`（`--revision R4`，seed 91001，population `['GIM3-E40x30-C100', 'GIM3-E35x30-C100']` × 3 固定初始化，teacher v4；开始/结束 09:03:15Z / 09:03:48Z，wall 32.7 s；`research_episodes=6`=`episode_budget`；19/19 硬门通过；`protocol_valid=true`；`teacher_plan.json` SHA256 `e31a547daa2d514c34f76db6149f95930b539785ccbd2ad4aae0b3b549aea1d8`；计划摘要 E40=`5fcc9816e3817418…`、E35=`20ce5539a79cca11…`；`teacher.py` SHA256 `18c62f74f61d4ea2…`）。
- 结果：**0/6 成功**，命中 §16.6 **分支 C**。max lift 0.005–0.088 mm（≤0.1 mm），max hold 0.000 s；球最大 XY 位移 0.24–0.63 m（2/6 推落球桌）；3/6 episode 出现仅拇指的瞬态接触（0.10–0.17 N），食指/中指从未出现在逐控制步末端接触标记中；逐条 lift：0.049/0.058/0.055/0.012/0.005/0.088 mm。
- §16.3 的实现核对：α_pre 二分收敛（E40 0.6385、E35 0.6706），静置段模型最小支撑间隙 = 9.000 mm（±2e-5），蠕合段平均 0.23 mm/步、≤0.44 mm/步（≤12 mm/s 量级）；预检（含 §15.5 窗口）对两候选均通过，窗口自命令步 145 起非空。计划形状与 §16.3 预注册一致。
- 0-episode 确定性复算（亚步回放 + 解析间隙，见 run 报告 §11）：
  - 首次真实接触（偏移 (0,0)）：E40 index 151 → thumb 156 → middle 160；E35 index 147 → thumb 152（middle 蠕合段内未接触）。(+2,0) 偏移下 E35 index 在命令步 125 / 亚步 9（五阶闭合段内，球仍在标称位）即触球，thumb 134 时球已以 0.14 m/s 离开。慢速蠕合确实把接触搬进低速段（设计目标达成），但**到达顺序仍是食指/中指先、拇指后**。
  - dwell 步 144 三族支持间隙（T/I/M，mm）：命令几何 [+9.000, +12.6…+14.1, +12.1…+13.7]；实际 q17、腰=0 [+11.7, +7.0…+8.5, +7.2…+8.8]；实际 q17+实际腰 [+14.3…+14.4, +0.8…+2.3, +2.4…+3.9]。同期 `waist_pitch` +0.01566 rad、roll +0.00052 rad。
  - 偏移分解（两候选一致）：臂伺服稳态 ≈ [+2.8, −5.6, −4.9] mm；腰 pitch 柔度追加 ≈ [+2.6, −6.2, −4.9] mm；总偏移 ≈ [+5.4, −11.8, −9.7] mm。**命令几何里拇指最近（9.0 mm）、物理几何里拇指最远（≈14.3 mm）而食指/中指已贴球（0.8–3.9 mm）**——到达顺序被静态位姿偏移反转，三指以单边按压（约 19 mN 即可滑动 2.7 g 球）把球推出，拇指墙闭合前球已逃逸。
  - 判读：§16.6 分支 C 成立，“接触时序是唯一卡点”被证伪；速度/时序进一步放慢不能修复到达顺序。卡点归属：**命令层位姿与物理到达位姿之间的静态不对称偏移**（主体为可测、可补偿的确定性项）。
- 测量注意事项：`mj_geomDistance` 在 distmax>0 时对 mesh 指垫的负值不可靠（同一状态：1.0→−1.95 mm、0.01→−0.02 mm、0.0→+0.000；正值截断于 distmax）；本记录一律用真实接触事件（`d.ncon`）与解析最近顶点距。静态工具注意：`PickupKinematics.apply()` 只写 17 个臂/手关节，不重置腰 qpos；诊断脚本曾因此致后续 `build_plan` 带腰预检失败，runner 从不写腰、本次全部计划均在腰=0 下认证（`preclose` 数值复算逐一相同）。该文件属于 A0 冻结范围，未修改，仅记录用法。
- 协议偏差（仅报告层）：首次运行在 6/6 episode 与全部产物落盘后于 `build_report` 因缺少 `teacher` 局部导入（NameError）中断；修复仅涉及报告层（局部导入、R4 分支 C 标签、§10 分支 C 文案），`teacher.py` 与运行记录逐字节相同，采样代码路径与计划摘要未变。`report.md` 由同一 `build_report` 从原始产物确定性再生成两次（第二次含分支 C 修正），未重跑任何 episode；`run_screen.py` 的 manifest 后哈希漂移仅来自上述报告层修复，已声明。

**16.9 验收（2026-12-01）**

- 源码状态：`teacher.py` SHA256 `18c62f74f61d4ea2…` 与 manifest 记录一致；`run_screen.py` 在运行后仅有报告层修改（`build_report` 的 `teacher` 局部导入、R4 分支 C 标签、§10 分支 C 文案），采样路径、硬门与计划摘要未变，漂移已在 16.8 与 run 报告 §11.6 声明；`gim3.py`/`render.py`/`run_a0.py`/cfg 与 manifest 逐一相同。
- 测试：全仓 `pytest tests/ -q` **342 passed + 7 subtests passed**（含 v4 计划形状/蠕合剖面/预检测试与 v2/v3 逐位回归锁定）。
- 判读与记录：R4 screen 0/6、命中 §16.6 分支 C；`report.md` 由原始产物确定性再生成，`PROJECT_STATUS.md` 已按负结果更新（未写任何通过结论）。**验收通过（负结果）**。

## §17 轮次结束（2026-12-02，用户决定）

- 用户原话：“先结束本轮，然后起草下一步计划”。据此本轮 pickup 检查在 R4 之后正式收口。
- 决定：不进入 confirm（seeds 91101–91103 保持未触碰）、不在本合同下追加任何 screen/episode、不执行 R5 类实验；§14.6 预算 12/12、§15 预算 6/6、§16 预算 6/6 不再延长。旧产物全部保留，不删除、不改写。
- 收口口径：smoke 0/10（独立授权）与 screen 累计 0/24（R1 0/6 + R2a 0/3 + R2b 0/3 + R3 0/6 + R4 0/6），全部 `protocol_valid=true`；结论标签 `Verified`（负结果），机制归因与卡点见 §14.12 / §15.13 / §16.8；无任何通过结论。
- 本轮未测、转入新草案的唯一机制：命令层静态位姿补偿（§16.8 的静态不对称偏移归属，§14.13 决定 1 的单问题合同）。新合同草案 `docs/research_agent/contracts/EXP-20261202-PICKUP-002-static-pose-compensation.md`（Draft，未批准、未执行）。
- 本合同状态置为 `Complete`（负结果收口）；后续轮次一律另立合同，不得在本合同上追加预算或改阈值。
