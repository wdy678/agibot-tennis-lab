# A3 左手桌面拾球：Stage A 盘点、映射与首轮设置

```yaml
document_id: STAGE-A-20261130-A3-PICKUP
handoff: docs/research_agent/A3_PICKUP_AGENT_HANDOFF.md
contract: docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md
contract_status: Draft
stage: A（盘点，0 研究 episode）
updated: 2026-11-30
timezone: Asia/Shanghai
workspace: /data/wdy/Projects/agibot_tennis_lab
git_available: false
current_execution: 仅静态核查与文档；未实现环境、未采样、未训练
```

## 0. 结论先行

1. **Stage A 已完成**：本地 A3/OmniHand 资产、MuJoCo 接口、运行环境、上游版本与许可证均已核查；没有实现 pickup 环境、没有运行研究 episode、没有训练、没有 GPU 作业。合同仍为 `Draft`，尚无执行授权记录。
2. 现有 `DropServeEnv` 在本地环境可正常构造（1.91 s，7 维动作、50 维观测、162 控制步上限），说明 MuJoCo 3.1.6 + torch 2.7.0 的 CPU 链路可用；这只证明旧环境能加载，不是拾球结果。
3. 左臂/左手映射已逐项核对：左臂 7 关节（qpos 12–18，dof 11–17，actuator 5–11），左手 10 主动+6 mimic（qpos 19–34，actuator 31–40），mimic 耦合 6 条；球是自由体，`toss_ball` qpos 54–60 / dof 53–58。
4. 桌面几何：桌面顶面 `z=0.76 m`，近边 `x=0.60 m`，球桌中心 `x=1.97 m`，网在 `x=1.97 m`；标称球位建议 `(0.68, 0.15, 0.78)`，即近边内 8 cm、左半台、距网约 1.29 m。该位置尚未冻结。
5. 探索性静态探测：固定骨盆站位于 `x=0.30 m` 时，左臂可将张开手的指尖放到球周围；指尖碰撞网格距桌面最低 `+8.3 mm`、距球面最近 `+9.7 mm`，7 关节最小限位余量 `0.352 rad`。该结果只是 **pregrasp（预抓）可达性种子**，不是抓握解。
6. **未证明可抓**：该种子的拇指指尖距球面约 6.5 cm、拇指-食指指尖间距 16.9 cm；没有验证对向闭合、拇指可达、闭指推走球、动态跟踪误差或持稳。合同假设仍为 `Hypothesis`；A0 必须用带掌向/对向约束的 IK 与闭合轨迹检查，失败即命中合同分支 A。
7. **双球问题必须处理**：场景同时含 `toss_ball`（摩擦 0.7）和桌面资产自带 `pingpong_ball`（摩擦 0.25）。首轮建议使用 `toss_ball` 作为拾取球，把桌面球在 keyframe 中停放到远处；A0 冻结并在 `frozen_setup.json` 登记。另一种方案（用桌面球本身）会改变摩擦，不建议。
8. **上游不可直接运行**：SuperMimic 需要 Python `>=3.13,<3.14` + `mjlab`，本地只有 Python 3.11.16，无 mjlab/Python 3.13/uv；本地也没有 SuperMimic/SONIC checkout。训练骨干接入属于 Stage D，须另行批准环境。详细复用表见 [upstream_reuse.md](upstream_reuse.md)。
9. 首轮预算沿用合同：最多 136 episodes（smoke ≤10 + screen ≤36 + confirm 90）、4 h 墙钟、0 GPU；A0 为 0 研究 episode。所有数值在 A0 产出 `frozen_setup.json` 前都不算冻结。

## 1. 核查环境与原始证据

### 1.1 运行环境（2026-11-30）

| 项目 | 实测值 | 备注 |
|---|---|---|
| Python | 3.11.16 | `/home/wdy/miniconda3/envs/env_isaaclab/bin/python` |
| MuJoCo | 3.1.6 | CPU 物理 |
| torch | 2.7.0+cu128 | 仅说明可用；`device=cuda` 不改变 `mj_step` 的 CPU 物理 |
| numpy / scipy | 1.26.0 / 1.15.3 | 静态 IK 探测使用 scipy |
| GPU | RTX 5070 Laptop, 8151 MiB, driver 580.178.04 | 首轮 0 GPU-hours |
| `/data` 可用空间 | 752 GiB | 足够小规模 run |
| mjlab / Python 3.13 / uv | 均未安装 | SuperMimic 不能直接运行 |
| 本地 SuperMimic / SONIC checkout | 未发现 | 不能声称已集成 |
| Git working tree | 无 | manifest 必须写 `git_available=false` + SHA256 |

### 1.2 关键文件 SHA256（2026-11-30）

```text
4bedbedaed21d5528b05d3672e360862acd4aedeb641160500e60a4ac5340282  deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_body.xml
580d6cb4b4626a2d4bcda6e00f676050e78ba3159673daf9e99e49ed2c1a23e3  deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml
9bee340d42eedec6dfebce8d51957c9e0f0e37b2221dd604ae0c34ce46c1e099  deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml
7f32c4390802cc204cfb1fcf69c3d9e39c15d7b52ac1f4496a24cfb457474d33  deploy/src/models/bin/cfg/model/pingpong_table.xml
5652917653682ef0ad04b54022977bf9893253372ae4d024e356cba30bdd4018  source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py
3b23735b679735a45080a2aeac0574ecbc8a245936717b143a4f2b362b454e47  source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py
93b5261a7b309d8cff59e08843edd3dc75de626557cf22c9a33be7d65d833d60  source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py
9355fc4246887df065417098fc9e1a25c582095e196b1fa0ef6b9093ebdc34ca  source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py
b2896538a43fc72c570aa5dc729819058b2fc53d555aa02f852c884cd1327526  docs/research_agent/A3_PICKUP_AGENT_HANDOFF.md
48bfbc12f4140d0669c0e8e631c6af311b1ddbfcb5f9fe77602f8c80d8720ea8  docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md
```

### 1.3 编译后模型事实

独立加载 `a3_omnihand_drop_serve_physical_grasp_scene.xml` 得到：

```text
nq=68  nv=65  nu=41  nbody=69  ngeom=144  neq=7  timestep=0.00025 s
自由关节：pelvis_free_joint(qpos 0)、toss_ball_free(qpos 54, dof 53)、pingpong_ball_free(qpos 61, dof 59)
keyframe "stand"：pelvis (0,0,1.06839,1,0,0,0)
左臂 keyframe：[0.235516, -0.044014, 0.244366, -0.585528, -1.66477, 0.210081, 0.355242]
toss_ball keyframe：(0.275242, 0.264266, 1.20061)，quat (0.0142248, -0.706812, -0.01321, -0.707135)
pingpong_ball keyframe：(2.57, 0, 0.8)，quat (1,0,0,0)
```

注意：qpos/dof 地址依赖场景的 include 顺序；新 pickup scene 必须在运行时用名称解析，不能把上述地址写死。

### 1.4 现有环境构造 smoke（只读）

```text
DropServeEnv constructed OK in 1.91 s
num_actions=7, obs_dim=(50,), num_envs=1, max_episode_length=162
scene=deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_physical_grasp_scene.xml
```

结论标签：`Verified`（仅"旧环境在当前解释器可构造"这一事实）。

## 2. 状态、动作与坐标映射

### 2.1 左臂（7 主动）

| 关节 | qpos | dof | actuator | range (rad) | PD kp/kv |
|---|---|---|---|---|---|
| `left_shoulder_pitch_joint` | 12 | 11 | 5 | [-2.8798, 2.8798] | 1000 / 50 |
| `left_shoulder_roll_joint` | 13 | 12 | 6 | [-0.0873, 2.6180] | 1000 / 50 |
| `left_shoulder_yaw_joint` | 14 | 13 | 7 | [-2.7925, 2.7925] | 800 / 40 |
| `left_elbow_joint` | 15 | 14 | 8 | [-0.9599, 1.7453] | 800 / 40 |
| `left_wrist_roll_joint` | 16 | 15 | 9 | [-2.7925, 2.7925] | 500 / 25 |
| `left_wrist_pitch_joint` | 17 | 16 | 10 | [-1.6232, 1.6232] | 500 / 25 |
| `left_wrist_yaw_joint` | 18 | 17 | 11 | [-1.6232, 1.6232] | 500 / 25 |

执行器为 `position`（MJCF 中 `kp/kv`），力限在关节 XML 的 `actuatorfrcrange`；`FORCE_RANGE` 不是 0，需在 A0 从关节属性读取并写入冻结设置。

### 2.2 左手（10 主动 + 6 mimic 从动）

| 主动关节 | qpos | dof | actuator | range (rad) | 力限 (N·m) |
|---|---|---|---|---|---|
| `L_thumb_roll_joint` | 19 | 18 | 31 | [-1.1214, 0.0297] | 0.784 |
| `L_thumb_abad_joint` | 20 | 19 | 32 | [-0.0454, 1.6423] | 0.588 |
| `L_thumb_mcp_joint` | 21 | 20 | 33 | [-0.8416, 0.0000] | 1.764 |
| `L_index_abad_joint` | 24 | 23 | 34 | [0.0000, 0.1641] | 1.863 |
| `L_index_pip_joint` | 25 | 24 | 35 | [0.0000, 1.4835] | 1.764 |
| `L_middle_pip_joint` | 27 | 26 | 36 | [0.0000, 1.4835] | 1.764 |
| `L_ring_abad_joint` | 29 | 28 | 37 | [-0.1693, 0.0000] | 2.766 |
| `L_ring_pip_joint` | 30 | 29 | 38 | [0.0000, 1.4835] | 1.764 |
| `L_pinky_abad_joint` | 32 | 31 | 39 | [-0.1850, 0.0000] | 3.393 |
| `L_pinky_pip_joint` | 33 | 32 | 40 | [0.0000, 1.4835] | 1.764 |

mimic（关节等式约束，非执行器）：

```text
thumb_pip = 1.33 * thumb_mcp;  thumb_dip = 1.30 * thumb_mcp
index_dip = 1.097 * index_pip; middle_dip = 1.097 * middle_pip
ring_dip  = 1.097 * ring_pip;  pinky_dip  = 1.097 * pinky_pip
```

被动关节 qpos/dof：`thumb_pip` 22/21、`thumb_dip` 23/22、`index_dip` 26/25、`middle_dip` 28/27、`ring_dip` 31/30、`pinky_dip` 34/33；范围：拇指 pip/dip `[-1.1345, 0]`，其余 dip `[0, 1.7541]`。A0 必须在闭合命令中同时满足主动与 mimic 目标，不能只写 10 个主动关节后假设从动关节自动到位（它们由等式约束求解）。

### 2.3 球与桌

| 对象 | 自由关节 | qpos | dof | 质量/半径 | 接触参数 |
|---|---|---|---|---|---|
| `toss_ball`（建议拾取球） | `toss_ball_free` | 54–60 | 53–58 | 0.0027 kg / 0.020 m | friction 0.7 0.01 0.0001; solref 0.004 0.07; solimp 0.95 0.99 0.001 |
| `pingpong_ball`（桌面资产自带） | `pingpong_ball_free` | 61–67 | 59–64 | 0.0027 kg / 0.020 m | friction 0.25 0.005 0.0001; solref 0.004 0.07 |
| 桌面 `pp_top` | — | — | — | box `1.37 × 0.7625 × 0.02`，中心 `(1.97,0,0.74)` | friction 0.25 0.005 0.0001; solref 0.004 0.07 |
| 桌腿/横撑/网 | — | — | — | 近腿 `x=0.94, y=±0.5625`；近横撑 `x=0.94, z=0.43`；网 `x=1.97` | frame friction 0.45 0.01 0.0001; solref 0.02 1 |

世界坐标约定：`+X` 指向球桌（机器人面向 +X），`+Y` 为机器人左侧，`+Z` 向上。桌面顶面 `z=0.76`，近边 `x=0.60`，网中心 `x=1.97`，网顶约 `z=0.9125`。

手部 `collision` class：`contype=1, conaffinity=7, condim=3, friction 1.5 0.005 0.0001, solref 0.005 1`。因此球-手接触使用较高摩擦（球侧 0.7 / 手侧 1.5，MuJoCo 取几何组合），球-桌为 0.25；A0 冻结时不得为了抓取而临时改摩擦。

### 2.4 两球处理（首轮建议）

- pickup scene include `a3_omnihand_body.xml`、`pingpong_ball_toss.xml`、`../model/pingpong_table.xml`；用 `toss_ball` 作为拾取球，keyframe 设为 `(0.68, 0.15, 0.78, 1, 0, 0, 0)`。
- 桌面自带的 `pingpong_ball` 在 keyframe 中停放到远处（例如 `(10, 10, 0.5, 1, 0, 0, 0)`），让它自由落到地板，不参与任务；A0 记录其初始 qpos，并在审计中确认它不与机器人/拾取球接触。
- 另一方案是直接用桌面球作为拾取球，可省掉一个自由体，但会把球-桌摩擦从 0.7 改为 0.25，且与旧 drop-serve 物理不一致；除非用户明确要求，否则不采用。
- 新 scene 的固定骨盆 weld：`body1=world, body2=pelvis_link, relpose="0.30 0 1.06839 1 0 0 0"`，与 keyframe 的骨盆位姿一致。A0 需验证 weld 不影响手臂动力学以外的自由度。

## 3. 首轮几何种子（未冻结）

### 3.1 探索性静态探测

目的：在写 A0 之前，快速判断"现有 A3 站在桌边、左臂能否把张开的手放到球周围"。这不是抓握解，也不是 A0 的正式结果。

设置：加载旧 physical-grasp scene；keyframe stand；手动把 pelvis 的 qpos x 设为候选站位（旧 weld 仍在 x=0，只用于 FK，不能代表新场景动力学）；左臂 7 关节用 scipy `least_squares` 优化；目标为拇指/食指/中指三个 tip body 原点的中点到球心 `(0.68,0.15,0.78)`；张开手固定为：thumb roll -0.6、thumb abad 0.9、thumb mcp -0.05、index abad 0.02、index/middle/ring/pinky pip 0.05、ring/pinky abad -0.02；约束为 tip 原点高于桌面 ≥5 mm、手部网格 AABB 高于桌面 ≥2 mm、关节余量 ≥0.03 rad。

| 站位 x (m) | 指尖中点到球心残差 (mm) | 7 关节最小限位余量 (rad) | 备注 |
|---|---|---|---|
| 0.20 | 31.0 | 0.0297 | 不可达（残差 > 1 cm） |
| 0.25 | 0.9 | 0.0300 | 可达但余量贴约束 |
| **0.30** | **0.0** | **0.3522** | 推荐种子；余量最大 |
| 0.35 | 0.0 | 0.1865 | 可达 |
| 0.40 | 0.0 | 0.0300 | 解含 wrist_roll ≈ -2.37 rad，姿态不自然 |

`x=0.30` 的种子：

```text
q_left_seed = [-0.4893, 0.2650, -1.2855, 0.9187, 0.1867, 0.2845, 0.0903]
hand_base/palm ≈ (0.6087, 0.2083, 0.9098)
thumb_tip  ≈ (0.5746, 0.1033, 0.7952)
index_tip  ≈ (0.7310, 0.1630, 0.7735)
middle_tip ≈ (0.7344, 0.1837, 0.7713)
```

精确网格顶点检查（同一姿态）：

```text
手部碰撞网格顶点距桌面最低 +0.0083 m（L_ring_dip_link_collision_0）
手部碰撞网格顶点距球面最近 +0.0097 m（L_index_dip_link_collision_0）
拇指-食指 tip 间距 0.1688 m；拇指-中指 0.1805 m
```

解释：在 `x=0.30` 时，腕/手掌位于桌面近边之外的上方（palm x≈0.61、z≈0.91），手指向桌内下探，三根指尖从球的前后两侧包住球，但尚未接触球（最近 9.7 mm），也未碰桌（最低 8.3 mm）。这是一个**预抓姿态**：手掌在球后上方，拇指在球的后侧（相对球心 -X 约 10.5 cm），食指/中指在球的前侧（+X 约 5 cm）。它满足"手能到"，不满足"能夹住"。

### 3.2 为什么这不是抓握解

- 目标函数只约束三个指尖原点的中点，7 个关节对 3 维目标欠定；解没有约束掌面朝向、拇指对向轴或闭合路径。
- 拇指尖距球面约 6.5 cm；拇指的 roll/abad/mcp 总行程是否能把它送到球面，尚未验证。
- 闭指时指尖会沿圆弧运动，可能先推球再接触；必须用接触反馈和限幅闭合，而不是纯位置追踪。
- 腕部在桌面近边上方 15 cm，手掌下探角度很陡；动态 PD 跟踪误差可能让最低的 ring 指撞桌（当前仅 8.3 mm）。
- 球在桌面上的静置高度只比指尖高 1 cm 左右；任何向下过冲都可能把球压向桌面。

结论标签：`Hypothesis`（几何可达性种子）；抓握可行性仍为 `Hypothesis`，A0 才能给出可证伪的静态结论。

### 3.3 A0 应采用的抓姿参数化（建议，待冻结）

**抓型（2）**

- `GI`：拇指-食指对向（two-finger pinch）。
- `GIM`：拇指-食指-中指三指包夹（tripod）。

**接近倾角（2）**

- `T0`：掌面水平向下，手指轴沿 +X 伸入桌面；腕保持在近边之外。
- `T1`：在 `T0` 基础上绕世界 +Y 轴倾斜 20°（腕抬高、指尖降低），用于降低腕/掌与桌边的碰撞风险。
- 规则：倾角按固定值计算；若某候选在静态间隙/自碰撞/限位检查中不可行，记录不可行，不用动态试错替换。倾角定义在 A0 中冻结。

**闭合幅度（3）**

- 由几何计算 `c_max`：使支持指尖到达球面（留 1 mm 余量）且不超关节限位的协同值；候选幅度取 `{0.5, 0.75, 1.0} × c_max`。
- 若 `c_max` 无解（指尖无法到达球面），该候选记为不可行。
- 闭合命令必须限幅、限速，并在接触力出现时停止继续闭合（接触反馈），不能为了追角度穿入球。

**手部协同（2~3 维，建议）**

- `s1`：拇指对向（thumb roll + abad + mcp 的线性/分段映射）。
- `s2`：食指/中指屈曲（index/middle pip 同幅或按抓型分别映射；dip 由 mimic 跟随）。
- `s3`（可选）：环指/小指收拢，提供辅助支撑；不参与成功判据的"对指"计数。
- 10 个主动关节的映射在 A0 中写成显式表，并保留 mimic 等式；不允许每个手指独立学习。

**候选总数**：2 抓型 × 2 倾角 × 3 幅度 = 12，和合同一致。

## 4. 六个接口合同（实现设计，不是已实现 API）

单位统一 SI（m, rad, s, N, N·m）；坐标默认 world，除非注明。下表是职责与建议签名，A0/Stage B 实现时必须写实际函数签名和源模块映射。

| # | 接口 | 建议签名 | 维度/单位/坐标 | 说明 |
|---|---|---|---|---|
| 1 | 真实环境 | `reset(env_ids=None)`, `step(action)`, `get_full_state(i)`, `get_policy_obs(i)`, `get_goal(i)` | action/obs 见下；state 见 §4.1 | 复用 `MuJoCoVecEnv` 的 `MjModel`/`MjData` 模式；pickup 独立 env，不改 drop_serve |
| 2 | 参考接口 | `query(i, phase, t) -> ReferenceFrame`; `query_window(i, t0, horizon) -> list[ReferenceFrame]` | q 7+10+6 rad；腕位姿 7；球 pose 7/vel 3；阶段/时间 | 只从**真实执行过**的教师轨迹导出；不能由 IK 单独伪造参考 |
| 3 | 状态表示 | `pack(full_state) -> x`; `unpack(x)`; `integrate(x, action, dt) -> x'`; `fk(x) -> FKOut` | x 含基座 7+6、31 身体 q/qdot、10 主动+6 mimic、球 7+6；FK 输出 link 位姿 | 四元数归一化、自由体积分、关节限位分别处理；腕/指尖位置由 FK 算，不独立预测 |
| 4 | 想象观察 | `build_actor_obs(x, goal, ref_window, history) -> TensorDict` | `history (B,H,obs_dim)` + `goal_<name>`；可带 `critic` | 对齐上游 `build_actor_obs_td`；真实与想象使用同一缩放/单位 |
| 5 | 想象奖励/终止 | `reward(x, x_next, action, goal, ref)`, `termination(x, goal)` | 标量（per env） | 用连续几何/接近/握持代理；真实成功判据只在评测器计算；代理与真实口径分别报告 |
| 6 | 评测接口 | `on_reset`, `on_step`, `finalize -> EpisodeRecord` | 逐控制步；完整 episode | 记录球高、接触对、持稳、滑移、碰撞、阶段、分母；给视频提供数据 |

### 4.1 全状态建议字段

```text
sim_time_s
pelvis_pose (7, world) + pelvis_twist (6, world)
body_q (31) + body_qdot (31)
hand_active_q (10) + hand_active_qdot (10) + hand_mimic_q (6)
ball_pose (7, world) + ball_linvel (3) + ball_angvel (3)
left_hand_base_pose (7, world)
contact_flags: thumb_support, opposing_support, ball_table, hand_table, self, other
phase (enum), phase_time_s, reference_index, last_action (10)
```

`get_policy_obs` 的建议内容（具体维度在 Stage C 冻结）：左臂 q/qdot、左手主动 q（+mimic 估计）、球相对掌/指尖的 pos/vel、腕位姿、当前阶段/计时、目标高度、当前及短期参考、上一步动作、接触标志。球状态与接触来自仿真，属于**特权信息**；部署不可直接获得，登记时不得宣称已有视觉/触觉。

### 4.2 动作接口建议

- 教师：直接写 7 个手臂关节目标 + 10 个手指执行器目标（或 2~3 个协同参数再映射）；不经过策略。
- 策略（Stage E 以后）：`a = [a_arm(7), a_hand(2~3)]`；`q_arm_target = clip(q_ref + scale * a_arm, limits)`；`q_hand_target = synergy(a_hand)`；限幅/限速；实际采集与模型想象使用同一映射。
- 动作维度不是旧发球右臂 7 维的复用；pickup 必须新的 7+2~3 接口。
- 观测/动作的缩放、PD、限幅、频率必须在实际 env 与 WM 想象中一致；否则学到的动力学与真实不一致。

## 5. 最小改动清单（Stage B 及以后）

只新增，不改旧 drop-serve 文件/资产/参考/JSON/旧 gate。

| 类型 | 路径 | 用途 |
|---|---|---|
| 新 scene | `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_pickup_scene.xml` | include body + toss ball + table；固定骨盆 weld 在 `x=0.30`；keyframe 设置拾取球与停放桌面球 |
| 新 cfg | `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/left_hand_pickup_cfg.py` | 时间尺度、阶段超时、候选表、判据参数、接触 pair |
| 新 env | `.../mujoco_envs/tasks/left_hand_pickup.py` | reset/step/state/obs/goal；教师与策略共用物理 |
| 新包 | `.../mujoco_envs/pickup/__init__.py` | pickup 专用模块 |
| 新模块 | `.../pickup/a0_freeze.py` | 生成 `frozen_setup.json`（IK、间隙、限位、hash、命令） |
| 新模块 | `.../pickup/grasp_candidates.py` | 12 候选的参数化、IK、对向/掌向约束 |
| 新模块 | `.../pickup/teacher.py` | 阶段教师：接近→闭合→微抬→保持；接触反馈 |
| 新模块 | `.../pickup/reference.py` | 真实执行轨迹的导出/加载/查询 |
| 新模块 | `.../pickup/criteria.py` | 成功判据、C0/C1 期望失败、阶段统计 |
| 新模块 | `.../pickup/record.py` | episodes.json / steps.npz / metrics.json |
| 新脚本 | `scripts/mujoco_rl/pickup/run_a0.py` | A0 静态检查，0 episode |
| 新脚本 | `scripts/mujoco_rl/pickup/run_smoke.py`、`run_screen.py`、`run_confirm.py`、`replay.py` | 分级评测与回放（未实现） |
| 新测试 | `tests/test_pickup_mapping.py`、`test_pickup_criteria.py`、`test_pickup_no_hidden_ball_state.py`、`test_pickup_frozen_setup.py`、`test_pickup_teacher_static.py` | 映射/mimic、判据阴性样本、禁止写球审计、冻结设置、教师静态检查 |
| run 目录 | `artifacts/left_hand_pickup/<run_id>/` | manifest/episodes/metrics/run.log/report.md/videos |
| 文档 | `docs/research_agent/upstream_reuse.md`（已建）、本文件（已建） | Stage A 交付 |

默认**不修改** `tasks/__init__.py`；若导出需要，只允许追加一行 import/`__all__`，并做旧环境构造回归。上游 SuperMimic 的改动属于 Stage D，不在本合同内。

## 6. A0 静态检查清单（对应合同 §8.1）

A0 为 0 研究 episode，必须先于任何采样完成，并产出 `frozen_setup.json`。

1. **独立 scene 导入**：新 scene 能被 `mujoco.MjModel.from_xml_path` 加载；不依赖 drop_serve env；断言 `nq/nv/nu/neq` 与名称解析。
2. **映射/限位**：逐项核对左臂 7、左手 10 主动+6 mimic、球 6 DOF、actuator 索引、qpos/dof 地址、关节范围、PD、力限；左右手/球名称不得混用。
3. **mimic**：写入主动关节目标后，检查 6 条等式约束的从动关节解得在范围内；闭合命令不能只写主动关节。
4. **碰撞预检**：候选姿态下检查手部 collision mesh 与桌面/球/自身的最小距离；明确允许的球-手软接触与禁止的手-桌、球-桌（抬升后）、球-其他身体接触。
5. **IK/候选表**：按 §3.3 生成 12 候选；记录可行/不可行、最小限位余量、桌面间隙、球面距离、掌向误差、对向轴误差；不可行者不能进入 smoke/screen。
6. **判据阴性样本**：用合成状态序列测试成功判据：球静置桌面、球被推但未抬起、球被抬起但无支持接触、球抬起但有球-桌接触、球相对掌滑移 >1 cm、球高不足/持稳不足，全部必须判失败；C0/C1 的期望失败在 smoke 中再验。
7. **禁止写球审计**：静态 AST/源码扫描确认只有 `reset` 路径可写球 qpos/qvel；运行时检查 `d.xfrc_applied` 的球 6 维为 0；检查 `eq_active` 中没有球-手约束；检查无 mocap 球、无 weld、无隐藏外力。发现即停止。
8. **冻结设置**：标称球位/站位、候选表、全部映射/限制、闭合范围、阶段超时、碰撞监控 pair、容差、手内区域、SHA256、实际命令写入 `frozen_setup.json`；生成后不得根据 screen 轨迹修改。
9. **回归**：旧 `DropServeEnv` 构造/单步 smoke 仍通过；旧资产/JSON hash 不变。

### 6.1 `frozen_setup.json` 建议结构

```json
{
  "contract_id": "EXP-20261130-PICKUP-001",
  "created_utc": "...",
  "git_available": false,
  "hashes": {"scene": "...", "body_xml": "...", "ball_xml": "...", "table_xml": "...", "cfg": "...", "script": "..."},
  "scene": {"path": "...", "weld": {"body1": "world", "body2": "pelvis_link", "relpose": [0.30, 0, 1.06839, 1, 0, 0, 0]}},
  "robot": {"pelvis_pose": [0.30, 0, 1.06839, 1, 0, 0, 0], "left_arm_q": [7], "left_hand_open_q": [10], "left_hand_mimic_q": [6], "waist_q": [3], "right_arm_q": [7]},
  "ball": {"body": "toss_ball", "qpos": [0.68, 0.15, 0.78, 1, 0, 0, 0], "radius_m": 0.02, "mass_kg": 0.0027, "friction": [0.7, 0.01, 0.0001], "parked_table_ball_qpos": [10, 10, 0.5, 1, 0, 0, 0]},
  "table": {"top_z": 0.76, "near_edge_x": 0.60, "net_x": 1.97},
  "actuators": {"left_arm": [], "left_hand": [], "mimic_equalties": []},
  "candidates": [{"id": "GI-T0-C50", "family": "GI", "tilt_deg": 0, "closure_fraction": 0.5, "q_arm": [], "q_hand_open": [], "q_hand_closed": [], "feasible": true, "static_metrics": {}}],
  "phase_timeouts_s": {"approach": 2.0, "closure": 1.0, "lift": 1.5, "hold": 0.5, "episode": 8.0},
  "success": {"height_m": 0.05, "hold_s": 0.5, "ball_palm_disp_m": 0.01, "ball_palm_vel_mps": 0.05, "max_penetration_m": 0.002},
  "contact_pairs": {"required_support": [], "forbidden": []},
  "in_hand_region": {"frame": "L_palm", "center_m": [], "radius_m": 0.01},
  "commands": []
}
```

## 7. 首轮可执行设置（合同数值，未批准）

| 项目 | 设置 |
|---|---|
| 物理 | 正常重力；球为自由体；真实手-球-桌碰撞；仅骨盆固定；不改求解器/摩擦 |
| 时间 | `sim_dt=0.00025 s`，`decimation=80` → 50 Hz 控制；episode 最长 8 s（400 控制步） |
| 标称球位 | `(0.68, 0.15, 0.78)`，静置桌面，初始速度 0；近边内 8 cm |
| 站位 | pelvis `(0.30, 0, 1.06839)`，weld 固定；左手可达，右脚/腿不碰桌 |
| 候选 | 2 抓型 × 2 倾角 × 3 闭合幅度 = 12；A0 冻结 |
| 对照 | C0 张手同路径；C1 同接近闭合但不抬腕；完整判据下均须 0 成功 |
| Smoke | ≤10 ep：C0 2、C1 2、首个静态可行候选 6；仅检验执行/记录/判据，不选型 |
| Screen | ≤36 ep：12 候选 × 3 开发初始化；seed 91001；球 XY (0,0)、(+2 mm,0)、(0,+2 mm)；只允许 3/3 硬门候选进入 top1 |
| Confirm | seed 91101/91102/91103 各独立进程 ×30 = 90；每集球 XY 独立均匀 ±2 mm、左臂起始角 ±0.002 rad |
| 通过 | pooled ≥81/90；每 seed ≥24/30；C0/C1 0 成功；审计/记录/分母/NaN 全过 |
| 预算 | ≤136 ep / 4 h 墙钟 / 0 GPU / 0 云作业；无自动重试/补桶 |
| 结论范围 | 仅固定底座、局部球位、指定物理下的程序教师接触可行性；不等于完整策略/25 cm/自由站立 |

合同仍为 `Draft`；上表是"首轮设置建议"，不是用户已批准的门槛或预算。

## 8. 阶段划分与"参考/控制/世界模型/训练"的分工

| 环节 | 做什么 | 不做什么 |
|---|---|---|
| 参考生成 | 抓姿 IK（限位/桌面/自碰撞）→ 限速五次多项式接近/抬升 → 接触反馈闭指 → 微抬；只有真实执行成功且持稳的轨迹才导出为参考 | 不把 IK 动画或时间播放当参考；不把掌内释放姿态直接反放成抓取 |
| 关节控制 | 位置执行器 PD；臂 7 关节跟踪参考；手 2~3 协同映射到 10 主动+mimic；限幅/限速/接触停止 | 不为了让手指追角度而穿入球；不静默改 PD/摩擦 |
| 世界模型 | 从真实采集学习 A3+球动力学；预测状态、可微 FK、想象观察/奖励/终止；策略更新时冻结权重但保留前向梯度 | 不读取真实 MuJoCo 未来接触；不把硬阶段开关当可微信号 |
| 策略训练 | SuperMimic 循环：采集→拟合→想象 rollout→actor/critic；先跟踪可行整段参考，再加有限球位/初始误差 | 不在评测中从中间状态初始化；不以训练集成功率替代未参与调参的测试 |

## 9. 风险与判读

| 风险 | 影响 | A0/首轮应对 |
|---|---|---|
| 拇指对向闭合不可达 | 12 候选全不可行，命中分支 A | A0 用掌向+对向轴约束的 IK；报告拇指尖到球面的最小距离 |
| 桌面间隙只有 8.3 mm | 动态跟踪误差撞桌 | 预抓提高 2~5 cm，末段慢速下降；候选静态间隙门槛 |
| 闭指推走球 | 球滚出可达区/失败 | 限速闭合、接触力触发停止；C1 对照 |
| 球-手网格接触面薄 | 穿透/滑落 | 冻结碰撞 mesh 与 2 mm 穿透上限；记录正常软接触 |
| 双球 | 桌面球干扰 | keyframe 停放远处；审计无相互作用 |
| 世界模型多步误差 | 抓取阶段预测失真 | 按接近/首触/闭合/抬升/保持分别测多步误差；不以整段 MSE 代替 |
| Python/mjlab 不兼容 | Stage D 无法启动 | 用户批准新环境后再接入；不升级现有 Isaac 环境 |
| 8 GB 显存 | 后续训练受限 | 首轮 CPU；训练预算另批 |
| 无 Git | 追溯困难 | manifest 写 `git_available=false` + 全部 SHA256 |

判读分支映射（合同 §9）：A 几何不可行 → 停在 A0；B screen 无候选 → 负结果；C 硬门有效但确认不足 → `Supported exploratory`；D 全过 → `Verified within fixed-base local pickup scope`；E 协议无效 → 标无效并保留原始记录。

## 10. 结论标签、已测/未测与授权状态

- `Verified`：本地文件存在、SHA256、模型维度、关节/执行器/mimic 映射、环境版本、现有 `DropServeEnv` 可构造、上游 commit/路径/符号（在 2026-11-30 会话内读取）。
- `Hypothesis`：`x=0.30` 站位的可达/预抓种子、8.3 mm 桌面间隙、9.7 mm 球面距离、抓握可行性、首轮 12 候选能否至少一个 3/3。
- `Inferred`：桌面近边 8 cm 的球位在左臂工作空间内（由静态探测推断，尚未动态验证）。
- 未测：任何 pickup episode、任何抓取/抬升/持稳、C0/C1 对照、SuperMimic 适配/训练、SONIC 设计落地、自由站立、25 cm、视觉/触觉。
- 授权：合同 `Draft`；本阶段未实现、未采样、未训练、未使用 GPU。是否更新 `PROJECT_STATUS.md`：**不需要**（Stage A 无研究结论；旧发球 gate 不变）。

## 11. 下一项最小工作

1. **选项 A（仅 A0）**：批准实现 pickup scene + `left_hand_pickup_cfg.py` + A0 脚本与静态测试，产出 `frozen_setup.json`；0 研究 episode；完成后再看候选几何是否可行。
2. **选项 B（A0 + 合同全流程）**：批准 `EXP-20261130-PICKUP-001` 按现稿执行，A0 通过后 smoke/screen/confirm，总预算 ≤136 ep / 4 h / 0 GPU。
3. 两个选项都不授权 Stage D 上游训练环境、PPO、长训练或云 GPU。

在用户明确选择前，Agent 不实现、不采样、不训练。

## 12. 机制说明（给学习用途）

为什么"手能到球旁边"不等于"能抓起球"：7 个手臂关节共同决定腕的位置和姿态，这是一个**冗余**问题——同样的指尖位置可以由很多组肩、肘、腕角度实现。静态 IK 只约束了 3 维指尖位置，所以求解器可以选一个手掌在球后上方、手指向下伸的姿势，看起来"包住"了球；但真正抓取还需要：(1) 拇指和食指/中指从球的两侧**对向**闭合到球面；(2) 闭合过程中指尖沿圆弧运动，不能先撞球把它推走；(3) 手掌/手指与桌面保持间隙，而球离桌面只有 4 cm；(4) PD 跟踪有误差，静态 8.3 mm 的间隙在动态中可能变成碰撞。因此 A0 必须把掌向、对向轴、闭合路径和间隙一起作为约束求解，再用真实物理的微抬来验证。只做位置 IK 的动画不能替代这一步。
