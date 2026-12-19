
# MuJoCo sim-to-sim 交接文档

> 截止 2026-10-28。本文件是仓库内的副本，便于任何 AI 工具或新同学读取。

## 目标

给 `agibot_tennis_lab`（Isaac Lab 项目）补一条 MuJoCo 侧的链路，用途是
**换引擎做 sim-to-sim 验证 + 衔接真机部署**，不是替换训练。
训练仍在 Isaac Lab（任务定义、奖励、判据、rsl_rl 配置全在那边）。
`deploy/` 下的 C++ 用的就是 MuJoCo 3.1.6，这条路通到真机。

## 已完成

**环境**：`mujoco==3.1.6` 已装进 `/data/wdy/miniconda3/envs/env_isaaclab`，
与 `deploy/cmake/GetMujoco.cmake` 的 C++ 版本一致。

**两套 MuJoCo 资产**，都是四文件拆分（本体无 keyframe、入口各带对应 nq 的 keyframe）：

`deploy/src/models/bin/cfg/model/` — 右手球拍版，31 自由度
| 文件 | 说明 |
| --- | --- |
| `a3_pingpong_body.xml` | 本体，共享 |
| `a3_pingpong.xml` | **deploy 入口，C++ 对外契约，改前必须逐字段比对** |
| `pingpong_table.xml` | 球桌 + 球网 + 击球用球 + 两个相机 |
| `a3_pingpong_scene.xml` | 场景入口，nq=45，timestep 0.25 ms |

`deploy/src/models/bin/cfg/model_omnihand/` — 左手 OmniHand 版，47 关节
| 文件 | 说明 |
| --- | --- |
| `a3_omnihand_body.xml` | 本体，共享 |
| `a3_omnihand.xml` | 独立模型，nq=54 nu=41 neq=6 |
| `pingpong_ball_toss.xml` | 抛球专用球 `toss_ball` |
| `a3_omnihand_scene.xml` | 场景入口，nq=68（54 + 7 抛球 + 7 球桌自带球） |
| `a3_omnihand_raw.xml`、`mimic_pairs.txt` | 中间产物，可重跑 |

**脚本**（都在 `scripts/assets/`，均不需要 Isaac Sim）：
- `check_mujoco_pingpong_scene.py` — 24 项自检，**现在全过**
- `check_omnihand_mjcf.py` — OmniHand 自检，**现在全过**
- `check_pd_tracking.py` — PD 跟踪自检，**现在全过**
- `test_weld_grasp_release.py` — 验证 weld 持球 + 释放机制
- `view_mujoco_pingpong_scene.py` — 交互查看 / 离屏出图
- `play_arm_motion_mujoco.py` — 播放真机轨迹 YAML，`--report` 出分析
- `convert_omnihand_to_mjcf.py` + `finalize_omnihand_mjcf.py` — URDF→MJCF，可重跑

**MuJoCo VecEnv**（`source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/`）：
- `base_env.py` — MuJoCoVecEnv 基类 + ThreadedVecEnv（线程并行，实现 rsl_rl VecEnv 接口）
- `adapters.py` — 关节名/actuator/qpos/qvel 地址映射
- `tasks/stand_balance.py` — 站立平衡任务（15D action, 69D obs, 5 s episode）
- 验证：`scripts/mujoco_rl/check_vecenv.py`（17 项全过），rsl_rl OnPolicyRunner 兼容
- 吞吐：16 环境 ~1250-1500 steps/s（ThreadedVecEnv），物理一致性完美
- 训练：200 iteration 未收敛（reward -1934, ep_len 136/500），需调 reward/PD 增益

**真机轨迹已验证可播**：`back10_fast2_arm.yaml`（314 帧 @ 50 Hz，14 关节）
零超限，SHA256 前 16 位 `514bdeb89d6e6fe2` 与运行说明一致，
第 226 帧右腕偏航 0.8778 等数据全部对得上。配套运行说明是
`back10_fast2_运行说明(1).docx`（描述的是**真机 deploy 流程**，不是本仓库）。

**文档**：`项目改动记录.md` 有两节（MuJoCo 乒乓场景、OmniHand 转入 MuJoCo）；
周报在 `week_report/`。

## 卡住的问题（按优先级）

**1. ~~球在 MuJoCo 里留不住手掌~~ ✅ 已解决**
根因不变（PhysX 容许球与手指在软接触下共存，MuJoCo 立刻解除重叠），
解决方案是在 `a3_omnihand_scene.xml` 加 `<weld name="grasp_weld">` equality 约束，
把 `toss_ball` 锁在 `L_palm` 局部坐标 `(0.042, -0.005, 0.055)` 处，
同时用 23 条 `<exclude>` 关掉 `toss_ball` 与所有 `L_*` 手部连杆的碰撞。
释放时设 `data.eq_active[weld_id] = False`，球立刻变成自由刚体。
实测：weld 锁住时 0.5 s 内球-掌局部偏移变化 ≤ 0.05 mm；
释放后球做精确自由落体（t=0.3 s, vz=-2.943 m/s vs 理论 g·t=-2.943 m/s）。
验证脚本：`scripts/assets/test_weld_grasp_release.py`。

**2. PD 增益已针对 MuJoCo 显式弹簧标定**
MuJoCo 的 `position` actuator 用显式弹簧 + 隐式阻尼，而 Isaac Lab 的 `ImplicitActuatorCfg`
在 PhysX 内做全隐式积分。直接搬 Isaac Lab 增益（knee kp=250, kv=8）会导致机器人无法站立。
标定后增益约为 Isaac Lab 的 20×（knee kp=5000, kv=160），详见
`scripts/assets/finalize_omnihand_mjcf.py` 的 STIFFNESS/DAMPING 表和注释。
验证：`scripts/assets/check_pd_tracking.py` 零动作站立 3 s 漂移 0.79 cm、倾角 0.4°。

**3. ~~OmniHand 模型没有右手球拍~~ ✅ 已解决**
`finalize_omnihand_mjcf.py` 现在会在 `right_wrist_yaw_Link` 下添加 5 个碰撞几何
（palm/finger/thumb/racket/racket_handle）、`right_racket` site、以及 4 个传感器
（framepos/framequat/framelinvel/frameangvel）。碰撞网格从
`model/meshes/collision_optimized/right_racket_face_collision.STL` 复制到
`model_omnihand/meshes/collision_optimized/`。球拍位置与 `a3_pingpong.xml` 完全一致
（差异 < 1e-6 m）。验证脚本 `check_omnihand_mjcf.py` 已更新，新增 11 项检查全过。

**4. 乒乓场景里球拍只有一帧能碰到球**
整条挥拍轨迹 222–233 帧，**只有第 226 帧（设计击球点）球拍落在左手 xy 范围内**被挡住，
其余帧都是空的。左臂在核心段 83 帧全程锁死，手不会让开。
另外这条 YAML **不含抛球初速度**——左掌到球拍只差 21 cm 落差，而 380 ms 自由落体掉 70.8 cm，
说明真机上球离手时有约 1.3 m/s 向上初速度，来自手指动作，不在文件里。

## 关键数字（省得重新测）

| 项 | 值 |
| --- | --- |
| 抛球策略 | obs 114 维，action 32 维（15 平衡 + 7 左臂 + 10 手指） |
| 击球策略 | obs 40 维，action 7 维（纯右臂）；**必须用训练时存档的配置**，当前 HEAD 算出来是 70 维 |
| **站立平衡策略** | **obs 77 维（含 8 维足底接触），action 15 维** |
| 达标抛球 checkpoint | `logs/rsl_rl/agibot_ball_toss/2026-10-26_22-44-36_toss_waistlimit_stage1/model_1500.pt` |
| 唯一有效击球训练 | `logs/rsl_rl/agibot_ball_strike/2026-10-25_16-04-20_stage1_fixed_descending/model_2999.pt`，配置在同目录 `params/` |
| **站立平衡训练** | **`logs/mujoco_rl/stand_balance_fixed/model_499.pt`，500 iter，reward 4287，length 397/500** |
| Isaac Lab 吞吐 | 128 环境、`num_steps_per_env=64`、2.2 s/iter ≈ 3700 策略步/秒 |
| MuJoCo 吞吐 | ThreadedVecEnv 16 环境：~1125 步/秒（0.25 ms 步长） |
| MuJoCo 1 ms 单环境 | 1449 步/秒（降到 0.25 ms 的代价是 9 倍） |
| **足底接触观测** | **重量守恒误差 2.74%（静态），CoP < 0.083 m，无 NaN** |
| 接触参数 | `solref="0.004 0.07"`，实测 e=0.79–0.87，穿透 < 1.1 mm |
| 持球 weld | `grasp_weld` equality，relpose=`0.042 -0.005 0.055 1 0 0 0`，局部偏移漂移 ≤ 0.05 mm/0.5 s |
| PD 站立质量 | 零动作 3 s：漂移 0.79 cm、倾角 0.4°、最低高度 1.056 m |
| MuJoCo VecEnv | 15D action, 69D obs, 5 s episode; rsl_rl OnPolicyRunner 兼容, ~950 steps/s × 4 env |
| 显存 | 8 GB，`num_envs` 只能 128（配置默认 1024） |

## 复现命令

```bash
cd /data/wdy/Projects/agibot_tennis_lab
PY=/data/wdy/miniconda3/envs/env_isaaclab/bin/python

# 自检（都应全过）
$PY scripts/assets/check_mujoco_pingpong_scene.py
$PY scripts/assets/check_omnihand_mjcf.py
$PY scripts/assets/check_pd_tracking.py
$PY scripts/assets/test_weld_grasp_release.py
$PY scripts/mujoco_rl/check_vecenv.py

# 看场景（viewer 要在你自己的终端起，否则会被 agent 会话清掉）
$PY scripts/assets/view_mujoco_pingpong_scene.py --drop --hold
$PY scripts/assets/play_arm_motion_mujoco.py back10_fast2_arm.yaml --loop
$PY scripts/assets/play_arm_motion_mujoco.py back10_fast2_arm.yaml --report

# 重跑 OmniHand 转换（源 zip 不会被改）
D=deploy/src/models/bin/cfg/model_omnihand
$PY scripts/assets/convert_omnihand_to_mjcf.py --bundle a3_31dof_omnihand_left_bundle.zip --out $D
$PY scripts/assets/finalize_omnihand_mjcf.py --raw $D/a3_omnihand_raw.xml --mimic $D/mimic_pairs.txt --out $D/a3_omnihand.xml
```

## 踩过的坑别重踩

详见 `项目改动记录.md` 的两节（MuJoCo 乒乓场景、OmniHand 转入 MuJoCo）。
最容易重犯的四个：
- **`step()` 必须调用 `_compute_observations()`**，否则观测不更新，训练完全不收敛（策略比零动作还差）。
- `solref` 第二位是**阻尼比**不是 restitution，填 0.88 等于几乎不弹。
- 转 MJCF 必须 `fusestatic="false"`，否则 `L_palm` 消失，两边观测没法对齐。
- 测弹性用 `e = -v_后/v_前`，**不能用回弹顶点高度**，失稳时会把"注入能量"误判成"弹性好"。
- 球在掌心的 weld `relpose` 用 MuJoCo 的 (x,y,z,w) 四元数格式，
  恒等旋转写成 `0 0 0 1`；keyframe 的球四元数也是 (x,y,z,w) 不是 (w,x,y,z)。
- 测 weld 效果必须在**掌心局部坐标系**里算偏移，不能看世界坐标——
  手臂受 PD/重力会动，世界坐标 drift 大不代表 weld 滑了。
- **MuJoCo 的 position actuator 用显式弹簧**，需要 ~20× Isaac Lab 的 kp 才能稳定站立。
  直接搬 Isaac Lab 增益（knee kp=250）机器人会倒；kv 太高（>200）也会接触振荡。
  已标定值：腿 kp=1000~5000 / kv=40~160，详见 `finalize_omnihand_mjcf.py`。
- **VecEnv 的 `step()` 必须返回 TensorDict**（不是裸 tensor），否则 rsl_rl ActorCritic
  用字符串 key 索引时会报 `IndexError: too many indices for tensor of dimension 2`。
- **`qvel` 地址 ≠ `qpos` 地址**：free joint 占 7 qpos 但 6 qvel，所以 hinge joint 的
  qvel 地址要用 `jnt_dofadr` 而不是 `jnt_qposadr`。
- **`jnt_range` 用 joint ID 索引**，不是 qpos 地址。用错会 `IndexError: index out of bounds`。
- **BALANCE_JOINT_NAMES 是 15 个关节**（腰 3 + 腿 12），不是迁移计划里写的 14 个。
- **multiprocessing.Pipe 在当前环境挂死**（spawn/fork 均试），改用 threading。
  MuJoCo `mj_step` 释放 GIL，线程可实现物理并行，但吞吐饱和在 ~1500 steps/s。
- **训练未收敛的常见原因**：reward 函数过于复杂（多项竞争）、PD 增益过高（策略探索困难）、
  episode length 下降但 reward 改善（策略在 hack penalty 项）。建议先简化 reward 或降低 PD 增益。

## 接手方式

先跑两个自检确认现状，再从"卡住的问题 1"开始。
动 `a3_pingpong.xml` 前务必逐字段比对编译出的 MjModel（C++ 依赖它）。
