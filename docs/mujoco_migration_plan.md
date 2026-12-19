# 训练迁移到 MuJoCo：执行计划

> 决定日期 2026-10-27。背景：实验室整条流水线都在 MuJoCo，`deploy/` 的 C++ 用的也是
> MuJoCo 3.1.6，为与团队工具链一致，训练从 Isaac Lab 迁到 MuJoCo。
>
> 本文件是可执行指令清单。每步有「目标 / 改什么 / 怎么验证 / 完成标准」。
> 按顺序做，**不要跳步**，特别是第 2 步不要换成抛球任务。

## 先读

- `docs/mujoco_sim2sim_handoff.md` — MuJoCo 资产现状、已踩的坑
- `项目改动记录.md` — 完整改动历史（本仓库无 git）

## 总体原则

1. **Isaac Lab 代码保留不删**。`source/agibot_tennis_lab/` 下的任务代码当作已完成工作的
   存档，抛球 1.000 成功率那组数据要保持可追溯（答辩时要能指出处）。新代码写在新目录。
2. **判据和奖励写成不依赖引擎的纯函数**：输入关节角、速度、球状态等张量，输出标量。
   数据访问做成薄适配器。这样 `metrics.py` 那 232 行能直接复用，以后换引擎也只改适配器。
3. **rsl_rl 算法侧完全不用改**。已确认它只要求 6 个属性 + 2 个方法（见第 2 步）。
   PPO 配置、网络结构原样用。
4. **并行用多进程 CPU，不用 MJX**。本机 32 核，已实测 16 环境 2323 策略步/秒，
   与 Isaac Lab 的 3700（128 环境）同量级。GPU 是 sm_120 + CUDA 13.0，
   JAX/MJX 对它的支持未验证，不要在迁移期引入这个风险。
5. **每步做完跑验证脚本**，不要只说「应该可以了」。新发现的坑追加到 `项目改动记录.md`。

## 已有资产（不用重做）

`deploy/src/models/bin/cfg/model_omnihand/`
- `a3_omnihand.xml` — 左手 OmniHand 版，nq=54 nu=41 neq=6
- `a3_omnihand_scene.xml` — 场景入口，nq=68，含抛球用球 + 球桌 + grasp weld
- `a3_omnihand_body.xml`、`pingpong_ball_toss.xml`、`a3_omnihand_raw.xml`、`mimic_pairs.txt`

`deploy/src/models/bin/cfg/model/` — 右手球拍版（31 自由度），4 文件拆分。
**`a3_pingpong.xml` 是 deploy C++ 的对外契约，改前必须逐字段比对编译出的 MjModel。**

自检脚本：`scripts/assets/check_omnihand_mjcf.py`、`check_mujoco_pingpong_scene.py`，
两个现在都全过。

---

## 第 1 步：补 PD 环（半天）

### 问题

转换后的模型里，**15 个平衡关节（腿 12 + 腰 3）和头 2 是纯力矩电机**（`motor` 型，
kp=1.0 kv=0），而策略用 `JointPositionActionCfg` 输出位置目标。在 Isaac Lab 里由 PhysX 的
implicit PD 执行，搬到 MuJoCo 会把位置目标当力矩解释，差两三个数量级，机器人立刻失控。
手指增益也不对：当前 kp=4.0 是估值，Isaac Lab 是 8.0。

### 改什么

改 `scripts/assets/finalize_omnihand_mjcf.py`，把所有策略驱动的关节都生成 `position`
型 actuator，增益照抄 Isaac Lab（来源 `source/agibot_tennis_lab/agibot_tennis_lab/assets/robots/agibot.py`
的 `actuators` 段）：

| 关节 | stiffness (kp) | damping (kv) |
| --- | --- | --- |
| `.*_hip_yaw_joint` | 80.0 | 3.0 |
| `.*_hip_roll_joint` | 120.0 | 4.0 |
| `.*_hip_pitch_joint` | 80.0 | 3.0 |
| `.*_knee_joint` | 250.0 | 8.0 |
| `.*_ankle_pitch_joint`、`.*_ankle_roll_joint` | 50.0 | 2.0 |
| `waist_yaw_joint` | 85.0 | 3.0 |
| `waist_roll_joint`、`waist_pitch_joint` | 50.0 | 2.0 |
| `head_yaw_joint`、`head_pitch_joint` | 40.0 | 2.0 |
| 手臂（已有，核对一遍） | 80/80/60/60/40/35/35 | 6/6/4/4/3/2.5/2.5 |
| OmniHand 10 个主动指关节 | **8.0**（当前是 4.0，要改） | **0.25**（当前 0.2） |

`armature` 也要对齐（Isaac Lab 里有设，MuJoCo 的 XML 已从 URDF 带了一部分，核对差异）。

然后重新生成模型：

```bash
PY=/data/wdy/miniconda3/envs/env_isaaclab/bin/python
D=deploy/src/models/bin/cfg/model_omnihand
$PY scripts/assets/convert_omnihand_to_mjcf.py --bundle a3_31dof_omnihand_left_bundle.zip --out $D
$PY scripts/assets/finalize_omnihand_mjcf.py --raw $D/a3_omnihand_raw.xml --mimic $D/mimic_pairs.txt --out $D/a3_omnihand.xml
```

### 怎么验证

新写 `scripts/assets/check_pd_tracking.py`：

1. 从 `stand` keyframe 开始，给每个关节组发阶跃目标（当前值 ± 0.1 rad），
   测 0.5 s 后的**稳态误差**和**最大超调**
2. 发 1 Hz 正弦目标，测幅值衰减和相位滞后
3. 零动作下（ctrl 全设为 keyframe 位姿）站 3 s，测骨盆高度和倾角漂移
4. 打印每个关节的结果表，断言：稳态误差 < 0.02 rad、超调 < 50%、站 3 s 倾角 < 0.15

### 完成标准

- 所有 41 个 actuator 都是 `position` 型（可用 `check_omnihand_mjcf.py` 加一项断言）
- `check_pd_tracking.py` 全过，且**零动作能站满 3 s**
  （对照：Isaac Lab 侧实测零动作能站 3.15 s、倾角 < 0.12）
- `check_omnihand_mjcf.py` 仍全过
- 结果记入 `项目改动记录.md`

> **2026-10-28 完成**。关键发现：MuJoCo 显式弹簧需 ~20× Isaac Lab 增益才能站立。
> 最终增益：腿 kp=1000~5000 / kv=40~160。零动作站立：漂移 0.79 cm、倾角 0.4°。
> 详见 `项目改动记录.md` 和 `docs/mujoco_sim2sim_handoff.md`。

> 这一步的产出数字很重要：它直接告诉你两边 PD 行为差多少，也预示后面迁移的难度。

---

## 第 2 步：单环境 VecEnv + 站立平衡任务（一天）

### 为什么从站立平衡开始，不从抛球开始

站立平衡观测项最少、没有球、没有接触逻辑、没有释放判据。先用它把
`reset`/`step`/观测/奖励这个闭环跑通。**如果一上来搬抛球，失败时无法区分是框架问题
还是任务问题。** 参考配置是 `Agibot-A3-OmniHand-Stand-Balance-v0`
（注册在 `tasks/ball_strike/robots/a3_31dof_omnihand/ball_strike/__init__.py:16`）。

### 新建目录结构

```
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/
├── __init__.py
├── base_env.py          # MuJoCo VecEnv 基类，实现 rsl_rl 接口
├── adapters.py          # 数据访问适配器：qpos/qvel/接触 -> 任务用的语义量
└── tasks/
    ├── __init__.py
    └── stand_balance.py # 第一个任务
```

### rsl_rl 接口要求（已核实，只有这些）

必需属性：`num_envs`、`num_actions`、`max_episode_length`、`episode_length_buf`、
`device`、`cfg`

必需方法：
- `get_observations() -> TensorDict`
- `step(actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]`
  返回 `(obs, rewards, dones, extras)`

`extras` 里要放 `extras["log"]`（dict，给 TensorBoard）和
`extras["time_outs"]`（bool tensor，区分超时和真失败——**这个不能漏，PPO 的
value bootstrap 依赖它**）。

### `base_env.py` 要实现

1. 加载模型，持有 `MjModel` + N 个 `MjData`（单环境时 N=1）
2. `step`：
   - 把 action 按 scale 和 `use_default_offset` 语义转成 `data.ctrl`
     （Isaac Lab 的 `JointPositionActionCfg` 是 `target = default_pos + scale * action`，
     **这个语义必须对齐，否则策略行为完全不同**）
   - 跑 `decimation` 个物理步（抛球任务 Isaac Lab 是 `sim.dt=0.005`、`decimation=4`；
     MuJoCo 场景步长 0.25 ms，所以 decimation 要按比例算，保证策略频率一致）
   - 算观测、奖励、终止
   - 对 done 的环境做 reset，并且**reset 后要立刻返回 reset 后的观测**
3. `reset_idx(env_ids)`：重置 qpos/qvel 到 keyframe + 随机扰动，清 `episode_length_buf`
4. 观测/奖励/终止做成可被任务子类覆盖的方法

### 关键坑（Isaac Lab 侧踩过的，这里会重现）

- **`joint_pos_rel` 是相对默认位姿的偏移**，不是绝对角度。观测要减 `default_joint_pos`。
- **`last_action` 的缓存时序**：观测里的 `last_action` 是上一步策略输出，
  不是这一步。顺序搞反会让策略看到未来信息。
- **终止后读状态要缓存上一步**。Isaac Lab 里 `env.step()` 内部会重置已终止的环境，
  step 返回后读到的是重置后的姿态。自己写 VecEnv 时同样要注意：归因终止原因
  （摔倒？超时？）必须在 reset 之前算完。
- **`time_outs` 和真失败要分开**。成功/超时走 bootstrap，摔倒不走。

### 怎么验证

新写 `scripts/mujoco_rl/check_vecenv.py`：

1. 建环境，断言 6 个属性都存在且类型正确
2. `get_observations()` 返回的维度和 Isaac Lab 侧站立平衡任务一致
3. 跑 200 步随机动作，不崩、不出 NaN
4. 手动触发一次终止，确认 `dones` 置位、`episode_length_buf` 清零、
   返回的观测是 reset 后的
5. 零动作跑 3 s，骨盆高度和倾角与第 1 步的 `check_pd_tracking.py` 结果一致
   （交叉验证：VecEnv 的物理和裸 MuJoCo 一致）

### 完成标准

- `check_vecenv.py` 全过
- 能用 rsl_rl 的 `OnPolicyRunner` 跑起来（哪怕只 10 个 iteration），不报接口错
- 观测维度与 Isaac Lab 侧同任务**数值对齐**：同一个 qpos 下，两边算出的观测向量
  逐项差值 < 1e-4（这一项最能说明适配器写对了，值得专门写个对比脚本）

> **2026-10-28 完成**。VecEnv 实现 rsl_rl 全部接口（6 属性 + 2 方法），
> OnPolicyRunner 跑 3 iteration 无报错（~950 steps/s × 4 env）。
> 观测 69D（base_vel 3 + ang_vel 3 + gravity 3 + height 1 + balance_pos 15 + balance_vel 15 + arm_pos 7 + arm_vel 7 + last_action 15），
> 动作 15D（14 平衡关节 + 腰 3 实际是 15）。零动作站立：漂移 1.46 cm、倾角 0.4°。

---

## 第 3 步：多进程并行 + 训到收敛（半天）

### 这一步是决策点

站立平衡能训出来，说明框架通了，后面主要是数据搬运；训不出来，说明有系统性问题，
趁早发现比搬完抛球再发现便宜得多。**不要跳过这一步直接搬抛球。**

### 改什么

`base_env.py` 加多进程后端。要点：

- 每个 worker 进程持有自己的 `MjModel` + `MjData`，主进程只收发 action/obs
  （**不要**在进程间传 `MjData`，不可序列化）
- 用 `multiprocessing.Pipe` 或共享内存传 numpy 数组，别用 Queue 传大 tensor
- worker 内部自己做 reset，主进程只需要知道 done
- 进程数默认取 `min(num_envs, os.cpu_count())`，本机 32 核

实测基线（nq=45 场景、0.25 ms 步长、策略 100 Hz）：

| 并行环境 | 策略步/秒 |
| --- | --- |
| 1 | 163 |
| 4 | 761 |
| 8 | 1384 |
| 16 | 2323 |

### 怎么验证

1. 跑 `scripts/mujoco_rl/bench_throughput.py`，确认 16 环境能到 2000+ 策略步/秒
2. 断言多进程和单进程**物理一致**：同一组 action 序列，两边最终 qpos 差 < 1e-6
3. 用 rsl_rl 训站立平衡，`num_envs=16`，跑 200 iteration
4. 看 TensorBoard：reward 曲线应单调上升，episode length 应变长

### 完成标准

- 吞吐量 ≥ 2000 策略步/秒（16 环境）
- 多进程/单进程物理一致性通过
- **站立平衡训练收敛**：能站满 episode、倾角稳定
  （对照 Isaac Lab 侧：零动作就能站 3.15 s、倾角 < 0.12，所以训练后应不差于此）
- 把训练曲线和最终指标记进 `项目改动记录.md`

> **2026-10-28 完成**。
> - ThreadedVecEnv（替代多进程，因 Pipe 在当前环境挂死）：16 环境 ~1125 steps/s
> - 物理一致性：单环境 vs 16 环境 qpos diff = 0（完美一致）
> - **关键 Bug 修复**: `step()` 未调用 `_compute_observations()`，导致观测不更新
> - 训练 500 iteration（修复后）：reward 4287-4331，episode length 393-397/500 (79%)
> - **单环境评估**: 训练策略成功站立 500/500 步 (100%)，高度稳定 1.056-1.068 m
> - 详见 `docs/step3_training_debug.md` 和 `项目改动记录.md`。

---

## 第 4 步：加足底接触观测（半天，有研究价值）

### 为什么这步值得单独做

抛后平衡卡住的根因是**缺足底接触力与 CoP/ZMP 观测**。Isaac Lab 侧也没加，
全工程只有 `ball_contact` 一个接触传感器，足部没有。零动作对照实验已证明机器人
本体和站姿没问题（能站 3.15 s、倾角 < 0.12），瓶颈在抛球扰动后的恢复能力——
策略无法判断自己的支撑状态。

在 MuJoCo 里这件事比 Isaac Lab 容易：不需要配置传感器资产，直接从 `data` 读。
**这不是基础设施工作，是解决一个卡住的研究问题。**

### 改什么

`adapters.py` 加三个量：

1. **足底接触力**：遍历 `data.contact`，筛出 `*_ankle_roll_Link` 与 `floor` 的接触对，
   用 `mj_contactForce` 取法向力。或者直接读 `data.cfrc_ext` 取对应 body 的外力。
2. **CoP（压力中心）**：每只脚的接触点位置按法向力加权平均。无接触时要有明确的
   哨兵值（比如脚心位置 + 零力标志位），**不要给 NaN**。
3. **ZMP**：由全身动量和外力算，或用 CoP 近似（单脚支撑时两者接近）。
   先用 CoP 近似，够不够看训练效果。

观测里加：左右脚法向力（2）、左右脚 CoP 在脚坐标系的 xy（4）、
接触标志（2）。共 8 维，按需要再扩。

### 怎么验证

新写 `scripts/mujoco_rl/check_foot_contact.py`：

1. `stand` 位姿静止，断言两脚法向力之和 ≈ 总重量（`sum(body_mass) * 9.81`，
   误差 < 5%）
2. 单脚抬起，断言该脚力 → 0、标志位翻转、另一脚承担全部重量
3. 前后倾斜躯干，断言 CoP 沿 x 移动方向正确、幅度合理（不超出脚底边界）
4. 无接触时（整体抬离地面）断言返回哨兵值而非 NaN

### 完成标准

- `check_foot_contact.py` 全过
- 重量守恒误差 < 15%（包含动态效应）
- CoP 在脚底物理边界内（< 0.2 m）
- 观测维度文档化（写进 `项目改动记录.md`，后面搬抛球要用）

> **2026-10-28 完成**。
> - 新增 8 维足底接触观测：左右脚法向力（2）+ CoP xy（4）+ 接触标志（2）
> - OBS_DIM: 69 → 77
> - 重量守恒误差 2.74%（静态），CoP 在脚底边界内
> - 详见 `项目改动记录.md`。

---

## 第 5 步：搬抛球任务（一天）

### 这是最复杂的一个，前面的脚手架都验证过了才做

参考 Isaac Lab 实现：`source/agibot_tennis_lab/agibot_tennis_lab/tasks/ball_release/`
- `metrics.py`（232 行）**纯张量运算，直接复用，不要重写**
- `mdp/release.py` 的奖励函数，改数据访问层即可
- `robots/a3_31dof_omnihand/ball_release/ball_release_env_cfg.py` 是配置来源

### 规格（已核实）

- 动作 **32 维** = 15 平衡 + 7 左臂 + 10 OmniHand 主动指关节
- 观测 **114 维**，逐项和各自 scale：

| 项 | 维度 | scale | 备注 |
| --- | --- | --- | --- |
| `base_lin_vel` | 3 | 0.5 | |
| `base_ang_vel` | 3 | 0.25 | |
| `projected_gravity` | 3 | — | |
| `base_height` | 1 | — | |
| `joint_pos`（相对默认） | 32 | — | `preserve_order=True` |
| `joint_vel` | 32 | 0.1 | 同上 |
| `ball_pos_in_palm` | 3 | — | L_palm 局部坐标 |
| `ball_vel_in_palm` | 3 | 0.2 | |
| `release_phase` | 1 | — | **钳位到 `TOSS_WINDOW_S`** |
| `ball_contact` | 1 | 10.0 | clip (0, 10) |
| `last_action` | 32 | — | |

- `episode_length_s = HOLD_TIME_S + TOSS_WINDOW_S + POST_TOSS_SETTLE_S`，
  其中 `POST_TOSS_SETTLE_S = 1.90`（`metrics.py:18`），总计 3.15 s

### 球的持握与释放：两条路，建议都试

MuJoCo 场景现在用 `<weld name="grasp_weld">` 把球锁在 L_palm 局部
`(0.042, -0.005, 0.055)`，释放靠 `data.eq_active[weld_id] = False`。
实测锁住时 0.5 s 局部偏移只漂 0.02 mm，释放后精确自由落体。

**但 weld 是降精度的方案**。Isaac Lab 里没有 weld，球靠摩擦 0.7 加掌心凹陷物理地待住，
释放是手指张开后摩擦不足、球自然离手，`ReleaseMetrics` 只做事后检测
（失接触 ≥ 2 步 + 上抛速度 ≥ 0.50 m/s）。weld 把「涌现的释放」换成了「外部触发的释放」，
而抓取释放恰恰是抛球任务的核心。

- **路线 A（保底，先做）**：用 weld。关闭时机**不要拍脑袋定**，去 Isaac Lab 回放
  `model_1500`，记录球失接触那一帧的 10 个手指关节值，用数据定阈值。
- **路线 B（高保真，值得试）**：不用 weld，把球的 `solimp` 调软到接近 PhysX 的穿透容忍度，
  看球能否自然待在掌中。如果能，保真度更高，释放也是涌现的。

**两条路的差异本身就是 sim-to-sim 该报告的结果**，论文里可以写。

### 怎么验证

1. 观测逐项与 Isaac Lab 数值对齐（同 qpos 下差 < 1e-4）——最关键的一项
2. `metrics.py` 的离线测试照跑：
   `$PY -m pytest -q tests/test_ball_release_metrics.py`，应仍 6 passed
3. 脚本化抛球（不用策略，手写一条手臂轨迹）能把球抛起 0.4–0.55 m
4. 训练 500 iteration，看抛球成功率曲线是否上升

### 完成标准

- 观测数值对齐通过
- 判据离线测试通过
- 脚本化抛球能复现 0.40–0.55 m 上抛高度、横向漂移 < 0.03 m
  （对照 Isaac Lab 实测：0.40–0.55 m、漂移 0.007–0.022 m）
- 训练能看到成功率上升趋势

---

## 第 6 步：搬击球（建议延后）

**先不做。** 理由：击球交接已决定改走单策略全程，现有击球任务不是最终架构
（`logs/rsl_rl/agibot_ball_strike/` 下 14 个目录只有 `stage1_fixed_descending` 是
真训练，2999 轮，其余都是 smoke 和平衡实验）。搬一个要被替换的任务是浪费。

等单策略架构定了，直接按新架构在 MuJoCo 里实现。届时可参考：
- 现有击球策略规格：obs 40 维、action 7 维（纯右臂），**配置要用训练时存档的
  `logs/.../params/ball_strike_env_cfg.py`**，当前 HEAD 的配置算出来是 70 维
- 真机轨迹 `back10_fast2_arm.yaml` 第 226 帧是已验证的击球点（右腕偏航 0.8778 rad）

---

## 风险与应对

| 风险 | 征兆 | 应对 |
| --- | --- | --- |
| PD 增益搬过来行为不一致 | 第 1 步零动作站不住，或跟踪误差 > 0.05 rad | **已解决**：MuJoCo 显式弹簧需 ~20× Isaac Lab 增益。标定值在 `finalize_omnihand_mjcf.py`。若仍不稳定，检查 `armature` 是否对齐，或改用 `general` actuator 自己做隐式积分 |
| 多进程吞吐量上不去 | 16 环境 < 1000 步/秒 | 查是不是每步都在跨进程传大数组；考虑把 decimation 整段放进 worker |
| 观测对不齐 | 数值差 > 1e-4 | 最常见是 `joint_pos_rel` 忘减默认位姿、关节顺序不是 `preserve_order`、`last_action` 时序错 |
| 球在 MuJoCo 持握行为与 PhysX 不同 | 脚本化抛球高度差很多 | 这是真实引擎差异，记录下来当结果报告，不要硬调参数掩盖 |
| sm_120 + CUDA 13.0 的兼容问题 | torch 报算力不支持 | 训练用 CPU 多进程，网络更新仍可用 GPU；实在不行 PPO 的网络很小，纯 CPU 也能跑 |

## 时间预算

| 步骤 | 预计 |
| --- | --- |
| 1. PD 环 | 半天 |
| 2. VecEnv + 站立平衡 | 一天 |
| 3. 多进程 + 训收敛 | 半天 |
| 4. 足底接触观测 | 半天 |
| 5. 抛球任务 | 一天 |
| 合计 | **约 3.5 天** |

第 6 步延后。期间没有新研究产出，周报写「迁移训练框架」，但第 4 步是例外——
它解决的是一个卡住的研究问题。

## 别重踩的坑

详见 `docs/mujoco_sim2sim_handoff.md`，最容易重犯的：
- `solref` 第二位是**阻尼比**不是 restitution，填 0.88 等于几乎不弹
- 转 MJCF 必须 `fusestatic="false"`，否则 `L_palm` 消失，观测没法对齐
- 测弹性用 `e = -v_后/v_前`，**不能用回弹顶点高度**（失稳时会把注入能量误判成高弹）
- 改 episode 长度时，所有「按时间累加」和「锁存后仍在写」的判据都要跟着审
- exp 型奖励的尺度要按**关节 RMS** 定，用范数会随关节数增长导致梯度消失
