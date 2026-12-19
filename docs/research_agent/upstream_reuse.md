# 上游复用清单：SuperMimic / SONIC → A3 左手桌面拾球

```yaml
document_id: UPSTREAM-REUSE-20261130-A3-PICKUP
updated: 2026-11-30
timezone: Asia/Shanghai
status: Stage A inventory (no upstream code fetched or executed)
parent_handoff: docs/research_agent/A3_PICKUP_AGENT_HANDOFF.md
contract: docs/research_agent/contracts/EXP-20261130-PICKUP-001-contact-feasibility.md
workspace: /data/wdy/Projects/agibot_tennis_lab
git_available: false
```

## 0. 结论先行

1. 本地没有 SuperMimic、SONIC/GR00T-WholeBodyControl 或 mjlab 的 checkout；本次没有获取、编译或执行任何上游代码。因此本文是**锁定版本的复用/借鉴计划与已核对符号表**，不是"已经集成"的证据。
2. 计划复用 SuperMimic 的训练骨干（采集—世界模型拟合—想象 rollout—actor/critic 更新、replay、网络、表示基类、runner、入口脚本）；A3 身体、OmniHand、球和拾取任务需要新增适配。
3. SONIC 只借鉴两点设计：**当前状态＋参考目标决定动作**、**身体/手臂运动与手部闭合分层**。不移植 G1 几何、token/VLA、大预训练或模型权重。
4. 环境不兼容：SuperMimic 要求 Python `>=3.13,<3.14` 且依赖 `mjlab`；本地只有 Python 3.11.16，无 mjlab、无 Python 3.13、无 uv。正式接入训练前需要用户另行批准新环境。
5. 许可证：SuperMimic 为 Apache-2.0。SONIC 仓库在 GitHub 元数据中为 `Other / NOASSERTION`；上游自述为源代码 Apache-2.0、模型权重 NVIDIA Open Model License（2026-11-30 会话核查；正式复制代码或权重前须按锁定 commit 的 LICENSE/README 复核）。
6. 本阶段没有修改上游或本地任何源码；合同 `EXP-20261130-PICKUP-001` 仍为 `Draft`。

## 1. 版本锁定

| 上游 | URL | 锁定版本 | 日期 | 许可证 | 本地位置 | 本动作中的角色 |
|---|---|---|---|---|---|---|
| SuperMimic | https://github.com/HybridRobotics/supermimic | `main` @ `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` | author date 2026-11-19 | Apache-2.0（`pyproject.toml`） | 未 checkout | 训练骨干（复用代码） |
| SONIC / GR00T-WholeBodyControl | https://github.com/NVlabs/GR00T-WholeBodyControl | `main` @ `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda` | 2026-11-03 | GitHub: `Other / NOASSERTION`；上游自述双许可（源码 Apache-2.0，权重 NVIDIA Open Model License） | 未 checkout | 控制设计参考（只借鉴） |

核查方式：GitHub API 读取 commit/tree、raw 文件读取 `pyproject.toml`、`envs/world_model_env.py`、`replay_buffer.py`、`tasks/task_spec.py`、`policy/g1_decoupled_whole_body_policy.py`；符号行号来自 2026-11-30 的 `grep '^class |^def '` 与 raw 文件核对。路径与符号在正式接入前必须按上述 commit 重新核对。

## 2. SuperMimic 文件级复用表

"复用方式"列为计划，不是已执行。正式接入时优先扩展配置/组合模块，不照着论文重写 learner/runner。

| 上游文件（`src/supermimic/`） | 已核对符号（2026-11-30） | 在本动作中的职责 | 复用方式 | 预期最小改动 | 风险/待核 |
|---|---|---|---|---|---|
| `learners/wm_learner.py` | `WorldModelLearnerCfg` (L25)、`WorldModelLearner` (L46) | 世界模型拟合 | 直接复用 | A3+球状态维度、损失尺度、窗口 mask | 状态字段与量纲需对齐 |
| `learners/policy_learner.py` | `BpttPolicyLearnerCfg` (L22)、`ActorCriticPolicyLearnerCfg` (L34)、`gae_returns` (L39)、`BpttPolicyLearner` (L61)、`ActorCriticPolicyLearner` (L149) | 想象 rollout 内的策略/价值更新 | 直接复用 | 动作维度（7+2~3）与终止权重 | 冻结 WM 权重、梯度穿过前向 |
| `replay_buffer.py` | `FieldSpec` (L8)、`ReplayBuffer` (L16)、`insert` (L43)、`sample_causal` (L54)、`sample` (L96) | 转移/窗口采样 | 直接复用 | schema 增加 A3/球/手/阶段字段；核对 episode 边界 | `sample_causal` 不得跨 episode |
| `models.py` | `_CudaGraphNormalization` (L15)、`build_mlp` (L31)、`Dynamics` (L46)、`MultiEncoderAE` (L104) | 动力学/编码网络 | 复用实现，配置尺寸 | 输入/输出维度；历史帧与 critic 输入 | 不默认增加复杂结构 |
| `representations.py` | `StateRepresentation` (L240)、`GenCoordRepresentation` (L453)、`MaxCoordRepresentation` (L596)、`create_representation` (L56)、`NUM_GOAL_FRAMES=10`、`GOAL_FRAME_STRIDE=5`、`goal_window_indices` (L173)、`motion_goal_window` (L192)、`motion_anchor_window` (L203)、`assemble_anchor_window` (L213)、`extract_actor_goal` (L141)、`term_major_to_temporal` (L123) | 状态打包、积分、可微 FK、预测观察/奖励/终止 | 新增 A3 子类/配置 | 浮动基座+31 身体+10 主动手+6 mimic+球；四元数/自由体/限位 | 上游目标是运动跟踪；拾取奖励/终止需新实现 |
| `envs/world_model_env.py` | `WorldModelEnv` (L21)、`sample_start` (L146)；构造参数 `dynamics, representation, env, task_specs, history_length, termination_softness`；obs = `history (B,H,obs_dim)` + `critic` + `goal_<name>` | 模型内观察、奖励、终止 | 复用类，配置/子类适配 | A3 环境包装、goal 组织、奖励/终止代理 | 不能读取真实 MuJoCo 未来接触 |
| `runners/supermimic_runner.py` | `SupermimicRunnerCfg` (L51)、`WorldModel` (L90)、`build_world_model` (L112)、`build_actor` (L174)、`load_wandb_checkpoint` (L196)、`Ratio` (L205)、`SupermimicRunner` (L224) | 采集—拟合—想象—更新循环、checkpoint | 复用，薄封装 | A3 env/task 注册、日志字段、checkpoint 元数据 | 不重构主循环 |
| `tasks/task_spec.py` | `TaskSpec` (L57)、`ContinuousGoalSpec` (L29)、`DiscreteGoalSpec` (L40)、`build_actor_obs_td` (L71)、`make_motion_task` (L85)、`make_velocity_task` (L99)、`VelocityTaskCfg` (L182)、`TasksCfg` (L196)、`resolve_task_specs` (L202) | 任务绑定、goal 宽度与编码路由 | 新增 pickup task | `TaskSpec.goal_dim` 与 goal 构造函数 | `task_specs[0]` 必须是 motion 的断言需调整/满足 |
| `tasks/env_cfgs.py` | `gencoord_env_cfg` (L162)、`maxcoord_env_cfg` (L203) 及观测项工厂 | 环境配置模板 | 新增 A3 配置，保留 G1 | 增加 `a3_pickup_env_cfg()`（仅追加） | 不改变原 G1 配置行为 |
| `scripts/train.py`、`scripts/play.py`、`scripts/train_utils.py`、`scripts/benchmark.py`、`scripts/viewers.py` | 入口/工具 | 训练、回放、评测入口 | 复用或薄封装 | 增加 A3 配置名与输出目录 | 未运行前不写"可运行命令" |
| `runners/reset_sampling.py`、`runners/run_config.py`、`runners/exporter.py` | 状态初始化、运行配置、导出 | 阶段初始化/导出 | 先审后复用 | 球位/臂初始角采样；导出仅辅助 | 不能把中间状态初始化当评测起点 |
| `utils/analytic_ik.py`、`utils/tracking_reward.py`、`utils/gencoord_helpers.py`、`utils/maxcoord_helpers.py`、`utils/helpers.py`、`utils/logger.py`、`utils/wandb_artifacts.py`、`learners/learner_utils.py`、`sim_context.py` | 工具/辅助 | 参考跟踪、IK、日志 | 先审后复用 | 视接口而定 | `analytic_ik` 是上游用途，不能假定适配 A3 |

## 3. SONIC 借鉴表

| 上游文件（`decoupled_wbc/control/`） | 已核对符号 | 借鉴内容 | 不借鉴/不移植 |
|---|---|---|---|
| `policy/g1_decoupled_whole_body_policy.py` | `G1DecoupledWholeBodyPolicy`；`set_observation` (L29)、`set_goal` (L34)、`get_action` (L86)、`handle_keyboard_button` (L157)、`activate_policy` (L164) | "当前状态＋参考目标 → 动作"的接口分层；上身命令与下身 RL 动作通过索引解耦，骨盆由下半身控制 | G1 关节索引、具体控制器、键盘/VLA 交互 |
| `envs/g1/g1_hand.py` | `G1ThreeFingerHand` | 手部作为独立接口：关节组、动作映射、夹爪/手命令转换 | 三指几何；A3 是 OmniHand 五指 10 主动+6 从动 |
| `envs/g1/g1_body.py` | `G1Body` | 身体状态/动作打包抽象 | G1 自由度与资产 |
| `envs/robocasa/utils/robocasa_env.py` | `Gr00tLocomanipRoboCasaEnv` | 身体/夹爪命令转换与任务环境组织方式 | RoboCasa 场景、物体与任务 |
| `robot_model/model_data/g1/lift_box_43dof.xml`、`pnp_bottle_43dof.xml`、`pnp_cube_43dof.xml` | 43-DOF 示范任务模型 | 下游操作任务的资产组织参考 | G1 模型、权重、任务示范 |

设计边界：第一版可如实命名为"SuperMimic 代码适配 + SONIC 控制设计借鉴"。若没有复制 SONIC 源码，不写成已集成两套训练算法或模型融合。

## 4. 最小补丁与集成策略（计划）

1. **上游尽量不改**：A3 专用代码放在本地 `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/pickup/` 与独立 adapter 模块；上游只加配置/注册的**追加式**入口。
2. 若上游缺少注册钩子，才做最小补丁；每个补丁记录：目标 commit、文件、行号上下文、diff、理由、回归命令。补丁文件放 `upstream/patches/`（正式接入时创建），不覆盖上游源码历史。
3. 必须保持 G1 原配置可运行：接入后至少做一次上游原任务 smoke（加载配置/构造 env/单步），证明没有破坏原行为。
4. 本地旧 drop-serve 文件、资产、reference bank、JSON 和历史报告一律不改；pickup 只新增独立 scene/cfg/env/脚本/run 目录。
5. 环境隔离：SuperMimic 需要 Python 3.13 + mjlab；本地 3.11.16 环境不能直接装。正式训练前由用户批准新建独立环境（或在用户指定的上游 checkout 中运行），不升级现有 Isaac 环境。
6. 许可合规：复制 SuperMimic 源文件时保留 Apache-2.0 LICENSE/NOTICE 并标注修改；SONIC 若只借鉴设计则不复制代码/权重；若后续复制源码，按锁定 commit 的许可证执行并登记。

## 5. A3 新增内容（相对上游）

| 新增内容 | 说明 | 上游对应位置 |
|---|---|---|
| A3/OmniHand 状态与动作映射 | 31 身体 DOF、左臂 7、左手 10 主动+6 mimic、球 6 DOF；名称解析而非硬编码 | `tasks/env_cfgs.py`、`tasks/task_spec.py` |
| A3 表示与可微 FK | 浮动基座/关节/自由球积分；腕/指尖/球位置由预测状态计算 | `representations.py` |
| 拾取 goal/reward/termination | 阶段目标、接近/接触/抬升/保持奖励；真实判据与模型代理分开 | `envs/world_model_env.py`、`representations.py` |
| 程序教师与参考导出 | 抓姿 IK、限速接近、接触反馈闭指、微抬；只导出真实执行成功的轨迹 | 上游无对应；本地新增 |
| 评测与记录 | 完整 episode 分母、阶段通过、球高/持稳/接触/碰撞/滑移、视频辅助 | 本地新增 |
| 多球场景处理 | pickup scene 明确使用 `toss_ball`；桌面资产自带 `pingpong_ball` 在 keyframe 中停放到远处，不参与任务 | 场景层新增，不改旧资产 |

## 6. 已核对的上游接口要点（供 A3 适配）

- `WorldModelEnv.__init__(dynamics, representation, env, task_specs, history_length, termination_softness)`；`task_specs[0].name == "motion"` 是硬断言。A3 若把 pickup 作为主任务，需要在本地子类中放松/改写该断言，而不是伪造一个 motion task。
- `TaskSpec` 由 `goal_dim`、`extract_training_goal`、`goal_specs`、`build_inference_goal_obs`、`precompute_replay_goal` 组成；`build_actor_obs_td` 生成 `history` + 可选 `critic` + `goal_<name>`。A3 的 `goal_pickup` 应走同一路径，避免另造观察管线。
- `ReplayBuffer` 要求 schema 含 `terminated`/`truncated`；`sample_causal` 以当前帧结尾采样窗口。多步窗口不得跨 episode，reset 后状态不能作为上一集末状态。
- `SupermimicRunner` 的主循环符号已核对；正式接入时先跑通"采集→拟合→想象→更新"各一段，再谈成功率。
- 上游依赖 `mjlab`；不能把本地 `device=cuda` 当作 GPU 物理。CPU MuJoCo 可做首轮，训练提速另议。

## 7. 未验证项与下一步

- 未获取上游源码、未安装 mjlab、未构造上游环境、未运行任何上游单元/训练。
- 未验证 SuperMimic 在当前 A3 资产上的状态维度、表示/FK 扩展点是否足够；接入时必须先做 0-episode 的构造/单步/梯度检查。
- 未验证 SONIC `set_observation/set_goal/get_action` 是否可直接作为 A3 策略边界；当前只作为设计模板。
- 下一步的最小工作：在用户批准 A0 后，先交付 `frozen_setup.json` 与静态检查；上游接入属于 Stage D，需另行批准环境与预算。
