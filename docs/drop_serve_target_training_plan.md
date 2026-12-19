# A3 落球目标发球训练：完整执行计划

> 日期：2026-11-03  
> 状态：待执行  
> 当前主目标：固定左手落球释放，让右手球拍击中下落球，并根据输入目标控制球过网后的落点。  
> 训练主线：先建立 MuJoCo 可验证基线，再训练 PPO；只有 PPO 达到明确瓶颈后，才评估移植
> `pingpongMJ` 的 world-model + BPTT 方法。

## 0. 给执行 AI 的约束

1. 按本文阶段顺序执行，不要跳过阶段门槛，也不要一开始就启动长时间训练。
2. 每阶段先完成代码、自检和短 smoke test，再报告结果；只有达到完成标准才进入下一阶段。
3. 保留现有 Isaac Lab 任务、历史日志和部署资产，不删除、不覆盖历史实验。
4. `deploy/src/models/bin/cfg/model/a3_pingpong.xml` 是部署侧契约，不得为本任务直接修改。
5. OmniHand MJCF 若需修改，优先修改生成脚本并重建，不手工维护生成后的 XML 分叉。
6. 两个输入 ZIP 是参考资料，不执行其中未知脚本；先做校验、归档和数据提取。
7. 所有未验证结论必须标为“未验证”，仿真结果不得表述为真机结果。
8. 每阶段把命令、配置、随机种子、checkpoint、指标和失败原因写入阶段报告。
9. 如果同一方案连续失败两次，停止盲目调参，先定位是几何、物理、观测、奖励还是算法问题。
10. 本仓库当前不是 Git 仓库。修改前后要保留文件清单和关键文件 SHA256，避免不可追溯覆盖。

## 1. 任务定义与范围

### 1.1 第一阶段真正要做的任务

一次 episode 的流程为：

1. A3 保持站立，左手在固定准备位姿持球；
2. 左手按固定的手指命令释放球，不上抛，球进入可重复的近竖直下落；
3. 右臂策略观察机器人状态、球状态和目标落点；
4. 右拍击中下落球；
5. 球越过球网，并在目标区域落台；
6. 记录接触、过网、落台、落点误差和机器人稳定性。

第一版只训练右臂。左臂、左手释放、头部和其余非必要关节使用固定命令。平衡控制在右臂目标
击球跑通后再开放，避免同时学习释放、击球和站立三个问题。

### 1.2 两种落点口径必须分开

实现时必须提供两种独立评测模式，不能混成一个 success：

- `targeting_v0`：击球后越网，球第一次落在对方台面目标附近。用于最快验证“指哪打哪”。
- `legal_bounce_v1`：击球后先落本方台面，再越网，再落对方台面目标附近。用于后续接近正式发球球路。

当前训练先以 `targeting_v0` 为主，待接触和落点控制稳定后再进入 `legal_bounce_v1`。

### 1.3 规则边界

“直接释放后下落再击球”适合作为控制研究和训练基线，但不是完整的正式乒乓球合法发球流程。
正式规则还涉及向上抛球高度、手掌展示、击球位置和遮挡等要求。本文不把第一阶段结果称为
“规则合法发球”。以后若要参赛，必须另开规则合规阶段，并以当时有效的官方规则原文复核。

### 1.4 本阶段不做

- 不复现 135 cm 上抛轨迹；该资料只归档，留作以后上抛发球或动作先验。
- 不让策略学习抓球或从桌面拾球。
- 不在第一版联合训练左手释放和右臂击球。
- 不先移植 `pingpongMJ` 全套训练器。
- 不做真机下发，不改真机控制参数。
- 不把 ZIP 中的毫米级仿真误差当作真机精度。

## 2. 已有资产与用途

### 2.1 两个输入资料包

原始位置：

```text
data/serve_reference/  # 各自的 source 子目录
├── a3_vertical_drop_web.zip
└── A3_135cm_upward_open_rise_aim_1_20261031.zip
```

用途：

- `a3_vertical_drop_web.zip`：当前主参考。提取左手 10 个主动指关节的 50 Hz 释放命令、
  SDK tick 对照、离手时刻和球路指标。选中候选 154 的名义仿真在 0.25 ms 步长下，下落
  20 cm 横向误差约 0.713 mm；这是仿真结果，不是真机保证。
- `A3_135cm_upward_open_rise_aim_1_20261031.zip`：只归档。以后用于上抛、右拍击球时序、
  双臂参考轨迹和 1 kHz 控制数据分析；本计划不要求复现。

### 2.2 当前仓库可复用资产

- `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_scene.xml`：A3、左 OmniHand、
  右手球拍、球桌和球的 MuJoCo 场景。
- `deploy/src/models/bin/cfg/model_omnihand/pingpong_ball_toss.xml`：抛/落球专用球。
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/`：CPU MuJoCo VecEnv 和
  `rsl_rl` 接口。
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/ball_toss.py`：已有 32 维
  抛球任务，可复用球、手和观测映射，但不能直接作为目标落点任务。
- `source/agibot_tennis_lab/agibot_tennis_lab/tasks/ball_strike/metrics.py`：接触、穿越目标
  平面和落点误差的纯 Torch 指标，可抽取为引擎无关逻辑。
- `source/agibot_tennis_lab/agibot_tennis_lab/tasks/ball_strike/mdp/strike.py`：右拍状态、
  固定下落球、脚本挥拍和目标平面逻辑参考。
- `logs/mujoco_rl/stand_balance_fixed/model_499.pt`：现有 MuJoCo 站立平衡 checkpoint。
- `logs/rsl_rl/agibot_ball_strike/2026-10-25_16-04-20_stage1_fixed_descending/model_2999.pt`：
  历史固定下降球击球训练，仅作对照；必须连同当时 `params/` 配置读取。

### 2.3 与 `pingpongMJ` 的核心差异

| 项目 | 当前仓库 | `pingpongMJ` |
| --- | --- | --- |
| 主要仿真 | CPU MuJoCo 3.1.6，多 `MjData` 线程并行；另有 Isaac Lab | MuJoCo Warp，NVIDIA GPU 大规模并行 |
| 训练算法 | `rsl_rl` PPO | 先拟合可微 world model，再冻结模型，用 32 步 BPTT 训练 actor，critic 做 bootstrap |
| 当前任务 | 抛球、固定下降球击球、站立平衡等分阶段任务 | A3 站定回球/击球，目标来自 HOPE planner |
| actor | PPO MLP，具体结构随历史配置 | 当前 `y07h5` 为 goal encoder + observation-history decoder |
| 输入目标 | 当前落球任务尚无可变落点 goal | 13 维击球 goal，含目标位置、拍速、TTS、站位和正反手 |
| 控制 | 当前 MuJoCo 任务多为 100 Hz；部署链路另有 50 Hz | 29 维 PD 目标，50 Hz |
| 物理随机化 | 当前 MuJoCo 任务较少 | 摩擦、标定偏置、质心、延迟、PD 比例、推力等较完整 |
| 移植成本 | 已经能接现有资产与 PPO | 训练器、state/task、replay、MuJoCo Warp 和数据接口均需移植 |

因此算法顺序定为：先让 PPO 在同一任务上形成可信基线，再用数据判断是否需要 world model。

## 3. 总体里程碑

| 阶段 | 目标 | 训练 |
| --- | --- | --- |
| A | 资料归档、环境审计、指标定义 | 否 |
| B | 在当前模型中复现固定垂直释放 | 否 |
| C | 脚本挥拍打中下落球并得到完整球路 | 否 |
| D | 建立目标条件化 MuJoCo RL 环境与离线测试 | 否 |
| E | PPO 课程训练：接触 → 越网 → 单目标 → 多目标 | 是 |
| F | 开放平衡控制并做扰动随机化 | 是 |
| G | PPO 评测和算法决策 | 否/短实验 |
| H | 可选：world-model + BPTT 对照 | 是，可选 |
| I | 可选：合法球路、联合释放和真机准备 | 是，可选 |

## 4. 阶段 A：归档与环境审计

### A1. 归档两个 ZIP

建议目录：

```text
data/serve_reference/
├── README.md
├── SHA256SUMS
├── vertical_drop/
│   ├── source/a3_vertical_drop_web.zip
│   └── extracted/
└── upward_strike_135cm/
    ├── source/A3_135cm_upward_open_rise_aim_1_20261031.zip
    └── extracted/
```

要求：

- 原 ZIP 原样复制，只读保存；记录原始路径、大小、SHA256、接收日期和用途。
- 解压时保留文件名和目录，不覆盖同名文件。
- `vertical_drop/extracted/` 是当前阶段的数据源；另一个包只归档。
- 不把 50 MB 的 `replay.json` 读入训练循环；先离线转换所需字段。

### A2. 核验解释器和依赖

使用项目指定解释器：

```bash
PY=/data/wdy/miniconda3/envs/env_isaaclab/bin/python
$PY -c "import mujoco, torch; print(mujoco.__version__, torch.__version__)"
```

记录：MuJoCo、Torch、`rsl_rl`、CUDA、CPU 核数和 GPU 信息。不要使用当前不存在的裸 `python`。

### A3. 跑现有自检

至少运行：

```bash
$PY scripts/assets/check_mujoco_pingpong_scene.py
$PY scripts/assets/check_omnihand_mjcf.py
$PY scripts/assets/check_pd_tracking.py
$PY scripts/assets/test_weld_grasp_release.py
$PY scripts/mujoco_rl/check_vecenv.py
$PY scripts/mujoco_rl/check_foot_contact.py
$PY scripts/mujoco_rl/test_ball_toss_env.py
```

输出写入 `artifacts/drop_serve/audit/`。若失败，先修基础设施，不进入阶段 B。

### A4. 逐字段核对环境契约

必须记录：

- 球、球拍正面/手柄、球桌、球网、左右手掌、双脚 body/geom/site 的实际名字；
- 球质量、直径、重力、球拍和球桌接触参数；
- 球桌坐标范围、网平面和网顶高度；
- 右臂 7 关节、平衡 15 关节、左臂 7 关节、手指 10 主动关节的顺序；
- `qpos`、`qvel`、actuator ID，禁止把 `jnt_qposadr` 当 `jnt_dofadr`；
- 物理步长、decimation、策略频率和 actuator 控制语义；
- 当前 VecEnv 实际 observation/action 维数，不照抄过时文档。

### A5. 完成标准

- 两个 ZIP 可追溯归档，校验值已记录；
- 自检全部通过或每个失败都有明确根因和修复记录；
- 生成 `artifacts/drop_serve/audit/environment_contract.json`；
- 明确阶段 D 使用的模型入口和不可修改的部署文件。

## 5. 阶段 B：固定垂直释放基线

### B1. 只复现垂直落球资料

使用以下数据：

- `left_vertical_rad_50hz.csv`：10 个主动手指关节的 rad 命令；
- `left_vertical_ticks_50hz.csv`：SDK tick 对照，仅用于一致性检查；
- `results_summary.json`、`comparison.json`：事件和指标基准；
- `vertical_finer_ball.csv`：0.25 ms 名义球路对照。

不运行网页包中的 `serve.py` 作为训练依赖，网页只用于人工回放。

### B2. 新增数据加载和回放工具

建议新增：

```text
source/agibot_tennis_lab/agibot_tennis_lab/serve_data/vertical_drop.py
scripts/assets/replay_vertical_drop_reference.py
tests/test_vertical_drop_reference.py
```

加载器要求：

- 检查列名、关节顺序、单位、采样率、帧数和时间单调性；
- 只读取 10 个主动关节，从动关节交给 MJCF equality/mimic；
- 明确插值方法。50 Hz 控制点下，物理子步保持最近控制目标或采用与参考一致的平滑曲线；
- 不用 SDK tick 线性猜角度，rad CSV 是控制基准；
- 输出 release command start、实际脱手、下落 20 cm 等事件。

### B3. 持球方式的第一版选择

第一版采用当前已验证的 `grasp_weld` 保证初始持球稳定，但释放不能只按固定 wall-clock 盲关：

1. 回放手指命令；
2. 到参考释放窗口后关闭 weld；
3. 接着依靠 MuJoCo 物理自由下落；
4. 单独记录“weld 关闭时刻”和“实际失接触时刻”。

这只是可控基线。后续可增加无 weld 的真实接触释放对照，但不能阻塞 PPO 主线。

### B4. 评测指标

- 持球阶段球在掌心局部坐标的最大漂移；
- weld 关闭与实际脱手时刻；
- 离手位置和速度；
- 离手横向速度；
- 下落 20 cm 横向误差；
- 是否再次碰手、碰身体或球拍；
- 不同物理步长 0.5/0.25/0.125 ms 的差异；
- 至少 12 组小初始扰动的均值、P90、最大误差。

### B5. 完成标准

- 名义回放能稳定持球、释放并自由下落；
- 无 NaN、无异常穿透、释放后不再次碰手；
- 0.25 ms 下落 20 cm 横向误差目标先定为 `< 5 mm`，不强求逐点复现 ZIP 的 0.713 mm；
- 12 组小扰动最大误差 `< 10 mm`；
- 若未达到，必须报告模型/接触/初始状态差异，不能通过改球轨迹掩盖。

## 6. 阶段 C：脚本击球可达性与完整球路

### C1. 为什么必须先做脚本基线

如果固定落球在右拍工作空间之外，或者球拍接触参数不能把球送过网，PPO 再久也学不出来。
本阶段只回答三个问题：能否打中、能否越网、可达落点范围多大。

### C2. 构造右拍脚本

优先级：

1. 复用当前 `ball_strike` 固定下降球环境和脚本挥拍逻辑；
2. 必要时参考 135 cm 包的右臂轨迹，但不要求复现整包；
3. 用 IK/轨迹优化生成若干不同球拍法向和速度的短挥拍；
4. 不允许通过瞬移球或直接改球速度伪造击球结果。

必须同时给正确的关节位置和速度，确保碰撞求解器看到真实移动球拍。

### C3. 扫描击球可达集

离线扫描：

- 击球时刻；
- 球拍中心位置；
- 球拍线速度和法向；
- 接触恢复/摩擦参数的合理小范围；
- 目标落点 `(target_y, target_x)`；
- 直接越网和本方先反弹两种球路。

输出 `artifacts/drop_serve/scripted_reachability.parquet` 或 CSV，至少包含每次实验的输入、事件序列、
首个落台点、是否碰网和最终状态。

### C4. 完整事件检测

新增引擎无关的事件状态机，建议：

```text
source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py
tests/test_serve_metrics.py
```

事件至少包括：

- `released`
- `racket_contact`
- `valid_racket_contact`
- `near_side_bounce`
- `net_contact`
- `net_cross`
- `far_side_bounce`
- `floor_contact`
- `out_of_bounds`
- `fall`

所有事件锁存前后顺序明确；落点必须用第一次符合条件的台面接触，不能被后续弹跳覆盖。

### C5. 完成标准

- 脚本动作有效击球率 100%（确定性名义条件）；
- 至少存在一组参数使球越网并落到对方台面；
- 得到目标区域的初始可达边界，而不是凭整张球台盲设训练范围；
- `serve_metrics` 离线测试覆盖正常、漏球、碰网、出界、错误事件顺序；
- 若无法越网，先报告所需与实际球拍速度、法向和净空差距，不进入 PPO。

## 7. 阶段 D：目标条件化 MuJoCo RL 环境

### D1. 新建任务，不直接继续膨胀 `ball_toss.py`

建议结构：

```text
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py
scripts/mujoco_rl/train_drop_serve.py
scripts/mujoco_rl/eval_drop_serve.py
tests/test_drop_serve_env.py
```

复用 `MuJoCoVecEnv` 的接口，但在编码前先核实 `ThreadedVecEnv` 是否能接受自定义 env class、reset
和 episode metrics。如果现有包装假定 `StandBalanceEnv`，先做最小通用化。

### D2. 第一版动作空间

课程分两级：

- `right_arm_7d`：只控制右臂 7 个关节。左臂/手指按阶段 B 固定释放，腰腿保持已验证站姿。
- `right_arm_balance_22d`：右臂 7 + 腰腿平衡 15。只有 7D 任务稳定后才开放。

动作采用相对默认/准备位姿的 PD 目标偏移。每个关节 scale 必须由关节范围、速度和脚本挥拍幅度确定，
不能统一拍脑袋设成 0.1。

### D3. 第一版观测

建议策略观测至少包含：

- base angular velocity：3；
- projected gravity：3；
- 受控关节相对默认位置和速度：7+7，或 22+22；
- 球相对球拍的位置和速度，使用球拍局部坐标：3+3；
- 球拍法向或姿态表示：3；
- 目标落点相对球桌中心：2；
- 当前阶段/距预计接触时间：1–2；
- 上一步动作：7 或 22；
- 若开放平衡：左右脚接触力/CoP/接触标志 8。

critic 可以使用 privileged observation：干净球状态、摩擦、延迟、准确接触状态等；actor 不能看到真机
无法提供的信息。所有观测项必须有顺序、单位、归一化和部署可用性表。

### D4. 目标采样

目标定义为对方台面坐标 `(target_x, target_y)`，首版按阶段 C 的可达区域取中心小矩形：

1. 单个固定目标；
2. 三个离散横向目标：左、中、右；
3. 3×3 网格；
4. 可达区域内连续采样；
5. 留出边缘和插值测试点，训练不采样。

不要一开始覆盖整张对方台面。

### D5. reset 与 episode

- 每个 episode 从稳定站姿和固定持球状态开始；
- 释放命令由同一条参考时序驱动；
- 对球、手指、球拍状态先做极小扰动；
- episode 覆盖持球、释放、击球、越网、首次落台和短暂收尾；
- 失败尽早终止：漏球已不可恢复、碰地、出界、机器人摔倒；
- timeout 与真正失败分开，保证 PPO bootstrap 语义正确；
- done 指标必须在 reset 前锁存。

### D6. 完成标准

- 随机动作运行 1,000 个策略步无 NaN、无索引错误；
- 零动作、脚本动作和随机动作三组结果符合预期；
- 同一个脚本动作通过新环境得到与阶段 C 一致的事件序列；
- `rsl_rl` smoke training 5–10 iteration 能保存/加载 checkpoint；
- observation/action/metrics 契约写入 JSON 并有单元测试。

## 8. 阶段 E：PPO 课程训练

### E0. 训练原则

- 先固定随机种子和验证集；训练 reward 与验收指标分开。
- 每一档课程只有上一档达标才提升难度。
- 使用单独 run 目录保存配置快照，不能在同一路径覆盖。
- 每次只改变一个主要因素，并保留对照。

### E1. 课程 1：学会接触

条件：固定释放、固定目标、固定或很小的球状态扰动。

奖励：

- 球拍中心接近预测接触点；
- 球拍法向朝向期望出球方向；
- 球拍接近球时具有合理速度；
- 有效球拍面接触奖励；
- 手柄/手臂碰球、漏球、关节限位和动作突变惩罚。

完成标准：验证集有效球拍面接触率 `>= 90%`，摔倒率 `< 1%`。

### E2. 课程 2：学会向前和越网

在接触奖励上增加：

- 接触后球速朝向 +x；
- 预测过网高度的稠密奖励；
- 实际越网奖励；
- 碰网和越界惩罚。

完成标准：有效接触条件下越网率 `>= 80%`，整体越网率 `>= 70%`。

### E3. 课程 3：固定目标落点

增加第一次对方台面接触的目标误差：

```text
e = ||landing_xy - target_xy||
r_target = exp(-(e / sigma)^2)
```

`sigma` 从 0.30 m 逐步收紧到 0.10–0.15 m。保留事件奖励，避免稀疏落点奖励在早期无梯度。

完成标准：固定目标落台率 `>= 75%`，成功样本平均误差 `<= 0.15 m`。

### E4. 课程 4：离散目标“左中右”

目标作为 observation 输入，均衡采样左、中、右三个点。训练日志必须分目标统计，不能只报总体均值。

完成标准：

- 每个目标落台率 `>= 65%`；
- 每个目标平均误差 `<= 0.18 m`；
- 三个目标的实际平均落点排序正确且置信区间明显分离。

### E5. 课程 5：连续目标

逐步扩展到 3×3 网格和连续可达区域，加入少量释放位置/速度、控制延迟和接触参数随机化。

完成标准：

- 训练区域目标命中半径 0.20 m 的比例 `>= 70%`；
- 留出目标命中比例 `>= 50%`；
- P90 落点误差 `<= 0.25 m`；
- 无目标坍缩，即策略不能把所有目标都打到同一点。

### E6. 奖励审计

每次评测必须输出各项 reward 和真实指标的相关性。若 reward 上升而接触率、越网率或落点误差不改善，
立即判定存在 reward hacking，停止长训并检查：

- 是否靠提前终止减少负奖励；
- 是否用手柄/手臂而非拍面击球；
- 是否只追求球速而忽略方向；
- 是否二次落台覆盖第一次落点；
- 是否通过倒地或异常碰撞给球注入能量；
- 是否目标输入被归一化或坐标系错误破坏。

## 9. 阶段 F：开放平衡控制与随机化

### F1. 从 7D 扩展到 22D

右臂目标控制稳定后，加入 15 个腰腿平衡动作。优先尝试：

1. 加载已有站立 checkpoint 的 actor 特征或做行为蒸馏；
2. 右臂 actor 与平衡 actor 分支后再融合；
3. 若直接拼接导致遗忘，先冻结平衡分支，只训练右臂，再联合微调。

不建议第一版直接做 39D 全身单策略。

### F2. 随机化顺序

逐项加入，并为每项保留关闭对照：

1. 球初始位置和释放时刻；
2. 离手横向/竖直速度；
3. 关节零位偏差和动作延迟；
4. 球拍/球/台面摩擦与恢复；
5. PD 增益比例；
6. base 小姿态和关节初始扰动；
7. 观测噪声；
8. 外部小推力。

随机化范围从当前仿真误差和可测真机数据得到，不能为了“鲁棒”任意放大。

### F3. 完成标准

- 加入随机化后，连续目标命中率相对名义条件下降不超过 20 个百分点；
- 机器人摔倒率 `< 2%`；
- 25 ms 总延迟下仍保持 `>= 50%` 的目标命中率；
- 关节位置、速度、力矩和球拍速度均在约束内。

## 10. 阶段 G：统一评测与算法决策

### G1. 固定评测集

建立不可由训练修改的评测配置：固定随机种子、目标点、初始扰动和随机化级别。至少报告：

- release success rate；
- racket contact rate / valid face contact rate；
- net-cross rate / net-contact rate；
- opponent-table landing rate；
- target hit@10 cm、hit@20 cm、hit@30 cm；
- mean、median、P90 landing error；
- 每个目标或网格单元的误差和成功率；
- fall rate；
- 关节超限、速度和力矩峰值；
- 推理耗时和仿真吞吐。

### G2. PPO 是否足够的决策标准

满足以下条件则暂不移植 world model：

- 有效接触率 `>= 90%`；
- 连续目标命中 20 cm 比例 `>= 70%`；
- 留出目标命中 20 cm 比例 `>= 50%`；
- 随机化后性能下降可接受；
- 样本和训练时间在项目预算内。

考虑 world model 的触发条件：

- PPO 接触率高但落点误差长期平台；
- 奖励需要经过完整球路才有信号，样本效率明显不足；
- 连续目标插值能力差；
- CPU MuJoCo 吞吐成为主要瓶颈；
- 已确认问题不是几何不可达、接触参数错误、目标坐标错误或观测缺失。

## 11. 阶段 H：可选的 world-model + BPTT 对照

### H1. 不直接复制整个 `pingpongMJ`

先写设计文档，明确复用思想而非盲目复制：

- 状态表示：base、受控关节、球、球拍/前向运动所需状态；
- world model 输入：状态、当前动作、上一动作、PD error、随机化上下文；
- world model 输出：规范化状态增量；
- actor 输入与 PPO 完全一致，确保公平比较；
- reward 和 `serve_metrics` 共用；
- replay 数据来自同一个 MuJoCo 任务；
- actor 在冻结 world model 中短时展开，不能让模型误差无限累积。

### H2. 先做模型验证

- 1-step、8-step、32-step 状态误差；
- 球拍位置/速度和球状态的专项误差；
- 接触前、接触中、接触后分段误差；
- rollout 是否保持物理合理；
- 模型预测误差与 actor 利用漏洞的检查。

若接触后的球状态预测不够准，不得用该模型宣称落点优化优于 PPO。

### H3. 公平对照

固定相同：

- 环境和物理参数；
- actor observation、goal 和动作空间；
- 训练数据量或真实仿真步数；
- 评测集和随机种子；
- 网络参数量尽量接近。

比较：命中率、P90 误差、真实 MuJoCo 样本数、训练时长和鲁棒性，而不是只比较训练 reward。

## 12. 阶段 I：后续扩展

### I1. `legal_bounce_v1`

在 `targeting_v0` 成功后切换球路：先本方落台、再过网、再对方落台。新增：

- 本方第一次反弹位置目标；
- 过网高度约束；
- 对方第二落点目标；
- 本方未落台、碰网、第二落点出界的判据。

这仍不等同于完整规则合法，因为第一阶段采用落球释放。

### I2. 联合学习释放

按顺序开放：

1. 手指释放时序的小 residual；
2. 左臂小 residual；
3. 释放和右拍联合微调；
4. 最后才考虑 39D 全身单策略。

每一步都要和固定释放基线对照，证明复杂度带来真实收益。

### I3. 合法上抛发球

届时再使用 135 cm 上抛资料，重新定义上抛、击球和规则判据；这是一条新任务线，不在当前落球训练
中偷偷加入。

### I4. 真机准备

- 明确策略频率、观测来源、坐标系和归一化；
- 导出 ONNX/JIT 并做数值一致性测试；
- 加动作限幅、速度/力矩监控、急停和阶段触发；
- 先做离线真机日志回放，再做低速/小范围试验；
- 真机动作需单独人工批准，本计划不自动执行。

## 13. 产物清单

完成主线 A–G 后应至少得到：

```text
data/serve_reference/                         # 两个资料包及校验信息
source/.../serve_data/vertical_drop.py        # 垂直释放数据加载器
source/.../serve_metrics.py                   # 引擎无关发球事件与落点指标
source/.../mujoco_envs/tasks/drop_serve.py    # 目标条件化落球击球环境
source/.../mujoco_envs/tasks/drop_serve_cfg.py
scripts/assets/replay_vertical_drop_reference.py
scripts/assets/check_drop_serve_scripted.py
scripts/mujoco_rl/train_drop_serve.py
scripts/mujoco_rl/eval_drop_serve.py
tests/test_vertical_drop_reference.py
tests/test_serve_metrics.py
tests/test_drop_serve_env.py
artifacts/drop_serve/audit/
artifacts/drop_serve/scripted/
artifacts/drop_serve/evaluation/
docs/drop_serve_stage_reports/
```

阶段报告至少包括：环境版本、代码/配置 SHA256、命令、随机种子、checkpoint、训练曲线、目标网格图、
失败分类、视频和下一阶段是否通过。

## 14. 推荐执行顺序和时间预算

| 阶段 | 内容 | 预计工程时间，不含长训 |
| --- | --- | --- |
| A | 归档、环境审计、现有自检 | 0.5–1 天 |
| B | 固定垂直释放回放与验证 | 1–2 天 |
| C | 脚本击球与可达落点扫描 | 1–2 天 |
| D | 新 RL 环境、指标和测试 | 2–3 天 |
| E | PPO 课程训练与调参 | 3–7 天，取决于吞吐与收敛 |
| F | 平衡控制和随机化 | 2–4 天 |
| G | 统一评测与算法决策 | 1 天 |
| H | world-model 对照 | 额外 4–8 天，可选 |
| I | 合法球路、联合释放、真机准备 | 后续项目 |

## 15. 第一轮工作包

让 AI 开始执行时，第一轮只做 A 和 B 的准备，不启动 PPO：

1. 创建 `data/serve_reference/` 并归档两个 ZIP、生成 SHA256 和说明；
2. 使用指定解释器跑阶段 A 的自检，生成环境契约；
3. 为垂直落球 CSV 写严格加载器和单元测试；
4. 写固定释放回放脚本，在当前 MJCF 上输出名义轨迹和事件；
5. 对比 ZIP 基准，给出差异归因和阶段 B 是否通过；
6. 在得到阶段 B 报告之前，不修改 RL reward，不启动长时间训练。

第一轮完成后，再按阶段 C 的脚本击球可达性开始下一轮。

## 16. 参考文档

- `docs/mujoco_sim2sim_handoff.md`：当前 MuJoCo 资产、版本、性能和已知坑。
- `docs/mujoco_migration_plan.md`：MuJoCo VecEnv 迁移及站立/足底观测历史。
- `docs/full_serve_plan.md`：较早的完整上抛发球路线；本文件是当前落球目标训练的执行路线。
- `docs/scripted_serve_steps.md`：较早的脚本化上抛击球思路，可用于阶段 C 的接触检查参考。
- `docs/ball_release_stage1.md`：Isaac Lab 上抛任务的历史规格，不是当前落球任务定义。
- 私有仓库 `RL2-PingPong-PRO/pingpongMJ`：world-model + BPTT 方法参考。

