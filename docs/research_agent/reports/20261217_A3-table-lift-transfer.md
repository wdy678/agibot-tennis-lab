# A3 桌面拾球与真机准备复核

**Supported。** 已在 MuJoCo 从站立连续伸手，抓起静止球并保持。建议保留 TL04 作为范围参照，用 TL05 做离线传感器对接。**当前真机动作 NO-GO**。没有读取实体设备、发布指令或改变正式基线。

[TL05 全身与近景](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/far_left_B.mp4) · [同版空手对照](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/smoke_A.mp4) · [TL04 九点同步](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/nine_positions.mp4)

## 证据边界

| 版本 | 实测范围 | 抓取 | 另计张手 | 抓取最低净空 | 保持期抬升 |
|---|---|---:|---:|---:|---:|
| [TL03](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/report.md) 预抓起步 | 9 个网格点和 4 个开发抽样点 | 13/13 | 1/1 | 3.944 mm | 149.212–150.431 mm |
| [TL04](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/report.md) 自然站立起步 | 同 13 点 | 13/13 | 1/1 | 4.018 mm | 149.324–150.346 mm |
| [TL05](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/report.md) 平滑控制、去掉球高反馈 | 中心和四角 | 5/5 | 1/1 | 4.012 mm | 149.815–150.739 mm |

三个独立合同均命中 S，覆盖完整。34 回合合计 1,145,458 帧，手桌接触为零。每版的完整性、接触、持稳、双足和几何判据都从记录复查。各版数据不合并估计成功率。23 条本地单元与静态测试通过。运行目录按机器 UTC，合同编号按会话日期。无 Git，按哈希绑定输入和代码。

以世界系 (660,240) mm 为中心，X、Y 偏移从 ±10、±25 mm 扩至 ±40、±70 mm。9 个网格位置加 4 个抽样点仅支撑指定位置，未测全桌、连续覆盖率和最大可达边界。用户未指定起始关节值，采用骨盆直立、膝微屈、左肘自然弯曲、手在左髋前侧、右手持拍。0.4 s 站稳，2 s 伸手，左腕前移约 438 mm，随后沿用下探、闭合、试提、抬升与保持，状态连续。未做行走、放球和收手。

## 已解决的仿真问题

- [TL04 驱动记录复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/transfer.json)中，每回合 2.400 s 的左腕偏航请求绝对值 7.070 N·m，超过 URDF 6 N·m，每次 1 个物理步。模型的关节力矩有限幅，不能把原始请求读作实际输出。
- [TL05 控制器](/data/wdy/Projects/agibot_tennis_lab/scripts/table_lift/packet.py)用 250 ms 逐渐加入手腕补偿。取消球高反馈，以三指法向载荷触发上提。控制端仅接收初始图像定位和模拟的自身状态、脚部及手指传感量。评测器仍用仿真真值判定成功，未替换物理求解器。两项改动联合评测，不能单独归因。
- [TL05 接口复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/packet_review.json)覆盖 28,256 个控制周期，重建指令最大绝对差 0 rad。全程左腕偏航请求峰值 0.650 N·m，所有驱动峰值相对各自 URDF 上限的最大比值 49.04%，关节速度最大占比 20.68%，47 个关节至位置边界最小余量仅约 0.002 rad。详见[关节记录](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/transfer.json)。这些是模型核对，不能代替实物限值。
- **Inferred**。TL05 抓取净空相对 2 mm 门槛只余约 2.01 mm，张手仅余约 1.67 mm。几何、定位和跟踪误差可能耗尽这部分空间。该差值不构成硬件允许误差。

## 真机仍需的证据与建议顺序

| 顺序 | 当前缺口 | 应先取得的结果 |
|---|---|---|
| 1 | [仓库配置](/data/wdy/Projects/agibot_tennis_lab/deploy/src/models/bin/cfg/a3_pingpong_iceoryx_cfg.yaml)为 sim2sim。身体 31 路顺序与本地文件相同，左手 10 路均缺少命令及状态映射，另有 6 个联动关节 | 按具体 A3 和 OmniHand 硬件版本，取 SDK 接口定义和只读状态日志。逐项确认控制模式、关节名、方向、零位、单位、联动、时间戳、权限和限值。核对厂商平衡控制与本地全身控制的所有权 |
| 2 | 当前配置未提供手指或双足载荷。该事实不说明实物没有这些传感器 | 对拇指、食指、无名指和双足核对可观测量，测零漂、噪声、采样率、延迟和同步。当前依赖每指 ≥0.02 N 持续 50 ms 才能试提，保持载荷约 0.1 N。若实物不支持，先设计并验证替代观测 |
| 3 | 外部单帧 RGB、固定球心平面与理想标定，仿真中使用浮动基座位姿和速度 | 取得相机内外参、畸变、真实桌面平面、基座位姿估计及误差分布。对照实物确认四个拇指碰撞件的朝向、指尖形状、摩擦及柔顺性。用独立量测核对净空 |
| 4 | 真实控制周期、延迟抖动与接触变化未测 | 用同步日志先做只读回放，按实测误差在仿真独立验证全部目标、丢帧与传感异常。TL05 尚缺其他 8 个开发点。验证未识别、失持、超限时的停止及恢复处理 |
| 5 | 未做现场风险评估、硬件保护验证和厂商验收 | 由现场负责人与厂家确认隔离、防跌、急停、通信中断保护、控制切换和受控试验条件，再单独批准硬件测试。参考 [OSHA 机器人系统安全技术手册第 VII–VIII 节](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)的一般风险评估与验证原则。具体要求以实物及现场规定为准 |

[关节映射表](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/joint_map.csv)中，qpos、qvel 为模拟器索引，sim_actuator 是驱动索引。缺失字段保持空白，不能把 47 行顺序直接当驱动顺序。现有配置使用基础模型 a3_pingpong.xml。尚无证据证明这些话题与实机 SDK 等价。

## 离线接入工具

[shadow.py](/data/wdy/Projects/agibot_tennis_lab/scripts/table_lift/shadow.py)只读取本地同步文件，不连接设备，不输出关节命令文件。[示例输入](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/shadow_input.npz)来自 TL05 中心抓取，剔除了球轨迹、动作和评测信息，保留初始视觉估计。[核对结果](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/shadow_check.json)为 4,690 次指令一致。样例仅演示格式和确定性回放。

| NPZ 字段 | 内容 |
|---|---|
| joints | 47 个关节名，按 joint_map.csv 逐行排列 |
| time_ns，q，v | 从零起每 2 ms。q 为世界系骨盆位置 m、四元数 wxyz 与 47 关节角 rad。v 为模型约定的 6 维基座速度及 47 角速度 rad/s |
| xy_m | 以桌面为参照的初始球心世界 XY 估计，单位 m |
| support_N | 两列左、右脚支持力，初值为零，其余取当前控制时刻之前最后一个子步 |
| pressure_ns，pressure_N | 每 0.25 ms 一行，三列顺序为拇指、食指、无名指法向力 N。N 个控制时刻对应 8(N−1) 行载荷 |

示例在仓库根目录下运行，依赖本地 env_isaaclab 和已冻结模型。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python -B scripts/table_lift/shadow.py --read /data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/shadow_input.npz
```

工具要求同步时间基准。原始硬件日志应另存，不能将插值数据视作实测高频信号。对 TL05 五次抓取的原压力记录，每 8 个样本取一个，遍历 8 种起始相位。若仅按 500 Hz 连续 25 个样本计数，首次满足的样本比原上提时刻早 0.25–8 ms。该离线诊断同时受到采样跨度和控制对齐影响，未进行降频闭环试验。

## 原始证据

- [TL03 逐回合](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/episodes.json) · [TL04 逐回合](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/episodes.json) · [TL05 逐回合](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/episodes.json)
- [TL03 独立复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/review.json) · [TL04 独立复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/review.json) · [TL05 独立复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/review.json)
- [TL05 原始轨迹例](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/far_left_B.npz) · [控制器输入验证](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/verify.log) · [接口核对脚本](/data/wdy/Projects/agibot_tennis_lab/scripts/table_lift/transfer_audit.py)

**结论范围**。仅开发运行，不建议改变 PROJECT_STATUS.md。未批准或执行真机动作，未训练、未改变正式验收标准、旧资产和历史结果。
