# A3 桌面抓球的 Sim2Sim 进度与真机沟通要点

**Supported。** 已执行一轮五点跨引擎验证和一轮中心点接触模型对照。两轮均未通过预设的整体验收条件。可以开始和设备负责人沟通真机准备。当前证据不足以直接执行整机抓球。

## 适合直接发给师兄的说明

> 师兄，我把 A3 身体、左手和关节反馈都设成了 50 Hz，用同一套控制器在 MuJoCo 和 PhysX 做了抓球 Sim2Sim。五个球位每点各跑一次，MuJoCo 全过，PhysX 加指尖内接球后只过中心。后来把两端的指尖接触都统一成局部球面，PhysX 在抬升 4.3 厘米时出现失力，按规则停了。现在用的是合成动捕输入。我想先跟你对一下真机接口和现场测试流程，能不能一起看一下怎样只读录一段关节、IMU、足底和手指反馈？后面做动作前还需要确认哪些保护条件？

## 结果及其含义

同一控制器分别与两个独立动力学引擎闭环交互，每端按自身状态生成后续命令。自由基座，左手物理夹持，自由球，控制和反馈 50 Hz，物理 4 kHz。静态合成起始定位沿用 /ball/point 与 /P1/pose 消息。没有运行真实动捕，也未连接机器人。PhysX 由 SAPIEN CPU 运行，未在 Isaac Lab 中测试。

| 项目 | MuJoCo | PhysX | 判读 |
|---|---|---|---|
| [TL16 五点](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/report.md) | 网格指端 5/5 | 网格加内接球 1/5 | 同点双端通过 1/5，分支 F |
| [TL18 首次受力](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/report.md) | 三指同凸包对照 | 8 种设置中 0 种三指全部达标 | 33 个探针，分支 F，未选用新缩放设置 |
| [TL19 中心抓球](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/report.md) | 单一局部球面 1/1 | 单一局部球面 0/1 | 中心配对失败，未放行四角，分支 F |

TL16 的 PhysX 原网格此前在 [TL14F](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/report.md) 的中心四档中均失败。TL19 的两个张手对照通过，抓球记录均未触发站立或关节限位保护。不同接触模型下的成绩不合并。每格只有一个开发样本，不能估计真实成功率。单指球形对照只支持首次受力位置接近。此前 [TL15 传输试验](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-094849Z_EXP-20261220-TL15_receiver/report.md)中存在计划延迟和丢帧时的力矩与推球失败。TL19 未复测扰动。

![中心抓球时序图](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/center_event.png)

PhysX 在末次反馈后 1.5 ms 出现全手接触力归零，首次触发即停止，未观察到下一周期。没有证据证明球已经落地或 50 Hz 是原因。事后取同一段 5.5 至 6.4 s，MuJoCo 和 PhysX 的食指平均力分别为 0.095 N 和 2.125 N。实机触觉尚未标定，不能据此指定真机握力。

## 向师兄确认的重点

1. **接口与权限。** 50 Hz 指令由哪一层接收，身体与手能否同步？关节名称、顺序、单位、控制模式、PD 增益管理、超时与控制权交接如何规定？[现有两套离线关节顺序](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/hand_bundle.json)不同，设备映射以实际 SDK 为准。
2. **只读数据。** 能否先拿到站立日志或由师兄协助只读记录？希望含时间戳、关节位置与速度、IMU、可用的足底载荷和指尖触觉，了解时间同步、量程和缺帧行为。确认基座位姿与联动关节如何获得。同步核对真实动捕坐标、消息和延迟。
3. **现场条件。** 请设备负责人说明实际的站立保障、急停、防跌保护、控制退出和复位流程，以及动作测试须由谁批准、现场怎样安排。此处仅列沟通事项，没有发出硬件命令。

## 原始记录与复核

- TL18 的[局部轨迹索引](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/episodes.json)、[复核](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/review.json)与[配置](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/manifest.json)。
- TL19 的[整机轨迹索引](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/episodes.json)、[控制与验收回放](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/review.json)、[逐帧接触核对](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/contact_audit.json)与[配置](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/manifest.json)。
- [本地测试记录](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/tests.log)共 72 项通过。独立复核 8,176 个局部物理步和 140,058 个整机物理帧、1,754 个控制周期。脚本、合同和原始证据仅在本地。未训练、未上机，发球基线和 PROJECT_STATUS.md 不变。
