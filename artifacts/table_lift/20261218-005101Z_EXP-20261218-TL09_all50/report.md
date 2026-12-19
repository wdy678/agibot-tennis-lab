# A3 桌面拾球 | 50 Hz 控制方式选择

## 1. 结论

**Supported · 分支 S**。中心限幅保持 ZL 和插值 R 均通过 A/B。直接保持 Z 在伸手时拇指力矩请求超限。选择 ZL 做跨版本复测。

[EXP-20261218-TL09-all50](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261218-TL09-all50.md) · 20261218-005101Z_EXP-20261218-TL09_all50

## 2. 实际执行

运行时间 2026-12-18T00:51:02.332699+00:00 至 2026-12-18T00:52:15.005841+00:00，UTC。git_available=false。Python 3.11.16、NumPy 1.26.0。开发 seed 1261809。无正式留出评测。

在 env_isaaclab 中执行，复跑须另取输出路径。

```bash
source scripts/table_lift/whole50_env.sh
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/whole50_run.py develop artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50 Z ZL R
```

使用 TL05 的自由基座模型，沿用 TL00 的拇指碰撞对齐。球自由运动，无手球绑定、骨盆固定或附加平衡力。踝关节距桌边 59.5 cm。先静立 0.4 s，再从髋部附近伸手 2 s，连续下探、三指闭合、试提、抬升与保持。控制器根据水平质心误差、速度、双足载荷和关节状态计算支撑补偿及踝部目标，腰部偏航与左臂按初始球位求逆解。未训练强化学习策略。

身体 31 路与左手 10 路同一帧下发。20 ms 一次的输入包括仿真浮基、关节位姿与速度、上一物理步的双足载荷及拇指、食指、无名指法向载荷。四次连续采样均 ≥0.02 N 才试提。独立物理判据仍用 4 kHz 轨迹和原物理触发时钟。控制阶段不使用球真值、未来轨迹和评测事件。模拟定位器仅用初始场景生成一对带时间戳的消息。

Z 和 ZL 在两帧间保持 41 个目标，ZL 依据当前 PD 请求限制目标。R 仅在接收端每 2 ms 作因果插值。这一功能在硬件上未经确认。


## 3. 覆盖

计划 6 回合，启动 5，物理轨迹 5 条。未启动 Z_smoke_B。正式样本 0。协议执行未更改验收阈值。

重新从原始记录核对 155,253 个物理帧和 1,945 个控制周期。逐帧重建接触载荷、判定阶段和终止条件，逐包复算输入、控制目标和生效值。生效值最大绝对误差 2.22e-16 rad。

## 4. 主要结果

每组完整分母包含定位、逆解及物理失败。张手单列。原判据包括站立、足移 ≤10 mm、净空和预测净空 ≥2 mm、力矩请求不超模型限值、真实三指接触、试提、无掉落、抬升 140–160 mm 连续 2 s、保持期滑移 ≤3 mm、水平漂移 ≤5 mm。

各版本每桶仅一次，均值、P90、最差值均为原值。Z 的 B 因 A 失败按计划未启动。ZL、R 各通过 A 1/1 及 B 1/1。

## 5. 逐目标结果

深度和横向偏移单位为 mm，横向正值向机器人左侧。偏差组复用中心实际位置。空项表示未进入对应阶段。

| 回合 | 深度 | 横向 | 结果 | 足移 mm | 净空 mm | 保持 s | 请求峰值占比 |
|---|---:|---:|---|---:|---:|---:|---:|
| Z_smoke_A | 60 | 0 | E_effort | 0.638 | 58.240 | 0.000 | 1.045 |
| ZL_smoke_A | 60 | 0 | 通过 | 7.444 | 3.681 | 2.000 | 0.823 |
| ZL_smoke_B | 60 | 0 | 通过 | 7.538 | 3.953 | 2.000 | 0.823 |
| R_smoke_A | 60 | 0 | 通过 | 7.992 | 3.579 | 2.000 | 0.411 |
| R_smoke_B | 60 | 0 | 通过 | 7.893 | 4.198 | 2.000 | 0.413 |

## 6. 失败原因与诊断

Z 在 0.820 s 请求拇指外展 0.6147 N·m，模型上限 0.588 N·m。按约定停止。

## 7. 对照与选择

限幅保持 ZL 避免该次超限。插值 R 在中心同样通过，硬件插值能力未知。选择无需接收端插值的 ZL。后续 TL10 独立发现 ZL 的指速超限，本次成功仅对应任务门槛。

## 8. 已测与未测

仅使用离线 ROS 2 Humble CDR 模拟 /ball/point 和 /P1/pose。假设 P1 已对齐骨盆、无定位时延。没有运行 VRPN、DDS 或师兄仓库的适配器，没有实测遮挡、延迟、噪声、关节零位、底层 PD、真实手指力与足底支持。没有运行 Isaac/PhysX、原厂部署总线或实机。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/metrics.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/run.log)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/review.json)
- [points.csv](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261218-005101Z_EXP-20261218-TL09_all50/points.csv)

## 10. 后续

停在本次开发判读。核实真实输入、关节限值和延迟后再决定迁移安排。维持发球 PROJECT_STATUS.md 和正式基线不变。
