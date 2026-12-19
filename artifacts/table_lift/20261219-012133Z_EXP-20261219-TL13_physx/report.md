# TL13 跨引擎 Sim2Sim

## 1. 结论
**Supported，分支 F。** EXP-20261219-TL13，20261219-012133Z_EXP-20261219-TL13_physx。PhysX 完成中心张手对照，抓球在闭合期失效。跨引擎抓球未通过。

## 2. 实际执行
目标端为 SAPIEN 3.0.2 的 PhysX CPU，另使用 transforms3d 0.4.2。实际将 tmp/tl12/physx、scripts/table_lift 加到 PYTHONPATH。运行命令均在项目根目录执行。

采样时间为 2026-12-19T01:21:34.631894+00:00 至 2026-12-19T01:22:22.286402+00:00（UTC）。运行时目录尚未初始化 Git，git_available=false。Python 3.11.16、NumPy 1.26.0、MuJoCo 3.1.6。场景、控制器、资产、合同哈希与命令见 manifest.json，配置见 frozen/config.json。

```bash
source scripts/table_lift/whole50_env.sh
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/physx_screen.py execute artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx
```

以上为原始命令记录。复现实验应另取空目录名。首轮离线复核遇到 ROS 2 CDR 对齐字节差异或存档索引类型问题。复核器改为同时比对解码消息及全部非填充字节，并在确认几何编号为整数后转换索引。采样时的原始脚本保留在 frozen。screen_evidence.py 校验采样逻辑与原件的语法树一致。无新采样、门槛变化或数据合并。

## 3. 覆盖
复查 TL11 源端中心原始轨迹 2 条。单开发 seed 1261810，正式 0。目标端中心 A、B 各 1，合计 60,002 个物理帧。B 未过，按合同停止，p00、p02、p06、p08 均未启动。五点覆盖不成立。

## 4–5. 主要指标与逐点结果
初始 72 个碰撞形状，连杆平移最大差 0.000532 mm，姿态最大差 0.00000114 rad，质量、惯量、关节与首条指令通过静态检查。保持原三指接触、试提、抬升与保持门槛。源端和目标端各自统计。

| 中心任务 | MuJoCo 3.1.6 | PhysX | 目标端最大足移 | 目标端手桌最小净空 |
|---|---:|---:|---:|---:|
| A 张手 | 1/1 | 1/1 | 3.04 mm | 4.90 mm |
| B 抓球 | 1/1 | 0/1 | 2.05 mm | 5.02 mm |

PhysX 两次最大足移均值 2.54 mm，最大值 3.04 mm。抓球在 5.40 s 提前停止。目标端速度未超标，显式 PD 请求最高占标称限额 90.48%，未见位置越界、手桌接触和支撑中断。

## 6. 失败与诊断
G_no_grip。PhysX 抓球只记录到拇指 6 帧正向接触冲量，峰值 0.03082 N，其中 2 帧达到 0.02 N。食指、无名指均为 0 帧，未产生试提命令。源端 5.19 s 达到物理三指判据，5.22 s 启动试提。在源端达到夹持条件的时刻，目标端掌心相对源端差约 (−3.86, +0.78, −0.43) mm。可观察到偏差，尚未证明它是失效原因。

![两端指力](contact.png)

## 7. 对照与适配差异
源端动力学与目标端独立。目标端采用自由基座、独立球体、固定肌腱、关节驱动、凸包和接触冲量。两端均按 4 kHz 物理、50 Hz 控制，控制器使用自己的运动学与动力学补偿。目标端仅用 MuJoCo 作控制器模型和离线几何计算。PhysX 采用单精度、32/8 次位置/速度迭代、0.05 mm 接触偏移、零恢复、凸包重烹制、关闭机器人自碰撞。右手椭球用凸包近似。联动和接触解算存在差异。驱动力矩检查是同式计算的请求值，并非读取 PhysX 驱动的实测力矩。

## 8. 已测与未测
单个球位、理想起始定位和理想合成载荷。未测目标端带噪声条件、四角、跨硬件平台或实机。足移只支持本次动作持续期间无越界。

## 9. 原始证据
- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/metrics.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/run.log)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/review.json)
- [samples50.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/samples50.npz)
- [sample_index.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/sample_index.json)

目标端 P_smoke_A.npz、P_smoke_B.npz 位于同目录。源端原始位置见 TL11 的 episodes.json。复算使用原始接触冲量、传感包、控制命令和关节轨迹。

## 10. 下一步
未通过。下一项建议单独研究闭合时抓握中心位置偏差与有效接触几何，保留既有门槛。不更新发球 PROJECT_STATUS.md，不做真机或 PPO。
