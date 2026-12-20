# A3 桌面抓球实验报告 · MuJoCo 与 PhysX

**中心点在两个引擎都能抓起并保持 2 秒。五个位置中，两个引擎共同通过了三个。** 本轮在试提开始后小幅增加手指闭合行程，解决了本次中心对照在 PhysX 中抬升到 4.33 cm 时失去接触的问题。两处远端球位仍有提前试提。证据等级为 **Supported**，命中 [TL20 合同](../contracts/EXP-20261220-TL20-retain.md) 的 **M 分支**，未达到五点全部通过的目标。

[中心动作视频，9.43 秒](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/center_side_by_side.mp4) · [视频关键帧](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/center_preview.png) · [全部 18 条结果](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/episodes.json) · [控制器](../../../scripts/table_lift/retain50.py) · [运行与复核](#运行与复核)

![五个测试球位在 MuJoCo 和 PhysX 的判定与终止高度](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/five_points.png)

## 结果怎么读

相同的控制器分别与 MuJoCo 3.1.6 和 SAPIEN 3.0.2 的 PhysX CPU 独立闭环运行。视频用 MuJoCo 统一渲染两端各自的状态。每端每点只有一次开发运行，中心参与了参数选择。四角在选定参数后才运行，**四角共同通过 2/4**。没有测量点间区域，也没有独立重复试验可用来估计成功概率。

| 球位 | 距近桌边 | 相对中心横移 | MuJoCo | PhysX |
|---|---:|---:|---|---|
| 中心 smoke | 6 cm | 0 | 通过 | 通过 |
| p00 | 2 cm | −7 cm | 通过 | 通过 |
| p02 | 2 cm | +7 cm | 通过 | 通过 |
| p06 | 10 cm | −7 cm | 提前 70 ms | 通过 |
| p08 | 10 cm | +7 cm | 通过 | 提前 28 ms |
| 全部 | | | **4/5** | **4/5** |

所选控制器的 10 条记录都把球抬到了约 15 cm 并保持 2 s，终止高度为 149.79–150.14 mm。所有记录通过了站立、净空和关节限制检查。按照原判据，试提时机也必须合格。两次提前试提都计失败。

**为什么画面上成功了还判失败？** 控制器每 20 ms 采样一次，连续四次收到三指各 ≥0.02 N 就触发试提。离线验收要求三指连续 50 ms 达标，由 4 kHz 物理帧检查，再对齐到 2 ms 的判定时刻。四个采样点之间可能短暂低于阈值。

| 失败记录 | 试提指令 | 验收允许时刻 | 最后四次反馈之间的低力记录 |
|---|---:|---:|---|
| MuJoCo p06 | 5.280 s | 5.350 s | 拇指 5 帧，最低 0.0061 N。食指 2 帧，最低 0.0181 N |
| PhysX p08 | 5.240 s | 5.268 s | 拇指 2 帧，最低 0 N |

## 控制和对照

- **腰腿与上肢**采用自由基座模型。用参考姿态、重力与速度补偿、估计质心位置和双足载荷分配修正关节目标，手臂另做末端跟踪修正。控制器基于模型和反馈，没有训练腰腿强化学习策略。见[全身控制](../../../scripts/table_lift/whole50.py)和[手指变化率限制](../../../scripts/table_lift/slew50.py)。
- **身体 31 轴、左手 10 轴和状态反馈**均为 50 Hz，关节目标在更新之间保持。低层仿真根据位置和速度计算驱动力。动捕输入为合成的静态 `/ball/point` 和 `/P1/pose`。基座状态、足载和指力均来自仿真。没有实测定位、传输或量程误差。
- **接触模型**沿用 [TL19](../../../scripts/table_lift/common_tips.py)。两端以半径 2 mm 的局部球面处理拇指、食指、无名指末节和球的接触，保留手桌碰撞网格，球自由运动。结论仅适用于这个接触模型。历史 [TL16 五点](../../../artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/metrics.json) 的两端指尖几何不同，不能用两轮的五点差值估计本轮改动的收益。
- **本次唯一干预**在试提开始后用 160 ms 五次平滑曲线叠加固定行程。触发当帧及以前，四档中心抓球指令在各自引擎内完全相同。张手和原控制器共四条中心记录与 [TL19 原始结果](../../../artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/episodes.json) 一致。

| 中心档位 | 相对原闭合行程的增量 | MuJoCo | PhysX | PhysX 食指峰值 |
|---|---:|---|---|---:|
| p17 原参数 | 0 | 通过 | 抬升 43.27 mm 时失力 | 3.383 N |
| r03 | 0.003 | 通过 | 保持 1.101 s 后失力 | 3.949 N |
| **r06** | **0.006** | **通过** | **通过** | **4.625 N** |
| r09 | 0.009 | 通过 | 通过 | 4.979 N |

失力指离桌后首次全手接触力归零，按协议立即停止，没有继续观测球是否落地。原预紧比例为 0.017。选取双端中心通过的最小增量 0.006，最终为 0.023。两端张手各 1 条，中心四档抓球各 2 条，所选四角共 8 条。合计 **18/18**，无重试或缺失。每条独立进程，开发 seed 为 1261912，正式评测 0 条。

## 站立与指力

以下统计覆盖 r06 每端全部五条记录，含两条提前触发记录。峰值比以模型标称上限为分母。保持力取每次末 8,000 个物理帧。

| 指标 | MuJoCo | PhysX |
|---|---:|---:|
| 每条最大足移的均值 / 最坏值 | 7.39 / 7.61 mm | 2.69 / 2.99 mm |
| 全部记录最小手桌净空 | 4.10 mm | 4.93 mm |
| 请求力矩峰值比 / 关节速度峰值比 | 83.23% / 95.52% | 90.35% / 19.74% |
| 中心保持段食指均值 / P95 | 0.097 / 0.098 N | 2.860 / 3.184 N |
| 五点中三指最大单指力 | 0.292 N | 5.121 N |

**指力差异仍然很大。** 若假设一根手指的载荷集中在量程 255 g 的单个触觉单元上，PhysX 中心食指有 205/471 个采样超过这一假设上限，MuJoCo 为 0/471。实际受力分布和设备量程尚未标定。仿真力不能直接设为真机目标。[逐条三指均值、P95 与峰值](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/force_review.json)包含所有完成保持的记录，提前结束者保留全程峰值。

建议下一步先核对触觉包时间戳、每个单元的量程和底层是否能提供采样间的最低力或接触中断标志，再测试更稳妥的试提条件。还需在新控制器下重测定位偏差、关节误差、延迟和丢帧。可先与设备负责人讨论只读采集，当前证据不足以放行整机动作。既有[传感接口调研](20261219_A3-sensors-physx.md)和[关节顺序核对](../../../artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/hand_bundle.json)可作准备。

## 运行与复核

**快速复核**只需 Python 3.11 和 NumPy。从仓库根目录运行，无需 ROS、模拟器或机器人。

```bash
python scripts/table_lift/retain_trace.py
```

脚本核对[文件摘要](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/trace_hashes.json)，从[接触与高度数据](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/contact_4khz.npz)复算三指受力、提前触发、失力和五点汇总。每条轨迹按回合 key 存储，列依次为拇指、食指、中指、无名指、小指、掌心力（N）和球心高度（m），4 kHz 无损提取。预期输出包含 `early 70 ms`、`early 28 ms` 和 `matched ['smoke', 'p00', 'p02']`。该复核仅覆盖上述字段。完整关节状态、原始碰撞和控制包保存在实验工作区，未放入分享包。

**重新仿真**需要 Linux、Python 3.11.16、NumPy 1.26.0、MuJoCo 3.1.6、SAPIEN 3.0.2 和 ROS 2 Humble Python 桥。先按[仓库安装说明](../../../README.md#抓球离线验证)配置环境。以下命令需要正常 Git 克隆，在仓库根目录创建新运行目录。不要用 Python 的 `-O` 选项。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
python scripts/table_lift/restore_center.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/table_lift
python scripts/table_lift/retain_screen.py static
run="artifacts/table_lift/$(date -u +%Y%m%d-%H%M%SZ)_EXP-20261220-TL20_repeat"
python scripts/table_lift/retain_screen.py execute "$run" &&
python scripts/table_lift/retain_review.py "$run"
```

复跑最多 18 条，最多四进程，预留至少 2 GB 轨迹空间。脚本按中心结果决定是否执行四角。快速复核工具针对本次完整 18 条记录。不同环境不保证逐帧相同。原运行于 2026-12-20 13:15–13:17 UTC，基于 `1504b7d` 加当时工作区改动，实际代码摘要以清单为准。本地完整重放检查 664,276 个物理帧和 8,314 个控制周期，重建发送与接收指令的最大误差均为 0 rad。独立导出的分享文件通过 77 项测试、中心记录恢复和静态检查。

[运行清单](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/manifest.json) · [配置](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/frozen/config.json) · [运行日志](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/run.log) · [汇总](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/metrics.json) · [逐帧复核结果](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/review.json) · [全部指标表](../../../artifacts/table_lift/20261220-131511Z_EXP-20261220-TL20_retain/report.md)

历史报告和运行目录内的原始 Markdown 保留了当时的本机路径。本页链接均相对仓库。桌面抓球开发结果不改变发球正式基线，[项目状态页](../PROJECT_STATUS.md)无需更新。
