# A3 桌面拾球 | 50 Hz 身体指令与站位比较

**Supported。** 现有腰腿控制在身体 50 Hz 发送、接收侧每 2 ms 线性插值的仿真中完成原五点拾球。推荐保留原站位为对照，将前移 1 cm 作为远端开发候选。新球位没有显示出普遍优势。

[18 cm 远端抓取视频](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p13_B_50hz.mp4) · [逐点图](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/stance_map.png) · [100 个配对测试记录](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/paired_points.csv)

![站位与新点](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/stance_map.png)

## 控制条件

- 保留原全身参考、双足与水平质心约束、关节 PD、动力学补偿、足底支持反馈和手指闭合逻辑。未训练新腰腿策略。新增脚本仅控制模拟下发、站位坐标和实验记录。
- TL06 的 50 Hz 零阶保持在 2.8555 s 触发球静置检查。球速 5.712 mm/s，高度误差 −0.00141 mm，手未碰球，双脚最大位移 1.704 mm。无法从这次触发推断身体失稳或抓取失败。TL06B 的均值方案在 2.52 s 请求左腕偏航 6.035 N·m，超过模型 6 N·m。两种方案均止于中心张手。
- TL06B 独立试验中，500 Hz 基准和接收侧插值的 50 Hz 方案各自通过中心张手和全部 5 个抓取点。插值方案抓取最大足移 8.203 mm，手桌最低净空 3.784 mm，保持 149.59–151.24 mm 满 2 s。所有身体目标由各自仿真的当前状态生成。接收端从上次发送值到本次发送值作因果插值，约滞后一帧。保持 500 Hz 状态、控制计算与手指目标，4 kHz 物理步及仿真压力。未验证只有 50 Hz 状态回传或只支持保持的硬件。
- 物理门槛与观测窗口保持不变。124 个已启动样本中，97 个具有物理轨迹，27 个止于视觉或逆解。3,462,566 帧逐步复核，未发现手桌接触。样本包含张手、重复中心及不同干预，不合并计算成功率。测试套件 32 项通过。

## 站位与覆盖

站距按左右踝中心连线到桌面近边水平距离计算。每回合独立平移机器人起始位置，固定桌、球、相机和其余初态。用站位平移量将本体和视觉输入转换到控制器局部坐标。各点只运行一次，未测试迈步。深度是球心在桌面上的投影距近边的距离。

| 前移 | 踝到桌边 | 原九点 | 另十点 | 开发点合计 | 最远通过深度 |
|---|---:|---:|---:|---:|---:|
| 0 | 60.5 cm | 9/9 | 5/10 | 14/19 | 16.2 cm |
| 1 cm | 59.5 cm | 9/9 | 6/10 | 15/19 | 18 cm |
| 1.5 cm | 59.0 cm | 未测 | 未测 | 张手对照时静置超限 | 未测 |
| 3 cm | 57.5 cm | 8/9 | 2/10 | 10/19 | 16.2 cm |
| 6 cm | 54.5 cm | 6/9 | 6/10 | 12/19 | 18 cm |

TL08B 以 TL08 的 G0 为已冻结开发参照。前移 1 cm 新增的 p13 位于横向中心，距桌边 18 cm。该点腰部侧倾请求峰值 37.32 N·m，达对应模型上限的 81.13%。全组 15 次有效抓取最小净空 3.697 mm，最大足位移 8.022 mm，保持满 2 s。四个失败点都在视觉检查停止。前移 6 cm 新增同一点，但在近桌边 2 cm 的右侧及中央、6 cm 的右侧损失三点。前移 3 cm 有四次球静置预检查超速，其余失败见逐点表。站近不能保证覆盖单调增加。

**新位置检查命中 N。** 固定 G0 和 G10 后，采用另一个种子按六常规、六远端生成 12 个新球位。两站位均为常规 6/6、远端 3/6，总计 9/12。深度 17.7 cm 横向 −7 cm 的点未定位，深度 17.8 cm 横向 +1.4 和 +3.9 cm 的两点未通过逆解。其余九点实际执行并通过。中心 smoke 单列。前移只在开发样本中显示增益，未建立连续可抓范围或独立成功率。

## 复核与后续

| 合同与分支 | 计划 | 启动 | 逐回合 | 离线复核 |
|---|---:|---:|---|---|
| [TL06 · D](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/report.md) | 12 | 2 | [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/episodes.json) | [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/independent.json) |
| [TL06B · L50](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/report.md) | 18 | 13 | [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/episodes.json) | [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/independent.json) |
| [TL08 · T](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/report.md) | 60 | 60 | [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/episodes.json) | [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/independent.json) |
| [TL08B · S](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/report.md) | 40 | 21 | [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/episodes.json) | [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/independent.json) |
| [TL08C · N](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/report.md) | 28 | 28 | [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/episodes.json) | [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/independent.json) |

协议约定张手或中心失败即停该组。未启动的 34 个样本不作推断。冻结脚本、每条原始会话、配置、命令和失败项详见各报告。另有[离线核查器](/data/wdy/Projects/agibot_tennis_lab/scripts/table_lift/rate_review.py)及[制图脚本](/data/wdy/Projects/agibot_tennis_lab/scripts/table_lift/stance_map.py)。本次结果仅作拾球开发依据，保持旧基线和 PROJECT_STATUS.md 不变。

建议先获取身体状态、下发和驱动生效目标的同步记录，确认 20 ms 指令之间的处理方式、实物反馈频率与延迟。另需核对静置超速的来源、手指反馈、视觉边缘定位和远端逆解约束。本次未接入实物、动捕、实际部署程序或进行训练。
