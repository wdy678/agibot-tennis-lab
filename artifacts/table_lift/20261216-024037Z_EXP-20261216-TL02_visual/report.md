# TL02 ｜ A3 用单张图像定位桌面乒乓球并抓起

## 1. 结论

**Supported，S 分支。** 在 9 个给定球位，A3 每次从相同预抓姿态出发，依据一帧外部仿真相机图像对准球。9/9 抓球均完成 150 mm 目标抬升并连续保持 2 s，另有 1/1 张手对照通过。合计 281034 帧，手桌接触 0 步。保持期间实际抬升 149.169–150.297 mm。

[九个位置同步回放](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/nine_positions.mp4) · [左前方全身与手部近景](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_left_B.mp4)

![初始相机原图的局部及球心标注](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/sight.png)

## 2. 实际执行

- [合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261216-TL02-visual-pick.md)。编号为 `20261216-024037Z_EXP-20261216-TL02_visual`。采集时间 2026-12-16 02:40:38–02:43:25 UTC，166.63 s。git_available=false。单进程 seed 1261602，无附加噪声，Python 3.11.16、MuJoCo 3.1.6、NumPy 1.26.0。17 项测试通过，含原判据、静态图像、关节限位、固定图像估计时更改真值的指令不变性检查。
- 运行命令为 `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/visual_run.py --execute artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual`，以 EGL 渲染初始图像。原 TL01-R2 二进制模型和控制、判据原件均通过哈希核查。只调整渲染近裁剪平面及显示选项。动力学仍用原 implicitfast、浮动骨盆、独立对齐的拇指、0.25 ms 步长、2 ms 控制周期。无训练、无重试、无正式验证。实验前冻结清单 SHA256 为 62fc229ef520ebc405d01ffc7a1de47e0aa2b66ea3ab985be4a214aa4c7ac3fe。
- 每回合开始时以 640×480 固定彩色相机观察，按颜色、尺寸、长宽比、填充率剔除手指，唯一球形区域的质心结合已知半径与球心平面反投影到桌面。相机在模型外部，仿真没有增加相机实体。手臂和腰部根据图像估计在 16 个高度求解几何修正，起始 0.25 s 后逐渐加入平移，至 1.45 s 完成。机器人初始 54 维姿态逐回合相同。保留指球法向力反馈和仿真垂直滑移反馈。
- 水平目标只来自图像。球心水平真值用于初始化、定位误差核查及位移判定，未传入抓取目标。实际执行沿用 R2 的静置、接触、试提、持稳、双足及全程避桌判据。无控制端回写球或机器人状态。无执行偏差。

## 3. 覆盖

| 阶段 | 计划 | 实际通过/完整 | 缺失 |
|---|---:|---:|---:|
| 张手对照 A | 1 | 1/1 | 0 |
| 首次抓取 B | 1 | 1/1 | 0 |
| 另八个位置 B | 8 | 8/8 | 0 |

A 和首次 B 的球位相同。原始坐标基准为世界系 (660,240,780) mm，偏移沿桌面前后 X ±10 mm、左右 Y ±25 mm，另有首次抓取偏移 (−5,+12.5) mm。每个球位抓取一次，未抽取随机样本。分母包含全部抓取回合。

## 4. 主要结果

| 验收项目 | 复算结果 | 判定 |
|---|---|---|
| 图像定位误差 ≤0.5 mm | 9 次抓取均值 0.113 mm，P90 0.127 mm，最大 0.1332 mm | 通过 |
| 五指和手掌全程不触桌，净空 ≥2 mm | 10 回合零接触，最低 3.650 mm，抓球回合最低 4.068 mm | 通过 |
| 支撑、位移、无其他辅助接触 | 每个连续 50 ms 窗口双足均有支持，脚水平位移最大 7.583 mm 以内 | 通过 |
| 试提前球偏移 ≤5 mm，三指各 ≥0.02 N 连续 50 ms | 试提前水平偏移最大 0.907 mm 以内，九次均建立三指支承 | 通过 |
| 试提稳定 200 ms，升高 7–13 mm | 最低 8.885 mm，最高 10.457 mm | 通过 |
| 离桌后不得回桌、不得失持 | 回桌和失持均 0 步，20 ms 窗口对握覆盖率最低 100% | 通过 |
| 指球穿入 ≤1 mm | 最大 0.081 mm 以内 | 通过 |
| 球心升高 140–160 mm 连续 2 s | 保持段 149.169–150.297 mm，全部满 8000 步 | 通过 |
| 保持时掌内滑移 ≤3 mm，水平漂移 ≤5 mm | 掌内最大滑移均值 0.0176 mm、P90 0.0191 mm、最差 0.02045 mm，水平漂移最差 0.469 mm 以内 | 通过 |

净空以最高白线 z=761 mm 为基准，覆盖指根、指尖标志、外观网格与碰撞网格。仿真中的亚毫米数值不用于推断真实传感精度。

## 5. 逐球位结果

各列单位 mm。点开位置名读取逐物理步状态，点开定位误差查看未标注的相机输入。

| 位置 | 初始 X、Y | 定位误差 | 最低净空 | 保持段升高范围 |
|---|---|---:|---:|---:|
| [张手对照](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/smoke_A.npz) | 655、252.5 | [0.121](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/smoke_A_rgb.png) | 3.650 | 不适用 |
| [首次抓取](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/smoke_B.npz) | 655、252.5 | [0.121](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/smoke_B_rgb.png) | 4.295 | 149.489–150.228 |
| [左](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/left_B.npz) | 660、265 | [0.123](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/left_B_rgb.png) | 4.246 | 149.570–150.119 |
| [右](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/right_B.npz) | 660、215 | [0.109](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/right_B_rgb.png) | 4.379 | 149.600–150.191 |
| [近](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_B.npz) | 650、240 | [0.133](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_B_rgb.png) | 4.245 | 149.326–150.242 |
| [远](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_B.npz) | 670、240 | [0.115](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_B_rgb.png) | 4.068 | 149.169–150.282 |
| [近左](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_left_B.npz) | 650、265 | [0.100](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_left_B_rgb.png) | 4.152 | 149.398–150.121 |
| [近右](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_right_B.npz) | 650、215 | [0.102](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/near_right_B_rgb.png) | 4.388 | 149.575–150.073 |
| [远左](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_left_B.npz) | 670、265 | [0.126](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_left_B_rgb.png) | 4.132 | 149.432–150.205 |
| [远右](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_right_B.npz) | 670、215 | [0.090](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/far_right_B_rgb.png) | 4.212 | 149.605–150.297 |

## 6. 失败原因与诊断

无失败、无漏测指定位置。最小抓球净空出现在正前方球位，定位误差最大发生于最近的球位。各项均保留逐回合原始记录。固定标定、无遮挡和已知球面高度有利于定位。各位置仅一次，无法单独估计重复性。

## 7. 对照与复核

同球位 A/B 前 8001 帧状态逐项相同，张手时没有手球接触，闭合后 B 成功抓起。9 个位置若一直猜原中心，初始水平误差平均 21.241 mm。这个数只用于定位对照，未测固定目标控制器在相同位置的实际抓球成功率。

`visual_run.py --verify` 重新读取原图，核对图像估计、目标、文件哈希、每一步判据与汇总。`visual_review.py` 单独根据几何体对、实际指力、球心、掌位和足底支持复算。A 只观察到双脚与地面、球与桌面接触。B 另有拇指、食指、无名指末节与球的接触。两次检查均通过。

## 8. 已测和未测

本次只代表规划区域内的 9 个静止球位，未证明连续覆盖、整桌范围、不同光照、遮挡、相机标定漂移、移动球、无仿真反馈或真机。未使用正式留出数据。未改项目基线或已有发球配置。

## 9. 原始证据

- [清单](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/manifest.json) 和 [采集日志](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/run.log)
- [回合索引](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/episodes.json)、[确定性汇总](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/metrics.json)、[复核日志](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/verify.log)、[接触与保持复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/review.json)
- [图像定位](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/frozen/locate.py)、[腰臂控制](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/frozen/retarget.py)、[运行入口](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/frozen/visual_run.py)、[配置](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/frozen/config.json)、[模型](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-024037Z_EXP-20261216-TL02_visual/frozen/model.mjb)

## 10. 处置

按 S 分支结束，不扩大采样。本轮为开发证据，保留版本，不更新 PROJECT_STATUS.md 的正式阶段判断。进一步验证应独立于本批，例如在未见位置加入相机标定偏差。
