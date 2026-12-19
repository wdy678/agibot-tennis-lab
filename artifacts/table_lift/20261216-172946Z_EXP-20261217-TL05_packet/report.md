# TL05 ｜ 受限输入与平滑手腕跟踪

## 1. 结论

**Supported，S 分支**。5/5 次抓球通过，中心张手对照 1/1 通过。226,006 帧含各自初始帧，手桌接触 0 步。仅适用于已测开发点。

## 2. 实际执行

- [实验合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261217-TL05-packet.md)，运行编号 `20261216-172946Z_EXP-20261217-TL05_packet`。
- `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/packet_run.py execute artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet`
- 主机 UTC 2026-12-16T17:29:47.621624+00:00 至 2026-12-16T17:32:03.366518+00:00，动力学 135.67 s。合同编号按会话日期，运行目录按主机 UTC 生成。
- git_available=false，Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0。0.25 ms 积分，2 ms 控制，单进程。输入、姿态、控制器 SHA256 见 [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/manifest.json)。模型 `57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0`，配置 `5df0b0f00c5cce9ddbdf3655e59bb83594a2609bcf113f9a9e8239f871ef6470`。
- 浮动骨盆、独立拇指碰撞对齐模型、固定外部相机、单帧橙球图像。无训练、无重试或验收门槛变动。实际运行与本合同一致。

## 3. 覆盖

开发 seed 1261705。中心 A、B 各 1/1，screen 抓取 4/4，每球位一次 B。总计 6/6，未启动 0，缺桶 0，正式评测 0。抓取全部计入分母，无幸存者筛选。

## 4. 主要结果

| 验收项 | 全部抓取中的最差值或范围 | 判定 |
|---|---:|---|
| 定位 ≤0.5 mm | 0.2187 mm | 通过 |
| 零触桌，实际与预测净空 ≥2 mm | 4.012 / 3.995 mm | 通过 |
| 50 ms 窗口足底支持，足位移 ≤10 mm | 7.534 mm | 通过 |
| 试提前三指各 ≥0.02 N 满 50 ms，水平偏移 ≤5 mm | 0.820 mm | 通过 |
| 试提 200 ms，升高 7–13 mm | 8.932–10.864 mm | 通过 |
| 离桌后失持和回桌均 0，20 ms 对握 ≥95% | 0 步，100.0% | 通过 |
| 指球穿入 ≤1 mm | 0.0850 mm | 通过 |
| 保持段升高 140–160 mm，连续 2 s | 149.815–150.739 mm，满 2 s | 通过 |
| 掌内滑移 ≤3 mm，水平漂移 ≤5 mm | 0.0813 / 0.6124 mm | 通过 |

各值按每回合统计后汇总。下表仅含抓取，单位 mm。完整分阶段统计见 metrics.json。

| 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---:|---:|---:|---:|
| 最低净空 | 5 | 4.1350 | 4.2311 | 4.0118 |
| 定位误差 | 5 | 0.1247 | 0.1903 | 0.2187 |
| 最大滑移 | 5 | 0.0526 | 0.0689 | 0.0813 |
| 最大漂移 | 5 | 0.4110 | 0.5286 | 0.6124 |

## 5. 逐桶原件

XY 相对 (660,240) mm，单位 mm。点开文件名可查逐物理步记录。

| 原始轨迹 | 偏移 X，Y | 定位误差 | 最低净空 | 保持段升高 | 结果 |
|---|---:|---:|---:|---:|---|
| [smoke_A.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/smoke_A.npz) | +0，+0 | 0.1478 | 3.674 | 张手对照 | 通过 |
| [smoke_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/smoke_B.npz) | +0，+0 | 0.1478 | 4.012 | 149.875–150.562 | 通过 |
| [near_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/near_left_B.npz) | -40，+70 | 0.2187 | 4.265 | 150.102–150.739 | 通过 |
| [near_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/near_right_B.npz) | -40，-70 | 0.0670 | 4.106 | 149.815–150.640 | 通过 |
| [far_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/far_left_B.npz) | +40，+70 | 0.1391 | 4.180 | 149.846–150.536 | 通过 |
| [far_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/far_right_B.npz) | +40，-70 | 0.0509 | 4.112 | 149.884–150.616 | 通过 |

## 6. 失败原因与诊断

无任务失败、缺帧或异常。所有回合最低点均在左手食指。离线复算按完整物理步接触对、真实球心、手掌姿态及脚部轨迹独立验证。
工程复核通过。[packet_review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/packet_review.json) 从受限输入重算全部 28256 次指令，最大绝对差 0 rad，试提触发一致。41 路全程请求无越限，最大占模型限值 49.04%。[transfer.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/transfer.json) 包括 URDF 比对。

## 7. 对照与消融

中心张手与抓取在合拢前逐步相同，张手无手球接触，最低净空 3.674 mm，球最大升高 0.0016 mm。
相对 TL04 增加 250 ms 平滑衔接，去掉球高反馈，从压力独立触发上提。两项联合改变，未拆分各自贡献。仅覆盖中心和四角。

## 8. 已测和未测

已测单一初始姿态与固定静止球、理想标定和仿真压力。未测真实桌高误差、运动球、低频触觉闭环、噪声、独立随机验证、硬件、放球或收手。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/run.log) · [verify.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/verify.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/review.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/frozen/config.json)

[far_left_B.mp4](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/far_left_B.mp4) · [smoke_A.mp4](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172946Z_EXP-20261217-TL05_packet/smoke_A.mp4)

## 10. 后续

S 分支，停止本合同。仅开发证据，不更新 PROJECT_STATUS.md。正式基线、实机和追加采样需另行决定。
