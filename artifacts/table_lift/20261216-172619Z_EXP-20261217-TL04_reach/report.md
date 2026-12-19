# TL04 ｜ 从直立屈肘姿态连续伸手提球

## 1. 结论

**Supported，S 分支**。13/13 次抓球通过，中心张手对照 1/1 通过。526,862 帧含各自初始帧，手桌接触 0 步。仅适用于已测开发点。

## 2. 实际执行

- [实验合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261217-TL04-reach.md)，运行编号 `20261216-172619Z_EXP-20261217-TL04_reach`。
- `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/reach_run.py execute artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach`
- 主机 UTC 2026-12-16T17:26:20.785138+00:00 至 2026-12-16T17:31:30.846593+00:00，动力学 309.99 s。合同编号按会话日期，运行目录按主机 UTC 生成。
- git_available=false，Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0。0.25 ms 积分，2 ms 控制，单进程。输入、姿态、控制器 SHA256 见 [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/manifest.json)。模型 `57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0`，配置 `b720f8c4b71e81bd0732e2b01148926b4c7a30d7c19a2bd18af6b56e054780ad`。
- 浮动骨盆、独立拇指碰撞对齐模型、固定外部相机、单帧橙球图像。无训练、无重试或验收门槛变动。实际运行与本合同一致。

## 3. 覆盖

开发 seed 1261704。中心 A、B 各 1/1，screen 抓取 12/12，每球位一次 B。总计 14/14，未启动 0，缺桶 0，正式评测 0。抓取全部计入分母，无幸存者筛选。

## 4. 主要结果

| 验收项 | 全部抓取中的最差值或范围 | 判定 |
|---|---:|---|
| 定位 ≤0.5 mm | 0.2187 mm | 通过 |
| 零触桌，实际与预测净空 ≥2 mm | 4.018 / 3.988 mm | 通过 |
| 50 ms 窗口足底支持，足位移 ≤10 mm | 7.801 mm | 通过 |
| 试提前三指各 ≥0.02 N 满 50 ms，水平偏移 ≤5 mm | 1.017 mm | 通过 |
| 试提 200 ms，升高 7–13 mm | 9.074–10.309 mm | 通过 |
| 离桌后失持和回桌均 0，20 ms 对握 ≥95% | 0 步，100.0% | 通过 |
| 指球穿入 ≤1 mm | 0.0798 mm | 通过 |
| 保持段升高 140–160 mm，连续 2 s | 149.324–150.346 mm，满 2 s | 通过 |
| 掌内滑移 ≤3 mm，水平漂移 ≤5 mm | 0.0213 / 0.4820 mm | 通过 |

各值按每回合统计后汇总。下表仅含抓取，单位 mm。完整分阶段统计见 metrics.json。

| 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---:|---:|---:|---:|
| 最低净空 | 13 | 4.1598 | 4.2212 | 4.0178 |
| 定位误差 | 13 | 0.1183 | 0.1938 | 0.2187 |
| 最大滑移 | 13 | 0.0184 | 0.0199 | 0.0213 |
| 最大漂移 | 13 | 0.3820 | 0.4746 | 0.4820 |

## 5. 逐桶原件

XY 相对 (660,240) mm，单位 mm。点开文件名可查逐物理步记录。

| 原始轨迹 | 偏移 X，Y | 定位误差 | 最低净空 | 保持段升高 | 结果 |
|---|---:|---:|---:|---:|---|
| [smoke_A.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/smoke_A.npz) | +0，+0 | 0.1478 | 3.700 | 张手对照 | 通过 |
| [smoke_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/smoke_B.npz) | +0，+0 | 0.1478 | 4.201 | 149.480–150.170 | 通过 |
| [left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/left_B.npz) | +0，+70 | 0.2053 | 4.170 | 149.513–150.142 | 通过 |
| [right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/right_B.npz) | +0，-70 | 0.0712 | 4.165 | 149.379–150.219 | 通过 |
| [near_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/near_B.npz) | -40，+0 | 0.1115 | 4.212 | 149.425–150.050 | 通过 |
| [far_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/far_B.npz) | +40，+0 | 0.1082 | 4.211 | 149.507–150.346 | 通过 |
| [near_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/near_left_B.npz) | -40，+70 | 0.2187 | 4.223 | 149.324–150.171 | 通过 |
| [near_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/near_right_B.npz) | -40，-70 | 0.0670 | 4.165 | 149.563–150.188 | 通过 |
| [far_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/far_left_B.npz) | +40，+70 | 0.1391 | 4.018 | 149.382–150.237 | 通过 |
| [far_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/far_right_B.npz) | +40，-70 | 0.0509 | 4.142 | 149.447–150.209 | 通过 |
| [draw1_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/draw1_B.npz) | -27，+7 | 0.0790 | 4.115 | 149.362–150.102 | 通过 |
| [draw2_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/draw2_B.npz) | -12，+16 | 0.1260 | 4.252 | 149.408–150.172 | 通过 |
| [draw3_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/draw3_B.npz) | -10，-40 | 0.0973 | 4.038 | 149.549–150.117 | 通过 |
| [draw4_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/draw4_B.npz) | +0，+42 | 0.1163 | 4.165 | 149.504–150.204 | 通过 |

## 6. 失败原因与诊断

无任务失败、缺帧或异常。所有回合最低点均在左手食指。离线复算按完整物理步接触对、真实球心、手掌姿态及脚部轨迹独立验证。
另有真机准备风险。见 [transfer.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/transfer.json)。14/14 在 2.4 s 时左腕偏航请求峰值 7.070 N·m，超过 URDF 6 N·m，每回合 1 步。模型启用关节限幅，原始请求不等于关节最终施力。该项不在 TL04 抓取验收内，禁止直接向硬件回放。

## 7. 对照与消融

中心张手与抓取在合拢前逐步相同，张手无手球接触，最低净空 3.700 mm，球最大升高 0.0016 mm。
相对 TL03 增加 0.4 s 站稳和 2 s 伸手，双脚支撑窗口连续，运动不中途重置。仅对比同位置，未对起步方式做统计推断。

## 8. 已测和未测

已测单一初始姿态与固定静止球、理想标定和仿真压力。未测真实桌高误差、运动球、低频触觉闭环、噪声、独立随机验证、硬件、放球或收手。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/run.log) · [verify.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/verify.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/review.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/frozen/config.json)

[far_left_B.mp4](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/far_left_B.mp4) · [nine_positions.mp4](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172619Z_EXP-20261217-TL04_reach/nine_positions.mp4)

## 10. 后续

S 分支，停止本合同。仅开发证据，不更新 PROJECT_STATUS.md。正式基线、实机和追加采样需另行决定。
