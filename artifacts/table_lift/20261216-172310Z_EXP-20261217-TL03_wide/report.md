# TL03 ｜ 从原预抓姿态扩大视觉抓球范围

## 1. 结论

**Supported，S 分支**。13/13 次抓球通过，中心张手对照 1/1 通过。392,590 帧含各自初始帧，手桌接触 0 步。仅适用于已测开发点。

## 2. 实际执行

- [实验合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261217-TL03-wide.md)，运行编号 `20261216-172310Z_EXP-20261217-TL03_wide`。
- `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/wide.py execute artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide`
- 主机 UTC 2026-12-16T17:23:11.742415+00:00 至 2026-12-16T17:27:07.895293+00:00，动力学 236.08 s。合同编号按会话日期，运行目录按主机 UTC 生成。
- git_available=false，Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0。0.25 ms 积分，2 ms 控制，单进程。输入、姿态、控制器 SHA256 见 [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/manifest.json)。模型 `57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0`，配置 `80f532dcf0869aefe7bc76c3aca5fa11ef3b9830099078f8d8c4e9226d35851b`。
- 浮动骨盆、独立拇指碰撞对齐模型、固定外部相机、单帧橙球图像。无训练、无重试或验收门槛变动。实际运行与本合同一致。

## 3. 覆盖

开发 seed 1261703。中心 A、B 各 1/1，screen 抓取 12/12，每球位一次 B。总计 14/14，未启动 0，缺桶 0，正式评测 0。抓取全部计入分母，无幸存者筛选。

## 4. 主要结果

| 验收项 | 全部抓取中的最差值或范围 | 判定 |
|---|---:|---|
| 定位 ≤0.5 mm | 0.2187 mm | 通过 |
| 零触桌，实际与预测净空 ≥2 mm | 3.944 / 3.930 mm | 通过 |
| 50 ms 窗口足底支持，足位移 ≤10 mm | 7.676 mm | 通过 |
| 试提前三指各 ≥0.02 N 满 50 ms，水平偏移 ≤5 mm | 0.888 mm | 通过 |
| 试提 200 ms，升高 7–13 mm | 8.804–10.333 mm | 通过 |
| 离桌后失持和回桌均 0，20 ms 对握 ≥95% | 0 步，100.0% | 通过 |
| 指球穿入 ≤1 mm | 0.0800 mm | 通过 |
| 保持段升高 140–160 mm，连续 2 s | 149.212–150.431 mm，满 2 s | 通过 |
| 掌内滑移 ≤3 mm，水平漂移 ≤5 mm | 0.0216 / 0.5234 mm | 通过 |

各值按每回合统计后汇总。下表仅含抓取，单位 mm。完整分阶段统计见 metrics.json。

| 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---:|---:|---:|---:|
| 最低净空 | 13 | 4.2187 | 4.3874 | 3.9436 |
| 定位误差 | 13 | 0.1183 | 0.1938 | 0.2187 |
| 最大滑移 | 13 | 0.0182 | 0.0202 | 0.0216 |
| 最大漂移 | 13 | 0.3741 | 0.4937 | 0.5234 |

## 5. 逐桶原件

XY 相对 (660,240) mm，单位 mm。点开文件名可查逐物理步记录。

| 原始轨迹 | 偏移 X，Y | 定位误差 | 最低净空 | 保持段升高 | 结果 |
|---|---:|---:|---:|---:|---|
| [smoke_A.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/smoke_A.npz) | +0，+0 | 0.1478 | 3.905 | 张手对照 | 通过 |
| [smoke_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/smoke_B.npz) | +0，+0 | 0.1478 | 4.389 | 149.528–150.201 | 通过 |
| [left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/left_B.npz) | +0，+70 | 0.2053 | 4.340 | 149.466–150.220 | 通过 |
| [right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/right_B.npz) | +0，-70 | 0.0712 | 3.998 | 149.212–150.431 | 通过 |
| [near_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/near_B.npz) | -40，+0 | 0.1115 | 4.128 | 149.508–150.109 | 通过 |
| [far_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/far_B.npz) | +40，+0 | 0.1082 | 3.944 | 149.477–150.146 | 通过 |
| [near_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/near_left_B.npz) | -40，+70 | 0.2187 | 4.265 | 149.528–150.091 | 通过 |
| [near_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/near_right_B.npz) | -40，-70 | 0.0670 | 4.226 | 149.357–150.284 | 通过 |
| [far_left_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/far_left_B.npz) | +40，+70 | 0.1391 | 4.168 | 149.439–150.191 | 通过 |
| [far_right_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/far_right_B.npz) | +40，-70 | 0.0509 | 4.433 | 149.503–150.244 | 通过 |
| [draw1_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/draw1_B.npz) | -27，+7 | 0.0790 | 4.336 | 149.526–150.275 | 通过 |
| [draw2_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/draw2_B.npz) | -12，+16 | 0.1260 | 4.073 | 149.512–150.166 | 通过 |
| [draw3_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/draw3_B.npz) | -10，-40 | 0.0973 | 4.164 | 149.526–150.192 | 通过 |
| [draw4_B.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/draw4_B.npz) | +0，+42 | 0.1163 | 4.379 | 149.547–150.070 | 通过 |

## 6. 失败原因与诊断

无任务失败、缺帧或异常。所有回合最低点均在左手食指。离线复算按完整物理步接触对、真实球心、手掌姿态及脚部轨迹独立验证。

## 7. 对照与消融

中心张手与抓取在合拢前逐步相同，张手无手球接触，最低净空 3.905 mm，球最大升高 0.0024 mm。
只改变初始球位。四个抽样点与九个网格点共同用于开发，未估计随机成功率。

## 8. 已测和未测

已测单一初始姿态与固定静止球、理想标定和仿真压力。未测真实桌高误差、运动球、低频触觉闭环、噪声、独立随机验证、硬件、放球或收手。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/run.log) · [verify.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/verify.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/review.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-172310Z_EXP-20261217-TL03_wide/frozen/config.json)



## 10. 后续

S 分支，停止本合同。仅开发证据，不更新 PROJECT_STATUS.md。正式基线、实机和追加采样需另行决定。
