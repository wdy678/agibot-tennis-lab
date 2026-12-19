# TL06B 运行报告

## 1. 结论

**Supported · 分支 L50**。身体 50 Hz 下发、接收端分十步线性衔接，原腰腿控制完成 5/5。发送端均值方案在中心张手时腰腿尚有支撑，但左腕请求超限。

合同 [EXP-20261217-TL06B-output](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/frozen/EXP-20261217-TL06B-output.md)，运行 20261217-084506Z_EXP-20261217-TL06B_dispatch。

## 2. 实际执行

UTC 2026-12-17T08:45:07.916410+00:00 至 2026-12-17T08:46:52.113463+00:00。Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。

实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/dispatch.py execute artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch
```

模型 SHA256 57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0。配置 SHA256 5dc8432431bfe752ff7ffc73ccca7920d9923719e538722df23f7a7325a6d66a。脚本、参考与输入哈希见清单。

## 3. 覆盖

开发 seed 1261705，每条件每点一次，正式 0。计划 18，实际启动 13，有物理轨迹 13，未启动 5。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。

| 条件 | 计划 | 启动 | 通过 | 未启动 |
|---|---:|---:|---:|---:|
| C500_A | 1 | 1 | 1 | 0 |
| C500_B | 5 | 5 | 5 | 0 |
| M50_A | 1 | 1 | 0 | 0 |
| M50_B | 5 | 0 | 0 | 5 |
| L50_A | 1 | 1 | 1 | 0 |
| L50_B | 5 | 5 | 5 | 0 |

## 4. 主要结果

身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。

| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---|---:|---:|---:|---:|
| C500_A | max_feet_mm | 1 | 7.84434 | 7.84434 | 7.84434 |
| C500_A | min_clearance_mm | 1 | 3.67355 | 3.67355 | 3.67355 |
| C500_A | min_forecast_mm | 1 | 3.63101 | 3.63101 | 3.63101 |
| C500_A | peak_ratio | 1 | 0.40823 | 0.40823 | 0.40823 |
| C500_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| C500_B | max_feet_mm | 5 | 7.40731 | 7.52793 | 7.53423 |
| C500_B | min_clearance_mm | 5 | 4.13504 | 4.23108 | 4.01182 |
| C500_B | min_forecast_mm | 5 | 4.11711 | 4.21188 | 3.99454 |
| C500_B | peak_ratio | 5 | 0.42368 | 0.46051 | 0.49036 |
| C500_B | max_jump_rad | 5 | 0.00356 | 0.00356 | 0.00356 |
| C500_B | min_hold_mm | 5 | 149.90438 | 150.01467 | 149.81487 |
| C500_B | max_hold_mm | 5 | 150.61854 | 150.69948 | 150.73945 |
| C500_B | max_slip_mm | 5 | 0.05257 | 0.06888 | 0.08126 |
| C500_B | max_drift_mm | 5 | 0.41104 | 0.52863 | 0.61240 |
| M50_A | max_feet_mm | 1 | 1.60735 | 1.60735 | 1.60735 |
| M50_A | min_clearance_mm | 1 | 58.30938 | 58.30938 | 58.30938 |
| M50_A | min_forecast_mm | 1 | 58.29212 | 58.29212 | 58.29212 |
| M50_A | peak_ratio | 1 | 1.00584 | 1.00584 | 1.00584 |
| M50_A | max_jump_rad | 1 | 0.03561 | 0.03561 | 0.03561 |
| L50_A | max_feet_mm | 1 | 7.99453 | 7.99453 | 7.99453 |
| L50_A | min_clearance_mm | 1 | 3.60511 | 3.60511 | 3.60511 |
| L50_A | min_forecast_mm | 1 | 3.56438 | 3.56438 | 3.56438 |
| L50_A | peak_ratio | 1 | 0.40595 | 0.40595 | 0.40595 |
| L50_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| L50_B | max_feet_mm | 5 | 7.78105 | 8.11476 | 8.20282 |
| L50_B | min_clearance_mm | 5 | 3.95365 | 4.14703 | 3.78424 |
| L50_B | min_forecast_mm | 5 | 3.91358 | 4.11651 | 3.74527 |
| L50_B | peak_ratio | 5 | 0.42808 | 0.46734 | 0.50003 |
| L50_B | max_jump_rad | 5 | 0.00356 | 0.00356 | 0.00356 |
| L50_B | min_hold_mm | 5 | 149.79275 | 149.95745 | 149.59309 |
| L50_B | max_hold_mm | 5 | 150.88179 | 151.13764 | 151.23918 |
| L50_B | max_slip_mm | 5 | 0.05476 | 0.07784 | 0.09458 |
| L50_B | max_drift_mm | 5 | 0.51067 | 0.60191 | 0.61149 |

## 5. 逐点结果

位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。

| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |
|---|---:|---:|---|---|---:|---:|---:|---|
| [C500_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.8443 | 3.6735 | 0.4082 | — |
| [M50_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/M50_smoke_A.npz) | 60 | 0 | E_effort | settle | 1.6074 | 58.3094 | 1.0058 | — |
| [L50_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.9945 | 3.6051 | 0.4060 | — |
| [C500_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.3345 | 4.0118 | 0.4098 | 149.88–150.56 |
| [L50_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.9827 | 4.2369 | 0.4092 | 149.59–150.84 |
| [C500_near_left_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_near_left_B.npz) | 20 | 70 | 通过 | hold | 7.4860 | 4.2651 | 0.4101 | 150.10–150.74 |
| [L50_near_left_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_near_left_B.npz) | 20 | 70 | 通过 | hold | 8.2028 | 3.8650 | 0.4118 | 150.00–150.99 |
| [C500_near_right_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_near_right_B.npz) | 20 | -70 | 通过 | hold | 7.5342 | 4.1060 | 0.4157 | 149.81–150.64 |
| [L50_near_right_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_near_right_B.npz) | 20 | -70 | 通过 | hold | 7.5381 | 3.8699 | 0.4183 | 149.90–150.68 |
| [C500_far_left_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_far_left_B.npz) | 100 | 70 | 通过 | hold | 7.5185 | 4.1801 | 0.4904 | 149.85–150.54 |
| [L50_far_left_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_far_left_B.npz) | 100 | 70 | 通过 | hold | 7.5139 | 3.7842 | 0.5000 | 149.65–150.66 |
| [C500_far_right_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/C500_far_right_B.npz) | 100 | -70 | 通过 | hold | 7.1633 | 4.1121 | 0.3924 | 149.88–150.62 |
| [L50_far_right_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/L50_far_right_B.npz) | 100 | -70 | 通过 | hold | 7.6678 | 4.0122 | 0.4011 | 149.83–151.24 |

## 6. 失败与诊断

M50 在第 10080 步的左腕偏航请求绝对值 6.035 N·m，高于模型 6 N·m。该量是限幅前的请求。L50 每 20 ms 发一个身体目标，每 2 ms 用前一个目标与最新目标做因果线性插值，约滞后一帧。控制内部与反馈仍为 500 Hz。没有低频状态和硬件接口测试。

故障计数为 E_effort × 1。具体终止步及原因见逐回合文件。

## 7. 对照与独立复算

本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。462,085 帧中手桌接触为零，重建身体生效目标最大误差 4.44e-16 rad。

C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。

## 8. 已测与未测

仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/run.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/review.json) · [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/independent.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084506Z_EXP-20261217-TL06B_dispatch/frozen/config.json)

## 10. 收尾

分支 L50 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。
