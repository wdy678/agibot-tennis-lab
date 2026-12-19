# TL08C 运行报告

## 1. 结论

**Supported · 分支 N**。原站位与前移 1 cm 在同一批新球位均为 9/12，常规 6/6，远端 3/6。两者失败点相同，未复现扩展收益。

合同 [EXP-20261217-TL08C-newpoints](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/frozen/EXP-20261217-TL08C-newpoints.md)，运行 20261217-085652Z_EXP-20261217-TL08C_newpoints。

## 2. 实际执行

UTC 2026-12-17T08:56:54.604371+00:00 至 2026-12-17T08:59:10.994245+00:00。Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。

实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/newpoints.py execute artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints
```

模型 SHA256 57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0。配置 SHA256 dedddb257654171d7ce14a10a6a6ecbc52f8827354bfa6fe6e632bc767488ad0。脚本、参考与输入哈希见清单。

## 3. 覆盖

开发 seed 1261709，每条件每点一次，正式 0。计划 28，实际启动 28，有物理轨迹 22，未启动 0。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。

| 条件 | 计划 | 启动 | 通过 | 未启动 |
|---|---:|---:|---:|---:|
| G0_A | 1 | 1 | 1 | 0 |
| G0_B | 13 | 13 | 10 | 0 |
| G10_A | 1 | 1 | 1 | 0 |
| G10_B | 13 | 13 | 10 | 0 |

表内包含中心检查。扣除各组中心 B 后，以下主分析仅含新点。

## 4. 主要结果

身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。

| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---|---:|---:|---:|---:|
| G0_B | max_feet_mm | 9 | 7.64620 | 7.80291 | 7.80787 |
| G0_B | min_clearance_mm | 9 | 4.21924 | 4.42100 | 3.96957 |
| G0_B | min_forecast_mm | 9 | 4.19277 | 4.38668 | 3.94134 |
| G0_B | peak_ratio | 9 | 0.50788 | 0.73186 | 0.77124 |
| G0_B | max_jump_rad | 9 | 0.00356 | 0.00356 | 0.00356 |
| G0_B | min_hold_mm | 9 | 149.73548 | 149.91128 | 149.39846 |
| G0_B | max_hold_mm | 9 | 150.85800 | 151.05245 | 151.13216 |
| G0_B | max_slip_mm | 9 | 0.05226 | 0.06246 | 0.09727 |
| G0_B | max_drift_mm | 9 | 0.67232 | 0.89440 | 1.03358 |
| G10_B | max_feet_mm | 9 | 7.66860 | 7.89047 | 7.94194 |
| G10_B | min_clearance_mm | 9 | 4.18793 | 4.34173 | 3.81879 |
| G10_B | min_forecast_mm | 9 | 4.16143 | 4.31635 | 3.78883 |
| G10_B | peak_ratio | 9 | 0.48802 | 0.66868 | 0.69618 |
| G10_B | max_jump_rad | 9 | 0.00356 | 0.00356 | 0.00356 |
| G10_B | min_hold_mm | 9 | 149.87873 | 150.07331 | 149.66054 |
| G10_B | max_hold_mm | 9 | 151.01162 | 151.20759 | 151.27569 |
| G10_B | max_slip_mm | 9 | 0.06670 | 0.09403 | 0.10377 |
| G10_B | max_drift_mm | 9 | 0.79155 | 1.01620 | 1.16366 |

## 5. 逐点结果

位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。

| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |
|---|---:|---:|---|---|---:|---:|---:|---|
| [G0_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.9945 | 3.6051 | 0.4060 | — |
| [G10_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_smoke_A.npz) | 60 | 0 | 通过 | hold | 8.0821 | 3.6351 | 0.4091 | — |
| [G0_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.9827 | 4.2369 | 0.4092 | 149.59–150.84 |
| [G10_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.7924 | 4.1060 | 0.4107 | 149.73–151.67 |
| [G0_near1_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near1_B.npz) | 48 | -44 | 通过 | hold | 7.6436 | 4.2101 | 0.4129 | 150.25–151.13 |
| [G10_near1_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near1_B.npz) | 48 | -44 | 通过 | hold | 7.5626 | 4.0604 | 0.4167 | 149.78–150.97 |
| [G0_near2_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near2_B.npz) | 33 | 19 | 通过 | hold | 7.8079 | 3.9696 | 0.4134 | 149.50–150.77 |
| [G10_near2_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near2_B.npz) | 33 | 19 | 通过 | hold | 7.9419 | 4.2934 | 0.4151 | 149.66–150.82 |
| [G0_near3_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near3_B.npz) | 39 | 46 | 通过 | hold | 7.6358 | 4.3914 | 0.4148 | 149.40–150.69 |
| [G10_near3_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near3_B.npz) | 39 | 46 | 通过 | hold | 7.6706 | 4.1585 | 0.4129 | 149.78–150.73 |
| [G0_near4_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near4_B.npz) | 74 | -66 | 通过 | hold | 7.7321 | 4.2299 | 0.4094 | 149.83–150.92 |
| [G10_near4_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near4_B.npz) | 74 | -66 | 通过 | hold | 7.7918 | 3.8188 | 0.4086 | 149.80–150.94 |
| [G0_near5_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near5_B.npz) | 98 | -8 | 通过 | hold | 7.7554 | 4.1239 | 0.3993 | 149.77–150.62 |
| [G10_near5_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near5_B.npz) | 98 | -8 | 通过 | hold | 7.7809 | 4.1833 | 0.3958 | 149.91–150.91 |
| [G0_near6_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_near6_B.npz) | 77 | 55 | 通过 | hold | 7.4851 | 4.2366 | 0.3943 | 149.79–150.98 |
| [G10_near6_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_near6_B.npz) | 77 | 55 | 通过 | hold | 7.8776 | 4.2364 | 0.3968 | 149.76–151.19 |
| [G0_far1_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far1_B.npz) | 153 | -61 | 通过 | hold | 7.8017 | 4.1524 | 0.6336 | 149.71–151.03 |
| [G10_far1_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far1_B.npz) | 153 | -61 | 通过 | hold | 7.2783 | 4.5352 | 0.5883 | 150.26–151.09 |
| [G0_far2_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far2_B.npz) | 160 | 18 | 通过 | hold | 7.2185 | 4.1200 | 0.7712 | 149.69–150.82 |
| [G10_far2_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far2_B.npz) | 160 | 18 | 通过 | hold | 7.6595 | 4.2549 | 0.6962 | 149.93–151.19 |
| [G0_far3_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far3_B.npz) | 152 | 27 | 通过 | hold | 7.7357 | 4.5393 | 0.7220 | 149.67–150.76 |
| [G10_far3_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far3_B.npz) | 152 | 27 | 通过 | hold | 7.4542 | 4.1505 | 0.6618 | 150.03–151.28 |
| [G0_far4_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far4_B_rgb.png) | 177 | -70 | V_detection | 预检查 | — | — | — | — |
| [G10_far4_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far4_B_rgb.png) | 177 | -70 | V_detection | 预检查 | — | — | — | — |
| [G0_far5_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far5_B_rgb.png) | 178 | 14 | K_ik | 预检查 | — | — | — | — |
| [G10_far5_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far5_B_rgb.png) | 178 | 14 | K_ik | 预检查 | — | — | — | — |
| [G0_far6_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G0_far6_B_rgb.png) | 178 | 39 | K_ik | 预检查 | — | — | — | — |
| [G10_far6_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/G10_far6_B_rgb.png) | 178 | 39 | K_ik | 预检查 | — | — | — | — |

## 6. 失败与诊断

两个站位的 far4 均未识别，far5、far6 均未通过当前逆解检查。每组 12 个新位置中 9 个进入动力学并完成。分母包含这三次前置失败。中心两次仅作流程检查。没有新增或丢失，结果不支持 1 cm 前移普遍提升覆盖。

故障计数为 V_detection × 2、K_ik × 4。具体终止步及原因见逐回合文件。

## 7. 对照与独立复算

本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。827,158 帧中手桌接触为零，重建身体生效目标最大误差 4.44e-16 rad。

C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。

## 8. 已测与未测

仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/run.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/review.json) · [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/independent.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085652Z_EXP-20261217-TL08C_newpoints/frozen/config.json)

## 10. 收尾

分支 N 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。
