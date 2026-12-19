# TL08B 运行报告

## 1. 结论

**Supported · 分支 S**。前移 1 cm 在同一开发点集保留原 14 个点，新增 p13。前移 1.5 cm 张手时未满足静置约束，抓取全部未启动。

合同 [EXP-20261217-TL08B-fine](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/frozen/EXP-20261217-TL08B-fine.md)，运行 20261217-085347Z_EXP-20261217-TL08B_fine。

## 2. 实际执行

UTC 2026-12-17T08:53:49.441828+00:00 至 2026-12-17T08:55:37.311517+00:00。Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。

实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/fine.py execute artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine
```

模型 SHA256 57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0。配置 SHA256 86a7cfac08ab42161c5a07f92d95ba037eb96bcc7f40039506b95deb62c24714。脚本、参考与输入哈希见清单。

## 3. 覆盖

开发 seed 1261708，每条件每点一次，正式 0。计划 40，实际启动 21，有物理轨迹 17，未启动 19。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。

| 条件 | 计划 | 启动 | 通过 | 未启动 |
|---|---:|---:|---:|---:|
| G10_A | 1 | 1 | 1 | 0 |
| G10_B | 19 | 19 | 15 | 0 |
| G15_A | 1 | 1 | 0 | 0 |
| G15_B | 19 | 0 | 0 | 19 |

## 4. 主要结果

身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。

| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---|---:|---:|---:|---:|
| G10_A | max_feet_mm | 1 | 8.08211 | 8.08211 | 8.08211 |
| G10_A | min_clearance_mm | 1 | 3.63507 | 3.63507 | 3.63507 |
| G10_A | min_forecast_mm | 1 | 3.59370 | 3.59370 | 3.59370 |
| G10_A | peak_ratio | 1 | 0.40908 | 0.40908 | 0.40908 |
| G10_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| G10_B | max_feet_mm | 15 | 7.74376 | 7.95370 | 8.02219 |
| G10_B | min_clearance_mm | 15 | 4.17345 | 4.34809 | 3.69656 |
| G10_B | min_forecast_mm | 15 | 4.14471 | 4.32365 | 3.66224 |
| G10_B | peak_ratio | 15 | 0.48940 | 0.65766 | 0.81129 |
| G10_B | max_jump_rad | 15 | 0.00356 | 0.00356 | 0.00356 |
| G10_B | min_hold_mm | 15 | 149.80616 | 150.05927 | 149.15997 |
| G10_B | max_hold_mm | 15 | 151.11547 | 151.57506 | 151.71651 |
| G10_B | max_slip_mm | 15 | 0.07195 | 0.10868 | 0.20852 |
| G10_B | max_drift_mm | 15 | 0.68878 | 1.01105 | 1.02701 |
| G15_A | max_feet_mm | 1 | 1.91651 | 1.91651 | 1.91651 |
| G15_A | min_clearance_mm | 1 | 58.46946 | 58.46946 | 58.46946 |
| G15_A | min_forecast_mm | 1 | 58.45242 | 58.45242 | 58.45242 |
| G15_A | peak_ratio | 1 | 0.36946 | 0.36946 | 0.36946 |
| G15_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |

## 5. 逐点结果

位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。

| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |
|---|---:|---:|---|---|---:|---:|---:|---|
| [G10_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_smoke_A.npz) | 60 | 0 | 通过 | hold | 8.0821 | 3.6351 | 0.4091 | — |
| [G15_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G15_smoke_A.npz) | 60 | 0 | W_rest | settle | 1.9165 | 58.4695 | 0.3695 | — |
| [G10_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.7924 | 4.1060 | 0.4107 | 149.73–151.67 |
| [G10_p00_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p00_B.npz) | 20 | -70 | 通过 | hold | 7.9635 | 4.2753 | 0.4192 | 150.07–151.24 |
| [G10_p01_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p01_B.npz) | 20 | 0 | 通过 | hold | 7.6598 | 4.1850 | 0.4206 | 149.96–151.21 |
| [G10_p02_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p02_B.npz) | 20 | 70 | 通过 | hold | 8.0222 | 4.2066 | 0.4143 | 149.78–150.78 |
| [G10_p03_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p03_B.npz) | 60 | -70 | 通过 | hold | 7.9389 | 4.3328 | 0.4146 | 149.75–150.89 |
| [G10_p05_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p05_B.npz) | 60 | 70 | 通过 | hold | 7.8961 | 4.2077 | 0.3992 | 150.05–151.29 |
| [G10_p06_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p06_B.npz) | 100 | -70 | 通过 | hold | 7.4554 | 3.8778 | 0.3988 | 149.60–151.07 |
| [G10_p07_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p07_B.npz) | 100 | 0 | 通过 | hold | 7.8447 | 4.2046 | 0.3942 | 150.01–150.83 |
| [G10_p08_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p08_B.npz) | 100 | 70 | 通过 | hold | 7.4512 | 4.3032 | 0.4446 | 149.65–150.88 |
| [G10_p09_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p09_B_rgb.png) | 140 | -70 | V_detection | 预检查 | — | — | — | — |
| [G10_p10_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p10_B.npz) | 140 | 0 | 通过 | hold | 7.6093 | 3.6966 | 0.5585 | 149.87–150.97 |
| [G10_p11_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p11_B.npz) | 140 | 70 | 通过 | hold | 7.9168 | 4.1123 | 0.6678 | 150.40–151.72 |
| [G10_p12_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p12_B_rgb.png) | 180 | -70 | V_detection | 预检查 | — | — | — | — |
| [G10_p13_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p13_B.npz) | 180 | 0 | 通过 | hold | 7.3772 | 4.4430 | 0.8113 | 149.62–150.71 |
| [G10_p14_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p14_B_rgb.png) | 180 | 70 | V_accuracy | 预检查 | — | — | — | — |
| [G10_p15_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p15_B.npz) | 85 | 85 | 通过 | hold | 7.8392 | 4.3583 | 0.3899 | 149.56–151.00 |
| [G10_p16_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p16_B_rgb.png) | 115 | -80 | V_detection | 预检查 | — | — | — | — |
| [G10_p17_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p17_B.npz) | 133 | 32 | 通过 | hold | 7.7233 | 4.0202 | 0.5548 | 149.89–151.04 |
| [G10_p18_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/G10_p18_B.npz) | 162 | -28 | 通过 | hold | 7.6664 | 4.2724 | 0.6424 | 149.16–151.43 |

## 6. 失败与诊断

独立新运行与 TL08 G0 作开发比较。p13 距近边 180 mm，横向偏移零。G10 在这里保持抬升 149.62–150.71 mm，腰部侧倾请求峰值为模型上限的 81.13%。G10 的另外四个失败来自定位。p09、p16 的橙色轮廓宽度 101、103 像素，超过当前检测器 100 像素上限。p12 被图像右边界裁切。p14 定位误差 0.5174 mm，超过 0.5 mm。G15 因张手停止，不能将其抓取成功率记为零。

故障计数为 W_rest × 1、V_detection × 3、V_accuracy × 1。具体终止步及原因见逐回合文件。

## 7. 对照与独立复算

本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。612,812 帧中手桌接触为零，重建身体生效目标最大误差 4.44e-16 rad。

C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。

## 8. 已测与未测

仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/run.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/review.json) · [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/independent.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-085347Z_EXP-20261217-TL08B_fine/frozen/config.json)

## 10. 收尾

分支 S 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。
