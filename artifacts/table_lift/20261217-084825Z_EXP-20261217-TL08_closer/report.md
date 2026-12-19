# TL08 运行报告

## 1. 结论

**Supported · 分支 T**。前移 6 cm 新增 18 cm 深处一个点，丢失近端三个点。前移 3 cm 无新增，丢失四点。未见严格扩展。

合同 [EXP-20261217-TL08-closer](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/frozen/EXP-20261217-TL08-closer.md)，运行 20261217-084825Z_EXP-20261217-TL08_closer。

## 2. 实际执行

UTC 2026-12-17T08:48:28.154088+00:00 至 2026-12-17T08:51:43.430825+00:00。Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。

实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/closer.py execute artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer
```

模型 SHA256 57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0。配置 SHA256 ad7b2315266a3a13256098526c63f277e9fff88a7fa4d7de0d47f7b695247bdf。脚本、参考与输入哈希见清单。

## 3. 覆盖

开发 seed 1261708，每条件每点一次，正式 0。计划 60，实际启动 60，有物理轨迹 43，未启动 0。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。

| 条件 | 计划 | 启动 | 通过 | 未启动 |
|---|---:|---:|---:|---:|
| G0_A | 1 | 1 | 1 | 0 |
| G0_B | 19 | 19 | 14 | 0 |
| G30_A | 1 | 1 | 1 | 0 |
| G30_B | 19 | 19 | 10 | 0 |
| G60_A | 1 | 1 | 1 | 0 |
| G60_B | 19 | 19 | 12 | 0 |

## 4. 主要结果

身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。

| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---|---:|---:|---:|---:|
| G0_A | max_feet_mm | 1 | 7.99453 | 7.99453 | 7.99453 |
| G0_A | min_clearance_mm | 1 | 3.60511 | 3.60511 | 3.60511 |
| G0_A | min_forecast_mm | 1 | 3.56438 | 3.56438 | 3.56438 |
| G0_A | peak_ratio | 1 | 0.40595 | 0.40595 | 0.40595 |
| G0_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| G0_B | max_feet_mm | 14 | 7.73499 | 7.97674 | 8.20282 |
| G0_B | min_clearance_mm | 14 | 4.08407 | 4.25717 | 3.78424 |
| G0_B | min_forecast_mm | 14 | 4.05060 | 4.23292 | 3.74527 |
| G0_B | peak_ratio | 14 | 0.49400 | 0.68216 | 0.75800 |
| G0_B | max_jump_rad | 14 | 0.00356 | 0.00356 | 0.00356 |
| G0_B | min_hold_mm | 14 | 149.71715 | 150.01803 | 149.31930 |
| G0_B | max_hold_mm | 14 | 150.92505 | 151.23266 | 151.56645 |
| G0_B | max_slip_mm | 14 | 0.05935 | 0.09247 | 0.09458 |
| G0_B | max_drift_mm | 14 | 0.62269 | 0.77624 | 1.26771 |
| G30_A | max_feet_mm | 1 | 7.89240 | 7.89240 | 7.89240 |
| G30_A | min_clearance_mm | 1 | 3.71378 | 3.71378 | 3.71378 |
| G30_A | min_forecast_mm | 1 | 3.68552 | 3.68552 | 3.68552 |
| G30_A | peak_ratio | 1 | 0.41234 | 0.41234 | 0.41234 |
| G30_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| G30_B | max_feet_mm | 14 | 6.06854 | 7.92355 | 7.99077 |
| G30_B | min_clearance_mm | 14 | 19.67386 | 58.46946 | 3.89000 |
| G30_B | min_forecast_mm | 14 | 19.64836 | 58.45242 | 3.87661 |
| G30_B | peak_ratio | 14 | 0.41140 | 0.44577 | 0.54181 |
| G30_B | max_jump_rad | 14 | 0.00356 | 0.00356 | 0.00356 |
| G30_B | min_hold_mm | 10 | 149.76840 | 150.06672 | 149.55185 |
| G30_B | max_hold_mm | 10 | 150.90567 | 151.05272 | 151.10914 |
| G30_B | max_slip_mm | 10 | 0.05977 | 0.08938 | 0.10933 |
| G30_B | max_drift_mm | 10 | 0.64385 | 0.83805 | 0.99873 |
| G60_A | max_feet_mm | 1 | 7.76890 | 7.76890 | 7.76890 |
| G60_A | min_clearance_mm | 1 | 3.48609 | 3.48609 | 3.48609 |
| G60_A | min_forecast_mm | 1 | 3.45391 | 3.45391 | 3.45391 |
| G60_A | peak_ratio | 1 | 0.41648 | 0.41648 | 0.41648 |
| G60_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| G60_B | max_feet_mm | 12 | 7.63543 | 7.92175 | 8.19410 |
| G60_B | min_clearance_mm | 12 | 3.97406 | 4.23739 | 3.70956 |
| G60_B | min_forecast_mm | 12 | 3.94225 | 4.19112 | 3.68062 |
| G60_B | peak_ratio | 12 | 0.41762 | 0.42050 | 0.50948 |
| G60_B | max_jump_rad | 12 | 0.00356 | 0.00356 | 0.00356 |
| G60_B | min_hold_mm | 12 | 149.72862 | 150.02086 | 148.99802 |
| G60_B | max_hold_mm | 12 | 151.09181 | 151.54731 | 151.75197 |
| G60_B | max_slip_mm | 12 | 0.06507 | 0.10729 | 0.11420 |
| G60_B | max_drift_mm | 12 | 0.61745 | 0.80016 | 0.81827 |

## 5. 逐点结果

位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。

| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |
|---|---:|---:|---|---|---:|---:|---:|---|
| [G0_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.9945 | 3.6051 | 0.4060 | — |
| [G30_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.8924 | 3.7138 | 0.4123 | — |
| [G60_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.7689 | 3.4861 | 0.4165 | — |
| [G0_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.9827 | 4.2369 | 0.4092 | 149.59–150.84 |
| [G30_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.9496 | 4.1366 | 0.4156 | 150.04–150.94 |
| [G60_smoke_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_smoke_B.npz) | 60 | 0 | 通过 | hold | 7.3418 | 3.7125 | 0.4208 | 150.01–150.92 |
| [G0_p00_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p00_B.npz) | 20 | -70 | 通过 | hold | 7.5381 | 3.8699 | 0.4183 | 149.90–150.68 |
| [G30_p00_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p00_B_rgb.png) | 20 | -70 | K_ik | 预检查 | — | — | — | — |
| [G60_p00_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p00_B_rgb.png) | 20 | -70 | K_ik | 预检查 | — | — | — | — |
| [G0_p01_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p01_B.npz) | 20 | 0 | 通过 | hold | 7.8459 | 4.2092 | 0.4159 | 149.32–150.70 |
| [G30_p01_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p01_B.npz) | 20 | 0 | 通过 | hold | 7.8628 | 4.1561 | 0.4155 | 149.91–150.80 |
| [G60_p01_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p01_B_rgb.png) | 20 | 0 | K_ik | 预检查 | — | — | — | — |
| [G0_p02_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p02_B.npz) | 20 | 70 | 通过 | hold | 8.2028 | 3.8650 | 0.4118 | 150.00–150.99 |
| [G30_p02_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p02_B.npz) | 20 | 70 | 通过 | hold | 7.5767 | 4.2458 | 0.4119 | 149.64–150.84 |
| [G60_p02_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p02_B.npz) | 20 | 70 | 通过 | hold | 7.7251 | 3.9663 | 0.4173 | 149.63–150.72 |
| [G0_p03_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p03_B.npz) | 60 | -70 | 通过 | hold | 7.9629 | 4.0175 | 0.4117 | 149.94–151.10 |
| [G30_p03_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p03_B.npz) | 60 | -70 | 通过 | hold | 7.8078 | 4.2348 | 0.4169 | 149.87–151.11 |
| [G60_p03_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p03_B_rgb.png) | 60 | -70 | K_ik | 预检查 | — | — | — | — |
| [G0_p05_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p05_B.npz) | 60 | 70 | 通过 | hold | 7.7696 | 4.1675 | 0.3984 | 149.64–151.22 |
| [G30_p05_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p05_B.npz) | 60 | 70 | 通过 | hold | 7.9908 | 4.2811 | 0.4148 | 150.29–151.05 |
| [G60_p05_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p05_B.npz) | 60 | 70 | 通过 | hold | 8.1941 | 3.9445 | 0.4142 | 149.89–150.79 |
| [G0_p06_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p06_B.npz) | 100 | -70 | 通过 | hold | 7.6678 | 4.0122 | 0.4011 | 149.83–151.24 |
| [G30_p06_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p06_B.npz) | 100 | -70 | 通过 | hold | 7.5732 | 4.1704 | 0.4110 | 149.58–150.78 |
| [G60_p06_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p06_B.npz) | 100 | -70 | 通过 | hold | 7.5117 | 3.9860 | 0.4174 | 149.63–150.87 |
| [G0_p07_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p07_B.npz) | 100 | 0 | 通过 | hold | 7.8366 | 4.2372 | 0.4166 | 150.03–150.87 |
| [G30_p07_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p07_B.npz) | 100 | 0 | 通过 | hold | 7.8347 | 3.9844 | 0.4045 | 149.57–150.99 |
| [G60_p07_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p07_B.npz) | 100 | 0 | 通过 | hold | 7.7540 | 4.0872 | 0.4166 | 149.78–151.01 |
| [G0_p08_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p08_B.npz) | 100 | 70 | 通过 | hold | 7.5139 | 3.7842 | 0.5000 | 149.65–150.66 |
| [G30_p08_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p08_B.npz) | 100 | 70 | 通过 | hold | 7.5924 | 4.0817 | 0.3919 | 149.57–150.70 |
| [G60_p08_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p08_B.npz) | 100 | 70 | 通过 | hold | 7.4300 | 4.2541 | 0.4090 | 149.58–150.98 |
| [G0_p09_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p09_B_rgb.png) | 140 | -70 | V_detection | 预检查 | — | — | — | — |
| [G30_p09_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p09_B_rgb.png) | 140 | -70 | V_detection | 预检查 | — | — | — | — |
| [G60_p09_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p09_B_rgb.png) | 140 | -70 | V_detection | 预检查 | — | — | — | — |
| [G0_p10_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p10_B.npz) | 140 | 0 | 通过 | hold | 7.7264 | 4.1798 | 0.6071 | 150.08–151.57 |
| [G30_p10_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p10_B.npz) | 140 | 0 | W_rest | settle | 1.8946 | 58.4695 | 0.3695 | — |
| [G60_p10_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p10_B.npz) | 140 | 0 | 通过 | hold | 7.5685 | 3.7096 | 0.3987 | 149.00–151.25 |
| [G0_p11_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p11_B.npz) | 140 | 70 | 通过 | hold | 7.8319 | 4.3219 | 0.7580 | 149.73–150.82 |
| [G30_p11_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p11_B.npz) | 140 | 70 | W_rest | settle | 1.8872 | 58.4695 | 0.3695 | — |
| [G60_p11_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p11_B.npz) | 140 | 70 | 通过 | hold | 7.5134 | 3.7976 | 0.3912 | 150.13–151.57 |
| [G0_p12_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p12_B_rgb.png) | 180 | -70 | V_detection | 预检查 | — | — | — | — |
| [G30_p12_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p12_B_rgb.png) | 180 | -70 | V_detection | 预检查 | — | — | — | — |
| [G60_p12_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p12_B_rgb.png) | 180 | -70 | V_detection | 预检查 | — | — | — | — |
| [G0_p13_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p13_B_rgb.png) | 180 | 0 | K_ik | 预检查 | — | — | — | — |
| [G30_p13_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p13_B.npz) | 180 | 0 | W_rest | settle | 1.8593 | 58.4695 | 0.3695 | — |
| [G60_p13_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p13_B.npz) | 180 | 0 | 通过 | hold | 7.6905 | 4.0584 | 0.5095 | 149.57–151.34 |
| [G0_p14_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p14_B_rgb.png) | 180 | 70 | V_accuracy | 预检查 | — | — | — | — |
| [G30_p14_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p14_B_rgb.png) | 180 | 70 | V_accuracy | 预检查 | — | — | — | — |
| [G60_p14_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p14_B_rgb.png) | 180 | 70 | V_accuracy | 预检查 | — | — | — | — |
| [G0_p15_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p15_B.npz) | 85 | 85 | 通过 | hold | 7.4961 | 4.0821 | 0.4427 | 149.41–150.77 |
| [G30_p15_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p15_B.npz) | 85 | 85 | W_rest | settle | 1.8776 | 58.4695 | 0.3695 | — |
| [G60_p15_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p15_B.npz) | 85 | 85 | 通过 | hold | 7.9404 | 4.4193 | 0.4126 | 149.75–150.62 |
| [G0_p16_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p16_B_rgb.png) | 115 | -80 | V_detection | 预检查 | — | — | — | — |
| [G30_p16_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p16_B_rgb.png) | 115 | -80 | V_detection | 预检查 | — | — | — | — |
| [G60_p16_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p16_B_rgb.png) | 115 | -80 | V_detection | 预检查 | — | — | — | — |
| [G0_p17_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p17_B.npz) | 133 | 32 | 通过 | hold | 7.3780 | 4.2657 | 0.6139 | 149.51–150.72 |
| [G30_p17_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p17_B.npz) | 133 | 32 | 通过 | hold | 7.8117 | 4.3753 | 0.4581 | 149.66–150.98 |
| [G60_p17_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p17_B.npz) | 133 | 32 | 通过 | hold | 7.4072 | 3.7746 | 0.3985 | 149.76–151.75 |
| [G0_p18_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G0_p18_B.npz) | 162 | -28 | 通过 | hold | 7.5372 | 3.9277 | 0.7114 | 149.42–150.79 |
| [G30_p18_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G30_p18_B.npz) | 162 | -28 | 通过 | hold | 7.4412 | 3.8900 | 0.5418 | 149.55–150.88 |
| [G60_p18_B](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/G60_p18_B.npz) | 162 | -28 | 通过 | hold | 7.5485 | 3.9787 | 0.4055 | 150.02–151.29 |

## 6. 失败与诊断

按站位 0、30、60 mm 分别在原九点通过 9、8、6 个，在外十点通过 5、2、6 个。原位 p13 逆解未收敛，两个更近站位的近点逆解失败涉及关节下限。G30 的四次 W_rest 均在第 11257 步，球未接触手，记录的瞬时速度为 5.686–5.696 mm/s。不得解读为跌倒。运动过程未安排迈步。

故障计数为 K_ik × 5、V_detection × 9、W_rest × 4、V_accuracy × 3。具体终止步及原因见逐回合文件。

## 7. 对照与独立复算

本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。1,510,687 帧中手桌接触为零，重建身体生效目标最大误差 4.44e-16 rad。

C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。

## 8. 已测与未测

仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/run.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/review.json) · [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/independent.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084825Z_EXP-20261217-TL08_closer/frozen/config.json)

## 10. 收尾

分支 T 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。
