# TL06 运行报告

## 1. 结论

**Supported · 分支 D**。身体目标直接保持 20 ms 未通过张手对照。两组均未启动抓球，腰腿失稳未获证实。

合同 [EXP-20261217-TL06-body-50hz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/frozen/EXP-20261217-TL06-body-50hz.md)，运行 20261217-084111Z_EXP-20261217-TL06_body。

## 2. 实际执行

UTC 2026-12-17T08:41:13.107582+00:00 至 2026-12-17T08:41:43.315714+00:00。Python 3.11.16，MuJoCo 3.1.6，NumPy 1.26.0，git_available=false。使用本地 EGL 渲染。无复跑、训练、物理或门槛调整。

实际命令在原工作区运行。以下为本次记录，原运行目录禁止重用。

```bash
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/body_rate.py execute artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body
```

模型 SHA256 57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0。配置 SHA256 dc1bbec3abca4b208c00ab7f40ab3e899b45386e9149c377df706081922d6e46。脚本、参考与输入哈希见清单。

## 3. 覆盖

开发 seed 1261705，每条件每点一次，正式 0。计划 12，实际启动 2，有物理轨迹 2，未启动 10。A 为中心张手，B 为抓取。每组分母含该组的所有已启动失败。未启动不作成功率估计。未完整覆盖的组不能宣称通过。

| 条件 | 计划 | 启动 | 通过 | 未启动 |
|---|---:|---:|---:|---:|
| C500_A | 1 | 1 | 1 | 0 |
| C500_B | 5 | 0 | 0 | 5 |
| D50_A | 1 | 1 | 0 | 0 |
| D50_B | 5 | 0 | 0 | 5 |

## 4. 主要结果

身体目标按 31 路映射，手指 10 路每 2 ms 更新，接触采样 4 kHz。通过需满足全部冻结门槛，包括定位 ≤0.5 mm、预备球速 ≤5 mm/s、实际和预测净空 ≥2 mm、零手桌接触、双足持续支持检查和位移 ≤10 mm、每路请求不超上限。抓取还要满足三指连续 50 ms 每指 ≥0.02 N、试提停留 7–13 mm、保持 140–160 mm 满 2 s、滑移 ≤3 mm、水平漂移 ≤5 mm。下表仅使用各字段有观测的轨迹，含已执行的中止片段。单位 mm，力矩列为占各自上限的比例。

| 组 | 指标 | 有效数 | 均值 | P90 | 最差 |
|---|---|---:|---:|---:|---:|
| C500_A | max_feet_mm | 1 | 7.84434 | 7.84434 | 7.84434 |
| C500_A | min_clearance_mm | 1 | 3.67355 | 3.67355 | 3.67355 |
| C500_A | min_forecast_mm | 1 | 3.63101 | 3.63101 | 3.63101 |
| C500_A | peak_ratio | 1 | 0.40823 | 0.40823 | 0.40823 |
| C500_A | max_jump_rad | 1 | 0.00356 | 0.00356 | 0.00356 |
| D50_A | max_feet_mm | 1 | 1.70361 | 1.70361 | 1.70361 |
| D50_A | min_clearance_mm | 1 | 58.22234 | 58.22234 | 58.22234 |
| D50_A | min_forecast_mm | 1 | 58.20088 | 58.20088 | 58.20088 |
| D50_A | peak_ratio | 1 | 0.93384 | 0.93384 | 0.93384 |
| D50_A | max_jump_rad | 1 | 0.03561 | 0.03561 | 0.03561 |

## 5. 逐点结果

位置按距近桌边深度和相对中心的左右偏移表示，单位 mm，正值向机器人左侧。无轨迹的失败链接到原始相机图。峰值为对模型上限的占比。

| 原件 | 深度 | 横向 | 结果 | 末阶段 | 足移 mm | 净空 mm | 请求占比 | 保持抬升 mm |
|---|---:|---:|---|---|---:|---:|---:|---|
| [C500_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/C500_smoke_A.npz) | 60 | 0 | 通过 | hold | 7.8443 | 3.6735 | 0.4082 | — |
| [D50_smoke_A](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/D50_smoke_A.npz) | 60 | 0 | W_rest | settle | 1.7036 | 58.2223 | 0.9338 | — |

## 6. 失败与诊断

第 11422 步，2.8555 s，球速 5.712 mm/s，球心高度误差 −0.00141 mm，未触手，水平位移为零。足位移最大 1.704 mm。该现象不支持把失败归因于腰腿。D50 的原始目标最大步变约 0.0356 rad。

故障计数为 W_rest × 1。具体终止步及原因见逐回合文件。

## 7. 对照与独立复算

本次按冻结配置核验哈希，逐步回放控制和事件链，另外从原始接触对复核三指及足底载荷、抬升、接触、足位移和时钟。49,824 帧中手桌接触为零，重建身体生效目标最大误差 0 rad。

C500 每 2 ms 下发，D50 每 20 ms 保持，M50 每 20 ms 发送过去十个候选的均值，L50 每 20 ms 发送并在接收端插值。G 后数字为 L50 身体站位前移毫米数。指令日志中 candidate 为计算结果，command 为每步生效值，mask 为接收端写入，外部发送时刻见对应 tx.json 或 TL06 的 mask。

## 8. 已测与未测

仅限本次固定起姿、单帧静止球、理想本体状态和压力。未测实物插值、50 Hz 状态反馈、手的真实频率、延迟、标定误差、连续覆盖概率或动作部署。

## 9. 原始证据

[manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/manifest.json) · [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/episodes.json) · [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/metrics.json) · [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/run.log) · [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/review.json) · [independent.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/independent.json) · [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261217-084111Z_EXP-20261217-TL06_body/frozen/config.json)

## 10. 收尾

分支 D 到此停止。保留证据，不修改正式基线与 PROJECT_STATUS.md。实际硬件能力仍需核实。
