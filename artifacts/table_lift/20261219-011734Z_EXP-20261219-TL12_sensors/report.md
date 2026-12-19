# TL12 合成传感与传输误差

## 1. 结论
**Supported，分支 S。** EXP-20261219-TL12，20261219-011734Z_EXP-20261219-TL12_sensors。理想与指定组合条件各通过 5/5。缺少指压时 0/5。20 ms 延迟加丢帧的组合失效。不能据此估算实机成功率。

## 2. 实际执行
采样时间为 2026-12-19T01:17:35.348423+00:00 至 2026-12-19T01:20:53.695669+00:00（UTC）。运行时目录尚未初始化 Git，git_available=false。Python 3.11.16、NumPy 1.26.0、MuJoCo 3.1.6。场景、控制器、资产、合同哈希与命令见 manifest.json，配置见 frozen/config.json。

```bash
source scripts/table_lift/whole50_env.sh
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/sensor_screen.py execute artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors
```

以上为原始命令记录。复现实验应另取空目录名。首轮离线复核遇到 ROS 2 CDR 对齐字节差异或存档索引类型问题。复核器改为同时比对解码消息及全部非填充字节，并在确认几何编号为整数后转换索引。采样时的原始脚本保留在 frozen。screen_evidence.py 校验采样逻辑与原件的语法树一致。无新采样、门槛变化或数据合并。

## 3. 覆盖
单开发 seed 1261912。中心张手 1/1 通过。抓球 10 组各 5/5 个位置均启动。共 51 项，5 项定位被拒，46 条物理轨迹，1,408,289 个物理帧、17,626 个反馈周期。无缺桶，正式 0。位置顺序是中心、近左、近右、远左、远右，距桌边 60、20、20、100、100 mm，横向相对基准 0、−70、+70、−70、+70 mm。

## 4–5. 主要指标与逐点结果

原标准包括三指接触，试提约 1 cm，提至约 15 cm 后稳定 2 秒，足移 ≤10 mm，手桌净空 ≥2 mm，并检查驱动请求与位置速度。表中足移为各回合最大值的均值和最大值，含提前停止，只在有轨迹时统计。提前终止的足移不可与完整动作直接比较。

| 组 | 五点按上述顺序，✓ 通过 | 通过 | 足移均值 / 最大 mm |
|---|---|---:|---:|
| ideal 理想 | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.40 / 7.63 |
| quant 指压按 1 g 量化 | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.45 / 7.85 |
| footless 量化并屏蔽足载 | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.47 / 7.77 |
| blind 三指读零 | 试提失败 ×5 | 0/5 | 3.96 / 4.08 |
| pose 带偏差的 CDR | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.43 / 7.76 |
| far 1 mm 额外偏差 | 定位拒绝 ×5 | 0/5 | 无运动 |
| joint 反馈噪声和执行偏置 | 静置 静置 静置 静置 ✓ | 1/5 | 2.85 / 7.63 |
| delay 4 ms 指令延迟 | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.47 / 7.98 |
| mixed 轻度组合 | ✓ ✓ ✓ ✓ ✓ | 5/5 | 7.61 / 7.77 |
| late 20 ms 延迟与丢帧组合 | 力矩请求超限 ×5 | 0/5 | 1.77 / 1.84 |

## 6. 失败原因与诊断
- blind 实际有接触但控制器读零，五次均未下发试提。独立物理判据按真实接触开始计时，随后触发 G_probe。
- joint 前四点在 2.813–2.825 s 球速 5.708–5.733 mm/s，超静置门 5 mm/s，手球接触帧数均为零。按失败计。无法从此推断增加噪声会改善抓球。
- late 在 2.16–2.80 s 出现请求力矩超限，峰值为限额的 100.53%–103.61%。食指 DIP 峰值速度为上限的约 146%–150%。届时只经历第 100 帧丢包，第 250 帧尚未到达。不能单独归因于延迟或丢帧。其余组未见位置或速度超限。
- far 用仿真真值评估起始定位，0.5 mm 误差门是离线验收条件。不能把它当成现场能自动检测绝对误差的功能。

## 7. 对照
同点使用同一噪声序列。mixed 含球与 P1 平面各轴 0.1 mm 标准差、偏航 0.01° 标准差、两帧差 5 ms、最新帧龄 15 ms、足载 1 N 标准差、指压 1 g 量化、关节测量噪声 0.0001 rad 和 0.001 rad/s、目标偏置 ±0.0002 rad、指令延迟 4 ms。五点初始平面误差 0.023–0.308 mm。五次保持高度 149.82–151.17 mm。晚到组只在此基础上更换指令延时和丢帧。指压假定每个指区由一个测点承载，足载是地面接触法向力，未实测分布。

## 8. 已测与未测
仅合成静止球、给定五点和单次扰动，保留浮基、从动关节等理想可观测量。无硬件、真实动捕、线上 DDS、外参标定、噪声统计、实物反馈或独立多 seed。没有接入 PPO。

## 9. 原始证据
- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/metrics.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/run.log)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/review.json)
- [samples50.npz](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/samples50.npz)
- [sample_index.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/sample_index.json)

逐帧轨迹按 episodes.json 的 path 相对本目录定位，含 50 Hz 上行、下行和物理状态。samples50.npz 为可分享子集，字段见总报告。

## 10. 下一步
组合组假设在本次样例内得到支持。后续应优先核对触觉量程、实际传输延迟与掉帧，保留全部失败。不更新发球 PROJECT_STATUS.md，不进入真机阶段。
