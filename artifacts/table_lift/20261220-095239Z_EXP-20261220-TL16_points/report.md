# EXP-20261220-TL16-points 开发筛查

## 1. 结论

**Supported，分支 F。** MuJoCo 五点均通过。PhysX pad2 仅中心通过，双端配对 1/5，未支持五点全部通过。

20261220-095239Z_EXP-20261220-TL16_points

## 2. 实际执行

UTC 2026-12-20T09:52:41.501984+00:00 至 2026-12-20T09:54:35.377238+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/paired_points.py execute artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points
```

## 3. 覆盖

计划 12，已启动 12，未启动 0。开发 seed 1261912，独立进程。正式 0。复核 409,447 个物理帧和 5,125 个控制周期。张手只测中心。B 每端五点各一次，输入为合成理想定位。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| S_raw-p17_ideal_smoke_A | 通过 | 0.00 | 7.589 | 3.774 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| S_raw-p17_ideal_smoke_B | 通过 | 3800.00 | 7.527 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_smoke_B | 通过 | 1766.75 | 3.415 | 5.024 | 0.9047 | 0.2436 | 2.00 |
| S_raw-p17_ideal_p00_B | 通过 | 3834.00 | 7.406 | 4.336 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_p00_B | H_lost | 1006.75 | 2.769 | 4.926 | 0.9047 | 0.1972 | 0.68 |
| S_raw-p17_ideal_p02_B | 通过 | 3798.00 | 7.623 | 4.275 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_p02_B | G_lost | 232.75 | 2.060 | 4.945 | 0.9047 | 0.1971 | 0.00 |
| S_raw-p17_ideal_p06_B | 通过 | 3814.00 | 7.240 | 4.101 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_p06_B | H_lost | 1072.25 | 2.504 | 4.984 | 0.9047 | 0.1971 | 0.00 |
| S_raw-p17_ideal_p08_B | 通过 | 3792.00 | 7.164 | 4.359 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_p08_B | H_lost | 366.50 | 2.392 | 5.013 | 0.9047 | 0.2329 | 0.00 |

## 6–7. 失败原因和对照

张手 2/2。每个球位只测一次。四角在两端全部离桌，目标端在球抬高 150.10、6.24、82.12、58.11 mm 时依次触发 H_lost、G_lost、H_lost、H_lost。包括保持 0.6775 秒、试提、抬升两例。均在第一次全手无正接触力时终止，未记录其后的落地或恢复。没有因力矩、足移、净空、速度或关节位置失败。提前结束的条目不能证明其后站立稳定。

各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。

| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |
|---|---|---|---|---|
| S_raw-p17_ideal_smoke_B | 0.241 / 0.175 / 0.120 | 0.106 / 0.106 / 0.106 | 0.107 / 0.107 / 0.107 | [0, 0, 0] / 472 |
| P_raw-p17_ideal_smoke_B | 2.655 / 3.743 / 2.184 | 1.035 / 1.859 / 1.353 | 1.351 / 2.220 / 1.617 | [0, 16, 0] / 471 |
| S_raw-p17_ideal_p00_B | 0.262 / 0.193 / 0.120 | 0.106 / 0.106 / 0.106 | 0.108 / 0.107 / 0.107 | [0, 0, 0] / 471 |
| P_raw-p17_ideal_p00_B | 2.465 / 4.196 / 2.268 | 无完整保持 | 无完整保持 | [0, 31, 0] / 404 |
| S_raw-p17_ideal_p02_B | 0.246 / 0.170 / 0.121 | 0.106 / 0.105 / 0.106 | 0.107 / 0.107 / 0.108 | [0, 0, 0] / 471 |
| P_raw-p17_ideal_p02_B | 1.873 / 3.689 / 2.042 | 无完整保持 | 无完整保持 | [0, 4, 0] / 274 |
| S_raw-p17_ideal_p06_B | 0.232 / 0.178 / 0.116 | 0.106 / 0.106 / 0.106 | 0.108 / 0.107 / 0.107 | [0, 0, 0] / 471 |
| P_raw-p17_ideal_p06_B | 2.817 / 4.207 / 2.647 | 无完整保持 | 无完整保持 | [0, 26, 0] / 333 |
| S_raw-p17_ideal_p08_B | 0.266 / 0.171 / 0.140 | 0.106 / 0.105 / 0.107 | 0.107 / 0.107 / 0.108 | [0, 0, 0] / 470 |
| P_raw-p17_ideal_p08_B | 1.941 / 3.457 / 2.166 | 无完整保持 | 无完整保持 | [0, 2, 0] / 326 |


- A 的记录数为 2，足移峰值均值 5.313 mm，最大 7.589 mm。提前结束会缩短观察期。
- B 的记录数为 10，足移峰值均值 5.010 mm，最大 7.623 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095239Z_EXP-20261220-TL16_points/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

仅在同一指令周期诊断原失力点，不外推连续可抓区域。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
