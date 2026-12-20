# EXP-20261219-TL14E-steady 开发筛查

## 1. 结论

**Supported，分支 S。** 高预紧组双端通过，PhysX 食指峰值 8.016 N。

20261219-020654Z_EXP-20261219-TL14E_steady

## 2. 实际执行

UTC 2026-12-19T02:06:56.538370+00:00 至 2026-12-19T02:08:03.698660+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/steady_grip.py execute artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady
```

## 3. 覆盖

计划 8，已启动 8，未启动 0。开发 seed 1261810，独立进程。正式 0。复核 287,420 个物理帧和 3,598 个控制周期。仅测理想输入中心点，各档一次。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| S_low_ideal_smoke_A | 通过 | 0.00 | 7.589 | 3.774 | 0.8323 | 0.9552 | 2.00 |
| P_low_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| S_low_ideal_smoke_B | G_sample_early | 3850.00 | 7.470 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_low_ideal_smoke_B | G_lost, G_sample_early | 79.00 | 2.115 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| S_medium_ideal_smoke_B | 通过 | 3826.00 | 7.444 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_medium_ideal_smoke_B | G_sample_early | 4250.25 | 3.206 | 5.024 | 0.9047 | 0.1967 | 2.00 |
| S_high_ideal_smoke_B | 通过 | 4250.25 | 7.631 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_high_ideal_smoke_B | 通过 | 4251.00 | 3.103 | 5.024 | 0.9047 | 0.1967 | 2.00 |

## 6–7. 失败原因和对照

张手 2/2。最低档两端试提过早且 PhysX 掉球。中档仅 MuJoCo 过，PhysX 试提过早。高档两端达到 2 秒保持，PhysX 为 pad2，保持不代表力符合真机要求。

各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。

| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |
|---|---|---|---|---|
| S_low_ideal_smoke_B | 0.277 / 0.192 / 0.132 | 0.115 / 0.115 / 0.115 | 0.118 / 0.118 / 0.118 | [0, 0, 0] / 475 |
| P_low_ideal_smoke_B | 2.410 / 2.806 / 1.746 | 无完整保持 | 无完整保持 | [0, 0, 0] / 280 |
| S_medium_ideal_smoke_B | 0.275 / 0.190 / 0.133 | 0.100 / 0.099 / 0.101 | 0.101 / 0.101 / 0.102 | [0, 0, 0] / 471 |
| P_medium_ideal_smoke_B | 2.676 / 5.704 / 3.150 | 1.491 / 3.502 / 2.267 | 1.793 / 3.850 / 2.514 | [0, 211, 27] / 470 |
| S_high_ideal_smoke_B | 0.316 / 0.296 / 0.235 | 0.081 / 0.080 / 0.082 | 0.082 / 0.081 / 0.083 | [0, 0, 0] / 470 |
| P_high_ideal_smoke_B | 3.632 / 8.016 / 4.421 | 2.398 / 6.211 / 3.664 | 2.686 / 6.582 / 3.906 | [47, 212, 211] / 470 |


- A 的记录数为 2，足移峰值均值 5.313 mm，最大 7.589 mm。提前结束会缩短观察期。
- B 的记录数为 6，足移峰值均值 5.162 mm，最大 7.631 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020654Z_EXP-20261219-TL14E_steady/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

将试提资格计数延至预紧末段，单独检查能否降载，并复测原始 PhysX 网格。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
