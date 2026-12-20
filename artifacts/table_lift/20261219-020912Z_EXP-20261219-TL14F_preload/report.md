# EXP-20261219-TL14F-preload 开发筛查

## 1. 结论

**Supported，分支 S。** 选择 p17 供后续开发使用。原始 PhysX 网格四档全失败。

20261219-020912Z_EXP-20261219-TL14F_preload

## 2. 实际执行

UTC 2026-12-19T02:09:15.278467+00:00 至 2026-12-19T02:11:00.172848+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/preload_screen.py execute artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload
```

## 3. 覆盖

计划 15，已启动 15，未启动 0。开发 seed 1261810，独立进程。正式 0。复核 502,535 个物理帧和 6,293 个控制周期。仅测理想输入中心点，各档一次。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| S_base-p17_ideal_smoke_A | 通过 | 0.00 | 7.589 | 3.774 | 0.8323 | 0.9552 | 2.00 |
| P_pad2-p17_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| P_stock-p17_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| S_base-p17_ideal_smoke_B | 通过 | 3800.00 | 7.527 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_pad2-p17_ideal_smoke_B | 通过 | 1766.75 | 3.415 | 5.024 | 0.9047 | 0.2436 | 2.00 |
| P_stock-p17_ideal_smoke_B | G_no_grip | 0.00 | 2.018 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| S_base-p20_ideal_smoke_B | 通过 | 3814.00 | 7.659 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_pad2-p20_ideal_smoke_B | 通过 | 2350.25 | 3.207 | 5.024 | 0.9047 | 0.1967 | 2.00 |
| P_stock-p20_ideal_smoke_B | G_no_grip | 0.00 | 2.017 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| S_base-p23_ideal_smoke_B | 通过 | 3790.00 | 7.346 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_pad2-p23_ideal_smoke_B | 通过 | 4250.25 | 3.369 | 5.024 | 0.9047 | 0.1967 | 2.00 |
| P_stock-p23_ideal_smoke_B | G_no_grip | 0.00 | 2.019 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| S_base-p42_ideal_smoke_B | 通过 | 3830.00 | 7.409 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_pad2-p42_ideal_smoke_B | 通过 | 4251.00 | 3.272 | 5.024 | 0.9047 | 0.1967 | 2.00 |
| P_stock-p42_ideal_smoke_B | G_no_grip | 0.00 | 2.026 | 5.024 | 0.9047 | 0.1967 | 0.00 |

## 6–7. 失败原因和对照

张手 3/3。MuJoCo 与 PhysX pad2 都是四档各 1/1，同等待的 p42 与 p17 在 pad2 上的最高指力分别为 7.927 与 3.743 N。原网格四档均无有效三指接触，0/4。场景敏感性仍然显著。

各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。

| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |
|---|---|---|---|---|
| S_base-p17_ideal_smoke_B | 0.241 / 0.175 / 0.120 | 0.106 / 0.106 / 0.106 | 0.107 / 0.107 / 0.107 | [0, 0, 0] / 472 |
| P_pad2-p17_ideal_smoke_B | 2.655 / 3.743 / 2.184 | 1.035 / 1.859 / 1.353 | 1.351 / 2.220 / 1.617 | [0, 16, 0] / 471 |
| P_stock-p17_ideal_smoke_B | 0.000 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| S_base-p20_ideal_smoke_B | 0.247 / 0.173 / 0.123 | 0.102 / 0.101 / 0.102 | 0.103 / 0.103 / 0.103 | [0, 0, 0] / 471 |
| P_pad2-p20_ideal_smoke_B | 2.260 / 4.809 / 2.565 | 1.134 / 2.462 / 1.743 | 1.443 / 2.816 / 2.000 | [0, 124, 0] / 471 |
| P_stock-p20_ideal_smoke_B | 0.000 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| S_base-p23_ideal_smoke_B | 0.289 / 0.203 / 0.137 | 0.102 / 0.101 / 0.103 | 0.103 / 0.103 / 0.104 | [0, 0, 0] / 471 |
| P_pad2-p23_ideal_smoke_B | 2.628 / 4.879 / 2.744 | 1.259 / 2.830 / 1.931 | 1.567 / 3.179 / 2.191 | [0, 203, 0] / 470 |
| P_stock-p23_ideal_smoke_B | 0.000 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| S_base-p42_ideal_smoke_B | 0.316 / 0.296 / 0.235 | 0.081 / 0.080 / 0.082 | 0.082 / 0.081 / 0.083 | [0, 0, 0] / 470 |
| P_pad2-p42_ideal_smoke_B | 3.473 / 7.927 / 4.416 | 2.390 / 6.139 / 3.660 | 2.692 / 6.505 / 3.901 | [64, 212, 211] / 470 |
| P_stock-p42_ideal_smoke_B | 0.000 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |


- A 的记录数为 3，足移峰值均值 4.554 mm，最大 7.589 mm。提前结束会缩短观察期。
- B 的记录数为 12，足移峰值均值 4.274 mm，最大 7.659 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020912Z_EXP-20261219-TL14F_preload/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

只将 MuJoCo 与 pad2 作为控制器开发对照，保留原网格的负例。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
