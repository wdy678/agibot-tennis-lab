# EXP-20261219-TL14B-contact 开发筛查

## 1. 结论

**Supported，分支 F。** 四种 PhysX 接触生成设置均未建立三指负载。

20261219-020040Z_EXP-20261219-TL14B_probe

## 2. 实际执行

UTC 2026-12-19T02:00:42.349475+00:00 至 2026-12-19T02:01:37.237019+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/contact_probe.py execute artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe
```

## 3. 覆盖

计划 8，已启动 8，未启动 0。开发 seed 1261810，独立进程。正式 0。复核 240,008 个物理帧和 3,008 个控制周期。仅测理想输入中心点，各档一次。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| P_stock_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| P_lead05_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| P_lead15_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| P_legacy_ideal_smoke_A | 通过 | 0.00 | 2.509 | 4.878 | 0.9046 | 0.1876 | 2.00 |
| P_stock_ideal_smoke_B | G_no_grip | 0.00 | 2.045 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| P_lead05_ideal_smoke_B | G_no_grip | 0.00 | 2.058 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| P_lead15_ideal_smoke_B | G_no_grip | 0.00 | 2.038 | 5.024 | 0.9047 | 0.1967 | 0.00 |
| P_legacy_ideal_smoke_B | G_no_grip | 0.00 | 1.435 | 5.059 | 0.9046 | 0.1969 | 0.00 |

## 6–7. 失败原因和对照

张手 4/4，抓球 0/4。拇指有正力的物理帧分别为 6、9、7、0，食指与无名指均为 0。gap_review.json 对历史轨迹的几何复算显示 5.19 s 时掌心原点相差约 3.86 mm，但三指虚拟中心分别距球心不足 0.5 mm。网格简化为每指 129 顶点。该证据不足以采用整掌平移补偿。

各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。

| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |
|---|---|---|---|---|
| P_stock_ideal_smoke_B | 0.031 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| P_lead05_ideal_smoke_B | 0.010 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| P_lead15_ideal_smoke_B | 0.019 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |
| P_legacy_ideal_smoke_B | 0.000 / 0.000 / 0.000 | 无完整保持 | 无完整保持 | [0, 0, 0] / 271 |


- A 的记录数为 4，足移峰值均值 2.904 mm，最大 3.036 mm。提前结束会缩短观察期。
- B 的记录数为 4，足移峰值均值 1.894 mm，最大 2.058 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020040Z_EXP-20261219-TL14B_probe/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

保留失败并另立数值敏感性检查。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
