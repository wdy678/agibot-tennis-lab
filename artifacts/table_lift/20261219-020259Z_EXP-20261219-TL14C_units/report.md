# EXP-20261219-TL14C-units 开发筛查

## 1. 结论

**Supported，分支 F。** 只完成三个张手对照，单位换算对抓取的影响未测。

20261219-020259Z_EXP-20261219-TL14C_units

## 2. 实际执行

UTC 2026-12-19T02:03:02.093357+00:00 至 2026-12-19T02:03:35.931942+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/unit_probe.py execute artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units
```

## 3. 覆盖

计划 6，已启动 3，未启动 3。开发 seed 1261810，独立进程。正式 0。复核 80,249 个物理帧和 1,006 个控制周期。仅测理想输入中心点，各档一次。

未启动项目为 P_metre_ideal_smoke_B、P_dm_ideal_smoke_B、P_cm_ideal_smoke_B。覆盖不全，不予验收。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| P_metre_ideal_smoke_A | 通过 | 0.00 | 3.036 | 4.898 | 0.9047 | 0.1885 | 2.00 |
| P_dm_ideal_smoke_A | 通过 | 0.00 | 4.415 | 4.798 | 0.9067 | 0.1888 | 2.00 |
| P_cm_ideal_smoke_A | E_effort | 0.00 | 0.314 | 56.824 | 1.0222 | 0.1664 | 0.00 |

## 6–7. 失败原因和对照

米、分米张手各通过一次，厘米的拇指滚转关节请求力矩比 1.0222。运行器对整批执行了更严格的张手停止条件，未按各单位独立放行。其余三条均未启动，覆盖不全。此处 Supported 只限已执行的张手结果。


- A 的记录数为 3，足移峰值均值 2.588 mm，最大 4.415 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261219-020259Z_EXP-20261219-TL14C_units/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

不累计样本，不用这批判断数值换算是否有助抓取。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
