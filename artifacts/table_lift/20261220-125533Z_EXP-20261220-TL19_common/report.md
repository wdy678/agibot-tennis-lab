# EXP-20261220-TL19-common 开发筛查

## 1. 结论

**Supported，分支 F。** 中心张手对照两端通过。中心抓球 MuJoCo 通过，PhysX 在抬高 43.27 mm 时首次出现全手接触力为零。触发预定停止条件，四角未启动，不作五点通过判断。

20261220-125533Z_EXP-20261220-TL19_common

## 2. 实际执行

UTC 2026-12-20T12:55:36.808726+00:00 至 2026-12-20T12:56:31.007824+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。配置和初态检查见 frozen/config.json，合同、脚本、模型和输入校验值见 manifest.json。

原命令使用当前项目的 Python 环境与本地 SAPIEN 目录。下列为历史调用，复现时须改用新的目录名。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/common_tips.py execute artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common
```

## 3. 覆盖

计划 12，已启动 4，未启动 8。开发 seed 1261912，独立进程。正式 0。复核 140,058 个物理帧和 1,754 个控制周期。已执行中心 A 与 B 各两端一次，B 的已启动配对为 0/1。未执行四角的 8 条记录。只测静态理想合成定位。复算使用 wire_review.py 与 common_evidence.py。

未启动项目为 S_raw-p17_ideal_p00_B、P_raw-p17_ideal_p00_B、S_raw-p17_ideal_p02_B、P_raw-p17_ideal_p02_B、S_raw-p17_ideal_p06_B、P_raw-p17_ideal_p06_B、S_raw-p17_ideal_p08_B、P_raw-p17_ideal_p08_B。覆盖不全，不予验收。

## 4–5. 结果与各桶指标

A 是张手对照，B 是抓球。S 为 MuJoCo，P 为 PhysX。每个标识均为一次独立启动，提前停止计失败。通过要求原事件链、足移与支撑、手桌净空和请求力矩达标，并且关节位置与速度无越界。峰值比是相对模型标称上限的比值。B 要求三指各 ≥0.02 N 连续 50 ms，1 cm 试提后抬至约 15 cm，保持 2 s。

| 条目 | 结果 | 三指最长 ms | 最大足移 mm | 最低手桌净空 mm | 峰值请求比 | 峰值速度比 | 保持 s |
|---|---|---:|---:|---:|---:|---:|---:|
| S_raw-p17_ideal_smoke_A | 通过 | 0.00 | 7.589 | 3.774 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_smoke_A | 通过 | 0.00 | 2.698 | 4.808 | 0.9035 | 0.1884 | 2.00 |
| S_raw-p17_ideal_smoke_B | 通过 | 3772.00 | 7.648 | 4.264 | 0.8323 | 0.9552 | 2.00 |
| P_raw-p17_ideal_smoke_B | H_lost | 748.75 | 1.993 | 4.996 | 0.9035 | 0.1972 | 0.00 |

## 6–7. 失败原因和对照

[中心点时序图](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/center_event.png)使用实际 4 kHz 记录。MuJoCo 峰值高度 149.53 mm，终止时 147.45 mm，保持 2 秒。PhysX 在 6.4015 s 时触发 H_lost，首次全手无正向力帧按既有规则停止。此处 H_lost 发生在抬升阶段，尚未进入最终保持。两端均未触发足移、支撑、手桌净空、请求力矩和关节位置速度保护。提前停止不能说明此后保持稳定。

唯一物理干预是将球与拇指、食指、无名指末节的碰撞各自交给固定的半径 2 mm 内接球。两端都保留原网格对桌面的碰撞。整体质量、惯量、关节控制和采样率与 TL16 不变。模型初始化检查覆盖各物体碰撞过滤和原有 37 个手部净空几何。逐帧接触索引确认三个内接球只与乒乓球作用，原末节网格无球接触。小球面只覆盖指腹的一小块，不能当成真实整面接触。历史 TL16 的配置保留原成绩，两批分别计分。

辅助诊断使用事后选取的同一时间窗 [5.5,6.4) s 共 3600 帧。食指力均值在 MuJoCo 为 0.095 N，在 PhysX 为 2.125 N。P95 分别为 0.110 和 2.575 N。末次 PhysX 反馈的三指力依次为 1.046、1.865、1.489 N，后 1.5 ms 目标保持不变。全手接触法向力之和从 4.465 N 降到 0，末帧球竖直速度仍为 +0.262 m/s。无法断言已经落地，也没有由该记录识别出 50 Hz 的因果影响。见 [contact_audit.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/contact_audit.json)。


各指顺序为拇指、食指、无名指。全程峰值与末两秒的均值和 P95 来自物理帧，单位 N。仅对完成保持的记录给出保持段力，提前触发的失败仍计失败。超量程统计为各指按 50 Hz 抽样时超过单点 255 g 合成上限的次数，包含理想组的离线估算，不能作为硬件量程。另见 force_review.json。

| B 条目 | 峰值 | 保持均值 | 保持 P95 | 超量程次 / 采样数 |
|---|---|---|---|---|
| S_raw-p17_ideal_smoke_B | 0.257 / 0.200 / 0.184 | 0.157 / 0.156 / 0.157 | 0.179 / 0.177 / 0.178 | [0, 0, 0] / 471 |
| P_raw-p17_ideal_smoke_B | 1.994 / 3.383 / 2.165 | 无完整保持 | 无完整保持 | [0, 7, 0] / 321 |


- A 的记录数为 2，足移峰值均值 5.144 mm，最大 7.589 mm。提前结束会缩短观察期。
- B 的记录数为 2，足移峰值均值 4.821 mm，最大 7.648 mm。提前结束会缩短观察期。

## 8. 已测与未测

仅限表内开发条件。没有独立多 seed 验证、实测动捕、真实触觉、底层驱动标定、训练或实机测试。各配置间不合并成功率。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125533Z_EXP-20261220-TL19_common/run.log)

逐回合原始记录按 episodes.json 内的 path 定位。

## 10. 下一步

停止本次采样。向设备负责人核实传感与控制接口，先取得可对照的只读信号。任何实际动作需另行评估和授权。 本次不更新发球 PROJECT_STATUS.md，不改变正式基线。
