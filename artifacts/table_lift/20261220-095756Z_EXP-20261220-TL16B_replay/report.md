# TL16B 同一条指令内的失力回放

## 1. 结论

**Supported，分支 M。** 四个失力点中只有 p00 在 2 ms 内重新达到三指各 0.02 N。原始判定全部保留，未重新计分。

20261220-095756Z_EXP-20261220-TL16B_replay

## 2. 实际执行

合同 EXP-20261220-TL16B-replay。UTC 2026-12-20T09:57:58.012264+00:00 至 2026-12-20T09:59:03.898740+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16，NumPy 1.26.0，MuJoCo 3.1.6，SAPIEN 3.0.2。独立 CPU PhysX，未接真机。使用 TL16 相同的环境与命令序列，在新进程中重放。不新增任何控制包。配置和输入摘要在 manifest 与 frozen/config.json，未偏离预定预算。

历史执行命令如下，复现须使用新目录。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/contact_replay.py execute artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay
python scripts/table_lift/contact_replay.py verify /data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay
```

## 3. 覆盖

开发 seed 1261912。中心对照 1/1，失力点 4/4。先复现中心截点及随后八帧，再复现四个事件、各记录后八帧，合计 32 个附加物理帧。原轨迹重合 128,617 帧，逐帧位置与速度、重合窗口指力的最大绝对误差为 0.0。从归档接触冲量独立复算手指受力。所有短窗止于下一个 50 Hz 目标之前。正式评测 0。

## 4–5. 各失力点表现

恢复时间从首次全手无正向力帧算起。位移在手掌局部坐标系计算，以零力帧为参照。几何间隙以记录的关节与球位重建，仅用于估算，正负分别表示间隙与几何重叠。微米级读数受引擎精度和重建误差影响。

| 点位 | 首次任一指正力 ms | 首次三指均达标 ms | 三指达标帧 / 8 | 前 5 ms 最大位移 mm | 后 2 ms 最大位移 mm | 拇、食、无名指估计间隙 μm |
|---|---:|---:|---:|---:|---:|---|
| p00 | 0.25 | 1.25 | 4 | 0.0211 | 0.0752 | 0.29 / 2.16 / 1.98 |
| p02 | 0.25 | 未恢复 | 0 | 0.0287 | 0.1957 | 5.01 / -0.53 / 1.26 |
| p06 | 0.75 | 未恢复 | 0 | 0.0352 | 0.2567 | 3.13 / -0.42 / 3.12 |
| p08 | 0.50 | 未恢复 | 0 | 0.0305 | 0.1969 | 0.49 / 0.17 / 4.48 |

四点在后 2 ms 窗内的最大相对位移均值 0.1811 mm，最差 0.2567 mm。

## 6–7. 对照和失败解释

中心第 21841 步的对照后八帧都满足三指接触。p00 在第 5 帧恢复，窗口末仍接触。另外三个点虽有正力瞬间，但在窗口内均未恢复三指接触，不能把全手失力统一解释为只漏报一帧。

## 8. 已测与未测

2 ms 只有一个控制周期的十分之一。未查看更远的轨迹、接下来一包的触觉、是否落地或能否完成两秒持球。没有独立 seed 或真实传感器。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/metrics.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/run.log)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-095756Z_EXP-20261220-TL16B_replay/review.json)

## 10. 建议

保持原验收口径。优先对齐目标手型的指端几何与接触模型，重新比较力差。原发球状态页无需更新。
