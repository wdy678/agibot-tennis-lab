# TL01-R1 ｜ 张手对照在预备期终止

## 1. 结论

**Supported**，仅限本次预备期观察。中心位 A 在第 1602 步即 0.4005 s 触发 W_rest，按合同命中 W，立即停止。未下探，未接触球，未开始 B。稳定抓球仍为 **Hypothesis**。

## 2. 实际执行

- 运行标识为 `20261216-022232Z_EXP-20261216-TL01-R1_dynamics`。2026-12-16 02:22:36–02:22:37 UTC，运行约 0.94 s。单进程 seed 1261601。静态复算、四个 1 mm 偏移逆解与 11 项测试通过。原 2 mm 合同仅做静态检查，未积分。
- 入口为 `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/run.py --execute artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics`。git_available=false，MuJoCo 3.1.6，步长 0.25 ms，控制周期 2 ms，独立拇指对齐版本使用 implicitfast。完整冻结输入、源代码、模型和参数见 manifest 及 frozen 目录。
- 接触状态取每个物理步的同状态正向计算。静置判据实现为末 100 ms 内每个采样点都需有球桌接触。未更改现场判据。事后核对入口碰到嵌套字典内数组无法直接比较，另以 JSON 规范化逐字段核查通过，保留原件。未重跑。

## 3. 覆盖

| 组别 | 计划 | 运行 | 通过 |
|---|---:|---:|---:|
| 中心张手 A | 1 | 1 | 0 |
| 中心抓球 B | 1 | 0 | 未测 |
| 4 桶筛查 A/B | 8 | 0 | 未测 |

## 4. 主要结果

保存 1603 帧含初末帧。全段手桌接触 0 帧，手球接触 0 帧，球水平偏移 0，最低净空 101.225 mm。左右脚最大水平偏移分别 0.952 和 0.190 mm。这里只有预备期覆盖。

## 5. 逐步证据

中心 A 第 1600、1601 步有球桌接触，第 1602 步无接触，球心较静置值高 0.352 µm，球速 1.799 mm/s，手部最低点净空 103.677 mm。最后 401 帧共 256 帧球桌接触，最长连续无接触 3 帧，绝对高度偏差最大 1.202 µm，球速最大 4.395 mm/s。该片段是失效前的回看窗口，没有覆盖尚未运行的预备期余下时长。

## 6. 失败诊断

**Inferred**。球桌微小弹跳使接触位反复变化，逐步必须接触的静置条件比球的实际平稳要求更严。此处没有证据说明手把球推出或全身失衡。

## 7. 对照与消融

对照未通过，停在 A。没有 B 比较，也没有参数消融。

## 8. 已测与未测

只测了中心位预备的一部分。下探、空提、夹球、试提、持稳、偏移动态测试均未测。禁止把未执行的 B 计为失败或成功。

## 9. 原始证据

- [冻结清单](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/manifest.json)
- [逐步原始数组](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/center_A.npz)
- [逐回合结果](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/episodes.json)
- [确定性汇总](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/metrics.json)
- [日志](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/run.log)

## 10. 处置

本次停止，不修改 PROJECT_STATUS.md。如修订静置判据，使用独立合同和新目录，禁止混用样本。
