# A3 左手资产核对与首次接触对照

## 1. 结论

**Supported，TL17 分支 F。** 用户确认实机与仿真使用同款左手。附件与项目压缩包的 SHA256 相同。固定指端后，给两引擎相同的简化凸包，PhysX 首次出现法向力仍比 MuJoCo 需要多走 0.355 至 1.030 mm。仅靠凸包简化无法解释这里的差异。相同球形对照的差异均小于 0.006 mm。此次没有重跑整机，保持此前的[五点结论](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/reports/20261220_A3-grip-delay-multipoint.md)。

## 2. 实际执行

[合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261220-TL17-onset.md) · 20261220-124158Z_EXP-20261220-TL17_onset  
UTC 2026-12-20T12:42:02.559679+00:00 至 2026-12-20T12:42:16.410375+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16、NumPy 1.26.0、MuJoCo 3.1.6、SAPIEN 3.0.2 的 CPU PhysX。各自采用原指端与自由球材料及相应引擎的接触实现，未调参。所有输入、配置及代码摘要见清单。

- 整合包来源标记为 OmniHand T2_1。附件与本地包的 SHA256 均为 `95cfe4668c9e0149a74dd6b8dbb48807749be7076334cf6cd780de19e4fafd9f`。校验了 17 份左手 STL，24 处父子关系与安装变换，16 个活动关节的轴向和上下限（最大角度差 4.83e-06 rad），6 个联动比例。沿用原有 TL00 拇指旋转对齐。附件 URDF 的三个末节用圆柱近似，当前 MJCF 使用同包内的碰撞 STL，模型表示有差异。
- 左手单独 10 轴列表与控制器一致。以 1 开始计数，附件 41 轴总表的左手在第 13–22 位，仿真主动指令数组在第 32–41 位。整表有 29 个位置不同。已生成[双向索引](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/hand_bundle.json)，用 TL16 共 5,125 份 41 维指令做了无损往返校验。JSON 使用零基索引。未曾把附件总表直接用于现有控制器。该表不代表实机 SDK 的顺序。
- 仅新增本地审计、诊断与测试。未执行附件程序。未改变资产、抓取控制、实机接口或评测门槛。回放与核验命令如下，首次执行时 A3ZIP 为附件路径，复算可用同摘要的仓库副本。重复执行需换新的输出目录。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
python -m pytest -q tests/table_lift/test_tip_onset.py
python scripts/table_lift/tip_onset.py static
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/tip_onset.py execute artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset
python scripts/table_lift/tip_onset.py verify /data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset
```

## 3. 覆盖与硬门

开发 seed 1261912，确定性输入。先静态与单测，再以拇指球形对照两条作为 smoke，随后 13 条。每格独立进程 1 次，15/15 均记录到首次受力，缺失 0，正式 0。复核 2,943 帧及球动量变化。模型局部顶点最大误差 1.62e-06 mm，要求 ≤0.001 mm。三指球形对照 3/3 满足两端差 ≤0.020 mm，同网格 0/3 满足。最终 table_lift 测试 67 项通过。无协议变更。

## 4–5. 逐指首次受力

无重力、固定末节、无桌面或其他物体。以第 200 号参考姿态球心至源凸包最近点定方向。2.7 g、半径 20 mm 的自由球以 20 mm/s 接近，步长 0.25 ms，每步前进约 0.005 mm。首次法向力超过 0.00001 N 时记录该步积分前球心。下表以源凸包理论相切位置为零，沿靠近指端的方向为正，全部为 mm。球形对照只保留单个半径 2 mm 的局部接触球。

| 末节 | MuJoCo 源凸包 | MuJoCo 简化凸包 | PhysX 简化凸包 | 同网格两端差 | 球形对照绝对差 |
|---|---:|---:|---:|---:|---:|
| 拇指 | 0.00500 | 0.13000 | 1.16000 | 1.03000 | 0.00545 |
| 食指 | 0.00500 | 0.05500 | 0.41009 | 0.35509 | 0.00526 |
| 无名指 | 0.00500 | 0.00500 | 0.84984 | 0.84484 | 0.00510 |

同网格两端差的绝对值均值 0.743 mm，最大 1.030 mm。MuJoCo 内只替换凸包时，三指分别移动 0.125、0.050、0.000 mm。分辨率有限，零差异只表示处于同一采样步。

## 6–7. 复核及解释边界

用记录的球心独立求最近点，在所有凸包顶点上验证支撑平面条件。首次受力时，PhysX 三指按简化凸包重建的几何重叠为 1.032, 0.357, 0.845 mm，MuJoCo 对同一凸包均低于 0.003 mm。位置是局部几何量，不能当作实际指腹压陷量。球形对照的一致性仅限首次受力位置。碰撞算法、网格比例、容差、接触生成与求解方式的独立贡献没有分离。

## 8. 已测与未测

仅覆盖指定三个法向和一个速度。没有测多指闭合、动态指腹顺应性、全身平衡、真实传感器、实机指令顺序或实机成功率。旧成绩不与此次单指样本合并。此处不以单步冲量估算持续握力。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/manifest.json)
- [hand_bundle.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/hand_bundle.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/review.json)
- [surface_review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/surface_review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/run.log)
- [tests.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/tests.log)

每条 NPZ 的路径和哈希在 episodes.json。x、v、u 依次为积分前球心、前速度、后速度，force 是法向力，mesh、cooked 分别为源凸包和简化凸包顶点。

## 10. 下一步

优先查 PhysX 网格缩放和球与凸包接触生成的敏感性，保持物理尺寸、手型和原抓球验收不变。正式基线和发球 PROJECT_STATUS.md 无需更新。
