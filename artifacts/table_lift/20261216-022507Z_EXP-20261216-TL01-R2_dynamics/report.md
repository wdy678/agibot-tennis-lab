# TL01-R2 ｜ A3 左手从球桌稳定提球

## 1. 结论

**Supported，开发筛查 S 分支。** 在固定球位的 MuJoCo 动力学场景，中心抓取 1/1、四个初始腕位偏差条件下抓取 4/4 全部完成。五次抓球均把球心抬高约 150 mm 并保持 2 s。十个回合合计 283714 帧，五指、手掌全程无触桌，最小净空 3.682 mm。五次抓球中的最小净空为 4.149 mm。所有净空均相对最高白线所在的 761 mm 平面。

[中心位双视角抓球回放](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_B.mp4) · [中心位张手对照](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_A.mp4)

![中心位保持结束](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_B.png)

## 2. 实际执行

- 合同为 [EXP-20261216-TL01-R2](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/frozen/EXP-20261216-TL01-R2-table-lift.md)，标识为 `20261216-022507Z_EXP-20261216-TL01-R2_dynamics`。2026-12-16 02:25:08–02:27:52 UTC，动态采集 164.61 s。单进程、seed 1261601，单线程数值计算，未加随机噪声。git_available=false。Python 3.11.16、MuJoCo 3.1.6、NumPy 1.26.0。静态几何复算通过，13 项测试通过，5 个初始化位姿通过。运行与复核均在 30 分钟预算内。
- 命令为 `/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/run.py --execute artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics`。参数、代码、逐个资产哈希及二进制模型在运行前冻结，见清单。
- 采用独立 A3 机体与球桌自带自由球。球初始位置 (660,240,780) mm。为对齐外观与碰撞件，仅对独立模型的拇指四节应用相同局部旋转，原资产未改。使用 implicitfast 积分处理原始驱动阻尼，物理步长 0.25 ms，控制周期 2 ms。对近桌段冗余躯干参考采用平滑外推，掌内三指围成的目标中心按竖直五次曲线运动。只有初始化设定姿态，后续只发 41 路驱动目标。骨盆自由，保留手指的 6 个联动约束，球无绑定、无外力辅助。
- 动态控制由原始驱动、重力与足底支撑补偿、掌位跟踪和手指法向力反馈组成。允许使用仿真球心与指球接触力。模型 SHA256 为 `57a57f436a15ee3a0ea30bcf0526d6b3ca011797ff215225dc195a063375aaa0`，控制器 SHA256 为 `417357baac27f115ab0a63155b21b3f2a813eb3c59f08a20cb23f5273af94f58`，分别与 R1 一致。
- 2 mm 初始腕位原案因 +X 逆解超差停止，未积分。R1 已单独运行张手预备 1 次，在 0.4005 s 因球桌微小间歇接触停止，见 [R1 诊断](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022232Z_EXP-20261216-TL01-R1_dynamics/report.md)。用户批准 R2，仅预备期改为连续 5 ms 窗口球桌至少接触一次，并要求逐步高度偏差 ≤0.01 mm、球速 ≤5 mm/s。R2 无重试，未合入 R1。五指碰桌一直按单个物理步判失败。

## 3. 覆盖

| 阶段 | 对照 A | 抓球 B | 缺失 |
|---|---:|---:|---:|
| 中心 smoke | 1/1 | 1/1 | 0 |
| 四方向 screen | 4/4 | 4/4 | 0 |

分母是各组实际完整回合。所有条件各做一次，开发结论不外推总体成功率。

## 4. 主要结果

| 判据 | 原始结果复算 | 验收 |
|---|---|---|
| 手桌零接触、净空 ≥2 mm | 10 回合 0 步，最低 3.682 mm | 通过 |
| 双足支持、脚水平偏移 ≤10 mm | 每个 50 ms 窗口均有支持，最大偏移 7.759 mm | 通过 |
| 试提前球水平偏移 ≤5 mm | 五次最大 0.7473 mm 以内 | 通过 |
| 三指各 ≥0.02 N 持续 50 ms 后才试提 | 5/5 达到 | 通过 |
| 试提停留 200 ms，抬升 7–13 mm | 8.8878–10.6832 mm | 通过 |
| 首次离桌后不回桌、无失持 | 0 回桌、0 失持，全部 20 ms 窗口对握覆盖均达 100% | 通过 |
| 指球穿入 ≤1 mm | 五次最深小于 0.080 mm | 通过 |
| 提起 140–160 mm，连续保持 2 s | 全部保持段 149.013–150.300 mm，均满 8000 步 | 通过 |
| 掌内滑移 ≤3 mm，水平漂移 ≤5 mm | 各回合最大值中的最差为 0.0202 mm 以内和 0.435 mm 以内 | 通过 |

## 5. 每个初始条件的结果

只有初始左腕偏移，球位不变。表中距离单位为 mm，B 高度是整个保持段内球心相对初始 780 mm 高度的变化。

| 腕位 | A 最低净空 | B 最低净空 | B 保持段高度范围 | B 最大掌内滑移 | B 回放 |
|---|---:|---:|---:|---:|---|
| 中心 | 3.682 | 4.223 | 149.362–150.300 | 0.01654 | [中心](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_B.mp4) |
| X +1 | 3.910 | 4.149 | 149.483–150.234 | 0.02012 | [向前](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/x_plus_B.mp4) |
| X −1 | 3.898 | 4.183 | 149.579–150.115 | 0.01511 | [向后](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/x_minus_B.mp4) |
| Y +1 | 3.929 | 4.229 | 149.319–150.192 | 0.02014 | [向左](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/y_plus_B.mp4) |
| Y −1 | 3.924 | 4.215 | 149.013–150.245 | 0.01454 | [向右](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/y_minus_B.mp4) |

四个偏移 B 桶的最低净空均值 4.194 mm、最小 4.149 mm。掌内最大滑移均值 0.01748 mm、P90 0.02014 mm，水平最大漂移均值 0.3344 mm、P90 0.4061 mm，覆盖均为 4/4。中心 B 另列。更多统计见 metrics.json。

## 6. 诊断和限制

R2 无失败、无缺桶。下探结束时，腕原点相对 TL00 名义参考仍有约 6.22–6.50 mm 的位置误差。控制器反馈目标在掌内抓球中心。初始 1 mm 偏移可能在下探中收敛，成功只能说明这五个初始状态可行。不能把 1 mm 解读为持续误差容忍度。球的位置和接触力来自仿真，亚毫米滑移数据只代表本模型数值结果。

## 7. 对照与核查

每对 A/B 的起始状态至第 8000 步逐帧 qpos 一致。A 在相同掌位目标下保持张手，球未被手触及。B 在低位合拢拇指、食指和无名指后升球。原始碰撞对仅有地面与双脚、球与桌面，B 另有球与三指末节。无关闭反馈的抓球消融，不归因于某个控制项。

核查入口 `run.py --verify` 比较文件哈希、初始姿态、帧序列、在线判据和汇总。额外的 `review.py` 直接由接触对、qpos、足底力、掌位和逐步净空复算，不调用在线判据。视频由冻结模型读取真实逐步姿态，抽取至 30 fps，仅用作视图。

## 8. 已测和未测

已测单一球位、从预抓姿态开始、浮动骨盆、双脚支撑、三指抓取和五指避桌。未测独立验证、随机球位、真实传感噪声、不同接触物理、直立到预抓、递球、发球或真机。没有训练、参数搜索或正式多 seed 评测。

## 9. 原始证据

- [冻结清单](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/manifest.json) 和 [运行日志](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/run.log)
- [逐回合索引及各 NPZ 的哈希](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/episodes.json)，[中心 B 原始轨迹](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_B.npz)，[中心 A 原始轨迹](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/center_A.npz)
- [确定性指标](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/metrics.json)，[复核日志](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/verify.log)，[接触和运动复算](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/review.json)
- [冻结控制器](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/frozen/servo.py)，[冻结评测器](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/frozen/criteria.py)，[冻结配置](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/frozen/config.json)，[模型](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261216-022507Z_EXP-20261216-TL01-R2_dynamics/frozen/model.mjb)

## 10. 处置

R2 命中 S，按合同停止。建议保留此版本为桌面拾球开发候选，独立验证另批。当前不更新 PROJECT_STATUS.md，不替换正式基线，不迁移其他场景的判断。
