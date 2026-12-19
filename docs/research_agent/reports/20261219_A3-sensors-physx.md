# A3 抓球的合成反馈和 PhysX 迁移

**Supported，跨引擎抓球未通过。** 同一 50 Hz 控制器在 MuJoCo 的轻度组合扰动下抓起并保持了五个位置的球，PhysX 的中心抓球在闭合期停止。两端中心张手对照均通过。结果仅支持继续仿真排查，不能据此上真机。

## 硬件接口核查

| 核查对象 | 公开证据及适用范围 |
|---|---|
| A3 与 A3 Ultra | [智元模型仓库](https://github.com/AgibotTech/A3-A3U-robot-model/blob/4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77/README.md)区分普通固定手与 Ultra 灵巧手。项目资产是 A3 31 自由度加定制左手，原包说明来自 OmniHand T2_1，10 主动与 6 联动。仅凭轴数无法确定实际手型、固件与适配板。 |
| 足部 | [官方 T3.0 对应 HAL 说明](https://github.com/AgibotTech/aimrt_mujoco_sim_a3/blob/7607ed518ac17d661a6c1928b8b23ea402923a25/docs/TOPICS.md)列出腿部关节、腰部关节、骨盆与躯干 IMU 等反馈。未找到左右足底载荷的独立话题。[A3 P1.0 模型](https://github.com/AgibotTech/A3-A3U-robot-model/blob/4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77/a3_p1d0/mjcf/a3_p1d0.xml)也不能确认实物足底传感器。有无硬件、驱动和访问权限仍待确认。 |
| O10 独立通道 | [智元手部 ROS 2 接口](https://github.com/AgibotTech/agilink_omnihand_sdk/blob/e64fb0ea4dd159caa51f9fc4c360339972c93d22/doc/zh_cn/API_ROS2_O10.md)给出左手关节回读、/o10/left/tactile_cmd 和 /o10/left/tactile_states。触觉流默认关闭，节点上限 50 Hz，原始区阵列以 1 g 为单位，最大 255 g。公有 CAN API 支持原始触觉，私有协议可能返回空。effort 对应电流 mA，不能用来直接替代接触力。 |
| 官方仿真 | 上述 T3.0 话题文档列出的仿真关节与 IMU 为 500 Hz、Ultra O10 手状态为 100 Hz，手触觉填零。这和使用者确认的 50 Hz 接口位于不同层。此次按 50 Hz 更新身体、手和控制反馈，4 kHz 推进物理。两种仿真均未连接原厂总线。 |

## 结果

1. [TL12 传感对照](../../../artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/report.md)使用一个开发 seed、五个球位、十组抓球，另有一项张手对照。理想、量化、量化且无足载、轻微定位误差、4 ms 指令延迟、轻度组合均 5/5。三指读零 0/5。1 mm 定位偏差 0/5，在仿真评测端拒绝，未执行。关节测量和执行误差组 1/5，另四次在接触前触发球静置检查。20 ms 指令延迟并丢帧的组合 0/5，出现力矩请求与速度越界。每格只有一次，不能推出概率或安全时延阈值。
2. [TL13 跨引擎](../../../artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/report.md)独立运行 PhysX CPU。源端中心抓球 1/1，PhysX 0/1。5.40 秒截至时仅拇指接触 6 个物理帧，食指和无名指均未接触。源端达到夹持判据时两端掌心前后相差约 3.86 mm。差异可能涉及跟踪、手指联动或碰撞几何，尚未做单变量归因。按停止规则未启动其余四点。

![指力对照](../../../artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/contact.png)

## 数据复用

[TL12 采样](../../../artifacts/table_lift/20261219-011734Z_EXP-20261219-TL12_sensors/samples50.npz)和[TL13 采样](../../../artifacts/table_lift/20261219-012133Z_EXP-20261219-TL13_physx/samples50.npz)是无硬件写入的离线数据。以 episodes.json 的 key 为前缀，ticks 以 0.25 ms 为单位。packets 每行按 54 个局部广义位置、53 个广义速度、2 个足载、3 个指力排列。tx 为控制器发出的 41 个目标，command 为采样时已经生效的目标。qpos、qvel、ball、palm、support、force 均是物理真值，不作额外控制输入。TL12 的 taxels 是屏蔽前合成的 268 个原始触觉计数。手指三路取第 0、16、52 项，其他点未建模。TL13 额外包含 source_force_N 和 target_force_N，覆盖前 5.4 秒，4 kHz。合成 CDR 仅覆盖静置球起始定位。沿用 [predict](https://github.com/RL2-PingPong-PRO/predict) 输出话题格式，没有运行真实动捕或上游跟踪。

```python
from pathlib import Path
import numpy as np

run = next(Path("artifacts/table_lift").glob("*TL12_sensors"))
with np.load(run / "samples50.npz") as z:
    seconds = z["mixed_smoke_B_ticks"] * 0.00025
    fingertips_N = z["mixed_smoke_B_packets"][:, -3:]
    targets_rad = z["mixed_smoke_B_tx"]
    assert len(seconds) == len(fingertips_N) == len(targets_rad)
```

[TL12 合同](../contracts/EXP-20261219-TL12-sensors.md)和[TL13 合同](../contracts/EXP-20261219-TL13-physx.md)分别命中 S 和 F。样本不合并，原始证据保留。两项均为抓球开发筛查，未变更发球 PROJECT_STATUS.md、训练路线或原始判据。下一项建议优先对齐闭合前手掌和三指相对球心的位置，再验证接触持续性。
