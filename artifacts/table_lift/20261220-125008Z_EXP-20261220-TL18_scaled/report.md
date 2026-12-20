# TL18 等形网格的接触位置对照

## 1. 结论

**Supported，分支 F。** 同一物理尺寸下两种网格导入倍数的 12 对轨迹首个受力步或截止步完全一致。改变场景长度单位与持续接触流形设置会改变起力位置，所有 8 种组合均无法让三指同时达到 0.020 mm 的偏差门槛。没有从中选择整机配置。

## 2. 实际执行

[合同](/data/wdy/Projects/agibot_tennis_lab/docs/research_agent/contracts/EXP-20261220-TL18-scaled.md) · 20261220-125008Z_EXP-20261220-TL18_scaled  
UTC 2026-12-20T12:50:12.090668+00:00 至 2026-12-20T12:50:42.538510+00:00。Git 1504b7d5fae8a718144dffbf19f521aaebb40c9c，dirty=True。Python 3.11.16、NumPy 1.26.0、MuJoCo 3.1.6 和 SAPIEN 3.0.2 的 CPU PhysX。原件和实现摘要见 manifest。固定手指、重力为零，保留 TL17 起点和法向，以 20 mm/s 接近，步长 0.25 ms。无指令控制、无桌、无自由基座。复现时改用空的新目录，以下为历史调用。

```bash
source scripts/table_lift/whole50_env.sh
export PYTHONPATH="$PWD/tmp/tl12/physx:$PWD/scripts/table_lift:$PYTHONPATH"
python -m pytest -q tests/table_lift/test_scale_onset.py
python scripts/table_lift/scale_onset.py static
/home/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/table_lift/scale_onset.py execute artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled
python scripts/table_lift/scale_onset.py verify /data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled
```

## 3. 覆盖

开发 seed 1261912，无随机扰动。每格独立进程一次，33/33、正式 0。含 3 个 MuJoCo 同凸包对照、6 个两端球形接触对照和 24 个 PhysX 凸包探针。静态、单测和拇指球形对照通过后放行，检查 8,176 帧、全部初态、法向力触发和动量变化。3/3 对球形偏差小于 0.006 mm。两端基线与 [TL17](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-124158Z_EXP-20261220-TL17_onset/episodes.json) 对应位置一致，网格顶点误差最大 0.0000027 mm，小于 0.001 mm。未偏离协议。

## 4–5. 逐项结果

首次受力要求法向力大于 0.00001 N。偏差为 PhysX 比同凸包 MuJoCo 多走的距离，单位 mm，正值表示起力更迟。L 为每米对应的场景数值单位，K 为构造凸包前的坐标倍数，构造后缩放 L/K。PCM 是持续接触流形选项。均值和最差为检出子集的绝对偏差，任一漏检即不合格。

| L | K | PCM | 拇指 | 食指 | 无名指 | 检出 | 均值 | 最差 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1000 | 开 | +1.03000 | +0.35509 | +0.84484 | 3/3 | 0.74331 | 1.03000 |
| 1 | 10 | 开 | +1.03000 | +0.35509 | +0.84484 | 3/3 | 0.74331 | 1.03000 |
| 1 | 1000 | 关 | +0.62003 | 未检出 | +0.69986 | 2/3 | 0.65995 | 0.69986 |
| 1 | 10 | 关 | +0.62003 | 未检出 | +0.69986 | 2/3 | 0.65995 | 0.69986 |
| 10 | 1000 | 开 | +0.23988 | -0.00493 | +1.09535 | 3/3 | 0.44672 | 1.09535 |
| 10 | 10 | 开 | +0.23988 | -0.00493 | +1.09535 | 3/3 | 0.44672 | 1.09535 |
| 10 | 1000 | 关 | -0.00009 | -0.00511 | +0.28020 | 3/3 | 0.09513 | 0.28020 |
| 10 | 10 | 关 | -0.00009 | -0.00511 | +0.28020 | 3/3 | 0.09513 | 0.28020 |

## 6–7. 失败和对照

米制下关闭 PCM 后食指两次均到达 400 步上限，全部探针 31/33 检出。完整组中最小的最差偏差为 0.28020 mm，来自无名指。设定变化影响各指的方向不一致，不能据单指表现挑选全局设置。

## 8. 界限

仅测三条低速局部轨迹。没有测实时硬件、不同接近方向和持续握持。原单位和两种导入方式在本测试中相同的首步记录不能外推所有几何或速度。球形对照只支持首次受力位置接近。

## 9. 原始证据

- [manifest.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/manifest.json)
- [frozen/config.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/frozen/config.json)
- [episodes.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/episodes.json)
- [metrics.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/metrics.json)
- [review.json](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/review.json)
- [run.log](/data/wdy/Projects/agibot_tennis_lab/artifacts/table_lift/20261220-125008Z_EXP-20261220-TL18_scaled/run.log)

逐例 NPZ 用 episodes.json 中的 path 和 sha256 定位，记录积分前后速度、位置、力、参考和导入后的凸包。

## 10. 下一步

停止此网格配置路线。按单独的 TL19 合同检查相同球面下的整机接触，保持原始网格结论不变。不更新发球 PROJECT_STATUS.md。
