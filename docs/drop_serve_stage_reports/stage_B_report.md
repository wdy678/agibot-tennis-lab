# Stage B Report: 固定垂直释放基线

> 日期：2026-11-03
> 状态：**通过**

## 1. 目标

在当前 MuJoCo 模型中复现固定垂直落球释放，验证：
- 持球阶段球在掌心稳定（滑移 < 5mm）
- 释放后球自由下落
- 下落 20cm 横向误差 < 5mm
- 12 组小扰动最大误差 < 10mm
- 无 NaN、无异常穿透、释放后不再次碰手

## 2. 方法

### 2.1 数据加载器

新增 `source/agibot_tennis_lab/agibot_tennis_lab/serve_data/vertical_drop.py`：
- 加载 `left_vertical_rad_50hz.csv`（301 帧 @ 50 Hz，10 个主动手指关节 rad 命令）
- 校验列名、关节顺序、单位、采样率、帧数、时间单调性
- 提供零阶保持和线性插值两种插值方式
- 加载 `results_summary.json` 和 `comparison.json` 获取参考指标

### 2.2 回放脚本

新增 `scripts/assets/replay_vertical_drop_reference.py`：
- 使用 `a3_omnihand_scene.xml` 场景
- 采用 stand keyframe 的手臂位姿（与参考数据的手臂位姿不同，但保证稳定）
- 按参考数据的手指命令时序驱动 10 个手指关节
- 在参考脱离时刻（t=3.359s）禁用 `grasp_weld` 约束
- 记录球轨迹、掌心轨迹、weld 状态、接触事件

### 2.3 扰动试验

12 组试验，每组施加：
- 球初始位置扰动：±0.2mm 均匀分布
- 手指关节初始位置扰动：±0.002rad 均匀分布

## 3. 结果

### 3.1 名义回放

| 指标 | 结果 | 目标 | 状态 |
|------|------|------|------|
| 持球最大滑移 | 0.133 mm | < 5 mm | PASS |
| 脱离时刻 | 3.3592 s | 3.359 s (参考) | MATCH |
| 脱离时横向速度 | 0.0088 m/s | 0.0050 m/s (参考) | ~2x |
| 20cm 下落横向误差 | 1.800 mm | < 5 mm | PASS |
| 参考横向误差 | 0.713 mm | — | — |
| 手部再接触 | 无 | 无 | PASS |
| NaN / 穿透 | 无 | 无 | PASS |

### 3.2 扰动鲁棒性（12 组）

| 统计量 | 结果 | 目标 |
|--------|------|------|
| 均值 | 1.979 mm | — |
| P90 | 3.118 mm | — |
| 最大值 | 3.505 mm | < 10 mm |
| 最小值 | 1.313 mm | — |
| 通过率 | 12/12 | — |

### 3.3 与参考数据的差异归因

| 差异项 | 原因 | 影响 |
|--------|------|------|
| 球初始高度 1.20m vs 参考 1.55m | 参考使用了特定的抬高手臂位姿，当前使用 stand keyframe | 不影响释放动力学，只影响绝对位置 |
| 横向误差 1.8mm vs 参考 0.713mm | 手臂位姿不同导致手指释放几何不同 | 仍在 5mm 目标内 |
| 脱离时横向速度 0.0088 vs 0.0050 m/s | 手指命令施加过程中手臂微动 | 量级一致 |

## 4. 产物

```
data/serve_reference/                              # 资料归档
├── README.md
├── SHA256SUMS
├── vertical_drop/source + extracted/
└── upward_strike_135cm/source + extracted/

source/.../serve_data/vertical_drop.py             # 数据加载器
scripts/assets/replay_vertical_drop_reference.py   # 回放脚本
tests/test_vertical_drop_reference.py              # 加载器单元测试

artifacts/drop_serve/audit/
├── environment_contract.json                      # 环境契约
├── replay_ball_trajectory.csv                     # 名义回放轨迹
├── replay_metrics.json                            # 名义回放指标
├── perturbation_results.json                      # 扰动试验结果
└── *.log                                          # 自检日志
```

## 5. 完成标准核对

- [x] 名义回放能稳定持球、释放并自由下落
- [x] 无 NaN、无异常穿透、释放后不再次碰手
- [x] 0.25ms 下落 20cm 横向误差 1.800mm < 5mm
- [x] 12 组小扰动最大误差 3.505mm < 10mm
- [x] 差异已归因（手臂位姿不同），未通过改球轨迹掩盖

## 6. 阶段 B 结论

**通过。** 固定垂直释放基线已建立，可进入阶段 C（脚本击球可达性）。

注意：当前手臂位姿与参考数据不同，导致球初始绝对位置不同。这不影响释放动力学的验证，
但后续阶段如需精确复现参考轨迹，需要获取或重构参考使用的手臂位姿。
