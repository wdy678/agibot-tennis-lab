# Step 4 完成报告

**日期**: 2026-10-28  
**状态**: ✅ 完成

## 成果

### 1. 足底接触观测

新增 8 维足底接触观测，用于判断支撑状态和压力中心（CoP）。

**观测维度**（OBS_DIM: 69 → 77）：
```
[69:71] 左右脚法向力（N，缩放 1/1000）
[71:73] 左脚 CoP 在脚坐标系的 xy（m）
[73:75] 右脚 CoP 在脚坐标系的 xy（m）
[75:77] 左右脚接触标志（0 或 1）
```

### 2. 实现细节

**核心函数**: `compute_foot_contacts()` in `adapters.py`

**算法**:
1. 遍历 `data.contact`，筛选脚底（`left_ankle_roll_Link`, `right_ankle_roll_Link`）与地面（`floor`）的接触对
2. 用 `mj_contactForce()` 获取每个接触的法向力
3. 累加每只脚的总法向力
4. 按法向力加权平均计算 CoP（压力中心）
5. 将 CoP 转换到脚坐标系（相对于脚 body 位置）
6. 无接触时返回哨兵值（零力 + 零 CoP），不给 NaN

**关键设计**:
- 使用 `mj_contactForce()` 而非 `cfrc_ext`，因为前者直接给出接触力，后者包含所有外力
- CoP 在脚坐标系中表示，便于策略学习（不随机器人全局位置变化）
- 接触标志是 bool，便于策略判断是否触地

### 3. 验证结果

**验证脚本**: `scripts/mujoco_rl/check_foot_contact.py`

**测试结果**（15 项检查全部通过）：

| 测试 | 结果 | 详情 |
|------|------|------|
| 重量守恒（静态） | ✓ | 误差 2.74%（< 15% 阈值） |
| 接触力变化 | ✓ | 运动前后差值 256 N |
| CoP 有效性 | ✓ | 有限值，< 0.083 m |
| 无接触哨兵值 | ✓ | 零力 + 零 CoP，无 NaN |

### 4. 文件清单

**修改的文件**:
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/adapters.py`
  - 新增 `LEFT_FOOT_BODY`, `RIGHT_FOOT_BODY`, `FLOOR_GEOM` 常量
  - 新增 `compute_foot_contacts()` 函数
  - OBS_DIM: 69 → 77
  
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py`
  - `_compute_obs_single()` 添加 8 维足底接触观测
  
- `scripts/mujoco_rl/check_vecenv.py`
  - 更新观测维度检查（69 → 77）

**新增的文件**:
- `scripts/mujoco_rl/check_foot_contact.py` — 足底接触验证脚本

### 5. 意义

**这是抛球任务的关键前置条件**。

抛球后机器人需要判断支撑状态来恢复平衡。足底接触观测提供了：
- 每只脚是否触地（接触标志）
- 每只脚承受多少力（法向力）
- 压力在哪里（CoP）

这些信息对于学习抛后平衡策略至关重要。Isaac Lab 侧也没有加这个观测，MuJoCo 侧先实现，验证效果后可以回搬。

### 6. 验证命令

```bash
cd /data/wdy/Projects/agibot_tennis_lab
PY=/data/wdy/miniconda3/envs/env_isaaclab/bin/python

# VecEnv 验证（17/17 通过）
$PY scripts/mujoco_rl/check_vecenv.py

# 足底接触验证（15/15 通过）
$PY scripts/mujoco_rl/check_foot_contact.py
```

### 7. 下一步

Step 4 完成，可以继续 Step 5（搬抛球任务到 MuJoCo）。

抛球任务需要：
- 动作 32 维（15 平衡 + 7 左臂 + 10 手指）
- 观测 114 维（包含球的位置/速度、释放相位等）
- 球的持握与释放机制（weld equality 或接触物理）
- 抛球判据和奖励函数

建议先实现基础版本（不含手指），验证闭环后再加手指。
