# Step 3 完成报告

**日期**: 2026-10-28  
**状态**: ✅ 完成

## 成果

### 1. 关键 Bug 修复

**问题**: `base_env.py` 的 `step()` 函数未调用 `_compute_observations()`，导致观测值在仿真步进后不更新。

**影响**: 训练完全不收敛——策略看到的观测始终不变，无法学习。训练后的策略比零动作策略还差。

**修复**: 在 `base_env.py:208` 添加 `self._compute_observations()`

**验证**: 
- `debug_env_pipeline.py` 确认观测现在正确更新（range [0.0099, 4.1177] vs 修复前 [0.0000, 0.0000]）
- `check_vecenv.py` 17 项检查全过

### 2. 训练收敛

**配置**:
- 简化奖励函数（height + upright only，去掉 5 个惩罚项）
- 16 环境，500 iteration
- ThreadedVecEnv（~1125 steps/s）

**结果**:
| 指标 | 值 |
|------|-----|
| 最终奖励 | 4287-4331 |
| Episode 长度 | 393-397/500 (79%) |
| 训练时间 | 452s |
| 单环境评估 | **500/500 步 (100%)** |
| 高度稳定性 | 1.056-1.068 m |

**验证**: `eval_trained_policy.py` 确认训练策略成功站立完整 500 步。

### 3. 调试工具链

新增 4 个调试/评估脚本：
- `debug_env_pipeline.py` — 验证 action→observation 管线
- `eval_trained_policy.py` — 单环境策略评估
- `train_stand_balance_simple.py` — 简化奖励训练
- `check_policy_sanity_fixed.py` — 策略 sanity check

## 调试过程

### 阶段 1: 初始训练失败
- 完整奖励函数（7 项）：reward -1934, length 136/500
- 原因：奖励项太多且相互竞争

### 阶段 2: 简化奖励
- 2 项奖励（height + upright）：reward 1940, length 196/500
- 改善但未收敛

### 阶段 3: Sanity check 发现问题
- 零动作：reward 19.50, length 62.5
- 随机：reward 17.04, length 62.5
- **训练后：reward 10.06, length 27.3** ← 比零动作还差！

### 阶段 4: 排除 PD 增益
- 尝试 pd_gain_scale=0.2（降低刚度）
- 结果更差：reward 12.90, length 37.3
- 结论：PD 增益不是根因

### 阶段 5: 发现观测 bug
- `debug_env_pipeline.py` 测试 4：观测 range [0.0000, 0.0000]
- **观测不更新！** 这就是训练失败的根因

### 阶段 6: 修复并验证
- 添加 `_compute_observations()` 调用
- 重新训练：reward 4287, length 397/500
- 单环境评估：500/500 步 ✓

## 关键教训

1. **Sanity check 是必须的**: 训练策略必须比零动作和随机策略都好，否则说明有系统性问题
2. **观测更新是基础**: `step()` 必须返回更新后的观测，否则训练完全不收敛
3. **简化问题**: 从最简单的奖励开始调试，逐步增加复杂度
4. **调试工具很重要**: 快速验证环境管线是否正确，能节省大量时间

## 文件清单

### 修改的文件
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py` — 修复观测更新 bug
- `docs/mujoco_migration_plan.md` — 更新 Step 3 完成状态
- `docs/mujoco_sim2sim_handoff.md` — 添加关键数字和踩坑记录
- `项目改动记录.md` — 添加 Step 3 完成详情

### 新增的文件
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/stand_balance_simple.py` — 简化奖励环境
- `scripts/mujoco_rl/train_stand_balance_simple.py` — 简化训练脚本
- `scripts/mujoco_rl/debug_env_pipeline.py` — 环境管线调试
- `scripts/mujoco_rl/eval_trained_policy.py` — 策略评估
- `scripts/mujoco_rl/check_policy_sanity_*.py` — Sanity check 系列
- `docs/step3_training_debug.md` — 完整调试报告

### 训练产物
- `logs/mujoco_rl/stand_balance_fixed/` — 修复后的训练结果（500 iter）
- `logs/mujoco_rl/stand_balance_fixed/model_499.pt` — 最终模型

## 下一步

Step 3 已完成，框架验证通过。可以继续：
- **Step 4**: 加足底接触观测（CoP/ZMP）
- **Step 5**: 搬抛球任务到 MuJoCo
- **Step 6**: 击球任务（deferred）

建议先跑 Step 4，因为抛球任务需要足底接触信息来判断支撑状态。

## 验证命令

```bash
cd /data/wdy/Projects/agibot_tennis_lab
PY=/data/wdy/miniconda3/envs/env_isaaclab/bin/python

# 1. VecEnv 验证
$PY scripts/mujoco_rl/check_vecenv.py
# 期望：17/17 通过

# 2. 环境管线调试
$PY scripts/mujoco_rl/debug_env_pipeline.py
# 期望：Test 4 观测 range > 0

# 3. 训练策略评估
$PY scripts/mujoco_rl/eval_trained_policy.py
# 期望：Episode length: 500/500

# 4. 重新训练（可选）
$PY scripts/mujoco_rl/train_stand_balance_simple.py 16 500 logs/mujoco_rl/test
# 期望：reward > 4000, length > 390
```
