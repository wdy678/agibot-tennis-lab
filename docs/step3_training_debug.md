# Step 3 训练调试报告

**日期**: 2026-10-28  
**目标**: 调试站立平衡训练不收敛问题

## 最终结果（成功！）

### 根因发现

**关键 Bug**: `step()` 函数没有调用 `_compute_observations()`，导致观测值在仿真步进后不更新。

**修复**: 在 `base_env.py:208` 添加 `self._compute_observations()`

### 训练结果（修复后）

| 指标 | 值 |
|------|-----|
| 最终奖励 | 4287-4331 |
| Episode 长度 | 393-397/500 (79%) |
| 训练时间 | 500 iter, 452s |
| 单环境评估 | **500/500 步 (100%)** |
| 高度稳定性 | 1.056-1.068 m |

### 验证

```bash
# 单环境评估：训练策略成功站立 500 步
python scripts/mujoco_rl/eval_trained_policy.py
# 结果：Episode length: 500/500, Total reward: 5428
```

**结论**: 训练完全收敛，策略能够稳定站立。

## 关键发现（历史）

### Sanity Check 结果

**训练后的策略比零动作和随机策略都差！**

| 策略 | 奖励/步 | episode 长度 |
|------|---------|--------------|
| 零动作 | 19.50 | 62.5/500 |
| 随机 (std=0.1) | 17.04 | 62.5/500 |
| **训练 500 iter** | **10.06** | **27.3/500** |

**结论**: 训练不仅没有收敛，反而学到了比零动作更差的策略。这是系统性问题，不是训练不足。

## 实验记录

### 实验 1: 完整奖励函数（7 项）
- **配置**: 16 envs, 200 iterations
- **结果**: reward -1934, episode length 136/500 (27%)
- **问题**: 奖励项太多且相互竞争，负奖励主导

### 实验 2: 简化奖励（仅 height + upright）
- **配置**: 16 envs, 100 iterations, tight scales (std=0.2/0.1)
- **结果**: reward 1940, episode length 196/500 (39%)
- **改进**: 去掉惩罚项后明显好转

### 实验 3: 更宽的奖励尺度
- **配置**: 16 envs, 300 iterations, wide scales (std=0.5/0.2)
- **结果**: reward 846, episode length 153/500 (31%)
- **结论**: 宽尺度使奖励景观太平，梯度信号弱，反而更差

### 实验 4: 长时间训练
- **配置**: 16 envs, 500 iterations, tight scales
- **结果**: reward 2197, episode length 215/500 (43%)
- **轨迹**: 1628 → 1888 → 1410 → 1953 → 1139 → 2000 → 2197（剧烈震荡）
- **结论**: 学习不稳定，未收敛

## 关键发现

1. **框架验证通过**: check_vecenv.py 17 项检查全过
2. **简化奖励有效**: 2 项 > 7 项，tight scales > wide scales
3. **训练不稳定**: 奖励震荡，episode length 卡在 40% 左右
4. **最佳结果**: reward ~2200, length ~215/500 steps

## 可能根因

### 1. PD 增益过高
- 当前: knee kp=5000, kv=160
- 问题: 高刚度使动作空间太"硬"，策略难以探索
- 对比: Isaac Lab 用隐式积分，kp=250 即可

### 2. PPO 超参数未调优
- 当前: lr=3e-4, entropy=0.005, clip=0.2
- 可能需要: 更小的学习率、更高的熵系数、课程学习

### 3. 观测空间复杂
- 69 维观测，15 维动作
- 可能需要: 观测归一化、特征选择

## 下一步选项

### 选项 A: 降低 PD 增益训练
```python
# 在 MuJoCoEnvCfg 中添加 pd_scale 参数
# 训练时用 kp=1000（Isaac Lab 的 4×），推理时用 kp=5000
```
- **优点**: 直接解决探索困难
- **缺点**: 需要修改 base_env.py，可能影响物理一致性

### 选项 B: 系统调优 PPO 超参数
```bash
# 网格搜索
for lr in 1e-4 3e-4 1e-3; do
  for entropy in 0.01 0.02 0.05; do
    python train_stand_balance_simple.py 16 300 logs/tune_lr${lr}_ent${entropy}
  done
done
```
- **优点**: 不改动环境代码
- **缺点**: 耗时长（每个配置 4 分钟，27 个配置 = 2 小时）

### 选项 C: 接受部分收敛，进入 Step 4
- **理由**: 框架已验证，训练收敛是独立问题
- **风险**: Step 4/5/6 可能遇到类似问题

### 选项 D: 深入调试
1. 测试零动作策略的奖励（sanity check）
2. 可视化策略行为（看它在学什么）
3. 检查观测分布（是否有异常值）

## 建议

**根因确认**: Sanity check 证明训练后的策略比零动作差，说明 PD 增益过高导致动作空间太"硬"，策略无法有效探索。

**立即执行**: 实现运行时 PD 增益缩放，训练时用低增益（kp×0.2），推理时用原始增益。

**实现方案**:
```python
# 在 MuJoCoEnvCfg 中添加
pd_gain_scale: float = 1.0  # 训练时设为 0.2

# 在 MuJoCoVecEnv.__init__ 中
if self.cfg.pd_gain_scale != 1.0:
    # 缩放 position actuator 的 kp 和 kv
    for i in range(self.model.nu):
        if self.model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_NONE:
            # position actuator: gainprm[0] = kp, biasprm[1] = -kp, biasprm[2] = -kv
            self.model.actuator_gainprm[i, 0] *= self.cfg.pd_gain_scale
            self.model.actuator_biasprm[i, 1] *= self.cfg.pd_gain_scale
            self.model.actuator_biasprm[i, 2] *= self.cfg.pd_gain_scale
```

**验证步骤**:
1. 用 pd_gain_scale=0.2 重新训练 500 iter
2. 运行 sanity check，确认训练策略 > 零动作 > 随机
3. 如果有效，逐步提高 scale 找到最优值
4. 记录训练用增益 vs 推理用增益的差异

## 文件清单

- `stand_balance_simple.py`: 简化奖励环境
- `train_stand_balance_simple.py`: 训练脚本
- `logs/mujoco_rl/stand_balance_simple_long/`: 500 iter 训练结果
- `/tmp/train_simple_long.log`: 完整训练日志
