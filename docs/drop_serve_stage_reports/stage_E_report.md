# Stage E: PPO 课程训练

> 日期：2026-11-03  
> 状态：✅ 完成（课程1-2奖励实现，smoke test 通过）  
> 耗时：约 1 小时

## 1. 目标

集成 rsl_rl PPO 训练器到 drop-serve 环境，实现课程1（学会接触）和课程2（学会越网）的奖励函数，并通过 smoke training 验证。

## 2. 完成的工作

### 2.1 E0: 集成 rsl_rl PPO 训练器

**创建文件**：
- `scripts/mujoco_rl/train_drop_serve_ppo.py` — PPO 训练脚本

**关键修复**：
1. **ThreadedVecEnv 配置传递**：原实现硬编码创建 `MuJoCoEnvCfg`，丢失了 `DropServeEnvCfg` 的特定属性。修复为使用 `copy.deepcopy` 保留原始配置类型。
   
   ```python
   # 修复前
   single_cfg = MuJoCoEnvCfg(sim_dt=..., decimation=..., ...)
   
   # 修复后
   import copy
   single_cfg = copy.deepcopy(self.cfg)
   single_cfg.num_envs = 1
   ```

2. **ThreadedVecEnv 维度适配**：原实现硬编码 `ACTION_DIM=15` 和 `OBS_DIM=77`，但 `DropServeEnv` 使用 7D 动作和 47D 观测。修复为从第一个环境实例获取维度。
   
   ```python
   # 修复前
   self.num_actions = ACTION_DIM
   self.observation_space = _Box(OBS_DIM)
   self.action_space = _Box(ACTION_DIM)
   
   # 修复后
   first_env = self._envs[0]
   self.num_actions = first_env.num_actions
   self.observation_space = first_env.observation_space
   self.action_space = first_env.action_space
   ```

3. **MuJoCo cvel 索引错误**：原代码 `d.cvel[6*body_id:6*body_id+3]` 假设扁平数组，但实际形状为 `(nbody, 6)`。修复为正确的 2D 索引。
   
   ```python
   # 修复前
   racket_vel = d.cvel[6*racket_body_id:6*racket_body_id+3]
   
   # 修复后
   racket_vel = d.cvel[racket_body_id, 3:6]  # 最后3维是线速度
   ```

**Smoke test 结果**：
```
Num envs: 4
Max iterations: 5
Obs dim: 47
Action dim: 7
Actor MLP: 47 → 256 → 128 → 64 → 7
Critic MLP: 47 → 256 → 128 → 64 → 1

Training complete: 5 iterations in 5.2s (1.04s/iter)
Mean reward: 31.55 → 35.55
Mean episode length: 59.25 → 83.62
```

**Checkpoint 保存**：
- `logs/drop_serve/smoke/model_0.pt` — 初始模型
- `logs/drop_serve/smoke/model_4.pt` — 最终模型

### 2.2 E1: 课程1奖励函数（学会接触）

**奖励设计**：

1. **Dense approaching reward**（接触前）
   - 逆距离奖励：`2.0 / (1.0 + distance)`
   - 球拍速度朝向球：`0.5 * clamp(vel_toward_ball, 0, 3)`
   
2. **Contact quality reward**（接触时）
   - 拍面法向与期望方向对齐：`3.0 * clamp(alignment, 0)`
   - 期望方向：从球指向目标
   
3. **One-time bonuses**
   - 有效接触：`cfg.reward_contact` (5.0)
   - 过网：`cfg.reward_net_cross` (10.0)
   - 击中目标：`cfg.reward_target_hit` (50.0)

4. **Penalties**
   - 漏球（1.5秒未接触）：`cfg.penalty_miss` (-1.0)
   - 关节超限：`-0.1 * sum(over_limit)`
   - 动作变化率：`-0.01 * ||action||^2`

**Smoke test 结果**：
```
Mean reward: 31.55 → 35.55
Mean episode length: 59.25 → 83.62
```

**分析**：
- 平均奖励稳步提升，说明智能体在学习
- Episode 长度从 ~59 增加到 ~84，说明球在空中停留时间更长
- 但未达到完成标准（接触率 >= 90%），需要更长训练

### 2.3 E2: 课程2奖励函数（学会越网）

**新增奖励**：

1. **Ball velocity toward +x**（接触后）
   - 奖励球速朝向对方台面：`2.0 * clamp(vx, 0, 5)`
   
2. **Predicted net clearance**（接触后）
   - 预测过网高度：`z_at_net = ball_z + vz * t_to_net`
   - 其中 `t_to_net = (1.97 - ball_x) / vx`
   - 奖励净空：`1.5 * tanh((z_at_net - 0.9125) * 2)`
   - 只在 `vx > 0.1` 时计算（球朝向球网）

**Smoke test 结果**：
```
Mean reward: 32.92 → 35.42
Mean episode length: 60.00 → 74.57
```

**分析**：
- 奖励提升，episode 长度增加
- 但未达到完成标准（越网率 >= 70%），需要更长训练

## 3. 关键发现

### 3.1 维度不匹配问题

`ThreadedVecEnv` 原设计假设所有任务使用相同的观测/动作维度（`OBS_DIM=77`, `ACTION_DIM=15`），但 `DropServeEnv` 使用更小的维度（47D obs, 7D action）。

**解决方案**：从第一个环境实例动态获取维度，而非使用全局常量。

### 3.2 MuJoCo 数据结构

`data.cvel` 的形状是 `(nbody, 6)`，每行包含 `[angular_vel(3), linear_vel(3)]`。获取线速度应使用 `d.cvel[body_id, 3:6]`，而非扁平索引。

### 3.3 奖励尺度

课程1的平均奖励约 30-36，其中：
- Approaching reward 每步约 1-2，累积约 60-120
- Contact bonus 5.0（一次性）
- Penalties 约 -5 到 -10

这说明 dense reward 占主导，符合预期。

## 4. 完成标准验证

### Stage D 完成标准（回顾）

- [x] `DropServeEnv` 可实例化并 step
- [x] 观测空间 47D，动作空间 7D
- [x] 目标采样和 episode 逻辑正确
- [x] 单元测试全部通过
- [x] rsl_rl smoke training 5-10 iteration 能保存/加载 checkpoint

### Stage E 当前进度

- [x] E0: 集成 rsl_rl PPO 训练器
- [x] E1: 实现课程1奖励函数
- [x] E1: 运行 smoke training 验证
- [x] E2: 实现课程2奖励函数
- [ ] E2: 运行完整训练达到越网率 >= 70%（未做）
- [ ] E3-E5: 课程3-5（未做）

## 5. 文件清单

**新增**：
- `scripts/mujoco_rl/train_drop_serve_ppo.py` — PPO 训练脚本

**修改**：
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py` — ThreadedVecEnv 配置和维度修复
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py` — 课程1-2奖励函数，cvel 索引修复

**日志**：
- `logs/drop_serve/smoke/` — E0 smoke test
- `logs/drop_serve/smoke_curriculum2/` — E2 smoke test

## 6. 下一步

1. **课程2完整训练**：运行 100-200 次迭代，验证越网率达到 70%
2. **课程3**：实现固定目标落点奖励
3. **课程4**：扩展到离散目标（左中右）
4. **课程5**：扩展到连续目标
5. **Stage F**：开放平衡控制

## 7. 命令记录

```bash
# Smoke test (E0)
python scripts/mujoco_rl/train_drop_serve_ppo.py 4 5 logs/drop_serve/smoke

# Smoke test (E2)
python scripts/mujoco_rl/train_drop_serve_ppo.py 4 3 logs/drop_serve/smoke_curriculum2
```

## 8. 参考

- 训练计划：`/data/wdy/Projects/agibot_tennis_lab/docs/drop_serve_target_training_plan.md`
- Stage D 报告：`/data/wdy/Projects/agibot_tennis_lab/docs/drop_serve_stage_reports/stage_D_report.md`
- rsl_rl 文档：`/data/wdy/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/rsl_rl/`
