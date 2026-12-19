# 落球发球定点训练：下一步完整执行计划

> 创建日期：2026-11-04  
> 项目目录：`/data/wdy/Projects/agibot_tennis_lab`  
> 当前状态：真实拍面碰撞、有效越网和落台事件链路已打通；尚未实现可靠的定点落球策略  
> 执行原则：先验证环境与指标，再按课程逐步训练；未通过当前阶段验收时，不进入下一阶段

---

## 1. 最终目标

机器人左手持球并释放，右手球拍完成发球。策略接收目标落点，根据目标位置调整挥拍，使球：

1. 与右侧球拍正面发生真实 MuJoCo 接触；
2. 球体完整地从网顶上方、两根网柱之间通过；
3. 落在对方半台；
4. 落点跟随输入目标变化，实现“指哪打哪”。

最终建议验收指标：

| 指标 | 最低要求 | 期望要求 |
|---|---:|---:|
| 真实拍面接触率 | 90% | 95% |
| 有效越网率 | 80% | 90% |
| 对方台面落地率 | 70% | 85% |
| 目标命中率（半径 0.15m） | 60% | 75% |
| 平均落点误差 | ≤0.20m | ≤0.15m |

所有比率均使用完整 episode 统计，不能用单步布尔值的平均数代替。

---

## 2. 当前已确认的基线

### 2.1 已修复

- 左臂持球姿态的 `jnt_qposadr` 映射已修复；
- 球位于右臂可达区域；
- 使用训练专用场景，不修改原始 deploy 场景；
- 球与显式球拍正面碰撞已开启；
- 接触检测改为真实 MuJoCo 接触，并按物理子步检查；
- 释放时刻、reset 缓存和 episode 事件保存已修复；
- 越网要求球体高于网顶且位于网柱之间；
- 落台要求球位于对方半台的真实边界内；
- `ThreadedVecEnv` 已聚合接触率、越网率和成功率。

### 2.2 当前 scripted 回放结果

- 真实拍面接触：成功；
- 有效越网：成功；
- 落到对方台面：成功；
- 网面交点约：`[1.970, 0.630, 0.960] m`；
- 固定目标：`[2.470, 0.000] m`；
- 实际落点约：`[2.565, 0.924] m`；
- 目标命中：失败，横向误差约 `0.93m`。

因此当前只能证明环境动作—碰撞—越网—落台链路可工作，不能证明定点发球已经实现。

基线报告：

- `docs/drop_serve_stage_reports/stage_E_postfix_validation.md`
- `artifacts/drop_serve/scripted/scripted_env_replay_metrics.json`

---

## 3. 阶段总览

| 阶段 | 主要目标 | 是否允许长时 PPO |
|---|---|---|
| P0 | 冻结并回归验证当前环境 | 否 |
| P1 | 完成 scripted 参数扫描和目标落点基线 | 否 |
| P2 | 固化事件、奖励和 episode 评测定义 | 否 |
| P3 | 验证 PPO 动作覆盖、日志和 checkpoint 链路 | 仅 smoke test |
| P4 | 课程 1：真实拍面接触 | 是 |
| P5 | 课程 2：有效越网 | 是 |
| P6 | 课程 3：固定中心目标 | 是 |
| P7 | 课程 4：左中右离散目标 | 是 |
| P8 | 课程 5：连续目标 | 是 |
| P9 | 独立评测和结果归档 | 否 |
| P10 | 平衡控制与真机迁移准备 | 后续阶段 |

---

# P0：冻结环境并建立回归基线

## P0.1 固定关键文件

涉及文件：

- `deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml`
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py`
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py`
- `source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py`
- `tests/test_drop_serve_env.py`

记录以下配置：

- MuJoCo timestep；
- policy control frequency；
- decimation；
- episode length；
- 释放时间；
- 右臂默认位置与动作缩放；
- 关节范围；
- 球半径、球质量；
- 球桌、球网坐标；
- 当前奖励权重。

建议新增机器可读快照：

```text
artifacts/drop_serve/config_snapshots/stage_E_postfix.json
```

## P0.2 运行回归测试

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python \
tests/test_drop_serve_env.py
```

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python -m py_compile \
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve.py \
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/tasks/drop_serve_cfg.py \
source/agibot_tennis_lab/agibot_tennis_lab/mujoco_envs/base_env.py \
scripts/assets/check_drop_serve_scripted_v2.py \
scripts/assets/replay_scripted_in_drop_serve_env.py
```

## P0 验收条件

- 所有单元测试通过；
- 无 NaN/Inf；
- 47 维 observation 和 7 维 action 正确；
- reset 缓存与 MuJoCo 状态一致；
- 真实拍面碰撞测试通过；
- 有效越网几何测试通过；
- 对方半台边界测试通过；
- `ThreadedVecEnv` 返回非空事件日志。

若任一项失败，停止后续任务并修复。

---

# P1：建立可控落点的 scripted 基线

## P1.1 创建批量扫描脚本

新增：

```text
scripts/assets/sweep_drop_serve_scripted_targets.py
```

第一轮扫描参数：

- `swing_y_offset`：`[-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20]`；
- 击球延迟：以当前值为中心上下扫描 `±20ms`、`±40ms`；
- post waypoint 的 x/y/z 偏移；
- 拍面目标法向的俯仰和横摆角；
- 必要时扫描 swing duration。

每次实验必须记录：

```json
{
  "parameters": {},
  "contact": true,
  "contact_time_s": 0.82,
  "ball_velocity_after_contact": [0, 0, 0],
  "net_plane_crossing": [0, 0, 0],
  "valid_net_cross": true,
  "landing_xy": [0, 0],
  "target_xy": [0, 0],
  "landing_error_m": 0.0,
  "success": false
}
```

输出：

```text
artifacts/drop_serve/scripted/scripted_target_sweep.json
artifacts/drop_serve/scripted/scripted_target_sweep.csv
```

## P1.2 优先修正横向偏差

先固定接触高度和击球时刻，降低接触后 `vy`，将中心目标的落点 y 从约 `+0.92m` 拉回 `0m`。

调参顺序：

1. hit waypoint 的 y 偏移；
2. post waypoint 的 y 偏移；
3. 拍面法向的横摆角；
4. hit → post 路段持续时间；
5. 接触时拍面横向速度。

禁止仅使用静态 IK 距离作为成功依据，必须使用动态 MuJoCo 落点。

## P1.3 再修正前后距离

横向误差进入 `±0.20m` 后，再调整：

- 接触后 `vx`；
- 接触后 `vz`；
- 击球时间；
- post waypoint 的 x/z；
- 拍面法向俯仰角。

使中心目标落点 x 接近 `2.47m`。

## P1.4 生成三目标参考

至少生成：

```text
左侧目标：[2.47, -0.40]
中心目标：[2.47,  0.00]
右侧目标：[2.47, +0.40]
```

每个目标保存至少 3 条成功轨迹。

## P1 验收条件

每条合格参考轨迹均须：

- 发生真实拍面接触；
- 从网顶上方、网柱之间通过；
- 落在对方半台；
- 目标误差不超过 `0.30m`；
- 所有右臂关节目标在动作与关节范围内；
- 不依赖直接写入右臂 `qpos`。

如果 scripted 路点无法产生三个不同方向的落点，停止正式 PPO，继续处理动作参数化或可达性问题。

---

# P2：固定事件、奖励和课程定义

## P2.1 统一 episode 事件

每个 episode 必须保存：

- `contact`；
- `contact_time_s`；
- `valid_net_cross`；
- `net_plane_crossing_xyz`；
- `net_clearance_m`；
- `opponent_table_landing`；
- `landing_xy`；
- `target_xy`；
- `landing_error_m`；
- `success`；
- `failure_reason`。

`failure_reason` 至少区分：

```text
missed_ball
wrong_racket_surface
hit_net
passed_outside_posts
landed_near_side
landed_out_of_table
target_miss
robot_fall
timeout
```

## P2.2 准确落点检测

当前近似高度检测应升级为真实球—桌接触事件：

- 检测 `toss_ball` 与 `pp_top` 接触；
- 接触发生时保存球心或接触点的 x/y；
- 只允许接触后第一次桌面落点作为发球落点；
- 桌外落地不能标记为台面落地；
- 桌边碰撞单独记录，避免和有效落台混淆。

## P2.3 课程 1 奖励：接触

启用：

- 球拍接近球；
- 拍面速度朝向预测球位置；
- 真实拍面碰撞一次性奖励；
- 漏球惩罚；
- 动作幅度/动作变化惩罚；
- 关节极限惩罚。

暂不让越网和目标奖励主导梯度。

## P2.4 课程 2 奖励：有效越网

仅在真实接触后计算：

- 正 x 方向球速；
- 使用重力项预测网面高度；
- 预测网面 y 坐标；
- 有效越网一次性奖励；
- 下网、撞网、绕网、横向出界惩罚。

## P2.5 课程 3 奖励：固定目标

建议拆分为：

- 对方台面真实落地奖励；
- 落点距离 dense reward；
- 目标半径内一次性成功奖励；
- 桌外落地惩罚。

推荐从 `0.30m` 目标半径开始，再收紧到 `0.20m`、`0.15m`。

## P2 验收条件

- 为所有关键事件编写单元测试；
- 手工构造的失败轨迹不会获得成功奖励；
- reward 分项可单独记录；
- 同一事件的一次性奖励不会重复发放；
- episode reset 后所有事件标记正确清零；
- done 前的事件统计不会因自动 reset 丢失。

---

# P3：训练管线 smoke test

## P3.1 动作覆盖检查

新增：

```text
scripts/assets/check_drop_serve_action_coverage.py
```

对 scripted 参考中的 `q_pre/q_hit/q_post` 逐关节计算：

```text
action = (target_q - default_q) / action_scale
```

检查：

- 是否超出 `clip_actions`；
- 是否被关节 target clamp 截断；
- 执行器是否能在给定时间内跟踪路点；
- 实际 q 与 target q 的峰值、均值误差；
- 关节速度和加速度是否过大。

## P3.2 日志管线检查

运行 2 个环境一步测试，确认：

```python
extras["log"] == {
    "contact_rate": ...,
    "net_cross_rate": ...,
    "success_rate": ...,
}
```

随后确认 rsl_rl 能将这些指标写入 TensorBoard。

## P3.3 运行 10 iteration smoke training

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python \
scripts/mujoco_rl/train_drop_serve_ppo.py \
8 10 logs/drop_serve/postfix_smoke
```

检查：

- checkpoint 正常保存；
- observation、reward、value、loss 无 NaN/Inf；
- episode 会结束和 reset；
- TensorBoard 有接触、越网、成功指标；
- 训练结束后可加载 checkpoint 评测。

## P3 验收条件

- smoke training 完整结束；
- checkpoint 可加载；
- 三项核心事件指标非空；
- 至少一项 episode 指标随采样被记录；
- 未发现动作覆盖不足；
- 未发现关节范围或 actuator target 错误。

未满足时禁止启动长时训练。

---

# P4：课程 1——真实拍面接触

## P4.1 训练配置

- 固定球释放状态；
- 固定中心目标，但目标奖励权重设低或关闭；
- 主要优化接触；
- 建议先使用 16 个环境；
- 保存频率不大于 50 iteration；
- 每个 checkpoint 自动进行短评测。

建议起始命令：

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python \
scripts/mujoco_rl/train_drop_serve_ppo.py \
16 300 logs/drop_serve/stage1_contact
```

## P4.2 监控指标

- episode 接触率；
- 接触时间分布；
- 接触面类型；
- 接触前拍球距离；
- 漏球率；
- 关节限位率；
- episode reward 分项。

## P4 验收条件

- 100 episode 滑窗接触率 ≥90%；
- 评测 100 episode 接触率 ≥90%；
- 接触来自 `right_racket_collision`；
- 无明显关节越限；
- 接触时间集中在允许窗口内。

如果接触率长期低于 50%，优先检查初始拍位、动作尺度、接近奖励、释放时间和控制带宽，不直接增加训练迭代。

---

# P5：课程 2——有效越网

## P5.1 初始化

从 P4 最佳 checkpoint 继续训练，不从随机策略重新开始。

启用：

- 正 x 球速奖励；
- 含重力的网面预测奖励；
- 有效越网奖励；
- 撞网/下网/绕网惩罚；
- 横向出界惩罚。

## P5.2 建议规模

```text
num_envs：16～32
iterations：300～500
```

## P5 验收条件

- 接触率 ≥90%；
- 有效越网率 ≥80%；
- 绕网成功计数为 0；
- 低于网顶的轨迹不会计为越网；
- 网面净空分布合理，不依赖极高弧线；
- 独立评测结果与训练日志一致。

---

# P6：课程 3——固定中心目标

## P6.1 目标

```text
target_xy = [2.47, 0.00]
```

从 P5 最佳 checkpoint 继续。

## P6.2 目标半径课程

依次使用：

```text
0.30m → 0.20m → 0.15m
```

只有当前半径的 100 episode 滑窗成功率达到 70%，才收紧半径。

## P6.3 监控

- 对方台面落地率；
- 平均 x 误差；
- 平均 y 误差；
- 平均欧氏落点误差；
- 目标半径内成功率；
- 出界率和撞网率。

## P6 验收条件

- 接触率 ≥90%；
- 有效越网率 ≥80%；
- 对方台面落地率 ≥70%；
- 0.15m 半径命中率 ≥60%；
- 平均落点误差 ≤0.20m；
- 独立评测至少 3 个随机种子结果稳定。

---

# P7：课程 4——左、中、右离散目标

目标集合：

```text
[2.47, -0.40]
[2.47,  0.00]
[2.47, +0.40]
```

## P7.1 观测检查

确认 observation 中的目标坐标会随 episode 改变，并采用一致的参考系与归一化尺度。

必须通过测试证明：

- 三个目标产生不同 observation；
- reset 后目标正确更新；
- policy 不能通过 observation 外的信息推断目标；
- target 不会在自动 reset 时与日志错位。

## P7.2 均衡采样

- 三个目标采样概率相等；
- 按目标分别记录训练次数和成功率；
- 不只统计全局平均值。

## P7 验收条件

| 目标 | 接触率 | 有效越网率 | 落台率 | 0.20m 命中率 |
|---|---:|---:|---:|---:|
| 左 | ≥90% | ≥80% | ≥70% | ≥50% |
| 中 | ≥90% | ≥80% | ≥70% | ≥60% |
| 右 | ≥90% | ≥80% | ≥70% | ≥50% |

另外，三个目标对应的落点分布均值必须明显分离，防止策略始终发向同一点。

---

# P8：课程 5——连续目标

建议目标范围：

```text
x ∈ [NET_X + 0.20, TABLE_FAR_EDGE_X - 0.20]
y ∈ [-0.55, +0.55]
```

## P8.1 课程扩展

先从离散目标附近加入小扰动，再逐步扩大到完整连续范围，避免目标分布突然变化。

## P8.2 评测分桶

将台面划分为网格，按目标区域分别统计：

- 样本数；
- 平均落点误差；
- 目标命中率；
- 越网率；
- 出界率。

## P8 验收条件

- 整体平均误差 ≤0.20m；
- 90% 分位误差 ≤0.35m；
- 台面不同区域均有有效样本；
- 不存在长期未成功的目标区域；
- 目标与实际落点在 x/y 两个方向都有显著正相关。

---

# P9：独立评测与归档

## P9.1 完善评测脚本

更新：

```text
scripts/mujoco_rl/eval_drop_serve_v2.py
```

输出至少包含：

- episode 数；
- 接触率；
- 有效越网率；
- 对方台面落地率；
- 目标命中率；
- x/y/欧氏落点误差；
- 接触时间均值、标准差；
- 网面净空均值、最小值；
- 漏球、撞网、绕网、出界比例；
- 每个目标或目标区域的独立指标。

## P9.2 固定评测协议

每个候选 checkpoint：

- 至少评测 100 episode；
- 使用 3 个固定随机种子；
- 报告均值和标准差；
- 评测期间禁用探索噪声；
- 不依据训练 reward 直接判定完成。

## P9.3 保存轨迹

每个阶段至少保存：

- 5 条成功轨迹；
- 5 条漏球轨迹；
- 3 条撞网/下网轨迹；
- 3 条出界或落点偏差轨迹。

每条轨迹保存：

```text
time
ball_pos
ball_vel
racket_pos
racket_vel
racket_normal
right_arm_q
right_arm_target
target_xy
contact_event
net_cross_event
landing_event
```

建议目录：

```text
artifacts/drop_serve/eval/stage1_contact/
artifacts/drop_serve/eval/stage2_net/
artifacts/drop_serve/eval/stage3_fixed_target/
artifacts/drop_serve/eval/stage4_discrete_targets/
artifacts/drop_serve/eval/stage5_continuous_targets/
```

## P9.4 最终报告

新增：

```text
docs/drop_serve_stage_reports/stage_E_final_training_report.md
```

报告必须包含：

- 环境与配置版本；
- checkpoint 路径；
- 训练曲线；
- 三个随机种子的评测结果；
- 成功和失败轨迹分析；
- 已知限制；
- 是否达到最终验收标准。

---

# P10：平衡控制与真机迁移准备

此阶段不属于当前固定底座落球发球训练，只有 P6/P7 达标后才进入。

需要检查：

1. 移除训练专用 base weld 后的全身稳定性；
2. 是否开放腰、腿或平衡控制；
3. 右臂关节速度、加速度和力矩限制；
4. 真实控制频率与仿真 50Hz 的一致性；
5. actuator delay、观测延迟和通信延迟；
6. 球拍质量、惯量和安装误差；
7. 球和球桌的摩擦、恢复系数标定；
8. 左手释放时间和初始球速误差；
9. domain randomization；
10. 从低速、软球或安全区域开始的真机验证方案。

---

## 4. 执行顺序与停止条件

严格顺序：

```text
P0 环境回归
→ P1 scripted 多目标基线
→ P2 事件和奖励固化
→ P3 PPO smoke test
→ P4 接触训练
→ P5 有效越网训练
→ P6 固定目标训练
→ P7 离散目标训练
→ P8 连续目标训练
→ P9 独立评测与归档
→ P10 平衡和真机迁移
```

任何阶段出现以下情况时停止长时训练：

- 测试失败；
- NaN/Inf；
- episode 指标为空或 reset 前丢失；
- 动作无法覆盖参考姿态；
- 接触来自错误碰撞体；
- 低于网顶或绕网轨迹被计为成功；
- 台外落地被计为命中；
- reward 上升但真实事件率不升；
- checkpoint 无法加载或复现；
- 指标只在单一随机种子上有效。

---

## 5. AI 执行要求

执行本计划的 AI 应遵守：

1. 每次只执行当前阶段，不擅自跳到长时训练；
2. 修改前先阅读相关实现和现有测试；
3. 每项物理事件都使用 MuJoCo 真实状态或接触验证；
4. 每次修改后运行针对性测试和完整回归测试；
5. 保存机器可读结果，不只在终端打印；
6. 不覆盖已有训练结果，使用新的日志目录；
7. 不把 scripted 路点结果描述成 PPO 策略结果；
8. 不把平均 reward 描述成物理任务成功；
9. 每阶段完成后更新对应报告并列出未解决问题；
10. 只有满足阶段验收条件后，才标记该阶段完成。

---

## 6. 下一次立即执行的任务

下一次应从 P0 和 P1 开始，具体顺序：

1. 保存当前环境配置快照；
2. 运行完整环境测试和编译检查；
3. 创建 `sweep_drop_serve_scripted_targets.py`；
4. 批量扫描横向 offset、击球时刻和拍面姿态；
5. 输出 JSON/CSV 扫描结果；
6. 找到中心目标误差最小的参数；
7. 再生成左、中、右三个目标的 scripted 参考；
8. P1 验收通过后再处理奖励和 PPO smoke test。

当前不应直接启动数百 iteration 的 PPO 正式训练。

