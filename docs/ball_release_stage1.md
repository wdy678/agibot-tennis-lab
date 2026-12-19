# 左手竖直上抛训练

任务名称：`Agibot-A3-OmniHand-Ball-Toss-v0`。历史名称
`Agibot-A3-OmniHand-Ball-Release-v0` 保留为完全相同任务的兼容别名。

## 初始状态

- 机器人采用浮动基座，双脚站地；腰和双腿参与控制，并非固定身体。
- 左手位于腰部侧前方，掌面法向朝上，球心位于掌面中心上方。
- 开始后的 0.15 秒是确定性准备段，策略动作暂时归零，让双脚和掌球接触稳定。
- 球为直径 40 mm、质量 2.7 g 的动态刚体，有重力和碰撞，不吸附、不焊接。

策略共控制 32 个主动关节：腰 3 个、双腿 12 个、左臂 7 个和左手 10 个。
右臂和头部保持默认位置。观测包含基座速度与姿态、受控关节位置与速度、
球在掌坐标系中的位置与速度、准备/上抛阶段、球接触力和上一动作。

## 目标和成功条件

准备段后，策略需要让球离开手掌并竖直向上运动：

- 目标上升高度为 0.50 m；0.30–0.70 m 计为合格，超过 0.80 m 立即失败。
- 从离手点到最高点的横向漂移不超过 0.08 m，释放横向速度不超过 0.18 m/s；
  漂移超过 0.15 m 会提前结束。
- 必须先在准备段检测到实际掌球接触，离手初速度的竖直分量至少为 0.50 m/s。
- 球到达最高点且高度、方向都合格才记为成功。

稠密奖励包括竖直速度、球的上升进度、掌面朝上、目标高度和低横向漂移；
最终成功另有奖励。身体方面持续奖励直立、骨盆高度和低基座速度，惩罚偏离默认
站姿和剧烈动作。身体倾角超过约 0.45 rad（26°）或骨盆高度低于 0.85 m
立即按摔倒结束。

## 验证与训练

离线判据测试：

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python -m unittest tests/test_ball_release_metrics.py
```

无策略物理检查（应看到 `hold_success_rate: 1.0`）：

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/assets/check_ball_release.py \
  --headless --device cuda:0
```

训练：

```bash
/data/wdy/miniconda3/envs/env_isaaclab/bin/python scripts/rsl_rl/train.py \
  --task Agibot-A3-OmniHand-Ball-Toss-v0 \
  --num_envs 128 --max_iterations 1000 --headless --device cuda:0
```

训练日志和权重位于 `logs/rsl_rl/agibot_ball_toss/`。重点关注：
`Release/hold_success_rate`、`Release/release_rate`、
`Release/vertical_toss_success_rate`、`Release/mean_max_rise_m` 和
`Release/mean_max_xy_drift_m`。
