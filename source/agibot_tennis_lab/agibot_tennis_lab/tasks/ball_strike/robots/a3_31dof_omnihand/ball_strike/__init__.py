"""Register the first-stage descending-ball strike environment."""

import gymnasium as gym

gym.register(
    id="Agibot-A3-OmniHand-Ball-Strike-v0",
    entry_point="agibot_tennis_lab.tasks.ball_strike.env:BallStrikeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_strike_env_cfg:AgibotBallStrikeEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.ball_strike.agents.rsl_rl_ppo_cfg:AgibotBallStrikePPORunnerCfg",
    },
)

gym.register(
    id="Agibot-A3-OmniHand-Stand-Balance-v0",
    entry_point="agibot_tennis_lab.tasks.ball_strike.env:BallStrikeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_strike_env_cfg:AgibotStandBalanceEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.ball_strike.agents.rsl_rl_ppo_cfg:AgibotBallStrikePPORunnerCfg",
    },
)

gym.register(
    id="Agibot-A3-OmniHand-Stand-Neutral-v0",
    entry_point="agibot_tennis_lab.tasks.ball_strike.env:BallStrikeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_strike_env_cfg:AgibotStandNeutralEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.ball_strike.agents.rsl_rl_ppo_cfg:AgibotBallStrikePPORunnerCfg",
    },
)
