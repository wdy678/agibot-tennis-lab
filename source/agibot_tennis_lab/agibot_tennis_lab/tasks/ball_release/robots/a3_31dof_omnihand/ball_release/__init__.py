import gymnasium as gym

gym.register(
    id="Agibot-A3-OmniHand-Ball-Release-v0",
    entry_point="agibot_tennis_lab.tasks.ball_release.env:BallReleaseEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_release_env_cfg:AgibotBallReleaseEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.ball_release.agents.rsl_rl_ppo_cfg:AgibotBallReleasePPORunnerCfg",
    },
)

# Descriptive alias for new runs; keep the historical ID so existing commands
# and checkpoints continue to resolve.
gym.register(
    id="Agibot-A3-OmniHand-Ball-Toss-v0",
    entry_point="agibot_tennis_lab.tasks.ball_release.env:BallReleaseEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_release_env_cfg:AgibotBallReleaseEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.ball_release.agents.rsl_rl_ppo_cfg:AgibotBallReleasePPORunnerCfg",
    },
)
