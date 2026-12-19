import gymnasium as gym

##
# Register Gym environments.
##

gym.register(
    id="Agibot-A3-31dof-TableTennis-Racket-Fixed",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tennis_env_cfg:AgibotA3EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.tennis_env_cfg:AgibotA3EnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.table_tennis_fixed.agents.rsl_rl_ppo_cfg:AgibotA3PPORunnerCfg",
    },
)

gym.register(
    id="Agibot-A3-31dof-Stand-Arms-Fixed",
    entry_point="agibot_tennis_lab.tasks.table_tennis_fixed.arm_restricted_env:ArmRestrictedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tennis_env_cfg:AgibotA3StandFixedArmsEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.tennis_env_cfg:AgibotA3StandFixedArmsEnvCfg",
        "rsl_rl_cfg_entry_point": "agibot_tennis_lab.tasks.table_tennis_fixed.agents.rsl_rl_ppo_cfg:AgibotA3PPORunnerCfg",
    },
)
