from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class AgibotBallReleasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO defaults for an upright, moderate-height vertical toss."""

    seed = 0
    num_steps_per_env = 64
    max_iterations = 10000
    save_interval = 50
    experiment_name = "agibot_ball_toss"
    clip_actions = 10.0
    empirical_normalization = False
    logger = "tensorboard"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.6,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
