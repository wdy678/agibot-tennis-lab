"""Manager-based environment with episode metrics for forward ball striking."""

from isaaclab.envs import ManagerBasedRLEnv

from .metrics import StrikeMetrics


class BallStrikeEnv(ManagerBasedRLEnv):
    """Train the right arm against a reproducible descending-ball curriculum."""

    requires_full_episode = True

    def load_managers(self):
        self.strike_metrics = StrikeMetrics(self.num_envs, self.device)
        super().load_managers()

    def step(self, action):
        from .mdp.strike import (
            hold_ball_for_balance,
            park_ball_for_standing_audit,
            hold_or_release_scripted_ball,
            scripted_right_arm_action,
            scripted_toss_targets,
            standing_pose_targets,
        )

        if getattr(self.cfg, "stand_balance_only", False):
            standing_pose_targets(self)
            ball_cfg = self.cfg.events.reset_ball.params["ball_cfg"]
            if getattr(self.cfg, "stand_balance_hold_ball", True):
                hold_ball_for_balance(self, ball_cfg)
            else:
                park_ball_for_standing_audit(self, ball_cfg)
        else:
            scripted_toss_targets(self)
            hold_or_release_scripted_ball(self, self.cfg.events.reset_ball.params["ball_cfg"])
            action = scripted_right_arm_action(self, action)
        return super().step(action)

    def _reset_idx(self, env_ids):
        completed = self.episode_length_buf[env_ids] > 0
        metrics = {}
        if completed.any():
            ids = env_ids[completed]
            state = self.strike_metrics
            count = completed.sum().float()
            metrics = {
                "Strike/trial_count": count,
                "Strike/contact_rate": state.contact[ids].float().mean(),
                "Strike/valid_contact_rate": state.valid_contact[ids].float().mean(),
                "Strike/target_cross_rate": state.crossed_plane[ids].float().mean(),
                "Strike/success_rate": state.success[ids].float().mean(),
            }
            valid = state.valid_contact[ids]
            if valid.any():
                metrics["Strike/mean_outgoing_vx_mps"] = state.outgoing_velocity[ids][valid, 0].mean()
            crossed = state.crossed_plane[ids]
            if crossed.any():
                errors = state.plane_error_yz[ids][crossed].abs()
                metrics["Strike/mean_plane_y_error_m"] = errors[:, 0].mean()
                metrics["Strike/mean_plane_z_error_m"] = errors[:, 1].mean()
        super()._reset_idx(env_ids)
        self.extras["log"].update(metrics)
