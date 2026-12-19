"""Episode-level release metrics for the manager-based hand task."""

from isaaclab.envs import ManagerBasedRLEnv

import torch

from .metrics import MAX_RISE_M, MAX_XY_DRIFT_M, MIN_RISE_M, ReleaseMetrics


class BallReleaseEnv(ManagerBasedRLEnv):
    requires_full_episode = True

    def load_managers(self):
        self.release_metrics = ReleaseMetrics(self.num_envs, self.device)
        super().load_managers()

    def step(self, action):
        # Do not let the exploratory policy kick the ball away during the brief
        # contact-settling phase.  Each environment is gated independently
        # because episodes reset asynchronously.
        from .metrics import HOLD_TIME_S

        preparing = self.episode_length_buf.float() * self.step_dt < HOLD_TIME_S
        if preparing.any():
            action = action.clone()
            action[preparing] = 0.0
        return super().step(action)

    def _reset_idx(self, env_ids):
        # Capture the old episode before the reset event clears its metrics.
        completed = self.episode_length_buf[env_ids] > 0
        metrics = {}
        if completed.any():
            ids = env_ids[completed]
            state = self.release_metrics
            metrics["Release/trial_count"] = completed.sum().float()
            metrics["Release/vertical_toss_success_count"] = state.success[ids].float().sum()
            for name, value in (
                ("hold_success_rate", state.hold_ok & state.contact_seen),
                ("release_rate", state.released),
                ("vertical_toss_success_rate", state.success),
            ):
                metrics[f"Release/{name}"] = value[ids].float().mean()
            metrics["Release/mean_max_rise_m"] = state.max_rise[ids].mean()
            metrics["Release/mean_max_xy_drift_m"] = state.max_xy_drift[ids].mean()
            # Mutually exclusive failure buckets make it possible to tune the
            # next training run from evaluation data instead of guessing from
            # aggregate height/drift means.
            failed = ~state.success[ids]
            valid_hold = state.hold_ok[ids] & state.contact_seen[ids]
            hold_failure = failed & ~valid_hold
            release_failure = failed & valid_hold & ~state.released[ids]
            height_ok = (state.max_rise[ids] >= MIN_RISE_M) & (state.max_rise[ids] <= MAX_RISE_M)
            height_low_failure = failed & state.released[ids] & (state.max_rise[ids] < MIN_RISE_M)
            height_high_failure = failed & state.released[ids] & (state.max_rise[ids] > MAX_RISE_M)
            height_failure = height_low_failure | height_high_failure
            release_xy_speed = torch.linalg.vector_norm(state.release_vel[ids, :2], dim=-1)
            straight_ok = (state.max_xy_drift[ids] <= MAX_XY_DRIFT_M) & (release_xy_speed <= 0.18)
            straight_failure = failed & state.released[ids] & height_ok & ~straight_ok
            categorized = hold_failure | release_failure | height_failure | straight_failure
            other_failure = failed & ~categorized
            for name, value in (
                ("failure_hold_rate", hold_failure),
                ("failure_release_rate", release_failure),
                ("failure_height_rate", height_failure),
                ("failure_height_low_rate", height_low_failure),
                ("failure_height_high_rate", height_high_failure),
                ("failure_straight_rate", straight_failure),
                ("failure_other_rate", other_failure),
            ):
                metrics[f"Release/{name}"] = value.float().mean()
        super()._reset_idx(env_ids)
        self.extras["log"].update(metrics)
