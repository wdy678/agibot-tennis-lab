"""Whole-body transfer environment with both arms held at their default pose."""

from isaaclab.envs import ManagerBasedRLEnv


class ArmRestrictedEnv(ManagerBasedRLEnv):
    """Preserve the pretrained 29-D interface while adapting waist and legs."""

    requires_full_episode = True

    def step(self, action):
        action = action.clone()
        start, stop = self.cfg.restricted_arm_action_slice
        action[:, start:stop] = 0.0
        # Keep the legacy command observation at the earliest pre-strike frame.
        # Without this, the old policy correctly anticipates an imminent swing
        # and deliberately initiates footwork even though this stage locks arms.
        motion = self.command_manager.get_term("motion")
        motion.time_steps[:] = motion.motion.seg_start[motion.clip_id]
        return super().step(action)
