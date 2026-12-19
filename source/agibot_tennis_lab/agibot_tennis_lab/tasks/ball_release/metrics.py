"""Batched vertical-toss scoring, independent of Isaac Sim for regression checks."""

import torch


# A short deterministic preparation phase lets the floating-base robot settle
# onto both feet while the ball establishes contact with the open palm.
HOLD_TIME_S = 0.15
HOLD_SETTLE_TIME_S = 0.12
TOSS_WINDOW_S = 1.10
GRAVITY = 9.81

# The trial is scored within TOSS_WINDOW_S, but the episode keeps running for
# this long afterwards so the whole flight stays visible and the body has to
# hold its balance after the toss instead of being reset at the apex.  Scoring
# is frozen once a trial is decided, so the ball falling back and bouncing
# during this phase never changes the result.
POST_TOSS_SETTLE_S = 1.90

TARGET_RISE_M = 0.50
MIN_RISE_M = 0.30
MAX_RISE_M = 0.70
MAX_XY_DRIFT_M = 0.08

# Backward-compatible name used by older scripts/config dumps.
DROP_WINDOW_S = TOSS_WINDOW_S


class ReleaseMetrics:
    """Score a supported hold followed by a moderately high, vertical toss."""

    def __init__(self, count, device):
        self.initial_pos = torch.zeros(count, 3, device=device)
        self.release_pos = torch.zeros_like(self.initial_pos)
        self.release_vel = torch.zeros_like(self.initial_pos)
        self.release_time = torch.zeros(count, device=device)
        self.max_rise = torch.zeros(count, device=device)
        self.max_xy_drift = torch.zeros(count, device=device)
        self.no_contact_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.hold_ok = torch.ones(count, dtype=torch.bool, device=device)
        self.contact_seen = torch.zeros_like(self.hold_ok)
        self.released = torch.zeros_like(self.hold_ok)
        self.apex_reached = torch.zeros_like(self.hold_ok)
        self.failed = torch.zeros_like(self.hold_ok)
        self.success = torch.zeros_like(self.hold_ok)
        # True only on the step a trial is first decided.  The episode outlives
        # that step now, so the one-shot bonus/penalty must not be re-paid.
        self.just_success = torch.zeros_like(self.hold_ok)
        self.just_failed = torch.zeros_like(self.hold_ok)
        self.height_reward = torch.zeros(count, device=device)
        self.straight_reward = torch.zeros(count, device=device)
        self.toss_reward = torch.zeros(count, device=device)

    @property
    def decided(self):
        """Trials whose outcome is already locked in; the episode may still run."""
        return self.failed | self.success

    def reset(self, ids, pos):
        self.initial_pos[ids] = pos
        self.release_pos[ids] = pos
        self.release_vel[ids] = 0.0
        self.release_time[ids] = 0.0
        self.max_rise[ids] = 0.0
        self.max_xy_drift[ids] = 0.0
        self.no_contact_steps[ids] = 0
        for field in (
            self.contact_seen,
            self.released,
            self.apex_reached,
            self.failed,
            self.success,
            self.just_success,
            self.just_failed,
        ):
            field[ids] = False
        self.hold_ok[ids] = True
        self.height_reward[ids] = 0.0
        self.straight_reward[ids] = 0.0
        self.toss_reward[ids] = 0.0

    def update(self, time, pos, vel, contact_force, hold_displacement=None, hold_speed=None):
        # Episodes now continue past the moment a trial is decided so the full
        # flight is visible and the body keeps balancing.  Freeze every piece of
        # trial state here: without this, the ball falling back down would keep
        # growing `max_xy_drift` and would re-touch the robot or the floor,
        # flipping an already-successful trial to failed.
        done = self.failed | self.success
        active = ~done
        self.just_success = torch.zeros_like(self.just_success)
        self.just_failed = torch.zeros_like(self.just_failed)
        contact = contact_force > 0.001
        self.no_contact_steps = torch.where(
            active, torch.where(contact, torch.zeros_like(self.no_contact_steps), self.no_contact_steps + 1), self.no_contact_steps
        )
        holding = time <= HOLD_TIME_S
        world_displacement = torch.linalg.vector_norm(pos - self.initial_pos, dim=-1)
        world_speed = torch.linalg.vector_norm(vel, dim=-1)
        # A floating-base humanoid settles a few millimetres when physics starts.
        # Holding quality must therefore be measured in the moving palm frame,
        # not against the initial world pose of the ball.
        displacement = world_displacement if hold_displacement is None else hold_displacement
        speed = world_speed if hold_speed is None else hold_speed

        self.contact_seen |= contact & holding & active
        # The first 120 ms let the floating base and contact solver settle;
        # the last 30 ms still have to satisfy the actual hold thresholds.
        stable = (displacement < 0.025) & (speed < 0.35) & (self.no_contact_steps <= 4)
        hold_violation = ~((~holding | (time < HOLD_SETTLE_TIME_S) | stable) & ((displacement < 0.045) | ~holding))
        self.hold_ok &= ~(hold_violation & active)
        self.failed |= ~self.hold_ok & active

        commanded = ~holding
        self.failed |= commanded & ~self.contact_seen & active
        first_free = commanded & ~contact & (self.no_contact_steps == 1) & ~self.released & ~done
        self.release_pos[first_free] = pos[first_free]
        self.release_vel[first_free] = vel[first_free]
        self.release_time[first_free] = time[first_free]

        detached = commanded & (self.no_contact_steps >= 2) & ~self.released & ~done
        upward = self.release_vel[:, 2] >= 0.50
        self.released |= detached & upward & self.hold_ok & ~self.failed
        self.failed |= detached & ~upward
        self.failed |= commanded & ~self.released & (time > HOLD_TIME_S + 0.30) & active

        age = (time - self.release_time).clamp(min=0.0)
        rise = pos[:, 2] - self.release_pos[:, 2]
        xy_drift = torch.linalg.vector_norm(pos[:, :2] - self.release_pos[:, :2], dim=-1)
        tracking = self.released & active
        self.max_rise = torch.where(tracking, torch.maximum(self.max_rise, rise), self.max_rise)
        self.max_xy_drift = torch.where(
            tracking, torch.maximum(self.max_xy_drift, xy_drift), self.max_xy_drift
        )

        predicted_rise = self.release_vel[:, 2].clamp(min=0.0).square() / (2.0 * GRAVITY)
        predicted_height_score = torch.exp(-torch.square((predicted_rise - TARGET_RISE_M) / 0.16))
        measured_height_score = torch.exp(-torch.square((self.max_rise - TARGET_RISE_M) / 0.18))
        # Shaping terms are paid while the trial is live and on the deciding
        # step; afterwards they hold at zero so a long episode cannot re-pay
        # them every step.
        self.height_reward = (
            0.5 * (predicted_height_score + measured_height_score) * self.released * ~self.failed * active
        )

        release_xy_speed = torch.linalg.vector_norm(self.release_vel[:, :2], dim=-1)
        self.straight_reward = torch.exp(
            -torch.square(release_xy_speed / 0.16) - torch.square(self.max_xy_drift / 0.06)
        ) * self.released * ~self.failed * active
        self.toss_reward = self.height_reward * self.straight_reward

        # Ignore the first few airborne frames when detecting the velocity sign change.
        self.apex_reached |= self.released & (age >= 0.06) & (vel[:, 2] <= 0.0) & active
        too_high = self.max_rise > MAX_RISE_M + 0.10
        too_sideways = self.max_xy_drift > 0.15
        recontact = self.released & contact & (age > 0.05) & ~self.apex_reached
        self.failed |= (too_high | too_sideways | recontact) & active

        height_ok = (self.max_rise >= MIN_RISE_M) & (self.max_rise <= MAX_RISE_M)
        straight_ok = (self.max_xy_drift <= MAX_XY_DRIFT_M) & (release_xy_speed <= 0.18)
        self.success |= self.apex_reached & height_ok & straight_ok & ~self.failed & active
        self.failed |= self.apex_reached & ~self.success & active
        # Scoring deadline.  The episode itself runs POST_TOSS_SETTLE_S longer.
        self.failed |= (time >= HOLD_TIME_S + TOSS_WINDOW_S - 1.0e-6) & ~self.success & active

        self.just_success = self.success & ~done
        self.just_failed = self.failed & ~done & ~self.just_success
