"""Pure-Torch episode metrics for the staged forward-strike task."""

from __future__ import annotations

import torch


TARGET_PLANE_OFFSET_X = 1.20
TARGET_HALF_WIDTH_Y = 0.15
TARGET_HALF_HEIGHT_Z = 0.18
MIN_FORWARD_SPEED = 2.0
MAX_FORWARD_SPEED = 4.5


class StrikeMetrics:
    """Track one descending-ball strike without depending on Isaac Sim."""

    def __init__(self, count: int, device: str):
        self.contact = torch.zeros(count, dtype=torch.bool, device=device)
        self.valid_contact = torch.zeros_like(self.contact)
        self.crossed_plane = torch.zeros_like(self.contact)
        self.success = torch.zeros_like(self.contact)
        self.failed = torch.zeros_like(self.contact)
        self.outgoing_velocity = torch.zeros(count, 3, device=device)
        self.plane_error_yz = torch.full((count, 2), torch.inf, device=device)

    def reset(self, ids: torch.Tensor) -> None:
        for field in (self.contact, self.valid_contact, self.crossed_plane, self.success, self.failed):
            field[ids] = False
        self.outgoing_velocity[ids] = 0.0
        self.plane_error_yz[ids] = torch.inf

    def update(
        self,
        ball_pos: torch.Tensor,
        ball_vel: torch.Tensor,
        racket_pos: torch.Tensor,
        contact_force: torch.Tensor,
        target_plane_x: torch.Tensor,
        target_yz: torch.Tensor,
        racket_radius: float = 0.105,
        contact_distance: float = 0.055,
    ) -> None:
        active = ~(self.success | self.failed)
        distance = torch.linalg.vector_norm(ball_pos - racket_pos, dim=-1)
        physical_contact = contact_force > 1.0e-3
        first_contact = active & physical_contact & ~self.contact
        self.contact |= active & physical_contact

        # The spherical distance check is deliberately a little looser than the
        # paddle radius because the center is reconstructed from the wrist frame.
        valid = first_contact & (distance <= racket_radius + contact_distance)
        self.valid_contact |= valid
        self.outgoing_velocity[valid] = ball_vel[valid]

        forward = self.valid_contact & (ball_vel[:, 0] > 0.05)
        crossed_now = forward & ~self.crossed_plane & (ball_pos[:, 0] >= target_plane_x)
        self.crossed_plane |= crossed_now
        self.plane_error_yz[crossed_now] = ball_pos[crossed_now, 1:3] - target_yz[crossed_now]

        speed_ok = (ball_vel[:, 0] >= MIN_FORWARD_SPEED) & (ball_vel[:, 0] <= MAX_FORWARD_SPEED)
        lateral_ok = self.plane_error_yz[:, 0].abs() <= TARGET_HALF_WIDTH_Y
        height_ok = self.plane_error_yz[:, 1].abs() <= TARGET_HALF_HEIGHT_Z
        self.success |= crossed_now & speed_ok & lateral_ok & height_ok
        self.failed |= crossed_now & ~self.success

