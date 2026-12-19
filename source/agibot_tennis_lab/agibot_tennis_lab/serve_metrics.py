"""Engine-agnostic serve event detection and metrics.

Tracks the full sequence of events in a drop-serve episode:
  released → racket_contact → valid_racket_contact → near_side_bounce →
  net_cross → far_side_bounce → floor_contact

All events are latched (once True, stay True). Landing point is the FIRST
qualifying table contact, not overwritten by subsequent bounces.

This module is pure NumPy and can be used with MuJoCo or any other physics engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Optional

import numpy as np


class Event(IntEnum):
    """Serve episode events in expected causal order."""
    RELEASED = auto()
    RACKET_CONTACT = auto()
    VALID_RACKET_CONTACT = auto()
    NEAR_SIDE_BOUNCE = auto()
    NET_CONTACT = auto()
    NET_CROSS = auto()
    FAR_SIDE_BOUNCE = auto()
    FLOOR_CONTACT = auto()
    OUT_OF_BOUNDS = auto()
    FALL = auto()


# Table geometry constants (from environment contract)
TABLE_LENGTH = 2.74  # m
TABLE_WIDTH = 1.525  # m
TABLE_HEIGHT = 0.76  # m
TABLE_NEAR_EDGE_X = 0.60  # m from robot center
TABLE_FAR_EDGE_X = TABLE_NEAR_EDGE_X + TABLE_LENGTH  # 3.34 m

NET_HEIGHT = 0.1525  # m above table surface
NET_TOP_Z = TABLE_HEIGHT + NET_HEIGHT  # 0.9125 m
NET_CENTER_X = TABLE_NEAR_EDGE_X + TABLE_LENGTH / 2  # 1.97 m
NET_WIDTH = 1.83  # m (from MJCF: pp_net geom size y=0.915, so width=1.83)

# Our side (near side) and opponent side (far side)
NEAR_SIDE_X_MIN = TABLE_NEAR_EDGE_X
NEAR_SIDE_X_MAX = NET_CENTER_X
FAR_SIDE_X_MIN = NET_CENTER_X
FAR_SIDE_X_MAX = TABLE_FAR_EDGE_X

TABLE_Y_MIN = -TABLE_WIDTH / 2
TABLE_Y_MAX = TABLE_WIDTH / 2

# Tolerance for table contact detection
TABLE_SURFACE_Z = TABLE_HEIGHT
TABLE_Z_TOLER = 0.02  # 2 cm tolerance for bounce detection

# Floor
FLOOR_Z = 0.0
FLOOR_Z_TOLER = 0.02

# Out of bounds
OOB_X_MIN = -0.5
OOB_X_MAX = TABLE_FAR_EDGE_X + 1.0
OOB_Y_MIN = -2.0
OOB_Y_MAX = 2.0
OOB_Z_MIN = -0.1
OOB_Z_MAX = 3.0


@dataclass
class ServeEvents:
    """Latched event states for a single episode."""
    released: bool = False
    racket_contact: bool = False
    valid_racket_contact: bool = False
    near_side_bounce: bool = False
    net_contact: bool = False
    net_cross: bool = False
    far_side_bounce: bool = False
    floor_contact: bool = False
    out_of_bounds: bool = False
    fall: bool = False

    # Event timestamps (None if not occurred)
    released_t: Optional[float] = None
    racket_contact_t: Optional[float] = None
    valid_racket_contact_t: Optional[float] = None
    near_side_bounce_t: Optional[float] = None
    net_contact_t: Optional[float] = None
    net_cross_t: Optional[float] = None
    far_side_bounce_t: Optional[float] = None
    floor_contact_t: Optional[float] = None
    out_of_bounds_t: Optional[float] = None
    fall_t: Optional[float] = None

    # Landing point (first far_side_bounce position)
    landing_xy: Optional[np.ndarray] = None
    landing_t: Optional[float] = None

    # Near side bounce point
    near_bounce_xy: Optional[np.ndarray] = None
    near_bounce_t: Optional[float] = None

    def reset(self) -> None:
        """Reset all events for a new episode."""
        for fld in self.__dataclass_fields__:
            val = getattr(self, fld)
            if isinstance(val, bool):
                setattr(self, fld, False)
            elif isinstance(val, (int, float)) and val is not None:
                setattr(self, fld, None)
            elif isinstance(val, np.ndarray):
                setattr(self, fld, None)
        self.landing_xy = None
        self.landing_t = None
        self.near_bounce_xy = None
        self.near_bounce_t = None

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        d = {}
        for fld in self.__dataclass_fields__:
            val = getattr(self, fld)
            if isinstance(val, np.ndarray):
                d[fld] = val.tolist()
            else:
                d[fld] = val
        return d

    def event_order_valid(self) -> bool:
        """Check if events occurred in a physically plausible order."""
        times = [
            (Event.RELEASED, self.released_t),
            (Event.RACKET_CONTACT, self.racket_contact_t),
            (Event.VALID_RACKET_CONTACT, self.valid_racket_contact_t),
            (Event.NEAR_SIDE_BOUNCE, self.near_side_bounce_t),
            (Event.NET_CROSS, self.net_cross_t),
            (Event.FAR_SIDE_BOUNCE, self.far_side_bounce_t),
        ]
        prev_t = -np.inf
        for evt, t in times:
            if t is not None:
                if t < prev_t:
                    return False
                prev_t = t
        return True


@dataclass
class ServeMetrics:
    """Aggregate metrics over multiple episodes."""
    num_episodes: int = 0
    release_count: int = 0
    racket_contact_count: int = 0
    valid_contact_count: int = 0
    near_bounce_count: int = 0
    net_cross_count: int = 0
    far_bounce_count: int = 0
    floor_contact_count: int = 0
    out_of_bounds_count: int = 0

    # Landing error statistics (for far_side_bounce episodes)
    landing_errors: list = field(default_factory=list)

    def update_from_events(self, events: ServeEvents, target_xy: Optional[np.ndarray] = None) -> None:
        """Update metrics from a single episode's events."""
        self.num_episodes += 1
        if events.released:
            self.release_count += 1
        if events.racket_contact:
            self.racket_contact_count += 1
        if events.valid_racket_contact:
            self.valid_contact_count += 1
        if events.near_side_bounce:
            self.near_bounce_count += 1
        if events.net_cross:
            self.net_cross_count += 1
        if events.far_side_bounce:
            self.far_bounce_count += 1
            if target_xy is not None and events.landing_xy is not None:
                error = np.linalg.norm(events.landing_xy - target_xy)
                self.landing_errors.append(float(error))
        if events.floor_contact:
            self.floor_contact_count += 1
        if events.out_of_bounds:
            self.out_of_bounds_count += 1

    @property
    def release_rate(self) -> float:
        return self.release_count / max(1, self.num_episodes)

    @property
    def contact_rate(self) -> float:
        return self.racket_contact_count / max(1, self.num_episodes)

    @property
    def valid_contact_rate(self) -> float:
        return self.valid_contact_count / max(1, self.num_episodes)

    @property
    def net_cross_rate(self) -> float:
        return self.net_cross_count / max(1, self.num_episodes)

    @property
    def far_bounce_rate(self) -> float:
        return self.far_bounce_count / max(1, self.num_episodes)

    @property
    def mean_landing_error(self) -> Optional[float]:
        if not self.landing_errors:
            return None
        return float(np.mean(self.landing_errors))

    @property
    def p90_landing_error(self) -> Optional[float]:
        if not self.landing_errors:
            return None
        return float(np.percentile(self.landing_errors, 90))

    def to_dict(self) -> dict:
        return {
            "num_episodes": self.num_episodes,
            "release_rate": self.release_rate,
            "contact_rate": self.contact_rate,
            "valid_contact_rate": self.valid_contact_rate,
            "net_cross_rate": self.net_cross_rate,
            "far_bounce_rate": self.far_bounce_rate,
            "mean_landing_error_m": self.mean_landing_error,
            "p90_landing_error_m": self.p90_landing_error,
            "landing_errors_m": self.landing_errors,
        }


class ServeEventDetector:
    """Detect serve events from physics state.

    This detector is designed for MuJoCo but can be adapted to other engines
    by providing the required state arrays.
    """

    def __init__(
        self,
        racket_geom_ids: np.ndarray,
        racket_face_geom_ids: np.ndarray,
        handle_geom_ids: np.ndarray,
        table_geom_id: int,
        net_geom_id: int,
        floor_geom_id: int,
        ball_geom_id: int,
    ):
        self.racket_geom_ids = set(racket_geom_ids.tolist())
        self.racket_face_geom_ids = set(racket_face_geom_ids.tolist())
        self.handle_geom_ids = set(handle_geom_ids.tolist())
        self.table_geom_id = table_geom_id
        self.net_geom_id = net_geom_id
        self.floor_geom_id = floor_geom_id
        self.ball_geom_id = ball_geom_id

        # Track previous ball x position for net crossing detection
        self._prev_ball_x: Optional[float] = None
        self._prev_ball_z: Optional[float] = None
        self._ball_was_above_table: bool = False

    def reset(self) -> None:
        """Reset detector state for a new episode."""
        self._prev_ball_x = None
        self._prev_ball_z = None
        self._ball_was_above_table = False

    def update(
        self,
        t: float,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        events: ServeEvents,
        contacts: list[tuple[int, int, np.ndarray, float]],
        weld_active: bool = False,
    ) -> None:
        """Update event detection with current physics state.

        Args:
            t: Current simulation time
            ball_pos: Ball position [x, y, z] in world frame
            ball_vel: Ball velocity [vx, vy, vz] in world frame
            events: ServeEvents to update (modified in place)
            contacts: List of (geom1_id, geom2_id, contact_pos, normal_force)
            weld_active: Whether the ball is still welded to the hand
        """
        ball_x, ball_y, ball_z = ball_pos[0], ball_pos[1], ball_pos[2]
        ball_vz = ball_vel[2]

        # --- Release detection ---
        if not events.released and not weld_active:
            events.released = True
            events.released_t = t

        # --- Contact detection ---
        for g1, g2, pos, force in contacts:
            geom_ids = {g1, g2}

            # Racket contact
            if not events.racket_contact:
                if geom_ids & self.racket_geom_ids and self.ball_geom_id in geom_ids:
                    events.racket_contact = True
                    events.racket_contact_t = t

            # Valid racket face contact (not handle)
            if not events.valid_racket_contact:
                if geom_ids & self.racket_face_geom_ids and self.ball_geom_id in geom_ids:
                    if force > 0.1:  # Meaningful contact force
                        events.valid_racket_contact = True
                        events.valid_racket_contact_t = t

            # Net contact
            if not events.net_contact:
                if self.net_geom_id in geom_ids and self.ball_geom_id in geom_ids:
                    events.net_contact = True
                    events.net_contact_t = t

            # Table contact (near side or far side)
            if self.table_geom_id in geom_ids and self.ball_geom_id in geom_ids:
                if force > 1.0:  # Meaningful bounce
                    contact_x = pos[0]
                    # Determine if near or far side
                    if NEAR_SIDE_X_MIN <= contact_x <= NEAR_SIDE_X_MAX:
                        if not events.near_side_bounce:
                            events.near_side_bounce = True
                            events.near_side_bounce_t = t
                            events.near_bounce_xy = np.array([pos[0], pos[1]])
                            events.near_bounce_t = t
                    elif FAR_SIDE_X_MIN <= contact_x <= FAR_SIDE_X_MAX:
                        if not events.far_side_bounce:
                            events.far_side_bounce = True
                            events.far_side_bounce_t = t
                            events.landing_xy = np.array([pos[0], pos[1]])
                            events.landing_t = t

            # Floor contact
            if not events.floor_contact:
                if self.floor_geom_id in geom_ids and self.ball_geom_id in geom_ids:
                    if force > 0.1:
                        events.floor_contact = True
                        events.floor_contact_t = t

        # --- Net crossing detection ---
        if not events.net_cross and events.racket_contact:
            if self._prev_ball_x is not None:
                # Ball crossed net plane in +x direction
                if self._prev_ball_x < NET_CENTER_X <= ball_x:
                    # Check height: must be above net
                    if ball_z > NET_TOP_Z - 0.05:  # 5cm tolerance
                        events.net_cross = True
                        events.net_cross_t = t
            self._prev_ball_x = ball_x

        # --- Out of bounds detection ---
        if not events.out_of_bounds:
            if (ball_x < OOB_X_MIN or ball_x > OOB_X_MAX or
                ball_y < OOB_Y_MIN or ball_y > OOB_Y_MAX or
                ball_z < OOB_Z_MIN or ball_z > OOB_Z_MAX):
                events.out_of_bounds = True
                events.out_of_bounds_t = t

        # --- Fall detection (ball dropped below table without bouncing on far side) ---
        if not events.fall:
            if ball_z < TABLE_HEIGHT - 0.1 and events.released and not events.far_side_bounce:
                # Ball is falling and hasn't bounced on far side
                if ball_vz < -0.5:  # Moving downward significantly
                    events.fall = True
                    events.fall_t = t

        self._prev_ball_z = ball_z


def detect_table_contact_simple(
    ball_z: float,
    ball_vz: float,
    ball_x: float,
    prev_ball_z: float,
) -> Optional[str]:
    """Simple table contact detection based on ball height and velocity.

    Returns 'near' or 'far' if ball hit table, None otherwise.
    This is a fallback when contact forces are not available.
    """
    # Ball was above table and now at table level with downward velocity
    if prev_ball_z > TABLE_SURFACE_Z + TABLE_Z_TOLER and ball_z <= TABLE_SURFACE_Z + TABLE_Z_TOLER:
        if ball_vz < -0.1:  # Moving downward
            if NEAR_SIDE_X_MIN <= ball_x <= NEAR_SIDE_X_MAX:
                return "near"
            elif FAR_SIDE_X_MIN <= ball_x <= FAR_SIDE_X_MAX:
                return "far"
    return None


def compute_landing_error(
    landing_xy: np.ndarray,
    target_xy: np.ndarray,
) -> float:
    """Compute Euclidean distance between landing point and target."""
    return float(np.linalg.norm(landing_xy - target_xy))


def is_legal_targeting_v0(events: ServeEvents) -> bool:
    """Check if episode satisfies targeting_v0 criteria.

    targeting_v0: Ball crosses net and lands on opponent's table near target.
    Does not require near-side bounce first.
    """
    return (
        events.valid_racket_contact and
        events.net_cross and
        events.far_side_bounce and
        not events.net_contact and  # Didn't hit the net
        not events.out_of_bounds
    )


def is_legal_bounce_v1(events: ServeEvents) -> bool:
    """Check if episode satisfies legal_bounce_v1 criteria.

    legal_bounce_v1: Ball bounces on our side first, then crosses net,
    then lands on opponent's table.
    """
    return (
        events.valid_racket_contact and
        events.near_side_bounce and
        events.net_cross and
        events.far_side_bounce and
        not events.net_contact and
        not events.out_of_bounds and
        events.event_order_valid()
    )


def interpolate_net_crossing(
    prev_ball_pos: np.ndarray,
    prev_ball_time: float,
    curr_ball_pos: np.ndarray,
    curr_ball_time: float,
    net_x: float = NET_CENTER_X,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Interpolate net crossing position and time.
    
    Args:
        prev_ball_pos: Ball position at previous timestep [x, y, z]
        prev_ball_time: Time at previous timestep
        curr_ball_pos: Ball position at current timestep [x, y, z]
        curr_ball_time: Time at current timestep
        net_x: X coordinate of net plane (default: NET_CENTER_X)
    
    Returns:
        Tuple of (crossing_pos, crossing_time) or (None, None) if no crossing
    """
    prev_x = prev_ball_pos[0]
    curr_x = curr_ball_pos[0]
    
    # Check if ball crossed net plane in +x direction
    if not (prev_x < net_x <= curr_x):
        return None, None
    
    # Interpolate crossing position
    dx = curr_x - prev_x
    if abs(dx) < 1e-12:
        return None, None
    
    frac = (net_x - prev_x) / dx
    crossing_pos = prev_ball_pos + frac * (curr_ball_pos - prev_ball_pos)
    crossing_time = prev_ball_time + frac * (curr_ball_time - prev_ball_time)
    
    return crossing_pos, crossing_time


def is_valid_net_crossing(
    net_crossing_pos: Optional[np.ndarray],
    net_contact_occurred: bool,
    ball_radius: float = 0.02,
) -> bool:
    """Validate that net crossing meets all criteria.
    
    Requirements:
    - Crossing position exists
    - Ball crossed in +X direction (implicit from detection logic)
    - Ball center height >= NET_TOP_Z + ball_radius
    - Crossing position between net posts (|y| <= NET_WIDTH/2 - ball_radius)
    - No net contact occurred
    
    Args:
        net_crossing_pos: Net crossing position [x, y, z] or None
        net_contact_occurred: Whether ball contacted the net
        ball_radius: Ball radius in meters (default: 0.02)
    
    Returns:
        True if crossing is valid, False otherwise
    """
    if net_crossing_pos is None:
        return False
    if net_contact_occurred:
        return False
    
    # Check height: ball center must be above net top + ball radius
    crossing_z = net_crossing_pos[2]
    min_height = NET_TOP_Z + ball_radius
    if crossing_z < min_height:
        return False
    
    # Check lateral position: must be between net posts
    crossing_y = net_crossing_pos[1]
    max_y = NET_WIDTH / 2.0 - ball_radius
    if abs(crossing_y) > max_y:
        return False
    
    return True

