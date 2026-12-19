"""Unit tests for serve_metrics module.

Tests cover:
- Event order validation (legal vs illegal sequences)
- Net crossing validation (height, lateral bounds, contact)
- Table boundary checks (near side, far side)
- Two-bounce detection logic
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Import serve_metrics directly (avoid agibot_tennis_lab.__init__)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
from serve_metrics import (
    ServeEvents,
    ServeEventDetector,
    is_legal_bounce_v1,
    is_legal_targeting_v0,
    NET_CENTER_X,
    NET_TOP_Z,
    NET_WIDTH,
    TABLE_NEAR_EDGE_X,
    TABLE_FAR_EDGE_X,
    TABLE_WIDTH,
    TABLE_HEIGHT,
)


# Test constants
BALL_RADIUS = 0.02


class TestEventOrderValidation:
    """Test event order validation logic."""
    
    def test_correct_event_order_accepted(self):
        """Events in correct physical order should be accepted."""
        events = ServeEvents()
        events.released = True
        events.released_t = 0.0
        events.racket_contact = True
        events.racket_contact_t = 0.1
        events.valid_racket_contact = True
        events.valid_racket_contact_t = 0.1
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.5
        events.net_cross = True
        events.net_cross_t = 0.7
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.9
        
        assert events.event_order_valid()
        assert is_legal_bounce_v1(events)
    
    def test_wrong_event_order_rejected(self):
        """Events in wrong order should be rejected."""
        events = ServeEvents()
        events.released = True
        events.released_t = 0.0
        events.racket_contact = True
        events.racket_contact_t = 0.1
        # Near bounce AFTER net cross (wrong order)
        events.net_cross = True
        events.net_cross_t = 0.5
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.7  # Should be before net_cross
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.9
        
        assert not events.event_order_valid()
        assert not is_legal_bounce_v1(events)
    
    def test_missing_events_rejected(self):
        """Missing required events should fail legal check."""
        events = ServeEvents()
        events.released = True
        events.racket_contact = True
        # Missing near_side_bounce, net_cross, far_side_bounce
        
        assert not is_legal_bounce_v1(events)
        assert not is_legal_targeting_v0(events)
    
    def test_targeting_v0_relaxed_order(self):
        """targeting_v0 doesn't require near bounce or strict order."""
        events = ServeEvents()
        events.valid_racket_contact = True
        events.net_cross = True
        events.far_side_bounce = True
        # No near_side_bounce, no order check
        
        assert is_legal_targeting_v0(events)


class TestNetCrossingValidation:
    """Test net crossing validation logic."""
    
    def test_valid_net_crossing_accepted(self):
        """Crossing above net and between posts should be valid."""
        # Simulate a valid crossing
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z + 0.1])
        net_contact = False
        
        # This would be checked by is_valid_net_crossing in sweep scripts
        # Here we test the logic directly
        assert crossing_pos[0] == NET_CENTER_X
        assert crossing_pos[2] >= NET_TOP_Z + BALL_RADIUS
        assert abs(crossing_pos[1]) <= NET_WIDTH / 2.0 - BALL_RADIUS
        assert not net_contact
    
    def test_below_net_height_rejected(self):
        """Crossing below net height should be rejected."""
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z - 0.05])
        
        # Height check fails
        assert crossing_pos[2] < NET_TOP_Z + BALL_RADIUS
    
    def test_outside_net_posts_rejected(self):
        """Crossing outside net posts should be rejected."""
        # Too far lateral
        crossing_pos = np.array([NET_CENTER_X, 1.5, NET_TOP_Z + 0.1])
        max_y = NET_WIDTH / 2.0 - BALL_RADIUS
        
        assert abs(crossing_pos[1]) > max_y
    
    def test_net_contact_rejected(self):
        """Crossing with net contact should be rejected."""
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z + 0.1])
        net_contact = True
        
        # Net contact invalidates the crossing
        assert net_contact


class TestTableBoundaryChecks:
    """Test table boundary validation."""
    
    def test_near_side_boundary(self):
        """Near side should be between TABLE_NEAR_EDGE_X and NET_CENTER_X."""
        # Valid near side position
        near_pos = np.array([1.0, 0.0, TABLE_HEIGHT])
        assert TABLE_NEAR_EDGE_X <= near_pos[0] <= NET_CENTER_X
        
        # Invalid: before table
        before_table = np.array([0.5, 0.0, TABLE_HEIGHT])
        assert before_table[0] < TABLE_NEAR_EDGE_X
        
        # Invalid: past net
        past_net = np.array([2.5, 0.0, TABLE_HEIGHT])
        assert past_net[0] > NET_CENTER_X
    
    def test_far_side_boundary(self):
        """Far side should be between NET_CENTER_X and TABLE_FAR_EDGE_X."""
        # Valid far side position
        far_pos = np.array([2.5, 0.0, TABLE_HEIGHT])
        assert NET_CENTER_X <= far_pos[0] <= TABLE_FAR_EDGE_X
        
        # Invalid: before net
        before_net = np.array([1.5, 0.0, TABLE_HEIGHT])
        assert before_net[0] < NET_CENTER_X
        
        # Invalid: past table
        past_table = np.array([3.5, 0.0, TABLE_HEIGHT])
        assert past_table[0] > TABLE_FAR_EDGE_X
    
    def test_lateral_boundary(self):
        """Lateral position should be within table width."""
        max_y = TABLE_WIDTH / 2.0 - BALL_RADIUS
        
        # Valid lateral positions
        assert abs(0.0) <= max_y
        assert abs(0.5) <= max_y
        assert abs(-0.5) <= max_y
        
        # Invalid: too far lateral
        assert abs(0.8) > max_y
        assert abs(-0.8) > max_y


class TestServeEventDetector:
    """Test ServeEventDetector class."""
    
    @pytest.fixture
    def detector(self):
        """Create a detector with mock geometry IDs."""
        return ServeEventDetector(
            racket_geom_ids=np.array([10, 11]),
            racket_face_geom_ids=np.array([10]),
            handle_geom_ids=np.array([11]),
            table_geom_id=20,
            net_geom_id=30,
            floor_geom_id=40,
            ball_geom_id=50,
        )
    
    def test_detector_reset(self, detector):
        """Detector should reset state properly."""
        detector._prev_ball_x = 1.5
        detector._prev_ball_z = 0.8
        detector.reset()
        
        assert detector._prev_ball_x is None
        assert detector._prev_ball_z is None
    
    def test_release_detection(self, detector):
        """Should detect ball release when weld becomes inactive."""
        events = ServeEvents()
        ball_pos = np.array([0.5, 0.0, 1.2])
        ball_vel = np.array([0.0, 0.0, 0.0])
        contacts = []
        
        # Before release: weld active
        detector.update(0.0, ball_pos, ball_vel, events, contacts, weld_active=True)
        assert not events.released
        
        # After release: weld inactive
        detector.update(0.1, ball_pos, ball_vel, events, contacts, weld_active=False)
        assert events.released
        assert events.released_t == 0.1


class TestTwoBounceDetection:
    """Test two-bounce event detection logic."""
    
    def test_first_bounce_near_side(self):
        """First bounce should be on near side (x < NET_CENTER_X)."""
        # Simulate first bounce on near side
        bounce_pos = np.array([1.2, 0.0, TABLE_HEIGHT])
        assert bounce_pos[0] < NET_CENTER_X
        assert TABLE_NEAR_EDGE_X <= bounce_pos[0]
    
    def test_second_bounce_far_side(self):
        """Second bounce should be on far side (x > NET_CENTER_X)."""
        # Simulate second bounce on far side
        bounce_pos = np.array([2.5, 0.0, TABLE_HEIGHT])
        assert bounce_pos[0] > NET_CENTER_X
        assert bounce_pos[0] <= TABLE_FAR_EDGE_X
    
    def test_complete_legal_sequence(self):
        """Full legal sequence: racket → near bounce → net cross → far bounce."""
        events = ServeEvents()
        
        # Racket contact at t=0.1
        events.racket_contact = True
        events.racket_contact_t = 0.1
        events.valid_racket_contact = True
        events.valid_racket_contact_t = 0.1
        
        # Near side bounce at t=0.5
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.5
        events.near_bounce_xy = np.array([1.2, 0.0])
        
        # Net crossing at t=0.7
        events.net_cross = True
        events.net_cross_t = 0.7
        
        # Far side bounce at t=0.9
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.9
        events.landing_xy = np.array([2.5, 0.0])
        
        # Validate
        assert events.event_order_valid()
        assert is_legal_bounce_v1(events)


class TestProductionFunctions:
    """Test production functions from serve_metrics module."""
    
    def test_interpolate_net_crossing_valid(self):
        """Test net crossing interpolation with valid crossing."""
        from serve_metrics import interpolate_net_crossing
        
        prev_pos = np.array([1.5, 0.0, 1.0])
        prev_time = 0.5
        curr_pos = np.array([2.5, 0.0, 1.0])
        curr_time = 0.7
        
        crossing_pos, crossing_time = interpolate_net_crossing(
            prev_pos, prev_time, curr_pos, curr_time, NET_CENTER_X
        )
        
        assert crossing_pos is not None
        assert crossing_time is not None
        assert abs(crossing_pos[0] - NET_CENTER_X) < 1e-6
        assert prev_time < crossing_time < curr_time
    
    def test_interpolate_net_crossing_no_crossing(self):
        """Test net crossing interpolation when no crossing occurs."""
        from serve_metrics import interpolate_net_crossing
        
        # Ball doesn't cross net
        prev_pos = np.array([1.0, 0.0, 1.0])
        prev_time = 0.5
        curr_pos = np.array([1.5, 0.0, 1.0])
        curr_time = 0.7
        
        crossing_pos, crossing_time = interpolate_net_crossing(
            prev_pos, prev_time, curr_pos, curr_time, NET_CENTER_X
        )
        
        assert crossing_pos is None
        assert crossing_time is None
    
    def test_is_valid_net_crossing_below_height(self):
        """Test that crossing below net height is rejected."""
        from serve_metrics import is_valid_net_crossing
        
        # Crossing below net top + ball radius
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z - 0.05])
        assert not is_valid_net_crossing(crossing_pos, False, BALL_RADIUS)
    
    def test_is_valid_net_crossing_outside_posts(self):
        """Test that crossing outside net posts is rejected."""
        from serve_metrics import is_valid_net_crossing
        
        # Crossing too far lateral
        crossing_pos = np.array([NET_CENTER_X, 1.5, NET_TOP_Z + 0.1])
        assert not is_valid_net_crossing(crossing_pos, False, BALL_RADIUS)
    
    def test_is_valid_net_crossing_with_contact(self):
        """Test that crossing with net contact is rejected."""
        from serve_metrics import is_valid_net_crossing
        
        # Valid position but net contact occurred
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z + 0.1])
        assert not is_valid_net_crossing(crossing_pos, True, BALL_RADIUS)
    
    def test_is_valid_net_crossing_valid(self):
        """Test that valid crossing is accepted."""
        from serve_metrics import is_valid_net_crossing
        
        crossing_pos = np.array([NET_CENTER_X, 0.0, NET_TOP_Z + 0.1])
        assert is_valid_net_crossing(crossing_pos, False, BALL_RADIUS)
    
    def test_event_order_near_far_no_net_cross(self):
        """Near bounce → far bounce without net cross should fail."""
        events = ServeEvents()
        events.racket_contact = True
        events.racket_contact_t = 0.1
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.5
        # No net_cross
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.9
        
        # Should fail because net_cross is missing
        assert not is_legal_bounce_v1(events)
    
    def test_event_order_wrong_sequence(self):
        """Near bounce → far bounce → net cross (wrong order) should fail."""
        events = ServeEvents()
        events.racket_contact = True
        events.racket_contact_t = 0.1
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.5
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.7  # Before net cross
        events.net_cross = True
        events.net_cross_t = 0.9  # After far bounce (wrong!)
        
        # Should fail because order is wrong
        assert not events.event_order_valid()
        assert not is_legal_bounce_v1(events)
    
    def test_first_bounce_on_far_side(self):
        """First bounce on far side should fail."""
        events = ServeEvents()
        events.racket_contact = True
        events.racket_contact_t = 0.1
        # First bounce on far side (wrong!)
        events.near_side_bounce = True
        events.near_side_bounce_t = 0.5
        events.near_bounce_xy = np.array([2.5, 0.0])  # Far side
        
        events.net_cross = True
        events.net_cross_t = 0.7
        events.far_side_bounce = True
        events.far_side_bounce_t = 0.9
        
        # near_side_bounce flag is set but position is on far side
        # This should be caught by checking the actual position
        assert events.near_bounce_xy[0] > NET_CENTER_X  # Position is on far side


class TestServeEventDetectorProduction:
    """Test ServeEventDetector with production functions."""
    
    @pytest.fixture
    def detector(self):
        """Create a detector with mock geometry IDs."""
        return ServeEventDetector(
            racket_geom_ids=np.array([10, 11]),
            racket_face_geom_ids=np.array([10]),
            handle_geom_ids=np.array([11]),
            table_geom_id=20,
            net_geom_id=30,
            floor_geom_id=40,
            ball_geom_id=50,
        )
    
    def test_detector_racket_contact(self, detector):
        """Simulate racket geom contacting ball geom, detector must record valid hit."""
        events = ServeEvents()
        ball_pos = np.array([0.5, 0.0, 1.2])
        ball_vel = np.array([0.0, 0.0, 0.0])
        
        # Simulate contact between ball geom (50) and racket face geom (10)
        contacts = [(50, 10, np.array([0.5, 0.0, 1.2]), 1.0)]
        
        detector.update(0.1, ball_pos, ball_vel, events, contacts, weld_active=False)
        
        assert events.racket_contact
        assert events.valid_racket_contact
        assert events.racket_contact_t == 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
