# Stage C: Scripted Strike Reachability Analysis

**Date**: 2026-11-03  
**Status**: Geometric constraint identified, requires trajectory-based approach

## Objective

Verify that the right racket can hit a falling ball (held and released by the left hand) and send it over the net with a scripted swing trajectory.

## Approach

1. **Event detection state machine** (C4) - ✅ COMPLETED
   - Implemented in `source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py`
   - 16 unit tests pass (`tests/test_serve_metrics.py`)
   - Tracks: released → racket_contact → valid_racket_contact → near_side_bounce → net_cross → far_side_bounce

2. **Static reachability analysis** (C1, C2) - ❌ GEOMETRIC CONSTRAINT IDENTIFIED
   - Optimized left arm configuration to place ball within right arm workspace
   - Searched for configurations where ball (from left palm + grasp offset) is reachable by right racket
   - **Result**: Minimum distance ~480mm, required <165mm for contact
   - **Root cause**: Left hand holds ball on left/center side, right arm can only reach right side (negative Y)
   - Arms cannot cross midline sufficiently for static reach

3. **Workspace mapping**:
   - Left hand ball positions: X ∈ [-0.72, 0.72]m, Y ∈ [-0.72, 0.72]m, Z ∈ [0.59, 2.02]m
   - Right racket positions: X ∈ [-0.27, 0.53]m, Y ∈ [-0.21, -0.12]m, Z ∈ [1.07, 2.06]m
   - **Critical constraint**: Right arm Y range is entirely negative (right side), but left hand naturally holds ball at positive or near-zero Y

## Key Findings

### Static Reachability is Insufficient

The optimization found that with the robot in a static pose:
- Best configuration: ball at [0.216, -0.010, 1.660], racket at [-0.161, -0.200, 1.895]
- Distance: 483mm (required: <165mm for racket radius + contact threshold)
- Multi-start optimization (20 restarts) consistently converges to ~480mm minimum

### Dynamic Trajectory Required

The scripted strike must exploit **ball fall dynamics**:
1. Left hand holds ball at initial position (e.g., [0.15, 0.18, 1.45])
2. Release ball (disable weld constraint)
3. Ball falls under gravity
4. Right arm swings to intercept ball **during fall**, not at initial position
5. Contact occurs when ball has fallen to racket's reachable workspace

### Revised Strategy

Instead of static reachability, need to:
1. Design left arm pose for stable ball hold
2. Release ball at t=0
3. Design right arm swing trajectory to intercept ball at t=t_contact
4. Ensure racket velocity and orientation at contact are sufficient to send ball over net

## Scripts Created

1. `scripts/assets/reoptimize_ball_palm_config.py` - Left arm optimization with ball-from-palm constraint
2. `scripts/assets/joint_optimize_arms.py` - Joint left-right arm optimization
3. `scripts/assets/check_drop_serve_scripted.py` - Scripted strike simulation (needs revision)

## Next Steps

### Option A: Dynamic Trajectory Optimization
- Optimize swing trajectory to intercept falling ball
- Variables: swing start time, swing duration, waypoint positions
- Constraint: racket must intersect ball trajectory with sufficient velocity
- This is the correct approach per the original plan

### Option B: RL Training (Skip Scripted Baseline)
- Accept that scripted strike is geometrically constrained
- Move directly to Stage D (RL environment) and Stage E (PPO training)
- RL can discover dynamic intercept strategies

### Option C: Left-Handed Strike
- Use left arm to hit the ball (simpler geometry)
- Requires redefining "racket" attachment and action space
- Deviates from plan but may be more practical

## Recommendation

Proceed with **Option A**: Implement dynamic trajectory optimization for the scripted strike. The event detection state machine (C4) is complete and ready. Need to:

1. Fix ball position computation in `check_drop_serve_scripted.py` (use palm + grasp offset)
2. Design swing trajectory that intercepts ball during fall (not at initial position)
3. Optimize swing timing and racket velocity for successful net crossing
4. If dynamic optimization fails, proceed to Option B (RL)

## Metrics

- Static reachability: 483mm minimum distance (FAIL, need <165mm)
- Event detection: 16/16 tests pass (PASS)
- Workspace overlap: 65% of left hand positions have Y<0, but right arm Y range is [-0.21, -0.12]
- Conclusion: Static pose cannot achieve contact, dynamic intercept required

## Files

- Optimization results: `artifacts/drop_serve/scripted/multi_start_config.json`
- Event detection: `source/agibot_tennis_lab/agibot_tennis_lab/serve_metrics.py`
- Tests: `tests/test_serve_metrics.py`
