#!/usr/bin/env python3
"""Verify best centering parameters produce valid landing on target."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/agibot_tennis_lab/agibot_tennis_lab"))

# Import the trajectory runner from sweep script
from sweep_drop_serve_scripted_targets import run_single_trajectory, NET_X

import numpy as np

def main():
    # Best centering parameters from diagnostic
    params = {
        "desired_normal_y": 0.00,
        "pre_y_offset": 0.0,
        "hit_y_offset": -0.06,
        "post_y_offset": 0.08,
        "post_x_offset": 0.12,
        "hit_delay_s": 0.12,
        "post_delay_s": 0.20,
    }

    target_xy = np.array([NET_X + 0.5, 0.0])

    print("="*80)
    print("VERIFICATION: Best centering parameters")
    print("="*80)
    print(f"Parameters: {json.dumps(params, indent=2)}")
    print(f"Target: {target_xy}")
    print()

    result = run_single_trajectory(
        params["desired_normal_y"],
        params["pre_y_offset"],
        params["hit_y_offset"],
        params["post_y_offset"],
        params["post_x_offset"],
        params["hit_delay_s"],
        params["post_delay_s"],
        0.65,  # release_time
        target_xy,
    )

    print("Result:")
    print(f"  Contact: {result['contact']}")
    print(f"  Contact time: {result['contact_time_s']}")
    print(f"  Crossed net: {result['crossed_net']}")
    print(f"  Net clearance: {result['net_clearance_m']}")
    print(f"  Landed on table: {result['landed_on_table']}")
    print(f"  Landing valid: {result['landing_valid']}")
    if result['landing_pos']:
        print(f"  Landing pos: [{result['landing_pos'][0]:.3f}, {result['landing_pos'][1]:.3f}, {result['landing_pos'][2]:.3f}]")
    print(f"  Landing XY: {result['landing_xy']}")
    print(f"  Landing error: {result['landing_error_m']}")
    print(f"  Success (<0.30m): {result['success']}")

    if result['ball_velocity_pre_impact']:
        v_pre = result['ball_velocity_pre_impact']
        print(f"\n  Ball vel pre-impact:  [{v_pre[0]:+.3f}, {v_pre[1]:+.3f}, {v_pre[2]:+.3f}] m/s")
    if result['ball_velocity_post_impact']:
        v_post = result['ball_velocity_post_impact']
        print(f"  Ball vel post-impact: [{v_post[0]:+.3f}, {v_post[1]:+.3f}, {v_post[2]:+.3f}] m/s")
    if result['ball_delta_velocity']:
        dv = result['ball_delta_velocity']
        print(f"  Ball delta velocity:  [{dv[0]:+.3f}, {dv[1]:+.3f}, {dv[2]:+.3f}] m/s")
    if result['racket_normal_at_contact']:
        n = result['racket_normal_at_contact']
        print(f"  Racket normal at contact: [{n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}]")

    # Save result
    output_path = Path("artifacts/drop_serve/scripted/verification_best_centering.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "parameters": params,
            "target_xy": target_xy.tolist(),
            "result": result,
        }, f, indent=2)
    print(f"\nResult saved to: {output_path}")

    # Verdict
    print("\n" + "="*80)
    if result['success']:
        print("✅ SUCCESS: Landing error < 0.30m")
    elif result['landing_valid']:
        print(f"⚠️  VALID LANDING: But error {result['landing_error_m']:.3f}m > 0.30m")
    elif result['landed_on_table']:
        print("❌ LANDED ON TABLE: But outside valid opponent area")
    else:
        print("❌ NO VALID LANDING")
    print("="*80)

    return 0 if result['success'] else 1

if __name__ == "__main__":
    sys.exit(main())
