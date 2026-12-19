#!/usr/bin/env python3
"""Re-evaluate P1A results with corrected table geometry.

This script loads the existing P1A sweep results and re-validates them
using the correct table geometry constants (TABLE_FAR_EDGE_X = 3.34 m
instead of the old incorrect value of 2.74 m).

It does NOT re-run the simulation - it just re-processes the landing
validation logic with the corrected constants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Table geometry constants (from serve_metrics.py, verified against MJCF)
ROOT = Path(__file__).resolve().parents[2]
NET_X = 1.97  # NET_CENTER_X
TABLE_FAR_EDGE_X = 3.34  # Corrected from old wrong value of 2.74
TABLE_WIDTH = 1.525

BALL_RADIUS = 0.02


def reevaluate_result(result: dict) -> dict:
    """Re-evaluate a single result with corrected geometry."""
    # Make a copy to avoid modifying the original
    updated = result.copy()
    
    landing_pos = result.get("landing_pos")
    if landing_pos is None:
        updated["landing_valid"] = False
        updated["landing_error_m"] = None
        return updated
    
    landing_pos = np.array(landing_pos)
    landing_x = float(landing_pos[0])
    landing_y = float(landing_pos[1])
    
    updated["landing_x"] = landing_x
    updated["landing_y"] = landing_y
    updated["crossed_net"] = bool(landing_x > NET_X)
    
    # Re-validate with corrected geometry
    updated["landing_valid"] = bool(
        NET_X <= landing_x <= TABLE_FAR_EDGE_X
        and abs(landing_y) <= TABLE_WIDTH / 2.0 - BALL_RADIUS
    )
    
    if updated["landing_valid"]:
        target = np.array([NET_X + 0.5, 0.0])
        landing_xy = landing_pos[:2]
        updated["landing_error_m"] = float(np.linalg.norm(landing_xy - target))
    else:
        updated["landing_error_m"] = None
    
    return updated


def main():
    input_path = ROOT / "artifacts/drop_serve/scripted/sweep_p1a_normal.json"
    output_path = ROOT / "artifacts/drop_serve/scripted/sweep_p1a_normal_reevaluated.json"
    
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return 1
    
    print("="*80)
    print("Re-evaluating P1A results with corrected table geometry")
    print("="*80)
    print(f"\nCorrected constants:")
    print(f"  NET_X (center):     {NET_X:.4f} m")
    print(f"  TABLE_FAR_EDGE_X:   {TABLE_FAR_EDGE_X:.4f} m")
    print(f"  TABLE_WIDTH:        {TABLE_WIDTH:.4f} m")
    print(f"  BALL_RADIUS:        {BALL_RADIUS:.4f} m")
    print()
    
    with open(input_path) as f:
        data = json.load(f)
    
    results = data.get("results", [])
    print(f"Loaded {len(results)} results from {input_path}")
    print()
    
    # Re-evaluate each result
    updated_results = []
    for i, result in enumerate(results):
        updated = reevaluate_result(result)
        updated_results.append(updated)
    
    # Summary statistics
    old_valid_count = sum(1 for r in results if r.get("landing_valid"))
    new_valid_count = sum(1 for r in updated_results if r.get("landing_valid"))
    
    print("Re-evaluation summary:")
    print(f"  Old valid landings (wrong geometry): {old_valid_count}/{len(results)}")
    print(f"  New valid landings (corrected):      {new_valid_count}/{len(updated_results)}")
    print()
    
    # Show details of valid landings
    valid_results = [r for r in updated_results if r.get("landing_valid")]
    if valid_results:
        valid_results.sort(key=lambda r: r["landing_error_m"])
        print(f"TOP {min(10, len(valid_results))} VALID LANDINGS:")
        for i, r in enumerate(valid_results[:10]):
            print(f"\n#{i+1}: error={r['landing_error_m']:.3f}m")
            print(f"  normal_y={r['desired_normal_y']:+.2f}, swing_y={r['swing_y_offset']:+.2f}")
            print(f"  Landing: [{r['landing_x']:.3f}, {r['landing_y']:.3f}]")
            print(f"  Crossed net: {'✓' if r['crossed_net'] else '✗'}")
            if r.get("ball_velocity_post_impact"):
                v = r["ball_velocity_post_impact"]
                print(f"  Post-impact vel: [{v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f}] m/s")
    else:
        print("NO VALID LANDINGS FOUND")
    
    # Analyze why landings are invalid
    print("\n\nINVALID LANDING ANALYSIS:")
    invalid_results = [r for r in updated_results if not r.get("landing_valid") and r.get("landing_pos")]
    if invalid_results:
        print(f"\n{len(invalid_results)} landings detected but invalid:")
        
        # Categorize failures
        too_short = [r for r in invalid_results if r["landing_x"] < NET_X]
        too_long = [r for r in invalid_results if r["landing_x"] > TABLE_FAR_EDGE_X]
        too_wide = [r for r in invalid_results if abs(r["landing_y"]) > TABLE_WIDTH / 2.0 - BALL_RADIUS]
        
        print(f"  Too short (x < {NET_X:.2f}): {len(too_short)}")
        print(f"  Too long (x > {TABLE_FAR_EDGE_X:.2f}): {len(too_long)}")
        print(f"  Too wide (|y| > {TABLE_WIDTH/2.0 - BALL_RADIUS:.2f}): {len(too_wide)}")
        
        if too_long:
            print(f"\n  Too-long landings (closest to valid):")
            too_long.sort(key=lambda r: r["landing_x"])
            for r in too_long[:5]:
                print(f"    x={r['landing_x']:.3f} (exceeds by {r['landing_x'] - TABLE_FAR_EDGE_X:.3f}m), y={r['landing_y']:.3f}")
    
    # Save updated results
    from datetime import datetime
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "geometry": {
            "NET_X": NET_X,
            "TABLE_FAR_EDGE_X": TABLE_FAR_EDGE_X,
            "TABLE_WIDTH": TABLE_WIDTH,
            "BALL_RADIUS": BALL_RADIUS,
        },
        "summary": {
            "total_runs": len(updated_results),
            "valid_landings": new_valid_count,
            "old_valid_landings": old_valid_count,
        },
        "results": updated_results,
    }
    
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n\nUpdated results saved to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
