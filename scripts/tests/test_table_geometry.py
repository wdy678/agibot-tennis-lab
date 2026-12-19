#!/usr/bin/env python3
"""Regression test: verify table geometry constants match MJCF file.

This test ensures that the table geometry constants in serve_metrics.py
match the actual geometry defined in the MJCF file (pingpong_table.xml).

The test loads the MJCF, finds the pp_top geom, and verifies its world
coordinates match the expected values:
- Near edge: x = 0.60 m
- Far edge: x = 3.34 m
- Center: x = 1.97 m
- Width: y = ±0.7625 m (total 1.525 m)
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

# Add source to path
ROOT = Path(__file__).resolve().parents[2]
# Import serve_metrics directly (avoid agibot_tennis_lab.__init__ which triggers Isaac Lab deps)
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
from serve_metrics import (
    TABLE_NEAR_EDGE_X,
    TABLE_FAR_EDGE_X,
    NET_CENTER_X,
    TABLE_WIDTH,
    TABLE_LENGTH,
)


def test_table_geometry():
    """Verify table geometry constants match MJCF file."""
    # Load the MJCF file
    mjcf_path = ROOT / "deploy/src/models/bin/cfg/model_omnihand/a3_omnihand_drop_serve_scene.xml"
    if not mjcf_path.exists():
        print(f"ERROR: MJCF file not found: {mjcf_path}")
        return False
    
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    
    # Find the pp_top geom
    pp_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pp_top")
    if pp_top_id < 0:
        print("ERROR: pp_top geom not found in MJCF")
        return False
    
    # Get geom position in world frame
    # The geom is defined in the pingpong_table body, which is at pos="1.97 0 0"
    # The pp_top geom has size="1.37 0.7625 0.02" and pos="0 0 0.74" relative to body
    # So world position of geom center = body_pos + geom_pos = [1.97, 0, 0.74]
    # World bounds: x ∈ [1.97-1.37, 1.97+1.37] = [0.60, 3.34]
    
    # Get the body position
    table_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pingpong_table")
    if table_body_id < 0:
        print("ERROR: pingpong_table body not found in MJCF")
        return False
    
    body_pos = data.xpos[table_body_id].copy()
    print(f"Table body position: {body_pos}")
    
    # Get geom size (half-extents)
    geom_size = model.geom_size[pp_top_id].copy()
    print(f"pp_top geom size (half-extents): {geom_size}")
    
    # Compute world bounds
    # For a box geom, size = [half_x, half_y, half_z]
    # World bounds in x: [body_pos[0] - geom_size[0], body_pos[0] + geom_size[0]]
    computed_near_edge = body_pos[0] - geom_size[0]
    computed_far_edge = body_pos[0] + geom_size[0]
    computed_center = body_pos[0]
    computed_width = 2 * geom_size[1]
    computed_length = 2 * geom_size[0]
    
    print(f"\nComputed from MJCF:")
    print(f"  Near edge (x): {computed_near_edge:.4f} m")
    print(f"  Far edge (x):  {computed_far_edge:.4f} m")
    print(f"  Center (x):    {computed_center:.4f} m")
    print(f"  Width (y):     {computed_width:.4f} m")
    print(f"  Length (x):    {computed_length:.4f} m")
    
    print(f"\nExpected from serve_metrics:")
    print(f"  Near edge (x): {TABLE_NEAR_EDGE_X:.4f} m")
    print(f"  Far edge (x):  {TABLE_FAR_EDGE_X:.4f} m")
    print(f"  Center (x):    {NET_CENTER_X:.4f} m")
    print(f"  Width (y):     {TABLE_WIDTH:.4f} m")
    print(f"  Length (x):    {TABLE_LENGTH:.4f} m")
    
    # Verify with tolerance (1 mm)
    tol = 0.001
    all_pass = True
    
    checks = [
        ("Near edge X", computed_near_edge, TABLE_NEAR_EDGE_X),
        ("Far edge X", computed_far_edge, TABLE_FAR_EDGE_X),
        ("Center X", computed_center, NET_CENTER_X),
        ("Width", computed_width, TABLE_WIDTH),
        ("Length", computed_length, TABLE_LENGTH),
    ]
    
    print(f"\nValidation (tolerance = {tol*1000:.1f} mm):")
    for name, computed, expected in checks:
        error = abs(computed - expected)
        passed = error < tol
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name:15s} | computed={computed:.4f}, expected={expected:.4f}, error={error*1000:.2f}mm")
        if not passed:
            all_pass = False
    
    return all_pass


if __name__ == "__main__":
    print("="*80)
    print("Table Geometry Regression Test")
    print("="*80)
    print()
    
    success = test_table_geometry()
    
    print()
    print("="*80)
    if success:
        print("✓ ALL TESTS PASSED")
        print("="*80)
        sys.exit(0)
    else:
        print("✗ SOME TESTS FAILED")
        print("="*80)
        sys.exit(1)
