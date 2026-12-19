#!/usr/bin/env python3
"""Create recommended 5-anchor candidate bank for P8a.

Selects specific anchors from P7 bank and v2 optimization:
- -0.40 (P7 left)
- -0.30 (v2 optimized)
- 0.00 (P7 center)
- +0.40 (P7 right)
- +0.55 (v2 optimized)

Excludes -0.20 and -0.55 due to quality/discontinuity issues.
"""

import json
from pathlib import Path


P7_BANK_PATH = Path("artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json")
V2_BANK_PATH = Path("artifacts/drop_serve/p8/candidates/target_reference_bank_v2.json")
OUTPUT_PATH = Path("artifacts/drop_serve/p8/candidates/target_reference_bank_recommended.json")


def main():
    print("="*70)
    print("Creating Recommended 5-Anchor Bank")
    print("="*70)
    
    # Load P7 bank
    with open(P7_BANK_PATH) as f:
        p7_bank = json.load(f)
    
    # Load v2 bank
    with open(V2_BANK_PATH) as f:
        v2_bank = json.load(f)
    
    # Create recommended bank
    recommended = {
        "version": 2,
        "source": "P7 anchors + v2 optimized -0.30 and +0.55 (excluding -0.20 and -0.55)",
        "rationale": "v2 showed -0.20 causes trajectory discontinuity, -0.55 fails quality gate",
        "anchors": [],
    }
    
    # Add P7 left (-0.40)
    left_cfg = p7_bank["targets"]["left"]
    recommended["anchors"].append({
        "target_y": float(left_cfg["target_xy"][1]),
        "target_x": float(left_cfg["target_xy"][0]),
        "q_pre": left_cfg["q_pre"],
        "q_hit": left_cfg["q_hit"],
        "q_post": left_cfg["q_post"],
        "t_hit": float(left_cfg["t_hit"]),
        "t_post": float(left_cfg["t_post"]),
        "source": "P7 left anchor",
    })
    print(f"✓ Added y=-0.40 (P7 left)")
    
    # Add v2 optimized -0.30
    v2_anchors_by_y = {a["target_y"]: a for a in v2_bank["anchors"]}
    if -0.30 in v2_anchors_by_y:
        anchor = v2_anchors_by_y[-0.30]
        recommended["anchors"].append({
            "target_y": anchor["target_y"],
            "target_x": anchor["target_x"],
            "q_pre": anchor["q_pre"],
            "q_hit": anchor["q_hit"],
            "q_post": anchor["q_post"],
            "t_hit": anchor["t_hit"],
            "t_post": anchor["t_post"],
            "source": anchor.get("source", "v2 optimized"),
            "optimization_params": anchor.get("optimization_params"),
            "optimization_metrics": anchor.get("optimization_metrics"),
        })
        print(f"✓ Added y=-0.30 (v2 optimized)")
    else:
        print(f"✗ y=-0.30 not found in v2 bank")
    
    # Add P7 center (0.00)
    center_cfg = p7_bank["targets"]["center"]
    recommended["anchors"].append({
        "target_y": float(center_cfg["target_xy"][1]),
        "target_x": float(center_cfg["target_xy"][0]),
        "q_pre": center_cfg["q_pre"],
        "q_hit": center_cfg["q_hit"],
        "q_post": center_cfg["q_post"],
        "t_hit": float(center_cfg["t_hit"]),
        "t_post": float(center_cfg["t_post"]),
        "source": "P7 center anchor",
    })
    print(f"✓ Added y=0.00 (P7 center)")
    
    # Add P7 right (+0.40)
    right_cfg = p7_bank["targets"]["right"]
    recommended["anchors"].append({
        "target_y": float(right_cfg["target_xy"][1]),
        "target_x": float(right_cfg["target_xy"][0]),
        "q_pre": right_cfg["q_pre"],
        "q_hit": right_cfg["q_hit"],
        "q_post": right_cfg["q_post"],
        "t_hit": float(right_cfg["t_hit"]),
        "t_post": float(right_cfg["t_post"]),
        "source": "P7 right anchor",
    })
    print(f"✓ Added y=+0.40 (P7 right)")
    
    # Add v2 optimized +0.55
    if 0.55 in v2_anchors_by_y:
        anchor = v2_anchors_by_y[0.55]
        recommended["anchors"].append({
            "target_y": anchor["target_y"],
            "target_x": anchor["target_x"],
            "q_pre": anchor["q_pre"],
            "q_hit": anchor["q_hit"],
            "q_post": anchor["q_post"],
            "t_hit": anchor["t_hit"],
            "t_post": anchor["t_post"],
            "source": anchor.get("source", "v2 optimized"),
            "optimization_params": anchor.get("optimization_params"),
            "optimization_metrics": anchor.get("optimization_metrics"),
        })
        print(f"✓ Added y=+0.55 (v2 optimized)")
    else:
        print(f"✗ y=+0.55 not found in v2 bank")
    
    # Sort by Y
    recommended["anchors"].sort(key=lambda x: x["target_y"])
    
    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(recommended, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Recommended bank saved to: {OUTPUT_PATH}")
    print(f"Total anchors: {len(recommended['anchors'])}")
    print(f"Anchor Y values: {[a['target_y'] for a in recommended['anchors']]}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
