#!/usr/bin/env python3
"""Install the P7-left IK reference only after its 3x200 validation passes."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "artifacts/drop_serve/scripted/p1_multi_target/target_reference_bank.json"
BACKUP = BANK.with_name("target_reference_bank.pre_p7_left_optimized.json")
VALIDATION = ROOT / "artifacts/drop_serve/p7/left_ik_final_validation.json"
REFERENCE = ROOT / "artifacts/drop_serve/p7/left_ik_final_trajectory.json"


def main():
    validation = json.loads(VALIDATION.read_text())
    if validation.get("all_passed") is not True:
        raise SystemExit("Refusing to update the bank: formal 3x200 validation did not pass")
    if validation.get("episodes_per_seed") != 200 or validation.get("seeds") != [0, 1, 2]:
        raise SystemExit("Refusing to update the bank: expected exactly 3 seeds x 200 episodes")

    trajectory = json.loads(REFERENCE.read_text())
    bank = json.loads(BANK.read_text())
    if BACKUP.exists():
        raise SystemExit(f"Refusing to overwrite existing backup: {BACKUP}")
    shutil.copy2(BANK, BACKUP)

    left = bank["targets"]["left"]
    left.update({
        "target_idx": 0,
        "target_xy": [2.47, -0.4],
        "t_hit": trajectory["parameters"]["t_hit"],
        "t_post": trajectory["parameters"]["t_post"],
        "q_pre": trajectory["q_pre"],
        "q_hit": trajectory["q_hit"],
        "q_post": trajectory["q_post"],
        "source": "P7 robust IK reference; validated 3 seeds x 200 episodes",
        "validation_metrics": {
            str(seed): {
                key: validation["results"][str(seed)]["metrics"][key]
                for key in (
                    "legal_serve_rate", "landed_rate", "hit_20cm_rate", "mean_error"
                )
            }
            for seed in (0, 1, 2)
        },
    })
    bank["source"] = "P6 center reference plus P7 robust optimized left IK reference"
    bank["updated_at"] = datetime.now(timezone.utc).isoformat()
    bank["construction"]["left_parameters"] = validation["params"]
    bank["construction"]["left_gain"] = None

    temporary = BANK.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(bank, indent=2))
    temporary.replace(BANK)
    print(f"Updated: {BANK}")
    print(f"Backup: {BACKUP}")


if __name__ == "__main__":
    main()
