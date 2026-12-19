"""Validate the OmniHand close/open release command and URDF mimic joints.

This is a bounded controller/physics test, not an RL training task.  It fixes
the A3 root, holds the body at its default pose, closes the ten commanded hand
joints, then opens them as the deterministic ball-release action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--settle-steps", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from agibot_tennis_lab.assets.robots.agibot import (
    AGIBOT_A3_OMNIHAND_CFG,
    OMNIHAND_ACTIVE_JOINT_NAMES,
)


CLOSED = {
    "L_thumb_roll_joint": -0.70,
    "L_thumb_abad_joint": 0.80,
    "L_thumb_mcp_joint": -0.65,
    "L_index_abad_joint": 0.08,
    "L_index_pip_joint": 1.00,
    "L_middle_pip_joint": 1.00,
    "L_ring_abad_joint": -0.08,
    "L_ring_pip_joint": 1.00,
    "L_pinky_abad_joint": -0.08,
    "L_pinky_pip_joint": 1.00,
}

OPEN = {
    "L_thumb_roll_joint": -0.10,
    "L_thumb_abad_joint": 0.30,
    "L_thumb_mcp_joint": -0.05,
    "L_index_abad_joint": 0.03,
    "L_index_pip_joint": 0.05,
    "L_middle_pip_joint": 0.05,
    "L_ring_abad_joint": -0.03,
    "L_ring_pip_joint": 0.05,
    "L_pinky_abad_joint": -0.03,
    "L_pinky_pip_joint": 0.05,
}

MIMIC = {
    "L_thumb_pip_joint": ("L_thumb_mcp_joint", 1.33),
    "L_thumb_dip_joint": ("L_thumb_mcp_joint", 1.30),
    "L_index_dip_joint": ("L_index_pip_joint", 1.097),
    "L_middle_dip_joint": ("L_middle_pip_joint", 1.097),
    "L_ring_dip_joint": ("L_ring_pip_joint", 1.097),
    "L_pinky_dip_joint": ("L_pinky_pip_joint", 1.097),
}


def step_to(sim, robot, targets, joint_ids, steps):
    values = torch.tensor([[targets[name] for name in OMNIHAND_ACTIVE_JOINT_NAMES]], device=sim.device)
    for _ in range(steps):
        robot.set_joint_position_target(values, joint_ids=joint_ids)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())


def snapshot(robot):
    return {name: float(robot.data.joint_pos[0, i].cpu()) for i, name in enumerate(robot.joint_names)}


def mimic_errors(state):
    return {follower: abs(state[follower] - state[driver] * ratio) for follower, (driver, ratio) in MIMIC.items()}


def main():
    cfg = AGIBOT_A3_OMNIHAND_CFG.copy()
    cfg.prim_path = "/World/Robot"
    cfg.spawn.fix_base = True
    cfg.init_state.pos = (0.0, 0.0, 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=0.005, gravity=(0.0, 0.0, 0.0)))
    robot = Articulation(cfg)
    sim.reset()
    active_ids = robot.find_joints(OMNIHAND_ACTIVE_JOINT_NAMES, preserve_order=True)[0]
    if len(active_ids) != len(OMNIHAND_ACTIVE_JOINT_NAMES):
        raise RuntimeError("Not every commanded OmniHand joint was imported.")

    robot.set_joint_position_target(robot.data.default_joint_pos)
    step_to(sim, robot, CLOSED, active_ids, args.settle_steps)
    closed = snapshot(robot)
    closed_active_error = max(abs(closed[name] - value) for name, value in CLOSED.items())
    closed_mimic = mimic_errors(closed)

    step_to(sim, robot, OPEN, active_ids, args.settle_steps)
    opened = snapshot(robot)
    open_active_error = max(abs(opened[name] - value) for name, value in OPEN.items())
    open_mimic = mimic_errors(opened)
    opening_travel = {name: abs(opened[name] - closed[name]) for name in OMNIHAND_ACTIVE_JOINT_NAMES}

    result = {
        "status": "PASS",
        "meaning": "Ten-joint deterministic close-to-open release command; six mimic joints enforced by URDF.",
        "active_joint_count": len(active_ids),
        "closed_max_active_error_rad": closed_active_error,
        "open_max_active_error_rad": open_active_error,
        "closed_mimic_error_rad": closed_mimic,
        "open_mimic_error_rad": open_mimic,
        "minimum_active_opening_travel_rad": min(opening_travel.values()),
        "limitation": "This validates joint control and release timing, not a stable dynamic grasp of a ball.",
    }
    if closed_active_error > 0.15 or open_active_error > 0.15:
        result["status"] = "FAIL_ACTIVE_TRACKING"
    if max((*closed_mimic.values(), *open_mimic.values())) > 0.08:
        result["status"] = "FAIL_MIMIC_TRACKING"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
    app.close()
