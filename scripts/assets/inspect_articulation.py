"""Print the joint and body ordering produced by Isaac Lab's URDF importer."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--urdf", required=True)
parser.add_argument("--mimic", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=0.005))
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UrdfFileCfg(
                asset_path=args.urdf,
                fix_base=True,
                merge_fixed_joints=True,
                convert_mimic_joints_to_normal_joints=args.mimic,
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
                ),
            ),
            actuators={},
        )
    )
    sim.reset()
    print(f"JOINT_NAMES={robot.joint_names!r}", flush=True)
    print(f"BODY_NAMES={robot.body_names!r}", flush=True)
    print(f"COUNTS=({robot.num_joints}, {robot.num_bodies})", flush=True)


if __name__ == "__main__":
    main()
    app.close()
