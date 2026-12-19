"""Preview the procedural table-tennis scene without training or a checkpoint.

Examples:
    python scripts/assets/preview_table_tennis_scene.py
    python scripts/assets/preview_table_tennis_scene.py --headless --steps 20
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--steps",
    type=int,
    default=0,
    help="Exit after this many physics steps; 0 keeps the interactive window open.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from agibot_tennis_lab.assets.table_tennis import TABLE_CENTER_X, make_table_tennis_table_cfg


@configclass
class TableTennisPreviewSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8),
            color=(0.32, 0.35, 0.38),
        ),
        collision_group=-1,
    )
    table = make_table_tennis_table_cfg()
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.020,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0027),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.25,
                dynamic_friction=0.20,
                restitution=0.88,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.48, 0.08)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TABLE_CENTER_X - 0.55, 0.18, 0.81)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(color=(0.95, 0.92, 0.88), intensity=2600.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/SkyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.28, 0.32, 0.38), intensity=900.0),
    )


def main() -> None:
    sim = SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=0.005))
    sim.set_camera_view((4.6, 3.5, 2.6), (TABLE_CENTER_X, 0.0, 0.65))
    scene = InteractiveScene(TableTennisPreviewSceneCfg(num_envs=1, env_spacing=4.0))
    sim.reset()
    print("[INFO] Table-tennis scene ready. Close the window or press Ctrl+C to exit.", flush=True)

    count = 0
    while app.is_running() and (args.steps <= 0 or count < args.steps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        count += 1


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
