"""Replay an Agibot A3 table-tennis motion NPZ and report racket kinematics."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Replay an A3 NPZ motion and inspect its racket trajectory.")
parser.add_argument("--file", "-f", type=str, required=True, help="Path to an A3 motion NPZ file.")
parser.add_argument("--strike_time", type=float, default=0.86, help="Strike time in seconds.")
parser.add_argument("--strike_step", type=int, help="0-based strike step; overrides --strike_time.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat


_REPO_ROOT = Path(__file__).resolve().parents[2]
_ASSET_FILE = _REPO_ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/assets/robots/agibot.py"
_asset_spec = importlib.util.spec_from_file_location("agibot_table_tennis_asset", _ASSET_FILE)
if _asset_spec is None or _asset_spec.loader is None:
    raise ImportError(f"Unable to load A3 asset configuration: {_ASSET_FILE}")
_asset_module = importlib.util.module_from_spec(_asset_spec)
_asset_spec.loader.exec_module(_asset_module)
AGIBOT_A3_CFG = _asset_module.AGIBOT_A3_CFG
A3_WRIST_BODY = _asset_module.A3_WRIST_BODY
A3_MOUNT_OFFSET = _asset_module.A3_MOUNT_OFFSET


class MotionLoader:
    """Minimal local reader for the NPZ schema written by csv_to_npz_3.py."""

    def __init__(self, motion_file: str, body_indexes: torch.Tensor, device: str):
        path = Path(motion_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Invalid A3 motion NPZ path: {path}")
        data = np.load(path)
        self.fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]
        if self.time_step_total < 1:
            raise ValueError(f"A3 motion NPZ contains no frames: {path}")

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"),
    )
    robot: ArticulationCfg = AGIBOT_A3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def run_simulator(sim: SimulationContext, scene: InteractiveScene) -> None:
    robot: Articulation = scene["robot"]
    motion = MotionLoader(args_cli.file, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)
    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)
    strike_step = args_cli.strike_step if args_cli.strike_step is not None else round(args_cli.strike_time * motion.fps)
    strike_step = max(0, min(strike_step, motion.time_step_total - 1))
    wrist_ids = robot.find_bodies(A3_WRIST_BODY)[0]
    if len(wrist_ids) != 1:
        raise RuntimeError(f"A3 wrist body '{A3_WRIST_BODY}' was not found exactly once.")
    wrist_id = wrist_ids[0]
    mount_offset = torch.tensor(A3_MOUNT_OFFSET, dtype=torch.float32, device=sim.device).unsqueeze(0)
    marker_cfg = FRAME_MARKER_CFG.copy()
    marker_cfg.prim_path = "/Visuals/A3RacketFrame"
    marker_cfg.markers["frame"].scale = (0.15, 0.15, 0.15)
    racket_marker = VisualizationMarkers(marker_cfg)
    target_xs = (0.30, 0.35, 0.40)
    closest = {x: {"error": float("inf"), "step": -1, "time": 0.0, "pos": np.zeros(3)} for x in target_xs}
    printed_strike = False
    printed_summary = False
    print(f"[INFO] A3 racket centre: {A3_WRIST_BODY} + {tuple(A3_MOUNT_OFFSET)} m; strike step: {strike_step}")

    while simulation_app.is_running():
        reset = time_steps >= motion.time_step_total
        if reset.any() and not printed_summary:
            print("[A3_RACKET_X_CLOSEST] after step 30")
            for target, result in closest.items():
                if "step" in result:
                    p = result["pos"]
                    print(f"target_x={target:.2f}: step={result['step']}, time={result['time']:.3f}s, pos=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), abs_error={result['error']:.4f}")
            printed_summary = True
        time_steps[reset] = 0
        step = int(time_steps[0])
        root = robot.data.default_root_state.clone()
        root[:, :3] = motion.body_pos_w[time_steps][:, 0] + scene.env_origins
        root[:, 3:7] = motion.body_quat_w[time_steps][:, 0]
        root[:, 7:10] = motion.body_lin_vel_w[time_steps][:, 0]
        root[:, 10:] = motion.body_ang_vel_w[time_steps][:, 0]
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(motion.joint_pos[time_steps], motion.joint_vel[time_steps])
        scene.write_data_to_sim()
        scene.update(sim.get_physics_dt())
        wrist_pos = robot.data.body_pos_w[:, wrist_id]
        wrist_quat = robot.data.body_quat_w[:, wrist_id]
        wrist_lin_vel = robot.data.body_lin_vel_w[:, wrist_id]
        wrist_ang_vel = robot.data.body_ang_vel_w[:, wrist_id]
        offset_w = quat_apply(wrist_quat, mount_offset)
        racket_pos = wrist_pos + offset_w
        racket_quat = wrist_quat
        racket_vel = wrist_lin_vel + torch.cross(wrist_ang_vel, offset_w, dim=-1)
        racket_marker.visualize(racket_pos, racket_quat)
        pos = racket_pos[0].detach().cpu().numpy()
        if step > 30:
            for target in target_xs:
                error = abs(float(pos[0]) - target)
                if error < closest[target]["error"]:
                    closest[target] = {"error": error, "step": step, "time": step / motion.fps, "pos": pos.copy()}
        if step == strike_step and not printed_strike:
            velocity = racket_vel[0].detach().cpu().numpy()
            base_yaw = yaw_quat(robot.data.root_quat_w[0:1])
            relative = quat_apply_inverse(base_yaw, (racket_pos[0:1] - robot.data.root_pos_w[0:1]))[0].detach().cpu().numpy()
            print(f"[STRIKE] step={step}, time={step / motion.fps:.3f}s, racket_w=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), velocity_w=({velocity[0]:.3f}, {velocity[1]:.3f}, {velocity[2]:.3f}) m/s, racket_rel_yaw=({relative[0]:.3f}, {relative[1]:.3f}, {relative[2]:.3f})")
            printed_strike = True
        sim.render()
        time_steps += 1


def main() -> None:
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device, dt=0.02))
    scene = InteractiveScene(ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
