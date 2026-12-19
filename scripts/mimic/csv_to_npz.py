"""Convert a retargeted Agibot A3 table-tennis CSV motion into the local NPZ format.

Example:
    python scripts/table_tennis/csv_to_npz.py -f motion.csv --input_fps 30 --output_fps 50
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Convert an A3 motion CSV into an Isaac Lab NPZ motion.")
parser.add_argument("--input_file", "-f", type=str, required=True, help="Path to the input motion CSV.")
parser.add_argument("--input_fps", type=int, default=30, help="Input CSV frame rate.")
parser.add_argument("--frame_range", nargs=2, type=int, metavar=("START", "END"), help="1-based inclusive range.")
parser.add_argument("--output_name", type=str, help="Output NPZ path; defaults beside the input CSV.")
parser.add_argument("--output_fps", type=int, default=50, help="Output NPZ frame rate.")
parser.add_argument("--input_strike_frame", type=float, help="1-based strike frame in the input CSV.")
parser.add_argument("--output_strike_step", type=int, help="0-based output step aligned to the strike frame.")
parser.add_argument("--output_frames", type=int, help="Output frame count when strike alignment is used.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.output_name is None:
    args_cli.output_name = str(Path(args_cli.input_file).with_suffix(".npz"))

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_inv, quat_mul, quat_slerp, yaw_quat


_REPO_ROOT = Path(__file__).resolve().parents[2]
_ASSET_FILE = _REPO_ROOT / "source/agibot_tennis_lab/agibot_tennis_lab/assets/robots/agibot.py"
_asset_spec = importlib.util.spec_from_file_location("agibot_table_tennis_asset", _ASSET_FILE)
if _asset_spec is None or _asset_spec.loader is None:
    raise ImportError(f"Unable to load A3 asset configuration: {_ASSET_FILE}")
_asset_module = importlib.util.module_from_spec(_asset_spec)
_asset_spec.loader.exec_module(_asset_module)
AGIBOT_A3_CFG = _asset_module.AGIBOT_A3_CFG
AGIBOT_A3_JOINT_NAMES = _asset_module.AGIBOT_A3_JOINT_NAMES


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    robot: ArticulationCfg = AGIBOT_A3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class MotionLoader:
    def __init__(self, device: torch.device):
        self.device = device
        self.input_dt = 1.0 / args_cli.input_fps
        self.output_dt = 1.0 / args_cli.output_fps
        self.current_idx = 0
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self) -> None:
        motion = torch.from_numpy(np.loadtxt(args_cli.input_file, delimiter=","))
        if args_cli.frame_range is not None:
            start, end = args_cli.frame_range
            if start < 1 or end < start or end > motion.shape[0]:
                raise ValueError(f"Invalid --frame_range {start} {end} for {motion.shape[0]} CSV frames.")
            motion = motion[start - 1 : end]
        motion = motion.to(torch.float32).to(self.device)
        expected_columns = 7 + len(AGIBOT_A3_JOINT_NAMES)
        if motion.ndim != 2 or motion.shape[1] != expected_columns:
            raise ValueError(
                f"Expected {expected_columns} CSV columns (root pose + {len(AGIBOT_A3_JOINT_NAMES)} A3 joints), "
                f"received shape {tuple(motion.shape)}."
            )

        base_pos = motion[:, :3]
        base_rot = motion[:, [6, 3, 4, 5]]  # CSV xyzw -> Isaac Lab wxyz
        dof_pos = motion[:, 7:]

        # Match the G1 converter: use frame zero as the canonical XY/yaw frame.
        origin_xy = base_pos[0, :2].clone()
        yaw_align = quat_inv(yaw_quat(base_rot[0:1])).repeat(base_pos.shape[0], 1)
        shifted_xy = base_pos[:, :2] - origin_xy
        base_pos = base_pos.clone()
        base_pos[:, :2] = quat_apply(
            yaw_align,
            torch.cat((shifted_xy, torch.zeros(base_pos.shape[0], 1, device=self.device)), dim=-1),
        )[:, :2]

        self.base_pos_input = base_pos
        self.base_rot_input = quat_mul(yaw_align, base_rot)
        self.dof_pos_input = dof_pos
        self.input_frames = motion.shape[0]
        if self.input_frames < 3:
            raise ValueError("At least three input frames are required to estimate angular velocity.")
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"[INFO] Loaded A3 motion: {args_cli.input_file}, {self.input_frames} frames, {self.duration:.3f} s")

    def _interpolate_motion(self) -> None:
        if (args_cli.input_strike_frame is None) != (args_cli.output_strike_step is None):
            raise ValueError("--input_strike_frame and --output_strike_step must be provided together.")

        if args_cli.input_strike_frame is None:
            times = torch.arange(0.0, self.duration + 1.0e-6, self.output_dt, device=self.device)
        else:
            strike_time = (args_cli.input_strike_frame - 1) * self.input_dt
            start_time = strike_time - args_cli.output_strike_step * self.output_dt
            if start_time < -1.0e-6:
                raise ValueError("Strike alignment would start before the motion.")
            count = args_cli.output_frames
            if count is None:
                count = int(torch.floor(torch.tensor((self.duration - start_time) / self.output_dt)).item()) + 1
            times = start_time + torch.arange(count, device=self.device) * self.output_dt
            if times[-1] > self.duration + 1.0e-6:
                raise ValueError("Strike alignment would end after the motion.")
            print(f"[INFO] Strike alignment: input frame {args_cli.input_strike_frame} -> output step {args_cli.output_strike_step}")

        self.output_frames = times.numel()
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.clamp(index_0 + 1, max=self.input_frames - 1)
        blend = (phase * (self.input_frames - 1) - index_0).unsqueeze(-1)
        self.base_pos = self.base_pos_input[index_0] * (1 - blend) + self.base_pos_input[index_1] * blend
        self.dof_pos = self.dof_pos_input[index_0] * (1 - blend) + self.dof_pos_input[index_1] * blend
        self.base_rot = torch.stack(
            [quat_slerp(self.base_rot_input[i0], self.base_rot_input[i1], w[0]) for i0, i1, w in zip(index_0, index_1, blend)],
            dim=0,
        )
        print(f"[INFO] Resampled A3 motion: {self.output_frames} frames at {args_cli.output_fps} FPS")

    def _compute_velocities(self) -> None:
        self.base_lin_vel = torch.gradient(self.base_pos, spacing=self.output_dt, dim=0)[0]
        self.dof_vel = torch.gradient(self.dof_pos, spacing=self.output_dt, dim=0)[0]
        q_rel = quat_mul(self.base_rot[2:], quat_conjugate(self.base_rot[:-2]))
        angular = axis_angle_from_quat(q_rel) / (2.0 * self.output_dt)
        self.base_ang_vel = torch.cat((angular[:1], angular, angular[-1:]), dim=0)

    def next_state(self):
        idx = self.current_idx
        self.current_idx = (self.current_idx + 1) % self.output_frames
        return (
            self.base_pos[idx : idx + 1], self.base_rot[idx : idx + 1],
            self.base_lin_vel[idx : idx + 1], self.base_ang_vel[idx : idx + 1],
            self.dof_pos[idx : idx + 1], self.dof_vel[idx : idx + 1],
        ), self.current_idx == 0


def run_simulator(sim: SimulationContext, scene: InteractiveScene) -> None:
    motion = MotionLoader(sim.device)
    robot = scene["robot"]
    joint_ids = robot.find_joints(AGIBOT_A3_JOINT_NAMES, preserve_order=True)[0]
    if len(joint_ids) != len(AGIBOT_A3_JOINT_NAMES):
        raise RuntimeError("The A3 articulation does not expose every configured A3 joint.")
    log = {"fps": [args_cli.output_fps], "joint_pos": [], "joint_vel": [], "body_pos_w": [], "body_quat_w": [], "body_lin_vel_w": [], "body_ang_vel_w": []}

    while simulation_app.is_running():
        (base_pos, base_rot, base_lin_vel, base_ang_vel, dof_pos, dof_vel), completed = motion.next_state()
        root = robot.data.default_root_state.clone()
        root[:, :3] = base_pos
        root[:, :2] += scene.env_origins[:, :2]
        root[:, 3:7], root[:, 7:10], root[:, 10:] = base_rot, base_lin_vel, base_ang_vel
        robot.write_root_state_to_sim(root)
        joint_pos, joint_vel = robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone()
        joint_pos[:, joint_ids], joint_vel[:, joint_ids] = dof_pos, dof_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        sim.render()
        scene.update(sim.get_physics_dt())
        for key, value in (("joint_pos", robot.data.joint_pos), ("joint_vel", robot.data.joint_vel), ("body_pos_w", robot.data.body_pos_w), ("body_quat_w", robot.data.body_quat_w), ("body_lin_vel_w", robot.data.body_lin_vel_w), ("body_ang_vel_w", robot.data.body_ang_vel_w)):
            log[key].append(value[0].cpu().numpy().copy())
        if completed:
            for key in tuple(log.keys())[1:]:
                log[key] = np.stack(log[key])
            output = Path(args_cli.output_name).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez(output, **log)
            print(f"[INFO] Saved A3 motion NPZ: {output}")
            return


def main() -> None:
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device, dt=1.0 / args_cli.output_fps))
    scene = InteractiveScene(ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
