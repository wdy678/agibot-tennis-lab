#!/usr/bin/env python3
"""WP0 read-only interface trace for the frozen center-target baseline.

Records, step by step, what the policy actually sees and what actually reaches
the arm during the residual-authority window, so the audit does not have to
trust observation field names.  Zero residual action only; no configuration is
written back and no baseline artifact is touched.

Usage:
    /data/wdy/miniconda3/envs/env_isaaclab/bin/python \
        artifacts/drop_serve/ppo_center/preflight/baseline_snapshot/wp0_center_interface_trace.py \
        --episodes 6 --seed 64000 \
        --out artifacts/drop_serve/ppo_center/preflight/baseline_snapshot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts/mujoco_rl").is_dir())
sys.path.insert(0, str(ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(ROOT / "scripts/mujoco_rl"))

import mujoco
import mujoco
import numpy as np
import torch

from center_residual_baseline import build_center_cfg
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import (
    OBS_BALL_IN_LEFT_HAND,
    OBS_RELEASE_GATE,
    OBS_RELEASE_SPEED,
    RIGHT_ARM_OBS_DIM,
)


def _ctrl_targets(env: DropServeEnv) -> np.ndarray:
    d = env.data[0]
    return np.array([d.ctrl[a] for a in env._right_arm_act_ids], dtype=np.float64)


def _clamped_reference(env: DropServeEnv) -> np.ndarray:
    q_ref = env._compute_q_ref(
        float(env.data[0].time), env._effective_release_time(0), env_id=0
    )
    limits = env._right_arm_target_limits
    return torch.maximum(
        torch.minimum(q_ref, limits[:, 1]), limits[:, 0]
    ).cpu().numpy().astype(np.float64)


def _racket_site_velocity(env: DropServeEnv) -> tuple[np.ndarray, np.ndarray]:
    """Racket-site linear/angular velocity from the site Jacobian (world frame)."""
    d = env.data[0]
    nv = int(env.model.nv)
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    mujoco.mj_jacSite(env.model, d, jacp, jacr, env._racket_site_id)
    qvel = np.asarray(d.qvel, dtype=np.float64)
    return jacp @ qvel, jacr @ qvel


def _relvel_gap(trace: list[dict]) -> dict:
    """Compare obs[23:26] with the racket-frame ball velocity and with the true
    ball-minus-racket velocity, over the steps where the gate is open."""
    rows = []
    for r in trace:
        if r["gate"] != 1:
            continue
        ball_v = np.asarray(r["ball_world_vel"], dtype=np.float64)
        racket_v = np.asarray(r["racket_site_linvel"], dtype=np.float64)
        rows.append({
            "step": r["step"],
            "phase": r["phase_obs31"],
            "obs_norm_mps": float(np.linalg.norm(r["obs_ball_rel_vel"])),
            "ball_speed_mps": float(np.linalg.norm(ball_v)),
            "racket_speed_mps": float(np.linalg.norm(racket_v)),
            "true_relative_speed_mps": float(np.linalg.norm(ball_v - racket_v)),
        })
    if not rows:
        return {"gate_window_samples": 0}
    return {
        "gate_window_samples": len(rows),
        "max_racket_speed_mps": float(max(x["racket_speed_mps"] for x in rows)),
        "max_abs_obs_minus_true_relative_mps": float(
            max(abs(x["obs_norm_mps"] - x["true_relative_speed_mps"]) for x in rows)
        ),
        "at_contact_step": next(
            (x for x in rows if x["step"] == next(
                (t["step"] for t in trace if t["contact"] == 1), -1)), None
        ),
        "per_step": rows,
    }


def run(episode_count: int, seed: int) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = build_center_cfg(num_envs=1, residual_gating=True)
    env = DropServeEnv(cfg=cfg, device="cpu")
    action = torch.zeros(1, env.num_actions)

    episodes = []
    attempts = 0
    while len(episodes) < episode_count and attempts < episode_count * 4:
        attempts += 1
        trace = []
        gate_open_steps = 0
        leak_max = 0.0
        delivery_max = 0.0
        step_index = 0
        done = False
        while not done:
            reference = _clamped_reference(env)
            gate_before = bool(env._residual_gate(0))

            obs, reward, done_flag, extras = env.step(action)
            step_index += 1
            o = obs["policy"][0].cpu().numpy()
            delivered = _ctrl_targets(env)
            delta = delivered - reference
            if gate_before:
                gate_open_steps += 1
                delivery_max = max(delivery_max, float(np.max(np.abs(delta))))
            else:
                leak_max = max(leak_max, float(np.max(np.abs(delta))))

            ball_vel = np.asarray(
                env.data[0].qvel[env._ball_dof_adr:env._ball_dof_adr + 3], dtype=np.float64
            )
            site = env._racket_site_id
            racket_linvel, racket_angvel = _racket_site_velocity(env)
            trace.append({
                "step": step_index,
                "time_s": float(env.data[0].time),
                "phase_obs31": float(o[31]),
                "gate": int(bool(o[OBS_RELEASE_GATE])),
                "released": int(bool(env._ball_released[0])),
                "contact": int(bool(env._racket_contact[0])),
                "obs_ball_in_hand": float(o[OBS_BALL_IN_LEFT_HAND]),
                "obs_release_speed": float(o[OBS_RELEASE_SPEED]),
                "obs_ball_rel_pos": [float(x) for x in o[20:23]],
                "obs_ball_rel_vel": [float(x) for x in o[23:26]],
                "obs_racket_normal": [float(x) for x in o[26:29]],
                "racket_site_pos": np.asarray(env.data[0].site_xpos[site]).tolist(),
                "racket_site_linvel": racket_linvel.tolist(),
                "racket_site_angvel": racket_angvel.tolist(),
                "ball_world_vel": ball_vel.tolist(),
                "reward": float(reward[0].item()),
                "max_abs_delivered_minus_reference_rad": float(np.max(np.abs(delta))),
            })
            done = bool(int(done_flag.reshape(-1)[0]))
            if step_index > 800:
                raise RuntimeError("episode did not terminate within 800 policy steps")

        done_eps = extras.get("episodes") or []
        if not done_eps:
            continue
        ep = done_eps[0]
        gate_rows = [r for r in trace if r["gate"] == 1]
        contact_step = next((r["step"] for r in trace if r["contact"] == 1), None)
        first_gate_step = gate_rows[0]["step"] if gate_rows else None
        episodes.append({
            "seed": seed,
            "policy_steps": step_index,
            "gate_open_steps": gate_open_steps,
            "gate_open_phase_min": min((r["phase_obs31"] for r in gate_rows), default=None),
            "gate_open_phase_max": max((r["phase_obs31"] for r in gate_rows), default=None),
            "release_time_s": ep.get("release_time"),
            "release_speed_mps": (
                float(np.linalg.norm(ep["release_velocity"]))
                if ep.get("release_velocity") else None
            ),
            "first_contact_step": contact_step,
            "release_to_contact_policy_steps": (
                contact_step - first_gate_step
                if contact_step is not None and first_gate_step is not None else None
            ),
            "control_dt_s": float(cfg.decimation * cfg.sim_dt),
            "zero_residual_max_abs_delivery_in_window_rad": delivery_max,
            "zero_residual_max_abs_leak_out_of_window_rad": leak_max,
            "obs_rel_vel_vs_true_relative": _relvel_gap(trace),
            "episode": ep,
            "trace_gate_window": trace[max(0, (first_gate_step or 1) - 2):
                                       (first_gate_step or 0) + 12],
        })
    env.close()
    return {
        "seed": seed,
        "requested_episodes": episode_count,
        "episodes_recorded": len(episodes),
        "obs_dim": RIGHT_ARM_OBS_DIM,
        "episodes": episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=64000)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = run(args.episodes, args.seed)
    (out / "wp0_trace.json").write_text(json.dumps(result, indent=2))

    print(f"episodes_recorded={result['episodes_recorded']}/{result['requested_episodes']}")
    for ep in result["episodes"]:
        gap = ep["obs_rel_vel_vs_true_relative"]
        print(
            f"  steps={ep['policy_steps']:3d} gate_open={ep['gate_open_steps']:2d} "
            f"phase=[{ep['gate_open_phase_min']:.3f},{ep['gate_open_phase_max']:.3f}] "
            f"rel->contact={ep['release_to_contact_policy_steps']} "
            f"leak={ep['zero_residual_max_abs_leak_out_of_window_rad']:.2e} "
            f"max_racket_speed={gap['max_racket_speed_mps']:.3f} "
            f"obs_minus_true_rel={gap['max_abs_obs_minus_true_relative_mps']:.3f} "
            f"err={ep['episode']['landing_error'] if ep['episode']['landing_error'] is None else round(ep['episode']['landing_error'], 3)}"
        )
    print(f"saved: {out / 'wp0_trace.json'}")


if __name__ == "__main__":
    main()
