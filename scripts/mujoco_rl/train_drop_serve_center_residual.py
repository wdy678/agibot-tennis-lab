#!/usr/bin/env python3
"""Center-target residual PPO (PPO plan stages 2 and 4).

A standalone script on purpose: it does not inherit the P7 three-target recipe.
It trains one small correction on top of the frozen center reference that stage 0
already validated, under the rules of the plan:

  * the reference, the swing-speed feedforward operating point and the real
    grasp -> finger-open -> sustained-contact-loss release all come from
    ``center_residual_baseline.build_center_cfg``; the ball is never re-forced,
  * the residual is bounded to ``+-1.0 * 0.015 rad`` and, because the env gate is
    open only between the confirmed release and the first ball-racket contact,
    zero actions reproduce the recorded zero-residual baseline exactly,
  * the actor output layer is zero-initialized, so iteration 0 IS the baseline,
  * rewards follow the plan: legal far-side bounce + landing accuracy, minus net
    contact / miss, minus residual magnitude and residual change.  The dense
    approach term is off and the contact bonus is small -- a policy must not be
    paid for touching the ball instead of landing it,
  * every ``--eval-every`` iterations the run is scored by the frozen baseline
    evaluator (its own env, its own seed, >= ``--eval-episodes`` complete
    episodes), the best checkpoint is kept by that score, and a rollback aborts
    the run as soon as a guard is violated twice in a row.

Usage:
    python scripts/mujoco_rl/train_drop_serve_center_residual.py \
        --num-envs 32 --max-iterations 100 --eval-every 10 \
        --log-dir logs/drop_serve/center_residual/seed0 --seed 0
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "source/agibot_tennis_lab/agibot_tennis_lab"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import time

import numpy as np
import torch

from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from rsl_rl.runners import OnPolicyRunner

from center_residual_baseline import (
    CLIP_RESIDUAL,
    RESIDUAL_SCALE,
    SWING_SPEED_FF_GAIN,
    SWING_SPEED_FF_NOMINAL,
    TARGET_XY,
    ZERO_RESIDUAL_BASELINE,
    build_center_cfg,
    evaluate_policy,
    format_report,
)

# ── Reward recipe (plan stage 2) ─────────────────────────────────────────────
# Absolute per-episode budget: contact 5 + net cross 2 + far bounce 10 + up to
# 20 accuracy.  Penalties are kept an order of magnitude smaller than the
# accuracy term so smoothness can never out-vote landing where we aimed; the
# residual budget itself is enforced by residual_scale/clip_residual, not reward.

REWARD_OVERRIDES = {
    "curriculum_stage": 3,
    "reward_approach_scale": 0.0,     # dense approach shaping off
    "reward_contact": 5.0,            # deliberately not the P4 value of 50
    "reward_net_cross": 2.0,
    "reward_far_bounce": 10.0,        # legal far-side bounce
    "reward_target_accuracy": 20.0,   # exp(-(error/sigma)^2)
    "target_sigma": 0.20,
    "reward_vx_scale": 0.10,          # post-contact direction shaping, small
    "reward_net_clearance_scale": 0.20,
    "penalty_net_contact": -5.0,
    "penalty_action_rate": -0.02,     # ||a_t||
    "penalty_action_change": -0.02,   # ||a_t - a_{t-1}||
    "penalty_joint_limit": -0.1,
}

TRAIN_OVERRIDES = {
    "num_steps_per_env": 64,
    "init_noise_std": 0.008,
    "entropy_coef": 0.0,
    "learning_rate": 1.0e-5,
    "clip_param": 0.05,
    "num_learning_epochs": 1,
    "num_mini_batches": 4,
    "desired_kl": 0.01,
    "max_grad_norm": 1.0,
    "schedule": "fixed",
}

# ── Frozen-eval guards (plan stage 4) ────────────────────────────────────────

SAFETY_GATES = {
    "contact_rate": (">=", 0.95),
    "legal_serve_rate": (">=", 0.90),
    "net_contact_rate": ("<=", 0.08),
}
MAX_CONSECUTIVE_VIOLATIONS = 2
# Mean residual norm IN RADIANS measured only while the gate is open.  The
# ceiling is sqrt(7)*0.015 = 0.0397 rad, so this trips when the policy holds more
# than ~38 % of the whole budget through the last 0.12 s before impact.  The
# step-averaged residual_rad_mean cannot be used here: the gate is open for ~6 of
# ~94 steps, so it would stay near zero however hard the policy pushed.
RESIDUAL_GROWTH_LIMIT = 0.015


def zero_init_actor_output(actor_critic, expected_num_actions: int):
    """Zero the actor output layer so iteration 0 equals the zero-residual run."""
    linear_layers = [
        (name, module)
        for name, module in actor_critic.actor.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    if not linear_layers:
        raise RuntimeError("Actor contains no Linear layer to zero-initialize")
    name, output_layer = linear_layers[-1]
    if output_layer.out_features != expected_num_actions:
        raise RuntimeError(
            f"Last actor Linear has {output_layer.out_features} outputs; "
            f"expected {expected_num_actions}"
        )
    torch.nn.init.zeros_(output_layer.weight)
    torch.nn.init.zeros_(output_layer.bias)
    print(f"Zero-initialized actor output layer: {name}")


def build_train_env_cfg(num_envs: int):
    cfg = build_center_cfg(num_envs=num_envs)
    for key, value in REWARD_OVERRIDES.items():
        setattr(cfg, key, value)
    return cfg


def build_train_cfg(max_iterations: int, save_interval: int, seed: int,
                    num_steps_per_env: int = 64) -> dict:
    return {
        "seed": seed,
        "num_steps_per_env": num_steps_per_env,
        "max_iterations": max_iterations,
        "save_interval": save_interval,
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "clip_actions": CLIP_RESIDUAL,  # the env re-clips with the same budget
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": TRAIN_OVERRIDES["init_noise_std"],
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": TRAIN_OVERRIDES["clip_param"],
            "entropy_coef": TRAIN_OVERRIDES["entropy_coef"],
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "num_learning_epochs": TRAIN_OVERRIDES["num_learning_epochs"],
            "num_mini_batches": TRAIN_OVERRIDES["num_mini_batches"],
            "learning_rate": TRAIN_OVERRIDES["learning_rate"],
            "schedule": TRAIN_OVERRIDES["schedule"],
            "desired_kl": TRAIN_OVERRIDES["desired_kl"],
            "max_grad_norm": TRAIN_OVERRIDES["max_grad_norm"],
        },
    }


class EvalGuard:
    """Rollback bookkeeping: a guard must break twice in a row to stop the run."""

    def __init__(self):
        self._history: list[dict] = []
        self._streaks = {
            "safety": 0, "accuracy": 0, "residual": 0, "hit15": 0,
        }

    @staticmethod
    def _violated_gates(metrics) -> list[str]:
        violated = []
        for name, (op, limit) in SAFETY_GATES.items():
            value = metrics.get(name)
            if value is None:
                violated.append(f"{name}=n/a")
            elif (value < limit) if op == ">=" else (value > limit):
                violated.append(f"{name}={value:.3f} {op}{limit:g}")
        return violated

    def update(self, metrics) -> str | None:
        """Return the reason to roll back, or None to keep training."""
        self._history.append(metrics)

        # Safety is an absolute per-eval condition, so the first unsafe eval
        # must count toward the two-in-a-row guard.  The old early return below
        # skipped it and therefore required *three* unsafe evals to stop.
        gates = self._violated_gates(metrics)
        self._streaks["safety"] = self._streaks["safety"] + 1 if gates else 0
        if len(self._history) < 2:
            return None

        previous = self._history[-2]

        accuracy_declining = (
            metrics.get("mean_error") is not None
            and previous.get("mean_error") is not None
            and metrics["mean_error"] > previous["mean_error"]
        )
        self._streaks["accuracy"] = self._streaks["accuracy"] + 1 if accuracy_declining else 0

        residual_growing = (
            metrics.get("residual_rad_window_mean") is not None
            and previous.get("residual_rad_window_mean") is not None
            and metrics["residual_rad_window_mean"] > previous["residual_rad_window_mean"]
            and metrics["residual_rad_window_mean"] > RESIDUAL_GROWTH_LIMIT
        )
        self._streaks["residual"] = self._streaks["residual"] + 1 if residual_growing else 0

        hit_declining = (
            metrics.get("hit_15cm_rate") is not None
            and previous.get("hit_15cm_rate") is not None
            and metrics["hit_15cm_rate"] < previous["hit_15cm_rate"]
        )
        self._streaks["hit15"] = self._streaks["hit15"] + 1 if hit_declining else 0

        if self._streaks["safety"] >= MAX_CONSECUTIVE_VIOLATIONS:
            return f"safety gates violated twice in a row: {gates}"
        if (self._streaks["accuracy"] >= MAX_CONSECUTIVE_VIOLATIONS
                and self._streaks["hit15"] >= MAX_CONSECUTIVE_VIOLATIONS):
            return "landing accuracy fell for two consecutive frozen evals"
        if self._streaks["residual"] >= MAX_CONSECUTIVE_VIOLATIONS:
            return (
                "residual norm kept growing past "
                f"{RESIDUAL_GROWTH_LIMIT:g} rad for two consecutive evals"
            )
        return None


def frozen_eval(runner, num_episodes: int, num_envs: int, seed: int) -> dict:
    """Score the current policy under the stage-0 protocol, leaving RNG alone.

    The training rollout samples actions from the policy distribution, and the
    vectorised env draws its noise from the global NumPy RNG, so both RNG states
    are snapshotted and restored: a frozen eval must not perturb training.
    """
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    eval_cfg = build_center_cfg(num_envs=num_envs)
    policy = runner.alg.policy
    runner.eval_mode()
    try:
        with torch.no_grad():
            metrics = evaluate_policy(
                eval_cfg, num_episodes, policy=policy.act_inference, seed=seed
            )
    finally:
        runner.train_mode()
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
    return metrics


def score(metrics) -> tuple | None:
    """Formal ranking: safety gates decide eligibility, then Hit@15, then error."""
    if EvalGuard._violated_gates(metrics):
        return None
    hit15 = metrics.get("hit_15cm_rate")
    mean_error = metrics.get("mean_error")
    if hit15 is None or mean_error is None:
        return None
    return (hit15, -mean_error)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--num-steps-per-env", type=int,
                    default=TRAIN_OVERRIDES["num_steps_per_env"],
                    help="rollout length per iteration; episodes are ~94 steps")
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--log-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10,
                    help="frozen eval cadence; 0 disables eval and checkpoint ranking")
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--eval-envs", type=int, default=16)
    ap.add_argument("--eval-seed", type=int, default=4242,
                    help="fixed across iterations so the evals are comparable; "
                         "stage 5 acceptance uses seeds 0,1,2 separately")
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    if log_dir.exists() and any(log_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite or append to non-empty log dir: {log_dir}"
        )
    log_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = build_train_env_cfg(args.num_envs)
    env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")

    train_cfg = build_train_cfg(
        max_iterations=args.max_iterations,
        num_steps_per_env=args.num_steps_per_env,
        # rsl_rl also writes model_0.pt and one model_<last-it-of-the-segment>.pt
        # per learn() call, so the interval only has to suppress a per-iteration
        # dump; the ranked checkpoints are best.pt and the segment boundary is last.pt.
        save_interval=args.max_iterations * 100,
        seed=args.seed,
    )

    print("=" * 74)
    print("Center-target residual PPO")
    print("=" * 74)
    print(f"Target: {TARGET_XY}  reference: {cfg.reference_trajectory_path}")
    print(f"swing FF gain/nominal: {SWING_SPEED_FF_GAIN} / {SWING_SPEED_FF_NOMINAL}")
    print(f"residual_scale={cfg.residual_scale} rad  clip_residual={cfg.clip_residual}"
          f"  gating={cfg.residual_gating}")
    print(f"num_envs={args.num_envs}  max_iter={args.max_iterations}  seed={args.seed}")
    print(f"lr={TRAIN_OVERRIDES['learning_rate']}  clip_param={TRAIN_OVERRIDES['clip_param']}"
          f"  epochs={TRAIN_OVERRIDES['num_learning_epochs']}"
          f"  noise={TRAIN_OVERRIDES['init_noise_std']}"
          f"  entropy={TRAIN_OVERRIDES['entropy_coef']}")
    print(f"obs_dim={env.observation_space.shape[0]}  action_dim={env.num_actions}"
          f"  max_episode_length={env.max_episode_length}")
    print(f"eval: every={args.eval_every} episodes={args.eval_episodes}"
          f" envs={args.eval_envs} seed={args.eval_seed}")
    print()

    with open(log_dir / "config.json", "w") as f:
        json.dump({
            "env_cfg": {
                "num_envs": cfg.num_envs,
                "reference_trajectory_path": cfg.reference_trajectory_path,
                "target_xy": list(TARGET_XY),
                "residual_gating": cfg.residual_gating,
                "residual_scale": cfg.residual_scale,
                "clip_residual": cfg.clip_residual,
                "swing_speed_ff_gain": cfg.swing_speed_ff_gain,
                "swing_speed_ff_nominal": cfg.release_speed_ff_nominal,
                "release_speed_ff_gain": cfg.release_speed_ff_gain,
                "release_velocity_override_mode": cfg.release_velocity_override_mode,
                # Keep the two noise layers separate.  The P4b perturbations
                # are zero here, but the frozen Top-1 protocol intentionally
                # retains its small reset noise; recording only the former
                # would falsely describe the training physics as noise-free.
                "reset_noise": {
                    "root_pos": cfg.root_pos_range,
                    "root_rot": cfg.root_rot_range,
                    "root_vel": cfg.root_vel_range,
                    "joint_pos": cfg.joint_pos_range,
                    "joint_vel": cfg.joint_vel_range,
                },
                "additional_perturbations": {
                    "joint_init": cfg.perturb_joint_init,
                    "ball_pos": cfg.perturb_ball_pos,
                    "release_time": cfg.perturb_release_time,
                },
                "rewards": REWARD_OVERRIDES,
            },
            "train_cfg": train_cfg,
            "zero_residual_baseline": ZERO_RESIDUAL_BASELINE,
            "guards": {
                "safety_gates": SAFETY_GATES,
                "max_consecutive_violations": MAX_CONSECUTIVE_VIOLATIONS,
                "residual_growth_limit_rad": RESIDUAL_GROWTH_LIMIT,
            },
        }, f, indent=2)

    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=str(log_dir), device="cpu")
    # rsl_rl only initializes its logger inside learn(), but save() reads
    # self.logger_type unconditionally -- without this the pre-update checkpoint
    # below raises AttributeError before the first iteration is ever collected.
    runner._prepare_logging_writer()
    zero_init_actor_output(runner.alg.policy, env.num_actions)

    obs = env.get_observations()
    with torch.no_grad():
        actions = runner.alg.policy.act_inference(obs)
    print(f"  initial action max |a| = {actions.abs().max().item():.6f}")
    assert actions.abs().max().item() < 0.1, "Zero-init policy must be near-silent"

    # Keep an explicit zero-initialized fallback.  Normally every frozen eval
    # should satisfy the safety gates and create ``best.pt``; if a run starts
    # with two unsafe evals, however, there is otherwise no safe checkpoint to
    # restore.  The initial file also makes the claimed iteration-0 baseline
    # auditable without reconstructing the model from code.
    initial_path = log_dir / "initial.pt"
    runner.save(str(initial_path))

    guard = EvalGuard()
    best = {"score": None, "iteration": None, "metrics": None}
    eval_rows = []
    stop_reason = None
    rollback_restored = False
    restored_iteration = None
    started = time.time()

    # Put the zero-initialized policy into the exact same frozen-eval ranking as
    # every trained checkpoint.  Without this row, ``best.pt`` would merely be
    # the least-bad trained checkpoint even when every update degraded the
    # baseline.  ``iteration=-1`` denotes the pre-update policy; the RSL runner
    # checkpoint itself correctly keeps its resume counter at zero.
    if args.eval_every != 0:
        initial_metrics = frozen_eval(
            runner, args.eval_episodes, args.eval_envs, args.eval_seed
        )
        initial_row = {
            "iteration": -1,
            "checkpoint": "initial.pt",
            **initial_metrics,
        }
        eval_rows.append(initial_row)
        with open(log_dir / "frozen_evals.jsonl", "w") as f:
            f.write(json.dumps(initial_row) + "\n")
        print(format_report(
            initial_metrics,
            f"Frozen eval @ initial ({args.eval_episodes} ep, seed {args.eval_seed})",
        ))
        print()
        initial_score = score(initial_metrics)
        if initial_score is not None:
            best = {
                "score": initial_score,
                "iteration": -1,
                "metrics": initial_metrics,
            }
            runner.save(str(log_dir / "best.pt"))
            with open(log_dir / "best.json", "w") as f:
                json.dump(initial_row, f, indent=2)
            print("  -> initial zero-residual policy is the first best.pt")
        # The baseline is also the first guard observation.  This makes two
        # subsequent monotonic accuracy drops mean exactly two declines from
        # the starting point, while an unsafe baseline still counts honestly.
        guard.update(initial_metrics)

    # learn() uses current_learning_iteration as the FIRST index of its range and
    # leaves it at the LAST one it executed, so the counter cannot be used directly
    # as a resume point -- re-aiming it per segment is what keeps segments from
    # replaying an iteration (and the while-loop from never finishing).
    executed = 0
    if args.eval_every == 0:
        runner.learn(num_learning_iterations=args.max_iterations,
                     init_at_random_ep_len=False)
        executed = args.max_iterations
        runner.save(str(log_dir / "last.pt"))
    else:
        while executed < args.max_iterations:
            segment = min(args.eval_every, args.max_iterations - executed)
            runner.current_learning_iteration = executed
            runner.learn(num_learning_iterations=segment, init_at_random_ep_len=False)
            if runner.current_learning_iteration != executed + segment - 1:
                raise RuntimeError(
                    f"Segment accounting broke: expected last index "
                    f"{executed + segment - 1}, got "
                    f"{runner.current_learning_iteration}"
                )
            executed += segment
            iteration = runner.current_learning_iteration
            runner.save(str(log_dir / "last.pt"))

            metrics = frozen_eval(runner, args.eval_episodes, args.eval_envs, args.eval_seed)
            row = {"iteration": iteration, **metrics}
            eval_rows.append(row)
            with open(log_dir / "frozen_evals.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

            print(format_report(metrics, f"Frozen eval @ iter {iteration} "
                                         f"({args.eval_episodes} ep, seed {args.eval_seed})"))
            print()

            stop_reason = guard.update(metrics)
            if stop_reason:
                print(f"ROLLBACK: {stop_reason}")
                # ``last.pt`` is the violating policy.  Restore the full
                # learner state (policy + optimizer + iteration counter) from
                # the best frozen-eval checkpoint before leaving the run.  A
                # mere ``break`` would make the word rollback misleading and
                # could leave callers loading the unsafe last checkpoint.
                best_path = log_dir / "best.pt"
                restore_path = (
                    best_path if best["metrics"] is not None and best_path.is_file()
                    else initial_path
                )
                if restore_path.is_file():
                    runner.load(str(restore_path), load_optimizer=True, map_location="cpu")
                    rollback_restored = True
                    restored_iteration = int(runner.current_learning_iteration)
                    print(
                        f"  restored {'best' if restore_path == best_path else 'initial'} "
                        f"checkpoint from iteration {restored_iteration}"
                    )
                break

            # Rank only after the guard accepts the current evaluation.  In
            # particular, a policy whose residual just tripped the growth guard
            # must not overwrite ``best.pt`` and then be "restored" to itself.
            current = score(metrics)
            if current is not None and (best["score"] is None or current > best["score"]):
                best = {"score": current, "iteration": iteration, "metrics": metrics}
                runner.save(str(log_dir / "best.pt"))
                with open(log_dir / "best.json", "w") as f:
                    json.dump(row, f, indent=2)
                print(f"  -> new best checkpoint (Hit@15 {metrics['hit_15cm_rate']:.1%}, "
                      f"mean error {metrics['mean_error']:.4f} m) -> best.pt")

    elapsed = time.time() - started
    summary = {
        "iterations_run": executed,
        "elapsed_s": elapsed,
        "stop_reason": stop_reason,
        "rollback_restored": rollback_restored,
        "restored_iteration": restored_iteration,
        "best": best,
        "final": eval_rows[-1] if eval_rows else None,
        "zero_residual_baseline": ZERO_RESIDUAL_BASELINE,
    }
    with open(log_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if best["metrics"] is not None:
        baseline = ZERO_RESIDUAL_BASELINE
        print("=" * 74)
        print("Best checkpoint vs zero-residual baseline")
        print("=" * 74)
        for key in ("legal_serve_rate", "net_contact_rate", "hit_15cm_rate",
                    "hit_20cm_rate", "mean_error", "p90_error"):
            print(f"{key:<22s} baseline {baseline[key]:.4f}   best {best['metrics'][key]:.4f}")
        print(f"{'saved at iteration':<22s} {best['iteration']}")
    print(f"\nTraining finished in {elapsed:.1f}s -> {log_dir}")

    env.close()


if __name__ == "__main__":
    main()
