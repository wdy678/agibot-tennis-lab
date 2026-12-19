#!/usr/bin/env python3
"""Release-determinism diagnostics for the physical-grasp drop serve.

Two modes:

Default (gate + variance chain)
    Small center-target, zero-perturbation run that reports:
      * post-release hand re-contact count (must be ~0),
      * per-episode release time / speed / landing,
      * upstream scatter (release_speed vs prestrike_speed vs positions),
      * corr(landing_X, release_speed / release_time / prestrike_speed).

    python scripts/debug/diagnose_post_release_hand_contact.py [--episodes 40]

--ab (A/B/C velocity-attribution experiment)
    Keeps the FULL grasp -> finger-open -> contact-loss release, then edits the
    already-freed ball's velocity only after the release is confirmed
    (env cfg ``release_velocity_override_mode``).  Separates how much of the
    landing-X variance comes from release speed MAGNITUDE vs DIRECTION.

      A: natural physical release                 (mode "none")
      B: |v| fixed to A's mean speed, direction kept   ("normalize_speed")
      C: v set to A's mean 3-axis velocity vector       ("set_mean_velocity")

    python scripts/debug/diagnose_post_release_hand_contact.py --ab [--episodes 40]
"""
import sys
sys.path.insert(0, "source/agibot_tennis_lab/agibot_tennis_lab")

import argparse
import pathlib
import numpy as np
import torch
from mujoco_envs.base_env import ThreadedVecEnv
from mujoco_envs.tasks.drop_serve import DropServeEnv
from mujoco_envs.tasks.drop_serve_cfg import DropServeEnvCfg

TARGET = (2.47, 0.0)


def build_cfg(num_envs, mode="none", override_speed=0.0, override_mean=(0.0, 0.0, 0.0),
              finger_rate=1.0, finger_ema=1.0, ff_gain=0.0, swing_gain=0.0,
              swing_nominal=None, reference_path=None):
    cfg = DropServeEnvCfg(num_envs=num_envs)
    cfg.use_residual_control = True
    cfg.curriculum_stage = 3
    cfg.terminate_on_contact = False
    cfg.terminate_on_first_far_bounce = True
    cfg.perturb_joint_init = 0.0
    cfg.perturb_ball_pos = 0.0
    cfg.perturb_release_time = 0.0
    cfg.target_mode = "fixed"
    cfg.fixed_target = TARGET
    cfg.fixed_target_idx = None
    cfg.release_velocity_override_mode = mode
    cfg.release_velocity_override_speed = float(override_speed)
    cfg.release_velocity_override_mean_velocity = tuple(float(x) for x in override_mean)
    cfg.finger_open_rate = float(finger_rate)
    cfg.finger_cmd_ema_alpha = float(finger_ema)
    cfg.release_speed_ff_gain = float(ff_gain)
    cfg.swing_speed_ff_gain = float(swing_gain)
    if swing_nominal is not None:
        cfg.release_speed_ff_nominal = float(swing_nominal)
    if reference_path is not None:
        cfg.reference_trajectory_path = str(reference_path)
    return cfg


def run_arm(episodes, num_envs, mode="none", override_speed=0.0, override_mean=(0.0, 0.0, 0.0),
            finger_rate=1.0, finger_ema=1.0, ff_gain=0.0, swing_gain=0.0,
            swing_nominal=None, reference_path=None):
    cfg = build_cfg(num_envs, mode, override_speed, override_mean, finger_rate,
                    finger_ema, ff_gain, swing_gain, swing_nominal, reference_path)
    vec_env = ThreadedVecEnv(cfg=cfg, env_cls=DropServeEnv, device="cpu")
    eps = []
    vec_env.get_observations()
    step_count = 0
    max_steps = 500 * episodes
    while len(eps) < episodes and step_count < max_steps:
        actions = torch.zeros(num_envs, vec_env.num_actions)
        _, _, _, extras = vec_env.step(actions)
        step_count += 1
        for e in extras.get("episodes", []):
            eps.append(e)
            if len(eps) >= episodes:
                break
        if len(eps) >= episodes:
            break
    vec_env.close()
    return eps


# ----- small helpers over one episode dict -----
def _finite(v):
    return v is not None and np.isfinite(v)


def rel_speed(e):
    rv = e.get("release_velocity")
    if not rv:
        return float("nan")
    v = np.asarray(rv, dtype=float)
    return float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else float("nan")


def pre_speed(e):
    pv = e.get("prestrike_ball_vel")
    if not pv:
        return float("nan")
    v = np.asarray(pv, dtype=float)
    return float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else float("nan")


def rel_vec(e):
    rv = e.get("release_velocity")
    if not rv:
        return None
    v = np.asarray(rv, dtype=float)
    return v if np.all(np.isfinite(v)) else None


def land(e):
    lp = e.get("landing_xy")
    if not lp:
        return float("nan"), float("nan")
    return float(lp[0]), float(lp[1])


def summarize(eps):
    n = len(eps)
    rs = np.array([rel_speed(e) for e in eps], dtype=float)
    rs = rs[np.isfinite(rs)]
    lxs, lys = [], []
    for e in eps:
        x, y = land(e)
        if np.isfinite(x) and np.isfinite(y):
            lxs.append(x)
            lys.append(y)
    lxs = np.array(lxs, dtype=float)
    lys = np.array(lys, dtype=float)
    if len(lxs):
        err = np.hypot(lxs - TARGET[0], lys - TARGET[1])
        hit15 = float((err < 0.15).sum() / n)
        hit20 = float((err < 0.20).sum() / n)
        mean_err = float(err.mean())
        p90_err = float(np.percentile(err, 90))
    else:
        hit15, hit20, mean_err, p90_err = 0.0, 0.0, float("nan"), float("nan")
    net = float(np.mean([1.0 if e.get("net_contact") else 0.0 for e in eps]))
    n_legal = sum(1 for e in eps if e.get("legal_serve", False))
    rv = [v for v in (rel_vec(e) for e in eps) if v is not None]
    mean_vec = np.array(rv).mean(axis=0) if rv else np.array([np.nan, np.nan, np.nan])
    return {
        "n": n,
        "n_land": len(lxs),
        "n_legal": n_legal,
        "legal_rate": float(n_legal / n) if n else 0.0,
        "release_speed_mean": float(rs.mean()) if len(rs) else float("nan"),
        "release_speed_std": float(rs.std()) if len(rs) else float("nan"),
        "release_mean_vec": mean_vec,
        "land_x_mean": float(lxs.mean()) if len(lxs) else float("nan"),
        "land_x_std": float(lxs.std()) if len(lxs) else float("nan"),
        "land_y_mean": float(lys.mean()) if len(lys) else float("nan"),
        "land_y_std": float(lys.std()) if len(lys) else float("nan"),
        "hit15": hit15,
        "hit20": hit20,
        "mean_err": mean_err,
        "p90_err": p90_err,
        "net": net,
    }


def corr(eps, getter):
    xs, ys = [], []
    for e in eps:
        y = getter(e)
        x, _ = land(e)
        if _finite(x) and _finite(y) and y == y and x == x:
            xs.append(x)
            ys.append(y)
    if len(xs) > 2:
        return float(np.corrcoef(xs, ys)[0, 1]), len(xs)
    return float("nan"), len(xs)


def print_chain(eps, label):
    print(f"\n[{label}] upstream scatter at ZERO perturbation:")
    for name, arr in [
        ("release_time", np.array([e.get("release_time") for e in eps], float)),
        ("release_speed", np.array([rel_speed(e) for e in eps], float)),
        ("prestrike_speed", np.array([pre_speed(e) for e in eps], float)),
    ]:
        a = arr[np.isfinite(arr)]
        if len(a):
            print(f"  {name:<16} mean={a.mean():.4f} std={a.std():.4f} "
                  f"range=[{a.min():.4f},{a.max():.4f}]")
    for name, key in [("release_position", "release_position"),
                      ("prestrike_ball_pos", "prestrike_ball_pos")]:
        mat = [v for v in (np.asarray(e.get(key), float) for e in eps if e.get(key))
               if np.all(np.isfinite(v))]
        if mat:
            arr = np.array(mat)
            m = arr.mean(axis=0)
            s = arr.std(axis=0)
            print(f"  {name:<16} mean=[{m[0]:+.4f} {m[1]:+.4f} {m[2]:+.4f}]  "
                  f"std=[{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}]")
    # Landing Y: the +0.14m bias step-4 targets; report so we can attribute
    # the bias to release-Y vs prestrike-Y vs swing-induced-Y velocity.
    ly = np.array([land(e)[1] for e in eps], float)
    ly = ly[np.isfinite(ly)]
    if len(ly):
        print(f"  landing_Y        mean={ly.mean():+.4f} std={ly.std():.4f} "
              f"range=[{ly.min():+.4f},{ly.max():+.4f}]  (n={len(ly)})")
    print(f"[{label}] correlation with landing_X:")
    for name, getter in [("release_speed", rel_speed),
                         ("prestrike_speed", pre_speed),
                         ("release_time", lambda e: e.get("release_time"))]:
        r, k = corr(eps, getter)
        print(f"  corr(landing_X, {name:<15}) = {r:+.3f}  (n={k})")


def run_default(episodes, num_envs, finger_rate=1.0, swing_gain=0.0,
                swing_nominal=None, reference_path=None):
    eps = run_arm(episodes, num_envs, mode="none", finger_rate=finger_rate,
                  swing_gain=swing_gain, swing_nominal=swing_nominal,
                  reference_path=reference_path)
    n = len(eps)
    prc = np.array([int(e.get("post_release_hand_contacts", 0)) for e in eps], dtype=np.int64)
    print("=" * 66)
    print(f"Post-release hand-contact gate  ({n} center episodes, zero perturb)")
    print("=" * 66)
    print(f"episodes with post_release_hand_contacts > 0 : {(prc > 0).sum()} / {n}")
    print(f"total post-release contacts across episodes  : {prc.sum()}")
    print()
    print(f"{'ep':>3} {'postRC':>6} {'rel_t':>7} {'land_X':>7} {'land_Y':>7} {'|v_rel|':>7} {'|v_pre|':>7} hit_net")
    for i, e in enumerate(eps):
        x, y = land(e)
        rt = e.get("release_time")
        rt_s = "  n/a" if rt is None or not np.isfinite(rt) else f"{rt:.4f}"
        print(f"{i:>3} {int(e.get('post_release_hand_contacts', 0)):>6} "
              f"{rt_s:>7} {x:>7.4f} {y:>7.4f} "
              f"{rel_speed(e):>7.4f} {pre_speed(e):>7.4f}  {int(e.get('net_contact', False))}")
    clean = [i for i in range(n) if prc[i] == 0]
    touch = [i for i in range(n) if prc[i] > 0]
    print("\nLanding split by re-contact:")
    for lbl, idx in [("clean (0 re-contact)", clean), ("re-contact (>0)", touch)]:
        lx = np.array([land(eps[i])[0] for i in idx], float)
        lx = lx[np.isfinite(lx)]
        ly = np.array([land(eps[i])[1] for i in idx], float)
        ly = ly[np.isfinite(ly)]
        if len(lx) == 0:
            print(f"  {lbl:<22} n={len(idx)}  (no landed samples)")
        else:
            print(f"  {lbl:<22} n={len(idx)}  X mean={lx.mean():.3f} std={lx.std():.3f} | "
                  f"Y mean={ly.mean():.3f} std={ly.std():.3f}")
    print("\nGATE:")
    if (prc > 0).sum():
        print("  NONZERO -> hand re-touches ball after release (hand impulse).")
    else:
        print("  ZERO -> ball separates cleanly; scatter NOT from hand re-contact.")
    print_chain(eps, "A/natural")


def run_ab(episodes, num_envs):
    print("=" * 70)
    print(f"A/B/C release-velocity attribution  ({episodes} eps/arm, zero perturb)")
    print("=" * 70)
    print("All arms keep the full grasp->open->contact-loss release; only the")
    print("already-freed ball velocity is edited AFTER release confirmation.")

    A = run_arm(episodes, num_envs, mode="none")
    sA = summarize(A)
    mean_speed = sA["release_speed_mean"]
    mean_vec = sA["release_mean_vec"]
    print(f"\nA mean release speed = {mean_speed:.4f} m/s")
    print(f"A mean release vector = [{mean_vec[0]:.4f} {mean_vec[1]:.4f} {mean_vec[2]:.4f}] m/s")

    B = run_arm(episodes, num_envs, mode="normalize_speed", override_speed=mean_speed)
    sB = summarize(B)
    C = run_arm(episodes, num_envs, mode="set_mean_velocity", override_mean=mean_vec)
    sC = summarize(C)

    cols = [
        ("release_speed_std", "relV_std(m/s)", 4),
        ("land_x_std",        "X_std(m)",       4),
        ("land_x_mean",       "X_mean(m)",      4),
        ("land_y_mean",       "Y_mean(m)",      4),
        ("hit15",             "Hit@15",         3),
        ("mean_err",          "mean_err(m)",    4),
        ("net",               "net%",           3),
        ("n_land",            "n_land",         0),
    ]
    print(f"\n{'metric':<18}{'A natural':>12}{'B |v| fixed':>13}{'C mean-vec':>12}")
    print("-" * 55)
    for key, label, nd in cols:
        def cell(s, w):
            v = s[key]
            if v != v:
                return f"{'-':>{w}}"
            if nd == 0:
                return f"{int(v):>{w}}"
            return f"{v:>{w}.{nd}f}"
        print(f"{label:<18}{cell(sA,12)}{cell(sB,13)}{cell(sC,12)}")

    print("\nInterpretation:")
    print(f"  X_std: A={sA['land_x_std']:.3f} -> B={sB['land_x_std']:.3f} -> C={sC['land_x_std']:.3f}")
    dx_b = sA['land_x_std'] - sB['land_x_std']
    dx_c = sA['land_x_std'] - sC['land_x_std']
    if dx_c > dx_b + 0.02:
        print("  C collapses further than B -> release velocity DIRECTION also matters, not only magnitude.")
    elif dx_b > 0.05:
        print("  B already collapses ~as much as C -> release speed MAGNITUDE is the dominant driver.")
    else:
        print("  Neither B nor C helps -> landing X variance is NOT from release velocity (look at strike).")
    if sB['release_speed_std'] > 1e-3 or sC['release_speed_std'] > 1e-3:
        print("  WARNING: override did not zero release_speed std as expected -> check wiring.")
    else:
        print("  Override wiring OK: B/C release_speed std ~0.")


def _print_sweep_row(header, param_fmt, values, run_kwargs_fn, episodes, num_envs):
    print(f"\n{header}")
    print(f"{'param':>6}{'relV_mean':>10}{'relV_std':>9}{'X_std':>8}{'X_mean':>8}"
          f"{'Y_mean':>8}{'mean_err':>9}{'net%':>7}{'n_land':>7}")
    print("-" * 74)
    best = None
    for v in values:
        eps = run_arm(episodes, num_envs, mode="none", **run_kwargs_fn(v))
        s = summarize(eps)
        print(f"{param_fmt(v):>6}{s['release_speed_mean']:>10.4f}{s['release_speed_std']:>9.4f}"
              f"{s['land_x_std']:>8.4f}{s['land_x_mean']:>8.4f}{s['land_y_mean']:>8.4f}"
              f"{s['mean_err']:>9.4f}{100*s['net']:>7.1f}{s['n_land']:>7d}")


def run_rate_sweep(rates, episodes, num_envs):
    print("=" * 74)
    print(f"Finger-opening RATE sweep  ({episodes} eps/row, zero perturb, override OFF)")
    print("=" * 74)
    _print_sweep_row(
        "finger_open_rate: <1 stretches opening in real time (gentler unclamp).",
        lambda r: f"{r:.2f}", rates,
        lambda r: {"finger_rate": r}, episodes, num_envs)


def run_ema_sweep(alphas, episodes, num_envs):
    print("=" * 74)
    print(f"Finger-command EMA LOW-PASS sweep  ({episodes} eps/row, zero perturb, override OFF)")
    print("=" * 74)
    _print_sweep_row(
        "finger_cmd_ema_alpha (per 4kHz substep): <1 smooths finger motion, damps flick.",
        lambda a: f"{a:.3g}", alphas,
        lambda a: {"finger_ema": a}, episodes, num_envs)


def run_ff_sweep(gains, episodes, num_envs):
    print("=" * 82)
    print(f"Release-speed FEEDFORWARD gain sweep  ({episodes} eps/row, zero perturb, real release)")
    print("=" * 82)
    print("Ball speed is never edited; the strike phase shifts by gain*(|v_rel|-0.29).")
    print(f"{'gain':>6}{'X_std':>8}{'X_mean':>8}{'mean_err':>9}{'Hit@15':>7}"
          f"{'net%':>7}{'n_land':>7}  {'corr(lX,relV)':>14}")
    print("-" * 82)
    rows = []
    for g in gains:
        eps = run_arm(episodes, num_envs, mode="none", ff_gain=g)
        s = summarize(eps)
        r, _ = corr(eps, rel_speed)
        rows.append((g, s["land_x_std"], s["n_land"], s["hit15"], s["net"]))
        print(f"{g:>6.2f}{s['land_x_std']:>8.4f}{s['land_x_mean']:>8.4f}{s['mean_err']:>9.4f}"
              f"{s['hit15']:>7.2f}{100*s['net']:>7.1f}{s['n_land']:>7d}  {r:>14.3f}")
    # Gate on legality before trusting X_std: require most episodes to land and
    # low net contact, then pick the legal row with the smallest X_std.
    legal = [row for row in rows
             if row[2] >= 0.8 * episodes and row[4] <= 0.10 and row[1] == row[1]]
    if legal:
        bg, bs, bn, bh, bn_ = min(legal, key=lambda t: t[1])
        print(f"\nBest LEGAL gain={bg:.2f} -> X_std={bs:.4f} Hit@15={bh:.2f} "
              f"net={100*bn_:.1f}% n_land={bn} (>=0.8*{episodes} land, <=10% net)")
    else:
        print(f"\nNo gain satisfies the legality gate (n_land>=0.8*N and net<=10%): "
              f"timing feedforward has NO legality-preserving operating point here.")


def run_swing_ff_sweep(specs, episodes, num_envs):
    """specs: list of (gain, nominal, ff_gain).  nominal/ff_gain=None use cfg defaults."""
    print("=" * 120)
    print(f"SWING-SPEED (gain) feedforward sweep  ({episodes} eps/row, zero perturb, real release)")
    print("=" * 120)
    print("Ball speed never edited; contact TIME and POSE unchanged; the pre->hit")
    print("window is stretched to span=t_hit*tau while still ENDING at t_hit, so")
    print("racket-head speed at contact scales as 1/tau with")
    print("tau = 1 + gain*(|v_rel|-nominal), clamped [0.3, 3.0].")
    print("corr(land_X, relV)=-0.88 => fast toss lands SHORT.  NEGATIVE gain is the")
    print("two-sided compensation: fast toss -> tau<1 (faster swing), slow toss ->")
    print("tau>1 (slower swing).  nominal controls the mean tau (operating point).")
    print(f"{'gain':>6}{'nom':>6}{'ff':>6}{'relV_std':>9}{'X_std':>8}{'X_mean':>8}{'mean_err':>9}"
          f"{'P90':>7}{'Hit@15':>7}{'Hit@20':>7}{'net%':>7}{'n_land':>7}  {'corr(lX,relV)':>14}")
    print("-" * 120)
    rows = []
    for spec in specs:
        g, nom = spec[0], spec[1]
        ff = spec[2] if len(spec) > 2 else None
        eps = run_arm(episodes, num_envs, mode="none", swing_gain=g,
                      swing_nominal=nom, ff_gain=(0.0 if ff is None else ff))
        s = summarize(eps)
        r, _ = corr(eps, rel_speed)
        nom_s = "  def" if nom is None else f"{nom:.3f}"
        ff_s = "  def" if ff is None else f"{ff:.3f}"
        rows.append((g, nom, ff, s["land_x_std"], s["n_land"], s["hit15"], s["net"]))
        print(f"{g:>6.2f}{nom_s:>6}{ff_s:>6}{s['release_speed_std']:>9.4f}"
              f"{s['land_x_std']:>8.4f}{s['land_x_mean']:>8.4f}{s['mean_err']:>9.4f}"
              f"{s['p90_err']:>7.3f}{s['hit15']:>7.2f}{s['hit20']:>7.2f}"
              f"{100*s['net']:>7.1f}{s['n_land']:>7d}  {r:>14.3f}")
    legal = [row for row in rows
             if row[4] >= 0.8 * episodes and row[6] <= 0.10 and row[3] == row[3]]
    if legal:
        best = min(legal, key=lambda t: t[3])
        bg, bn_, bff, bs, bn, bh, bnet = best
        nom_s = "default" if bn_ is None else f"{bn_:.3f}"
        ff_s = "0" if bff is None else f"{bff:.3f}"
        print(f"\nBest LEGAL (gain={bg:.2f}, nominal={nom_s}, ff={ff_s}) -> "
              f"X_std={bs:.4f} Hit@15={bh:.2f} net={100*bnet:.1f}% n_land={bn} "
              f"(>=0.8*{episodes} land, <=10% net)")
    else:
        print("\nNo (gain, nominal, ff) triple satisfies the legality gate.")


def run_reference_sweep(paths, episodes, num_envs, swing_gain=0.0, swing_nominal=None):
    """Compare multiple reference JSONs at the same operating point."""
    print("=" * 136)
    print(f"Reference-JSON sweep  ({episodes} eps/row, zero perturb, real release, "
          f"swing_gain={swing_gain}, swing_nominal={swing_nominal})")
    print("=" * 136)
    print(f"{'ref':<34}{'X_std':>8}{'X_mean':>8}{'Y_std':>7}{'Y_mean':>8}"
          f"{'mean_err':>9}{'Hit15':>6}{'Hit20':>6}{'legal%':>7}{'net%':>6}"
          f"{'relV_mean':>10}{'relV_std':>9}{'corr(lX,relV)':>15}")
    print("-" * 136)
    rows = []
    for p in paths:
        path = pathlib.Path(p.strip())
        eps = run_arm(episodes, num_envs, mode="none", swing_gain=swing_gain,
                      swing_nominal=swing_nominal, reference_path=str(path))
        s = summarize(eps)
        r, _ = corr(eps, rel_speed)
        label = path.name[-30:] if len(path.name) > 30 else path.name
        rows.append((label, s, r))
        print(f"{label:<34}{s['land_x_std']:>8.4f}{s['land_x_mean']:>8.4f}"
              f"{s['land_y_std']:>7.4f}{s['land_y_mean']:>8.4f}"
              f"{s['mean_err']:>9.4f}{s['hit15']:>6.2f}{s['hit20']:>6.2f}"
              f"{100*s['legal_rate']:>7.1f}{100*s['net']:>6.1f}"
              f"{s['release_speed_mean']:>10.4f}{s['release_speed_std']:>9.4f}"
              f"{r:>15.3f}")
    # Screening gates only: legal>=90%, net<=10%.  System-identification runs
    # are not formal PASS/FAIL (per user's 40-ep = hypothesis rule).
    print("\nScreening (legal>=90%, net<=10%; NOT a formal gate at 40 eps):")
    for label, s, r in rows:
        lg = s['legal_rate'] >= 0.90
        nt = s['net'] <= 0.10
        print(f"  {label:<34}  Legal={lg and 'OK' or 'X'}  "
              f"Net={nt and 'OK' or 'X'}  => {'kept' if (lg and nt) else 'dropped'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--ab", action="store_true", help="run A/B/C velocity-attribution experiment")
    ap.add_argument("--sweep", type=str, default=None,
                    help="comma-separated finger_open_rate list, e.g. 1.0,0.7,0.5,0.35")
    ap.add_argument("--ema-sweep", type=str, default=None,
                    help="comma-separated finger_cmd_ema_alpha list, e.g. 1.0,0.3,0.1,0.03")
    ap.add_argument("--ff-sweep", type=str, default=None,
                    help="comma-separated release_speed_ff_gain list (s per m/s), "
                         "e.g. -0.4,-0.2,0.0,0.2,0.4")
    ap.add_argument("--swing-sweep", type=str, default=None,
                    help="comma-separated swing_speed_ff_gain list (s per m/s of |v_rel|); "
                         "optional per-item @nominal, e.g. 0.0,-1.0,-1.5,-1@0.32,-1@0.35")
    ap.add_argument("--swing-gain", type=float, default=0.0,
                    help="single swing_speed_ff_gain value; used when no sweep flag is set")
    ap.add_argument("--swing-nominal", type=float, default=None,
                    help="override release_speed_ff_nominal alongside --swing-gain")
    ap.add_argument("--ref-sweep", type=str, default=None,
                    help="comma-separated reference JSON paths to sweep at the current "
                         "swing-gain/nominal operating point")
    ap.add_argument("--reference-path", type=str, default=None,
                    help="single reference JSON override; used when no sweep flag is set")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed NumPy/Torch before environment construction; threaded MuJoCo "
                         "runs are statistically seeded but not guaranteed bitwise reproducible")
    ap.add_argument("--finger-rate", type=float, default=1.0)
    ap.add_argument("--finger-ema", type=float, default=1.0)
    args = ap.parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"Random seed: {args.seed} (threaded execution; not bitwise deterministic)")
    if args.ref_sweep is not None:
        run_reference_sweep(args.ref_sweep.split(","), args.episodes, args.num_envs,
                            swing_gain=args.swing_gain, swing_nominal=args.swing_nominal)
    elif args.swing_sweep is not None:
        specs = []
        for item in args.swing_sweep.split(","):
            item = item.strip()
            if not item:
                continue
            # parse g[@nominal][#ff_gain]; nominal/ff optional
            if "#" in item:
                item, ff_str = item.split("#", 1)
                ff_val = float(ff_str)
            else:
                ff_val = None
            if "@" in item:
                g_str, n_str = item.split("@", 1)
                spec = (float(g_str), float(n_str))
            else:
                spec = (float(item), None)
            spec = spec + (ff_val,)
            specs.append(spec)
        run_swing_ff_sweep(specs, args.episodes, args.num_envs)
    elif args.ff_sweep is not None:
        gains = [float(x) for x in args.ff_sweep.split(",") if x.strip()]
        run_ff_sweep(gains, args.episodes, args.num_envs)
    elif args.ema_sweep is not None:
        alphas = [float(x) for x in args.ema_sweep.split(",") if x.strip()]
        run_ema_sweep(alphas, args.episodes, args.num_envs)
    elif args.sweep is not None:
        rates = [float(x) for x in args.sweep.split(",") if x.strip()]
        run_rate_sweep(rates, args.episodes, args.num_envs)
    elif args.ab:
        run_ab(args.episodes, num_envs=args.num_envs)
    else:
        run_default(args.episodes, args.num_envs, finger_rate=args.finger_rate,
                    swing_gain=args.swing_gain, swing_nominal=args.swing_nominal,
                    reference_path=args.reference_path)


if __name__ == "__main__":
    main()
