"""Real-time replay of a recorded pickup episode (contract §11).

The primary replay is the recorded control-step stream played back at the
50 Hz control rate; ball height above the table, ball/table contact, support
contacts and the teacher phase are printed every step.  Video rendering is
explicitly auxiliary in the contract, so no renderer is required.

Usage:
    python -m agibot_tennis_lab.mujoco_envs.pickup.replay \
        --episodes artifacts/left_hand_pickup/<run>/episodes.json \
        --episode-id smoke-05
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from ..tasks import left_hand_pickup_cfg as cfg


def _fmt_vec(v):
    return "[" + ", ".join("%.4f" % float(x) for x in v) + "]"


def format_step(record, i):
    phase = str(record["phase"][i])
    height_mm = (float(record["ball_bottom_z"][i]) - cfg.TABLE_TOP_Z) * 1000.0
    support = bool(record["thumb_support"][i]) and bool(
        record["opposing_support"][i])
    return (
        "t=%6.2fs phase=%-8s ball_h=%+7.1fmm ball_table=%-5s "
        "thumb=%-5s opposing=%-5s support=%-5s ball_in_palm=%s"
        % (
            float(record["time_s"][i]), phase, height_mm,
            str(bool(record["ball_table_contact"][i])),
            str(bool(record["thumb_support"][i])),
            str(bool(record["opposing_support"][i])),
            str(support),
            _fmt_vec(record["ball_in_palm"][i]),
        )
    )


def play_episode(episode, pace=True, out=None, speed=1.0):
    """Play one recorded episode; returns the number of steps played."""
    record = episode["record"]
    n = len(record["time_s"])
    out = out or sys.stdout
    dt = float(cfg.CONTROL_DT)
    for i in range(n):
        out.write(format_step(record, i) + "\n")
        out.flush()
        if pace and i + 1 < n:
            time.sleep(dt / max(float(speed), 1e-9))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", required=True,
                    help="path to episodes.json")
    ap.add_argument("--episode-id", required=True)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed factor (1.0 = real time)")
    ap.add_argument("--no-sleep", action="store_true",
                    help="print as fast as possible")
    args = ap.parse_args(argv)
    with open(args.episodes, encoding="utf-8") as f:
        payload = json.load(f)
    episode = next((e for e in payload["episodes"]
                    if e["episode_id"] == args.episode_id), None)
    if episode is None:
        ap.error("episode not found: %s" % args.episode_id)
    n = play_episode(episode, pace=not args.no_sleep, speed=args.speed)
    print("played %d steps" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
