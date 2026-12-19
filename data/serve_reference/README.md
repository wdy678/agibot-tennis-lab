# Serve Reference Data

Two reference archives for the A3 drop-serve target training project.

## vertical_drop/

- **Source**: `a3_vertical_drop_web.zip`
- Both original archives are preserved under the respective `source/` directories.
- **SHA256**: `ce2fdefd6896006fd62360cc29be1845c612afae4f6b2cec241f46567e9bf163`
- **Size**: 20,562,896 bytes
- **Received**: 2026-10-21
- **Purpose**: **Current main reference**. Contains 10 active finger joint 50 Hz release commands, SDK tick cross-reference, ball trajectory data at various timestep resolutions (0.25 ms nominal: lateral error ~0.713 mm at 20 cm drop — simulation result, not real-robot guarantee).
- **Key files in extracted/**:
  - `left_vertical_rad_50hz.csv` — 10 active finger joint rad commands at 50 Hz
  - `left_vertical_ticks_50hz.csv` — SDK tick cross-reference
  - `results_summary.json`, `comparison.json` — event timing and metrics
  - `vertical_finer_ball.csv` — 0.25 ms nominal ball trajectory
  - `serve.py`, `app.js`, `index.html` — web replay (not used in training pipeline)
  - `replay.json` — large replay buffer (offline extraction only)

## upward_strike_135cm/

- **Source**: `A3_135cm_upward_open_rise_aim_1_20261031.zip`
- **Origin**: same directory
- **SHA256**: `968b2a56cd06612718ee4f424f6e72e0549471620de173793d3ee3873c8c44c8`
- **Size**: 9,595,966 bytes
- **Received**: 2026-11-02
- **Purpose**: **Archive only**. Contains 135 cm upward toss trajectory, 14 arm joints, 1 kHz control data, OmniHand left 10-joint commands. May be used later for upward toss serve or arm trajectory reference. NOT executed in current drop-serve plan.

## Constraints

- Source ZIPs are read-only references.
- Scripts inside the archives are NOT executed as part of the training pipeline.
- `replay.json` (50 MB) is never loaded into training loops; extract fields offline.
