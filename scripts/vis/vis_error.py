"""Visualize canonical strike-time error CSVs as forehand/backhand contour maps."""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


CSV_HEADER = (
    "target_y_local",
    "target_z",
    "racket_pos_error_m",
    "racket_vel_error_mps",
    "racket_orientation_error_deg",
    "swing_type",
)
FIXED_POS_LIMITS = (0.0, 0.06)
FIXED_VEL_LIMITS = (0.0, 0.30)
FIXED_ORI_LIMITS = (0.0, 40.0)
HAND_NAMES = {0: "Forehand", 1: "Backhand"}


def _load_csv(csv_path: str) -> np.ndarray:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(csv_path, encoding="utf-8") as file:
        header = tuple(part.strip() for part in file.readline().strip().split(","))
    if header != CSV_HEADER:
        raise ValueError(
            "Unsupported CSV schema. Regenerate samples with collect_error.py; expected header: "
            + ",".join(CSV_HEADER)
        )

    try:
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    except ValueError as error:
        raise ValueError("CSV has no numeric strike-time samples to visualize.") from error
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != len(CSV_HEADER) or data.shape[0] == 0:
        raise ValueError("CSV has no numeric strike-time samples to visualize.")
    if not np.isfinite(data).all():
        raise ValueError("CSV contains non-finite values.")
    return data


def _grid_mean(x: np.ndarray, y: np.ndarray, value: np.ndarray, x_bins: int, y_bins: int):
    sum_grid, x_edges, y_edges = np.histogram2d(x, y, bins=[x_bins, y_bins], weights=value)
    count_grid, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins])
    mean_grid = np.divide(sum_grid, count_grid, out=np.full_like(sum_grid, np.nan), where=count_grid > 0)
    return mean_grid.T, x_edges, y_edges


def _finite_values(grids: list[np.ndarray]) -> np.ndarray:
    values = [grid[np.isfinite(grid)] for grid in grids if np.isfinite(grid).any()]
    if not values:
        raise ValueError("No finite grid values to plot.")
    return np.concatenate(values)


def _resolve_limits(
    grids: list[np.ndarray],
    scale_mode: str,
    fixed_limits: tuple[float, float],
    cli_limits: tuple[float | None, float | None],
    percentile: float,
) -> tuple[float, float]:
    if scale_mode == "auto":
        values = _finite_values(grids)
        vmin, vmax = float(values.min()), float(values.max())
    elif scale_mode == "percentile":
        vmin, vmax = 0.0, float(np.percentile(_finite_values(grids), percentile))
    elif scale_mode == "fixed":
        vmin, vmax = fixed_limits
    else:
        raise ValueError(f"Unsupported scale mode: {scale_mode}")

    cli_vmin, cli_vmax = cli_limits
    if cli_vmin is not None:
        vmin = cli_vmin
    if cli_vmax is not None:
        vmax = cli_vmax
    if not vmax > vmin:
        raise ValueError(f"Invalid color scale limits: vmin={vmin}, vmax={vmax}")
    return vmin, vmax


def _plot_single(
    ax,
    grid: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
):
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(x_centers, y_centers)
    ax.set_facecolor("#f2f2f2")
    contour = ax.contourf(
        xx, yy, grid, levels=np.linspace(vmin, vmax, 21), cmap=cmap, vmin=vmin, vmax=vmax, extend="max"
    )

    finite_grid = grid[np.isfinite(grid)]
    line_levels = np.linspace(vmin, vmax, 5)
    if finite_grid.size and not np.isclose(finite_grid.min(), finite_grid.max()):
        line_levels = line_levels[(line_levels > finite_grid.min()) & (line_levels < finite_grid.max())]
        if line_levels.size:
            lines = ax.contour(xx, yy, grid, levels=line_levels, colors="white", linewidths=0.7, alpha=0.85)
            ax.clabel(lines, inline=True, fontsize=7, fmt="%.3f", colors="white")
    ax.set(xlabel="target_y_local", ylabel="target_z", title=title)
    return contour


def _print_error_summary(name: str, values: np.ndarray, vmax: float) -> None:
    percentiles = np.percentile(values, [50, 90, 95, 99])
    over = int((values > vmax).sum())
    print(
        f"[INFO] {name}: mean={values.mean():.4f}, std={values.std():.4f}, "
        f"p50={percentiles[0]:.4f}, p90={percentiles[1]:.4f}, "
        f"p95={percentiles[2]:.4f}, p99={percentiles[3]:.4f}, "
        f">vmax={over}/{values.size} ({over / values.size * 100.0:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize canonical strike-time error CSVs as contour maps.")
    parser.add_argument("--csv_path", required=True, help="Path to canonical strike_samples.csv.")
    parser.add_argument("--bins_y", type=int, default=50, help="Grid bins for target_y_local.")
    parser.add_argument("--bins_z", type=int, default=50, help="Grid bins for target_z.")
    parser.add_argument("--scale_mode", default="fixed", choices=("fixed", "percentile", "auto"))
    parser.add_argument("--clip_percentile", type=float, default=99.0)
    parser.add_argument("--pos_vmin", type=float, default=None)
    parser.add_argument("--pos_vmax", type=float, default=None)
    parser.add_argument("--vel_vmin", type=float, default=None)
    parser.add_argument("--vel_vmax", type=float, default=None)
    parser.add_argument("--ori_vmin", type=float, default=None, help="Orientation scale minimum in degrees.")
    parser.add_argument("--ori_vmax", type=float, default=None, help="Orientation scale maximum in degrees.")
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    if args.bins_y <= 0 or args.bins_z <= 0:
        raise ValueError("--bins_y and --bins_z must be > 0.")
    if not 0.0 <= args.clip_percentile <= 100.0:
        raise ValueError("--clip_percentile must be in [0, 100].")

    data = _load_csv(args.csv_path)
    swing_type = data[:, 5]
    if not np.all(np.isclose(swing_type, np.round(swing_type))):
        raise ValueError("swing_type must contain integer labels 0 (forehand) or 1 (backhand).")
    swing_type = np.round(swing_type).astype(np.int64)
    if set(np.unique(swing_type)) - set(HAND_NAMES):
        raise ValueError("swing_type must contain only 0 (forehand) and 1 (backhand).")

    hand_masks = {hand: swing_type == hand for hand in HAND_NAMES}
    missing_hands = [name for hand, name in HAND_NAMES.items() if not hand_masks[hand].any()]
    if missing_hands:
        raise ValueError(f"CSV is missing samples for: {', '.join(missing_hands)}.")

    target_y, target_z = data[:, 0], data[:, 1]
    metrics = (
        ("Racket Position Error", "position error (m)", data[:, 2], "viridis", FIXED_POS_LIMITS, (args.pos_vmin, args.pos_vmax)),
        ("Racket Velocity Error", "velocity error (m/s)", data[:, 3], "magma", FIXED_VEL_LIMITS, (args.vel_vmin, args.vel_vmax)),
        ("Racket Orientation Error", "orientation error (deg)", data[:, 4], "cividis", FIXED_ORI_LIMITS, (args.ori_vmin, args.ori_vmax)),
    )

    figure, axes = plt.subplots(3, 2, figsize=(14, 15), constrained_layout=True)
    summaries = []
    for row, (title, colorbar_label, values, cmap, fixed_limits, cli_limits) in enumerate(metrics):
        grids = []
        edges = []
        for hand in HAND_NAMES:
            mask = hand_masks[hand]
            grid, y_edges, z_edges = _grid_mean(target_y[mask], target_z[mask], values[mask], args.bins_y, args.bins_z)
            grids.append(grid)
            edges.append((y_edges, z_edges))
        vmin, vmax = _resolve_limits(
            grids=grids,
            scale_mode=args.scale_mode,
            fixed_limits=fixed_limits,
            cli_limits=cli_limits,
            percentile=args.clip_percentile,
        )
        forehand_y_edges, forehand_z_edges = edges[0]
        backhand_y_edges, backhand_z_edges = edges[1]
        contour = _plot_single(
            axes[row, 0], grids[0], forehand_y_edges, forehand_z_edges, f"{title} - Forehand", cmap, vmin, vmax
        )
        _plot_single(
            axes[row, 1], grids[1], backhand_y_edges, backhand_z_edges, f"{title} - Backhand", cmap, vmin, vmax
        )
        figure.colorbar(contour, ax=list(axes[row]), label=colorbar_label)
        summaries.append((colorbar_label, values, vmin, vmax))

    save_dir = args.save_dir or os.path.dirname(args.csv_path)
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, "error_contours.png")
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    print(f"[INFO] CSV loaded: {args.csv_path}")
    print(f"[INFO] Samples: {data.shape[0]}; scale mode: {args.scale_mode}")
    for name, values, vmin, vmax in summaries:
        print(f"[INFO] {name} color scale: [{vmin:.4f}, {vmax:.4f}]")
        _print_error_summary(name, values, vmax)
    print(f"[INFO] Saved figure: {output_path}")


if __name__ == "__main__":
    main()
