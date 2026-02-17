#!/usr/bin/env python3
"""
Benchmark Visualiser
====================
Reads CSVs produced by run_benchmark.py and generates publication-quality plots.

Outputs (all in output/plots/)
  per_track/          CTE time-series, XY trajectory, heading error per track

Usage
-----
  python -m src.benchmark.plot_results [--results output]
"""

from __future__ import annotations

import os
import csv
import math
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Colour / style config
# ---------------------------------------------------------------------------

CTRL_COLORS = {
    "Pure Pursuit": "#E74C3C",
    "Stanley": "#3498DB",
    "LQR": "#2ECC71",
    "MPC": "#F39C12",
}
CTRL_MARKERS = {
    "Pure Pursuit": "o",
    "Stanley": "s",
    "LQR": "^",
    "MPC": "D",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8F9FA",
        "axes.grid": True,
        "grid.alpha": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    }
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_telemetry(results_dir: Path) -> dict[str, dict[str, list[dict]]]:
    """Returns {track_name: {controller_name: [row, ...]}}"""
    data: dict = {}
    for track_dir in sorted(results_dir.iterdir()):
        if not track_dir.is_dir() or track_dir.name == "plots":
            continue
        track_name = track_dir.name
        data[track_name] = {}
        for csv_file in sorted(track_dir.glob("*.csv")):
            # Convert filename back to display name
            ctrl_name = csv_file.stem.replace("_", " ").title()
            # Fix specific capitalisation
            ctrl_name = ctrl_name.replace("Lqr", "LQR").replace("Mpc", "MPC")
            with open(csv_file) as f:
                rows = list(csv.DictReader(f))
            # Cast numerics
            for row in rows:
                for k, v in row.items():
                    try:
                        row[k] = float(v)
                    except ValueError:
                        pass
            data[track_name][ctrl_name] = rows
    return data


def load_summary(results_dir: Path) -> list[dict]:
    path = results_dir / "summary.csv"
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


# ---------------------------------------------------------------------------
# Per-track plots
# ---------------------------------------------------------------------------

FIG_W, FIG_H = 10, 5  # standard size for all non-radar plots


def plot_cte_timeseries(track_name: str, ctrl_data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for ctrl_name, rows in ctrl_data.items():
        if not rows:
            continue
        ts = [r["t"] for r in rows]
        cte = [r["cte"] for r in rows]
        ax.plot(
            ts,
            cte,
            label=ctrl_name,
            color=CTRL_COLORS.get(ctrl_name, "grey"),
            linewidth=1.4,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (m)")
    ax.set_title(f"{track_name.replace('_', ' ').title()} - CTE vs Time")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / f"{track_name}_cte_timeseries.png")
    plt.close(fig)


def plot_cte_histogram(track_name: str, ctrl_data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for ctrl_name, rows in ctrl_data.items():
        if not rows:
            continue
        cte = [abs(r["cte"]) for r in rows]
        ax.hist(
            cte,
            bins=60,
            alpha=0.55,
            label=ctrl_name,
            color=CTRL_COLORS.get(ctrl_name, "grey"),
            density=True,
        )

    ax.set_xlabel("|CTE| (m)")
    ax.set_ylabel("Density")
    ax.set_title(f"{track_name.replace('_', ' ').title()} - |CTE| Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{track_name}_cte_histogram.png")
    plt.close(fig)


def plot_trajectory(
    track_name: str, ctrl_data: dict, waypoints_xy: np.ndarray | None, out_dir: Path
):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    if waypoints_xy is not None:
        ax.plot(
            waypoints_xy[:, 0],
            waypoints_xy[:, 1],
            "k--",
            linewidth=1.2,
            alpha=0.4,
            label="Reference",
            zorder=1,
        )

    for ctrl_name, rows in ctrl_data.items():
        if not rows:
            continue
        xs = [r["x"] for r in rows]
        ys = [r["y"] for r in rows]
        ax.plot(
            xs,
            ys,
            label=ctrl_name,
            color=CTRL_COLORS.get(ctrl_name, "grey"),
            linewidth=1.4,
            alpha=0.85,
        )
        ax.plot(
            xs[0],
            ys[0],
            "o",
            color=CTRL_COLORS.get(ctrl_name, "grey"),
            markersize=6,
            zorder=5,
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.set_title(f"{track_name.replace('_', ' ').title()} - XY Trajectory")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / f"{track_name}_trajectory.png")
    plt.close(fig)


def plot_heading_error(track_name: str, ctrl_data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for ctrl_name, rows in ctrl_data.items():
        if not rows:
            continue
        ts = [r["t"] for r in rows]
        head = [r["head_err_deg"] for r in rows]
        ax.plot(
            ts,
            head,
            label=ctrl_name,
            color=CTRL_COLORS.get(ctrl_name, "grey"),
            linewidth=1.2,
            alpha=0.9,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Heading Error (°)")
    ax.set_title(f"{track_name.replace('_', ' ').title()} - Heading Error vs Time")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / f"{track_name}_heading_error.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary / cross-track plots
# ---------------------------------------------------------------------------


def plot_bar_metric(
    summary: list[dict],
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
    lower_is_better: bool = True,
):
    tracks = sorted({r["track"] for r in summary})
    controllers = list(CTRL_COLORS.keys())

    x = np.arange(len(tracks))
    width = 0.18
    offsets = np.linspace(
        -(len(controllers) - 1) * width / 2,
        (len(controllers) - 1) * width / 2,
        len(controllers),
    )

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for ctrl_name, offset in zip(controllers, offsets):
        vals = []
        for tr in tracks:
            row = next(
                (
                    r
                    for r in summary
                    if r["track"] == tr and r["controller"] == ctrl_name
                ),
                None,
            )
            vals.append(row[metric] if row and metric in row else 0.0)
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=ctrl_name,
            color=CTRL_COLORS[ctrl_name],
            alpha=0.85,
            edgecolor="white",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", "\n") for t in tracks], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")
    if lower_is_better:
        ax.set_title(title + "  (lower = better)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_heatmap(summary: list[dict], metric: str, title: str, out_path: Path):
    tracks = sorted({r["track"] for r in summary})
    controllers = list(CTRL_COLORS.keys())

    mat = np.zeros((len(controllers), len(tracks)))
    for i, ctrl in enumerate(controllers):
        for j, tr in enumerate(tracks):
            row = next(
                (r for r in summary if r["track"] == tr and r["controller"] == ctrl),
                None,
            )
            mat[i, j] = row[metric] if row and metric in row else float("nan")

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(tracks)))
    ax.set_xticklabels([t.replace("_", "\n") for t in tracks], fontsize=9)
    ax.set_yticks(range(len(controllers)))
    ax.set_yticklabels(controllers)
    ax.set_title(title)

    for i in range(len(controllers)):
        for j in range(len(tracks)):
            if not math.isnan(mat[i, j]):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )

    plt.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_radar(summary: list[dict], track_name: str, out_path: Path):
    """Spider/radar chart of normalised metrics for one track."""
    metrics_cfg = [
        ("rmse_cte_m", "RMSE CTE", True),
        ("max_abs_cte_m", "Max |CTE|", True),
        ("mean_abs_head_deg", "Mean Head Err", True),
        ("steer_activity_deg", "Steer Activity", True),
        ("completion_pct", "Completion %", False),  # higher=better
    ]
    labels = [m[1] for m in metrics_cfg]
    lower_better = [m[2] for m in metrics_cfg]
    n = len(labels)

    track_rows = [r for r in summary if r["track"] == track_name]
    controllers = list(CTRL_COLORS.keys())

    # Normalise each metric to [0, 1] across controllers (0=worst, 1=best)
    def normalise(vals, lb):
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return [0.5] * len(vals)
        normed = [(v - lo) / (hi - lo) for v in vals]
        if lb:  # lower is better -> invert
            normed = [1.0 - v for v in normed]
        return normed

    all_scores: dict[str, list[float]] = {c: [] for c in controllers}
    for mkey, _, lb in metrics_cfg:
        raw = []
        for ctrl in controllers:
            row = next((r for r in track_rows if r["controller"] == ctrl), None)
            raw.append(row[mkey] if row and mkey in row else 0.0)
        normed = normalise(raw, lb)
        for ctrl, val in zip(controllers, normed):
            all_scores[ctrl].append(val)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    for ctrl_name in controllers:
        vals = all_scores[ctrl_name] + all_scores[ctrl_name][:1]
        ax.plot(
            angles, vals, color=CTRL_COLORS[ctrl_name], linewidth=2, label=ctrl_name
        )
        ax.fill(angles, vals, color=CTRL_COLORS[ctrl_name], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels([])
    ax.set_title(
        f"Radar - {track_name.replace('_', ' ').title()}\n(outer = better)", pad=20
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_overall_ranking(summary: list[dict], out_path: Path):
    """Aggregate score (mean normalised rank) across all tracks."""
    metrics = ["rmse_cte_m", "max_abs_cte_m", "mean_abs_head_deg", "steer_activity_deg"]
    controllers = list(CTRL_COLORS.keys())
    tracks = sorted({r["track"] for r in summary})

    # For each metric × track, rank controllers (1=best)
    rank_sum = {c: 0.0 for c in controllers}
    count = 0
    for tr in tracks:
        for mkey in metrics:
            vals = {}
            for ctrl in controllers:
                row = next(
                    (
                        r
                        for r in summary
                        if r["track"] == tr and r["controller"] == ctrl
                    ),
                    None,
                )
                if row and mkey in row:
                    vals[ctrl] = row[mkey]
            if not vals:
                continue
            sorted_ctrls = sorted(vals, key=vals.get)  # ascending = lower is better
            for rank, ctrl in enumerate(sorted_ctrls, 1):
                rank_sum[ctrl] += rank
            count += 1

    if count == 0:
        return
    avg_rank = {c: rank_sum[c] / count for c in controllers}

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    sorted_ctrls = sorted(avg_rank, key=avg_rank.get)
    vals = [avg_rank[c] for c in sorted_ctrls]
    colors = [CTRL_COLORS[c] for c in sorted_ctrls]
    bars = ax.barh(sorted_ctrls, vals, color=colors, alpha=0.88, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(
            v + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}",
            va="center",
            fontsize=10,
        )
    ax.set_xlabel("Average Rank (1 = best)")
    ax.set_title("Overall Controller Ranking  (lower = better)")
    ax.set_xlim(0, len(controllers) + 0.5)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default=os.path.normpath(
            os.path.join(os.path.dirname(__file__), "../../output")
        ),
    )
    args = parser.parse_args()

    results_dir = Path(args.results)
    plots_dir = results_dir / "plots"

    per_track_dir = plots_dir / "per_track"
    summary_dir = plots_dir / "summary"
    per_track_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    telemetry = load_telemetry(results_dir)
    summary = load_summary(results_dir)

    if not telemetry:
        print("[Error] No telemetry CSVs found. Run run_benchmark.py first.")
        return

    print(f"[Plot] Loaded {len(telemetry)} tracks, {len(summary)} summary rows")

    # Per-track plots
    for track_name, ctrl_data in telemetry.items():
        print(f"  Plotting track: {track_name}")
        plot_cte_timeseries(track_name, ctrl_data, per_track_dir)
        plot_cte_histogram(track_name, ctrl_data, per_track_dir)
        plot_trajectory(track_name, ctrl_data, None, per_track_dir)
        plot_heading_error(track_name, ctrl_data, per_track_dir)

    # Summary / cross-track plots
    if summary:
        print("  Plotting summary charts")

        plot_bar_metric(
            summary,
            "rmse_cte_m",
            "RMSE CTE (m)",
            "RMSE of Cross-Track Error by Track",
            summary_dir / "bar_rmse_cte.png",
        )

        plot_bar_metric(
            summary,
            "max_abs_cte_m",
            "Max |CTE| (m)",
            "Maximum |CTE| by Track",
            summary_dir / "bar_max_cte.png",
        )

        plot_bar_metric(
            summary,
            "mean_abs_head_deg",
            "Mean |Heading Error| (°)",
            "Mean Heading Error by Track",
            summary_dir / "bar_heading_error.png",
        )

        plot_bar_metric(
            summary,
            "steer_activity_deg",
            "Σ|Δδ| (°)",
            "Steering Activity (smoothness) by Track",
            summary_dir / "bar_steer_activity.png",
        )

        plot_bar_metric(
            summary,
            "completion_pct",
            "Completion (%)",
            "Track Completion by Controller",
            summary_dir / "bar_completion.png",
            lower_is_better=False,
        )

        plot_heatmap(
            summary,
            "rmse_cte_m",
            "Heatmap - RMSE CTE (m)",
            summary_dir / "heatmap_rmse_cte.png",
        )

        plot_heatmap(
            summary,
            "max_abs_cte_m",
            "Heatmap - Max |CTE| (m)",
            summary_dir / "heatmap_max_cte.png",
        )

        for track_name in sorted({r["track"] for r in summary}):
            plot_radar(summary, track_name, summary_dir / f"radar_{track_name}.png")

        plot_overall_ranking(summary, summary_dir / "overall_ranking.png")

    print(f"\n[Done]  Plots -> {plots_dir}\n")


if __name__ == "__main__":
    main()
