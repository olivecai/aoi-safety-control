'''
NOTE this is literally a gpt generated script to just plot my data


Plot saved runs with plot_selected_trajectory.

Usage (from the project root):
    python3 src/plot_data.py                              # latest run in data/
    python3 src/plot_data.py data/<timestamp>             # one run
    python3 src/plot_data.py data/<run_a> data/<run_b>    # overlay several runs
'''

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from main_clf import DATA_DIR, plot_selected_trajectory


def latest_run(data_dir=DATA_DIR):
    # timestamped folder names sort chronologically; skip runs with nothing saved
    runs = sorted(p for p in data_dir.glob("*") if p.is_dir() and any(p.glob("*.npz")))
    if not runs:
        sys.exit(f"no saved runs found in {data_dir.resolve()}")
    return runs[-1]


def load_runs(run_dirs):
    Ys_mean, Ys_var, Ys_names = [], [], []
    h_seq = None
    for run_dir in run_dirs:
        files = sorted(run_dir.glob("*.npz"))
        if not files:
            sys.exit(f"no .npz files in {run_dir}")
        for path in files:
            with np.load(path) as d:
                name = json.loads(str(d["meta"]))["name"]
                if len(run_dirs) > 1:
                    name = f"{run_dir.name}: {name}"  # legend names must be unique
                Ys_mean.append(d["Y_mean"])
                Ys_var.append(d["Y_var"])
                Ys_names.append(name)

                if h_seq is None:
                    h_seq = d["h_seq"]
                elif not np.array_equal(h_seq, d["h_seq"]):
                    print(f"warning: {path} used a different reference; only the first one is drawn")
    return Ys_mean, Ys_var, Ys_names, h_seq

def plot_rmse_trajectory_for_tracking_error(run_dirs=None, show=True):
    """Plot per-time-step RMSE between each run and the human reference.

    RMSE is computed over all saved seeds and the two position coordinates:
        sqrt(mean((Y - h_seq)^2))
    """
    if run_dirs is None:
        run_dirs = [latest_run()]

    rmse_lines = []
    reference = None

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        for path in sorted(run_dir.glob("*.npz")):
            with np.load(path) as data:
                name = json.loads(str(data["meta"]))["name"]
                Y = np.asarray(data["Y"])
                h_seq = np.asarray(data["h_seq"])

                if Y.ndim != 3 or Y.shape[1] != 2:
                    print(f"warning: skipping {path}; Y has unexpected shape {Y.shape}")
                    continue

                if Y.shape[-1] != h_seq.shape[-1]:
                    print(f"warning: skipping {path}; trajectory length differs from h_seq")
                    continue

                # Euclidean-position RMSE across seeds and x/y coordinates.
                error = Y - h_seq[np.newaxis, :, :]
                rmse = np.sqrt(np.mean(error * error, axis=(0, 1)))

                if len(run_dirs) > 1:
                    name = f"{run_dir.name}: {name}"

                rmse_lines.append((name, rmse))
                if reference is None:
                    reference = h_seq

    if not rmse_lines:
        print("no valid trajectories found")
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, rmse in rmse_lines:
        ax.plot(np.arange(rmse.size), rmse, linewidth=1.5, label=name)

    ax.set_xlabel("Time step")
    ax.set_ylabel("RMSE from human reference")
    ax.set_title("Tracking-error RMSE trajectory")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax

def plot_trajectory_comparison(run_dirs=None, show=True,
                               safe_radius=None, safe_center=None):
    """Compare trajectories and rebound dynamics from separate run directories."""
    if run_dirs is None:
        run_dirs = [latest_run()]

    curves = []
    h_seq = None

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        for path in sorted(run_dir.glob("*.npz")):
            with np.load(path) as data:
                meta = json.loads(str(data["meta"]))
                name = meta["name"]
                if len(run_dirs) > 1:
                    name = f"{run_dir.name}: {name}"

                Y_mean = np.asarray(data["Y_mean"])
                h = np.asarray(data["h_seq"])

                if Y_mean.ndim != 2 or Y_mean.shape[0] != 2:
                    print(f"warning: skipping {path}; Y_mean has unexpected shape {Y_mean.shape}")
                    continue

                if h_seq is None:
                    h_seq = h
                elif not np.array_equal(h_seq, h):
                    print(f"warning: {path} uses a different reference; it is still included")

                curves.append((name, Y_mean, h, meta))

    if not curves:
        print("no valid trajectories found")
        return None

    if safe_radius is None:
        safe_radius = float(curves[0][3].get("safe_radius", 4.0))
    if safe_center is None:
        safe_center = float(curves[0][3].get("safe_center", 0.0))

    fig, (ax_xy, ax_clearance, ax_velocity) = plt.subplots(
        3, 1, figsize=(11, 11),
        gridspec_kw={"height_ratios": [3.0, 1.2, 1.2]})

    theta = np.linspace(0, 2 * np.pi, 400)
    ax_xy.plot(safe_center + safe_radius * np.cos(theta),
               safe_center + safe_radius * np.sin(theta),
               color="tab:green", linewidth=1.5, label="safe set")

    first_h = curves[0][2]
    ax_xy.plot(first_h[0], first_h[1], "k--", linewidth=1.5,
               alpha=0.7, label="desired reference")

    metrics = []
    for name, Y_mean, h, meta in curves:
        position = Y_mean.T - np.asarray([safe_center, safe_center])
        radial_distance = np.linalg.norm(position, axis=1)
        clearance = radial_distance - safe_radius

        velocity = np.vstack((np.zeros((1, 2)), np.diff(Y_mean.T, axis=0)))
        direction = position / np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-12)
        radial_velocity = np.sum(velocity * direction, axis=1)

        crossing_candidates = np.flatnonzero(clearance >= 0)
        crossing = int(crossing_candidates[0]) if crossing_candidates.size else None
        rebound = None
        if crossing is not None:
            inward = np.flatnonzero(radial_velocity[crossing:] < 0)
            if inward.size:
                rebound = crossing + int(inward[0])

        line, = ax_xy.plot(Y_mean[0], Y_mean[1], linewidth=1.8, label=name)
        color = line.get_color()
        ax_clearance.plot(clearance, linewidth=1.8, color=color, label=name)
        ax_velocity.plot(radial_velocity, linewidth=1.8, color=color, label=name)

        metrics.append({
            "name": name,
            "crossing_step": crossing,
            "rebound_step": rebound,
            "max_outside_penetration": float(np.max(clearance)),
        })

    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("x")
    ax_xy.set_ylabel("y")
    ax_xy.grid(alpha=0.25)

    ax_clearance.axhline(0.0, color="tab:green", linestyle="--", linewidth=1.2)
    ax_clearance.set_ylabel("radial clearance")
    ax_clearance.grid(alpha=0.25)

    ax_velocity.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax_velocity.set_xlabel("time step")
    ax_velocity.set_ylabel("radial velocity")
    ax_velocity.grid(alpha=0.25)

    for ax in (ax_xy, ax_clearance, ax_velocity):
        ax.legend(loc="best", fontsize="small")

    fig.tight_layout()

    if show:
        plt.show()

    print("trajectory comparison metrics:")
    for item in metrics:
        print(item)

    return fig, (ax_xy, ax_clearance, ax_velocity), metrics


def main():
    run_dirs = [Path(p) for p in sys.argv[1:]] or [latest_run()] 
    print("plotting:", ", ".join(str(p) for p in run_dirs))
    Ys_mean, Ys_var, Ys_names, h_seq = load_runs(run_dirs)
    plot_rmse_trajectory_for_tracking_error(run_dirs, show=True)
    plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq)
    plot_trajectory_comparison(run_dirs, show=True)


if __name__ == "__main__":
    main()