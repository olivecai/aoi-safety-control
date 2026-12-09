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

                Y = np.asarray(data["Y"])
                Y_mean = np.asarray(data["Y_mean"])
                Y_var = np.asarray(data["Y_var"])
                h = np.asarray(data["h_seq"])

                if Y_mean.ndim != 2 or Y_mean.shape[0] != 2:
                    print(f"warning: skipping {path}; Y_mean has unexpected shape {Y_mean.shape}")
                    continue

                if h_seq is None:
                    h_seq = h
                elif not np.array_equal(h_seq, h):
                    print(f"warning: {path} uses a different reference; it is still included")

                sigma_union = None
                sigma_keys = [key for key in data.files if key.endswith("__sigma_f")]
                if sigma_keys:
                    sigma_union = np.zeros(h.shape[-1], dtype=bool)
                    for key in sigma_keys:
                        sigma = np.asarray(data[key]).reshape(-1)
                        n = min(sigma_union.size, sigma.size)
                        sigma_union[:n] |= sigma[:n] == 0

                outage_enabled = bool(meta.get("force_forward_outage", meta.get("FORCE_FORWARD_OUTAGE", False)))
                sigma_union = None
                if outage_enabled:
                    sigma_union = np.zeros(Y_mean.shape[-1], dtype=bool)
                    start = int(meta.get("outage_start", meta.get("FORWARD_OUTAGE_START", 0)))
                    end = int(meta.get("outage_end", meta.get("FORWARD_OUTAGE_END", 0)))
                    sigma_union[start:min(end, sigma_union.size)] = True

                curves.append((name, Y, Y_mean, Y_var, h, meta, sigma_union))

    if not curves:
        print("no valid trajectories found")
        return None

    if safe_radius is None:
        safe_radius = float(curves[0][5].get("safe_radius", 4.0))
    if safe_center is None:
        safe_center = float(curves[0][5].get("safe_center", 0.0))

    fig, (ax_clearance, ax_velocity) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0]})

    ax_clearance.set_title("Safe-set radial clearance")
    ax_velocity.set_title("Plant radial velocity")

    loss_intervals = None
    metrics = []

    for name, Y, Y_mean, Y_var, h, meta, sigma_union in curves:
        position = Y_mean.T - np.asarray([safe_center, safe_center])
        radial_distance = np.linalg.norm(position, axis=1)
        clearance = radial_distance - safe_radius

        velocity = np.vstack((np.zeros((1, 2)), np.diff(Y_mean.T, axis=0)))
        direction = position / np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-12)
        radial_velocity = np.sum(velocity * direction, axis=1)
        if meta["clf_mode"] == "tracking":
            controller = " with Tracking CLF" 
        elif meta["clf_mode"] == "velocity":
            controller = " with Velocity CLF"
        else:
            controller = " without CLF"
        # label = f"AoI-aware - {controller}" if meta["aoi_aware"] else f"Naive - {controller}"
        label = "AoI-aware" if meta["aoi_aware"] else "AoI-ignorant" 
        label += controller
        line, = ax_clearance.plot(clearance, linewidth=1.8, label=label)
        color = line.get_color()
        ax_velocity.plot(radial_velocity, linewidth=1.8, color=color, label=label)

        # Compute seed-level clearance and radial velocity when individual trajectories exist.
        if Y.ndim == 3:
            seed_position = Y - np.asarray([safe_center, safe_center]).reshape(1, 2, 1)
            seed_radial = np.linalg.norm(seed_position, axis=1).T - safe_radius
            seed_velocity = np.concatenate((
                np.zeros((Y.shape[0], 1, 2)),
                np.diff(Y.transpose(0, 2, 1), axis=1)
            ), axis=1)
            seed_direction = Y.transpose(0, 2, 1) - np.asarray([safe_center, safe_center])
            seed_direction /= np.maximum(np.linalg.norm(seed_direction, axis=2, keepdims=True), 1e-12)
            seed_radial_velocity = np.sum(seed_velocity * seed_direction, axis=2)

            n_seeds = Y.shape[0]
            clearance_std = np.std(seed_radial, axis=1, ddof=1) if n_seeds > 1 else np.zeros_like(clearance)
            velocity_std = np.std(seed_radial_velocity, axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(radial_velocity)
            clearance_ci = 1.96 * clearance_std / np.sqrt(n_seeds)
            velocity_ci = 1.96 * velocity_std / np.sqrt(n_seeds)
            time = np.arange(clearance.size)
            ax_clearance.fill_between(time, clearance - clearance_ci,
                                      clearance + clearance_ci,
                                      color=color, alpha=0.15, linewidth=0.0
                                    #   label=f"{label} 95% CI"
                                      )
            ax_velocity.fill_between(time, radial_velocity - velocity_ci,
                                     radial_velocity + velocity_ci,
                                     color=color, alpha=0.15, linewidth=0.0
                                    #  label=f"{label} 95% CI"
                                     )

        crossing_candidates = np.flatnonzero(clearance >= 0)
        crossing = int(crossing_candidates[0]) if crossing_candidates.size else None
        rebound = None
        if crossing is not None:
            inward = np.flatnonzero(radial_velocity[crossing:] < 0)
            if inward.size:
                rebound = crossing + int(inward[0])

        if sigma_union is not None:
            changed = np.diff(np.pad(sigma_union.astype(int), (1, 1)))
            starts = np.flatnonzero(changed == 1)
            ends = np.flatnonzero(changed == -1)
            current_intervals = list(zip(starts.tolist(), ends.tolist()))
            if loss_intervals is None:
                loss_intervals = current_intervals

        metrics.append({
            "name": name,
            "crossing_step": crossing,
            "rebound_step": rebound,
            "max_outside_penetration": float(np.max(clearance)),
        })

    if loss_intervals:
        for start, end in loss_intervals:
            stop = max(start, end - 1)
            ax_clearance.axvspan(start, stop, color="tab:red", alpha=0.12,
                                 label="forced forward outage")
            ax_velocity.axvspan(start, stop, color="tab:red", alpha=0.12)

    ax_clearance.set_ylabel("radial clearance")
    ax_clearance.set_xlim(0, 1250)
    ax_clearance.grid(alpha=0.25)

    ax_velocity.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax_velocity.set_xlabel("time step")
    ax_velocity.set_ylabel("radial velocity")
    ax_velocity.grid(alpha=0.25)
    ax_velocity.set_xlim(0, 1250)

    # Increase legend font size
    ax_clearance.legend(fontsize=14)
    ax_velocity.legend(fontsize=14)

    # Increase axis labels and title font sizes
    ax_clearance.set_xlabel("Time (ms)", fontsize=14)
    ax_clearance.set_ylabel("Radial Clearance", fontsize=14)
    ax_clearance.set_title("Average Safe Set Radial Clearance Over 100 Trajectories", fontsize=16)

    # Increase axis labels and title font sizes
    ax_velocity.set_xlabel("Time (ms)", fontsize=14)
    ax_velocity.set_ylabel("Radial Velocity", fontsize=14)
    ax_velocity.set_title("Average Plant Radial Velocity Over 100 Trajectories", fontsize=16)

    # Increase tick label (numbers on axes) font sizes
    ax_clearance.tick_params(axis='both', labelsize=12)
    ax_velocity.tick_params(axis='both', labelsize=12)

    fig.tight_layout()

    for ax in (ax_clearance, ax_velocity):
        ax.legend(loc="lower right")

    if show:
        plt.show()

    print("trajectory comparison metrics:")
    for item in metrics:
        print(item)

    return fig, (ax_clearance, ax_velocity), metrics


def main():
    run_dirs = [Path(p) for p in sys.argv[1:]] or [latest_run()] 
    print("plotting:", ", ".join(str(p) for p in run_dirs))
    Ys_mean, Ys_var, Ys_names, h_seq = load_runs(run_dirs)
    plot_rmse_trajectory_for_tracking_error(run_dirs, show=True)
    plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq)
    plot_trajectory_comparison(run_dirs, show=True)


if __name__ == "__main__":
    main()