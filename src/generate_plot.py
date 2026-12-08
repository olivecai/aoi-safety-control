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

def main():
    run_dirs = [Path(p) for p in sys.argv[1:]] or [latest_run()] 
    print("plotting:", ", ".join(str(p) for p in run_dirs))
    Ys_mean, Ys_var, Ys_names, h_seq = load_runs(run_dirs)
    plot_rmse_trajectory_for_tracking_error(run_dirs, show=True)
    plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq)


if __name__ == "__main__":
    main()