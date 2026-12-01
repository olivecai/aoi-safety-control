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


def main():
    run_dirs = [Path(p) for p in sys.argv[1:]] or [latest_run()]
    print("plotting:", ", ".join(str(p) for p in run_dirs))
    Ys_mean, Ys_var, Ys_names, h_seq = load_runs(run_dirs)
    plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq)


if __name__ == "__main__":
    main()