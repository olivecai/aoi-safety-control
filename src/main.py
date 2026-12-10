
from experiment_go import *
from building_block import *
from cbf_layer import *
from cbf_library.mod import instantiate_cbf

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons
from datetime import datetime

import json
import re
from datetime import datetime
from pathlib import Path

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import CheckButtons

DATA_DIR = Path("data")  # relative to the directory you run the script from


def save_config(run_dir, index, name, Y, seed_logs, h_seq, meta):
    '''
    save all seeds of one configuration.
    keys: Y (seed first axis), Y_mean, Y_var, h_seq, seeds, meta, seed<seed>__<log key>
    '''
    arrays = {
        "Y": np.asarray(Y),
        "Y_mean": np.mean(Y, axis=0),
        "Y_var": np.var(Y, axis=0),
        "h_seq": h_seq,
        "seeds": np.asarray(RANDOM_SEEDS),
        "meta": np.asarray(json.dumps({"name": name, **meta}, default=str)),
    }
    for seed, log in zip(RANDOM_SEEDS, seed_logs):
        for key, value in log.items():
            arrays[f"seed{seed}__{key}"] = to_array(value)

    safe_name = re.sub(r"[^A-Za-z0-9._=-]+", "_", name).strip("_")
    path = run_dir / f"{index:03d}_{safe_name}.npz"
    np.savez_compressed(path, **arrays)
    print(f"saved {path}")

def generate_human_reference(
    N=N_s,
    radius=HUMAN_DESIRED_TRAJ_RADIUS,
    distance_from_boundary=SAFE_SET_EPSILON,
    turns=1
):
    '''
    human ref = parameterized curve in R^2
    '''
    r = np.linspace(0, radius - distance_from_boundary, N)
    t = np.linspace(0, 2 * np.pi * turns, N)
    return np.array([r * np.cos(t), r * np.sin(t)])


def plot_selected_trajectory(
    Ys, Ys_names, h_seq,
    SAFE_SET_RADIUS=SAFE_SET_RADIUS,
    SAFE_SET_CENTER=SAFE_SET_CENTER
):
    if not Ys:
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(right=0.7)

    desired_line, = ax.plot(
        h_seq[0], h_seq[1],
        label="desired trajectory h",
        color="black", alpha=0.5, linewidth=1
    )

    lines = []
    for Y, name in zip(Ys, Ys_names):
        line, = ax.plot(
            Y[0], Y[1],
            alpha=0.15, linewidth=1.2, label=name
        )
        lines.append((name, line))

    safe_theta = np.linspace(0, 2 * np.pi, 200)
    safe_line, = ax.plot(
        SAFE_SET_RADIUS * np.cos(safe_theta) - SAFE_SET_CENTER,
        SAFE_SET_RADIUS * np.sin(safe_theta) - SAFE_SET_CENTER,
        label='safe set',
        alpha=0.35, color='tab:green', linewidth=1.5
    )

    checkbox_ax = fig.add_axes([0.73, 0.25, 0.22, 0.5])
    checkboxes = CheckButtons(checkbox_ax, Ys_names)
    selected = {name: True for name in Ys_names}

    def update_plot(_label=None):
        for name, line in lines:
            is_selected = selected.get(name, False)
            line.set_alpha(0.8 if is_selected else 0.12)
            line.set_linewidth(2.5 if is_selected else 1.0)

        active_names = [
            name for name, is_on in selected.items() if is_on
        ]

        if active_names:
            legend_lines = [
                next(line for n, line in lines if n == name)
                for name in active_names
            ]
            legend_lines.extend([desired_line, safe_line])
            legend_labels = [
                *active_names, "desired trajectory h", "safe set"
            ]
            ax.legend(legend_lines, legend_labels, loc="upper left")
        else:
            ax.legend(
                [desired_line, safe_line],
                ["desired trajectory h", "safe set"],
                loc="upper left"
            )

        fig.canvas.draw_idle()

    def on_click(label):
        selected[label] = not selected.get(label, False)
        update_plot(label)

    checkboxes.on_clicked(on_click)
    update_plot()

    plt.show()
    return checkboxes


def main():

    h_seq = generate_human_reference()

    # Create directory for this experiment
    run_dir = DATA_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    Ys_mean = []
    Ys_var = []
    Ys_names = []
    logs = {}

    for aoi_aware in AOI_SIMULATION:
        for lossless in LOSSLESS_SIMULATION:
            for switching in SWITCHING_SIMULATION:
                for cbf_mode in CBF_SIMULATION:

                    make_cbf, get_u_cbf = instantiate_cbf(cbf_mode)

                    # Store results across random seeds
                    Y = []
                    seed_logs = []

                    for random_seed in RANDOM_SEEDS:

                        # Reinitialize RNG for reproducibility
                        rng = np.random.default_rng(random_seed)

                        Y_random_seed_i = simulate_run_cbf(
                            N_s=N_s,
                            h_seq=h_seq,
                            aoi_threshold_b=AOI_THRESHOLD,
                            aoi_threshold_f=AOI_THRESHOLD,
                            rng=rng,
                            make_cbf=make_cbf,
                            get_u_cbf=get_u_cbf,
                            switching=switching,
                            lossless=lossless,
                            aoi_aware=aoi_aware
                        )

                        Y.append(Y_random_seed_i)

                        # Capture logs for this random seed
                        seed_logs.append(
                            dict({})
                        )

                    # Convert to arrays: (n_seeds, 2, N_s)
                    Y = np.asarray(Y)

                    # Calculate mean and variance across seeds
                    Y_mean = np.mean(Y, axis=0)
                    Y_var = np.var(Y, axis=0)

                    name = (
                        f"lossless={lossless} "
                        f"switch={switching} "
                        f"cbf={cbf_mode} "
                        f"aoi_aware={aoi_aware}"
                    )

                    Ys_mean.append(Y_mean)
                    Ys_var.append(Y_var)
                    Ys_names.append(name)

                    logs[name] = seed_logs

                    # Configuration metadata
                    meta = dict(
                        lossless=lossless,
                        switching=switching,
                        aoi_aware=aoi_aware,
                        cbf_mode=cbf_mode,
                        N_s=N_s,
                        random_seeds=list(RANDOM_SEEDS),
                        n_seeds=len(RANDOM_SEEDS),
                        aoi_threshold=AOI_THRESHOLD,
                        safe_radius=SAFE_SET_RADIUS,
                        safe_center=SAFE_SET_CENTER,
                        human_desired_traj_radius=HUMAN_DESIRED_TRAJ_RADIUS,
                        safe_set_epsilon=SAFE_SET_EPSILON
                    )

                    # Save all individual runs and their logs
                    save_config(
                        run_dir,
                        len(Ys_names),
                        name,
                        Y,
                        seed_logs,
                        h_seq,
                        meta
                    )

                    print(
                        f"{name}: "
                        f"mean trajectory calculated over {len(Y)} seeds"
                    )

    print("h_seq")
    print(h_seq)

    # Plot mean trajectories
    plot_selected_trajectory(
        Ys_mean,
        Ys_names,
        h_seq
    )

    return Ys_mean, Ys_var, Ys_names, logs

if __name__ == "__main__":
    main()
