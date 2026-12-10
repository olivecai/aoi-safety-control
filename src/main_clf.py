'''
Instructions:
Edit `src/experiment_go.py`. Save the file. Then `python3 src/main_clf.py`

Runs the local-limit CBF + CLF with a chosen history length (n_x past states, n_u past commands).

Each execution saves its data to data/<timestamp>/, one .npz file per configuration.
'''

from experiment_go import *
from building_block import *
from clf_hist import simulate_run
from cbf_clf_augmented_state import make, get_u_cbf

import json
import re
from datetime import datetime
from pathlib import Path

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import CheckButtons

DATA_DIR = Path("data")  # relative to the directory you run the script from


def to_array(value):
    '''
    convert a logged value to an array that loads without pickle (None -> nan)
    '''
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        pass
    try:
        arr = np.asarray(value)
        if arr.dtype != object:
            return arr
    except ValueError:
        pass
    # ragged or mixed data (e.g. vectors with None entries): store as a JSON string
    return np.asarray(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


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


def generate_human_reference(N=N_s, radius=HUMAN_DESIRED_TRAJ_RADIUS, distance_from_boundary=SAFE_SET_EPSILON, turns=1):
    '''
    human ref = parameterized curve in R^2, < r(t) cos(t), r(t) sin(t) >
    '''
    r = np.linspace(0, radius - distance_from_boundary, N)
    t = np.linspace(0, 2 * np.pi * turns, N)
    return np.array([r * np.cos(t), r * np.sin(t)])

def generate_circular_reference(
    N=N_s,
    radius=HUMAN_DESIRED_TRAJ_RADIUS,
    entrance_turns=CIRCLE_ENTRANCE_TURNS,
    circle_turns=CIRCLE_TURNS,
):
    """Spiral from the center to the boundary, then follow one complete circle."""
    theta = np.linspace(0, 2 * np.pi * (entrance_turns + circle_turns), N)
    entrance_end = 2 * np.pi * entrance_turns

    radii = np.where(
        theta <= entrance_end,
        np.maximum(theta / entrance_end, 0.0) * (radius - SAFE_SET_EPSILON),
        radius,
    )

    x = SAFE_SET_CENTER + radii * np.cos(theta)
    y = SAFE_SET_CENTER + radii * np.sin(theta)
    return np.vstack((x, y))

def generate_straight_exit_reference(N=N_s, start_radius=STRAIGHT_EXIT_START_RADIUS,
                                     end_radius=STRAIGHT_EXIT_END_RADIUS,
                                     direction=STRAIGHT_EXIT_DIRECTION):
    """Radial line from inside the safe set to outside it."""
    radii = np.linspace(start_radius, end_radius, N)
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    return radii[np.newaxis, :] * direction[:, np.newaxis]


def generate_skinny_ellipse_reference(N=N_s,
                                      major_radius=SKINNY_ELLIPSE_MAJOR_RADIUS,
                                      minor_radius=SKINNY_ELLIPSE_MINOR_RADIUS):
    """Right-half ellipse: leaves inward, rams toward +x, then curves back."""
    theta = np.linspace(-np.pi / 2.0, np.pi / 2.0, N)
    x = SAFE_SET_CENTER + major_radius * np.cos(theta)
    y = SAFE_SET_CENTER + minor_radius * np.sin(theta)
    return np.vstack((x, y))


def plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq, SAFE_SET_RADIUS=SAFE_SET_RADIUS, SAFE_SET_CENTER=SAFE_SET_CENTER):
    if not Ys_mean:
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(right=0.7)

    desired_line, = ax.plot(h_seq[0], h_seq[1], label="desired trajectory h", color="black", alpha=0.5, linewidth=1)

    lines = []
    for Y, name in zip(Ys_mean, Ys_names):
        line, = ax.plot(Y[0], Y[1], alpha=0.15, linewidth=1.2, label=name)
        lines.append((name, line))

    # added shaded area for variance:
    for Y_mean, Y_var in zip(Ys_mean, Ys_var):
        ax.fill_between(Y_mean[0], Y_mean[1] - np.sqrt(Y_var[1]), Y_mean[1] + np.sqrt(Y_var[1]), alpha=0.1)

    safe_theta = np.linspace(0, 2 * np.pi, 200)
    safe_line, = ax.plot(
        SAFE_SET_CENTER + SAFE_SET_RADIUS * np.cos(safe_theta),
        SAFE_SET_CENTER + SAFE_SET_RADIUS * np.sin(safe_theta),
        label='safe set', alpha=0.35, color='tab:green', linewidth=1.5
    )

    checkbox_ax = fig.add_axes([0.73, 0.25, 0.22, 0.5])
    checkboxes = CheckButtons(checkbox_ax, Ys_names)
    selected = {name: True for name in Ys_names}

    def update_plot(_label=None):
        for name, line in lines:
            is_selected = selected.get(name, False)
            line.set_alpha(0.8 if is_selected else 0.12)
            line.set_linewidth(2.5 if is_selected else 1.0)

        active_names = [name for name, is_on in selected.items() if is_on]
        if active_names:
            legend_labels = [*active_names, "desired trajectory h", "safe set"]
            legend_lines = [next(line for n, line in lines if n == name) for name in active_names]
            legend_lines.extend([desired_line, safe_line])
            ax.legend(legend_lines, legend_labels, loc="upper left")
        else:
            ax.legend([desired_line, safe_line], ["desired trajectory h", "safe set"], loc="upper left")
        fig.canvas.draw_idle()

    def on_click(label):
        selected[label] = not selected.get(label, False)
        update_plot(label)

    checkboxes.on_clicked(on_click)
    update_plot()

    plt.show()
    return checkboxes


def plot_straight_exit_scenario(Y, h_seq, seed_logs, outage_start, outage_end,
                                safe_radius=SAFE_SET_RADIUS, safe_center=SAFE_SET_CENTER):
    fig, (ax_traj, ax_aoi) = plt.subplots(2, 1, figsize=(10, 8), sharex=False,
                                           gridspec_kw={"height_ratios": [3, 1]})

    theta = np.linspace(0, 2 * np.pi, 400)
    ax_traj.plot(safe_center + safe_radius * np.cos(theta),
                 safe_center + safe_radius * np.sin(theta),
                 color="tab:green", linewidth=1.5, label="safe set")
    ax_traj.plot(h_seq[0], h_seq[1], "k--", linewidth=1.5, label="desired crash-and-return reference")
    ax_traj.plot(Y[0], Y[1], color="tab:red", linewidth=2.0, label="mean plant trajectory")

    if outage_start is not None and outage_end is not None:
        in_outage = h_seq[:, outage_start:outage_end]
        ax_traj.plot(in_outage[0], in_outage[1], color="tab:orange", linewidth=4.0,
                     alpha=0.8, label="forced forward-link outage")
        ax_traj.scatter(h_seq[0, outage_start], h_seq[1, outage_start], marker="o",
                        color="tab:blue", s=45, zorder=5, label="outage starts")
        ax_traj.scatter(h_seq[0, outage_end - 1], h_seq[1, outage_end - 1], marker="x",
                        color="tab:red", s=55, zorder=5, label="outage ends")
    ax_traj.set_xlabel("x")
    ax_traj.set_ylabel("y")
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.grid(alpha=0.25)
    ax_traj.legend(loc="best")

    if seed_logs:
        aoi = np.asarray([np.asarray(log["aoi"]).reshape(-1) for log in seed_logs], dtype=float)
        mean_aoi = np.mean(aoi, axis=0)
    else:
        mean_aoi = np.arange(h_seq.shape[1])
    ax_aoi.plot(np.arange(mean_aoi.size), mean_aoi, color="tab:purple", linewidth=1.5,
                label="forward AoI")
    ax_aoi.axvspan(outage_start, outage_end - 1, color="tab:orange", alpha=0.20,
                   label="no forward packets")
    ax_aoi.axhline(AOI_THRESHOLD, color="tab:red", linestyle="--", linewidth=1.0,
                   label="switching threshold")
    ax_aoi.set_xlabel("time step")
    ax_aoi.set_ylabel("forward AoI")
    ax_aoi.grid(alpha=0.25)
    ax_aoi.legend(loc="upper left")
    fig.tight_layout()
    plt.show()
    return fig, (ax_traj, ax_aoi)


def plot_rebound_diagnostics(seed_logs, h_seq, outage_start, outage_end,
                             safe_radius=SAFE_SET_RADIUS,
                             safe_center=SAFE_SET_CENTER):
    """Plot crash depth and rebound behavior using the logged plant states."""
    if not seed_logs:
        return None

    positions = np.asarray([np.asarray(log["position"]) for log in seed_logs], dtype=float)
    velocities = np.asarray([np.asarray(log["velocity"]) for log in seed_logs], dtype=float)
    mean_positions = np.mean(positions, axis=0)

    mean_velocities = np.mean(velocities, axis=0)
    relative_positions = mean_positions - np.asarray([safe_center, safe_center])
    radial_distance = np.linalg.norm(relative_positions, axis=1)
    direction = relative_positions / np.maximum(radial_distance[:, np.newaxis], 1e-12)
    radial_velocity = np.sum(mean_velocities * direction, axis=1)
    clearance = radial_distance - safe_radius

    crossing_candidates = np.flatnonzero(clearance >= 0)
    crossing = int(crossing_candidates[0]) if crossing_candidates.size else None
    rebound = None
    if crossing is not None:
        rebound_candidates = np.flatnonzero(radial_velocity[crossing:] < 0)
        if rebound_candidates.size:
            rebound = crossing + int(rebound_candidates[0])

    fig, (ax_clearance, ax_velocity) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1]})

    ax_clearance.plot(clearance, color="tab:red", linewidth=2.0,
                      label="radial clearance (radius - boundary)")
    ax_clearance.axhline(0.0, color="tab:green", linestyle="--", linewidth=1.2,
                         label="safe-set boundary")
    ax_clearance.axvspan(outage_start, outage_end - 1, color="tab:orange", alpha=0.18,
                         label="no forward packets")
    if crossing is not None:
        ax_clearance.scatter(crossing, clearance[crossing], marker="v", s=70,
                             color="black", zorder=5,
                             label="first boundary crossing")
    if rebound is not None:
        ax_clearance.scatter(rebound, clearance[rebound], marker="^", s=70,
                             color="tab:blue", zorder=5,
                             label="first inward rebound")
    ax_clearance.set_ylabel("radial clearance")
    ax_clearance.grid(alpha=0.25)
    ax_clearance.legend(loc="best", ncol=2)

    ax_velocity.plot(radial_velocity, color="tab:purple", linewidth=2.0,
                     label="radial velocity")
    ax_velocity.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax_velocity.axvspan(outage_start, outage_end - 1, color="tab:orange", alpha=0.18)
    if crossing is not None:
        ax_velocity.axvline(crossing, color="black", linestyle=":", alpha=0.7)
    if rebound is not None:
        ax_velocity.axvline(rebound, color="tab:blue", linestyle="--", alpha=0.9,
                            label="first inward rebound")
    ax_velocity.set_xlabel("time step")
    ax_velocity.set_ylabel("radial velocity")
    ax_velocity.grid(alpha=0.25)
    ax_velocity.legend(loc="best")

    fig.tight_layout()
    plt.show()

    metrics = {
        "boundary_crossing_step": crossing,
        "first_rebound_step": rebound,
        "max_outside_penetration": float(np.max(clearance)),
        "radial_velocity_at_crossing": (float(radial_velocity[crossing])
                                        if crossing is not None else None),
    }
    print("straight-exit rebound metrics:", metrics)
    return fig, (ax_clearance, ax_velocity), metrics


def main():
    forward_outage = ((FORWARD_OUTAGE_START, FORWARD_OUTAGE_END)
                      if FORCE_FORWARD_OUTAGE else None)

    if HUMAN_TRAJECTORY == "circle":
        h_seq = generate_circular_reference(
            radius=SAFE_SET_RADIUS,
            entrance_turns=CIRCLE_ENTRANCE_TURNS,
            circle_turns=CIRCLE_TURNS,
        )
    elif HUMAN_TRAJECTORY == "skinny_ellipse":
        h_seq = generate_skinny_ellipse_reference()
    elif HUMAN_TRAJECTORY == "straight":
        h_seq = generate_straight_exit_reference()
    else:
        h_seq = generate_human_reference()
    run_dir = DATA_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    Ys_mean = []
    Ys_var = []
    Ys_names = []
    logs = {}
    for aoi_aware in AOI_SIMULATION:
        for lossless in LOSSLESS_SIMULATION:
            for switching in SWITCHING_SIMULATION:
                for (n_x, n_u) in HIST_SIMULATION:
                    for clf_mode in CLF_SIMULATION:
                        Y = []
                        seed_logs = []
                        for random_seed in RANDOM_SEEDS:
                            rng = np.random.default_rng(random_seed)  # re-invoke every run so runs share the same rng

                            Y_random_seed_i = simulate_run(N_s=N_s, h_seq=h_seq, aoi_threshold_b=AOI_THRESHOLD,
                                            aoi_threshold_f=AOI_THRESHOLD, rng=rng,
                                            make_cbf=make, get_u_cbf=get_u_cbf,
                                            switching=switching, lossless=lossless, aoi_aware=aoi_aware,
                                            n_x=n_x, n_u=n_u, use_clf=clf_mode is not None,
                                            equilibrium=clf_mode,
                                            alpha=ALPHA, slack_weight=SLACK_WEIGHT,
                                            forward_outage=forward_outage)
                            Y.append(Y_random_seed_i)
                            seed_logs.append(dict(simulate_run.last_log))

                        # get the mean and variance over Y:
                        Y_mean = np.mean(Y, axis=0)
                        Y_var = np.var(Y, axis=0)

                        name = (f"lossless={lossless} switch={switching} aoi_aware={aoi_aware} "
                                f"clf={clf_mode} hist=({n_x},{n_u})")
                        Ys_mean.append(Y_mean)
                        Ys_var.append(Y_var)
                        Ys_names.append(name)
                        logs[name] = simulate_run.last_log

                        meta = dict(lossless=lossless, switching=switching, aoi_aware=aoi_aware,
                                    clf_mode=clf_mode, n_x=n_x, n_u=n_u, N_s=N_s,
                                    aoi_threshold=AOI_THRESHOLD, alpha=ALPHA, slack_weight=SLACK_WEIGHT,
                                    safe_radius=SAFE_SET_RADIUS, safe_center=SAFE_SET_CENTER,
                                    straight_exit=STRAIGHT_EXIT,
                                    human_trajectory=HUMAN_TRAJECTORY,
                                    force_forward_outage=FORCE_FORWARD_OUTAGE,
                                    outage_start=FORWARD_OUTAGE_START,
                                    outage_end=FORWARD_OUTAGE_END)
                        save_config(run_dir, len(Ys_names), name, Y, seed_logs, h_seq, meta)

                        d = [x for x in simulate_run.last_log["delta"] if x is not None and not np.isnan(x)]
                        if d:
                            print(f"{name}: mean delta={np.mean(d):.4g}, steps with delta>1e-6: "
                                  f"{np.mean(np.array(d) > 1e-6):.1%}, fallbacks: "
                                  f"{sum(bool(f) for f in simulate_run.last_log['fallback'])}")

    print("h_seq")
    print(h_seq)
    plot_selected_trajectory(Ys_mean, Ys_var, Ys_names, h_seq)
    if HUMAN_TRAJECTORY in ("straight", "skinny_ellipse"):
        plot_straight_exit_scenario(Y_mean, h_seq, seed_logs,
                                    FORWARD_OUTAGE_START, FORWARD_OUTAGE_END)
        plot_rebound_diagnostics(seed_logs, h_seq,
                                 FORWARD_OUTAGE_START, FORWARD_OUTAGE_END)


if __name__ == "__main__":
    main()