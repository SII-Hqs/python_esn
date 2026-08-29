"""Animate coupled joint motion and candidate reservoir state dynamics."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.collections import LineCollection


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.reservoir_screening_100ms import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    EXPECTED_JOINTS,
    SAMPLE_RATE_HZ,
    Standardizer,
    load_trajectory,
    make_esn,
    robust_motion_threshold,
    run_reservoir,
    selected_columns,
    split_files,
    stack,
)


DEFAULT_CANDIDATES = (20, 2, 8, 14)
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "animations"
DEFAULT_FFMPEG = Path("/home/maker4090/miniconda3/envs/picture/bin/ffmpeg")
FINGER_NAMES = ("index", "middle", "ring", "little")
JOINT_COLORS = ("#1677b8", "#dc7b24", "#258d5b")
STATUS_COLORS = {"pass": "#258d5b", "review": "#d99a00", "reject": "#c43c39"}
TIME_CURSOR_COLOR = "#202020"


def load_candidate_rows(results_dir: Path, candidate_ids: list[int]) -> pd.DataFrame:
    path = results_dir / "candidate_diagnostics.csv"
    metrics = pd.read_csv(path)
    lookup = metrics.set_index("candidate_id")
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in lookup.index]
    if missing:
        raise ValueError(f"Candidate IDs are missing from {path}: {missing}")
    return lookup.loc[candidate_ids].reset_index()


def retained_candidate_ids(results_dir: Path) -> list[int]:
    retained_path = results_dir / "retained_candidates.csv"
    if retained_path.is_file():
        retained = pd.read_csv(retained_path)
    else:
        metrics = pd.read_csv(results_dir / "candidate_diagnostics.csv")
        retained = metrics[
            metrics["screening_status"].eq("review")
            | (metrics["screening_status"].eq("pass") & metrics["pareto_core"])
        ]
    if "candidate_id" not in retained or retained.empty:
        raise ValueError(f"No retained candidates found in {results_dir}")
    return sorted(retained["candidate_id"].astype(int).tolist())


def prepare_trajectory(data_dir: Path, trajectory_index: int):
    files = split_files(data_dir)
    development = files["development"]
    if not 0 <= trajectory_index < len(development):
        raise ValueError(
            f"Trajectory index must be between 0 and {len(development) - 1}"
        )
    qpos_columns, qvel_columns = selected_columns(development[0])
    trajectories = [
        load_trajectory(path, qpos_columns, qvel_columns) for path in development
    ]
    scaler = Standardizer.fit(stack(item.inputs for item in trajectories))
    delta_scaler = Standardizer.fit(stack(item.delta_q for item in trajectories))
    all_motion_scores = np.concatenate(
        [np.linalg.norm(item.delta_q / delta_scaler.std, axis=1) for item in trajectories]
    )
    threshold = robust_motion_threshold(all_motion_scores)
    trajectory = trajectories[trajectory_index]
    inputs = scaler.transform(trajectory.inputs)
    motion_score = np.linalg.norm(trajectory.delta_q / delta_scaler.std, axis=1)
    return trajectory, inputs, motion_score, threshold, qpos_columns


def candidate_config(row: pd.Series) -> dict[str, int | float]:
    return {
        "reservoir_size": int(row["reservoir_size"]),
        "seed": int(row["seed"]),
        "spectral_radius": float(row["spectral_radius"]),
        "leak_rate": float(row["leak_rate"]),
        "input_scaling": float(row["input_scaling"]),
        "connectivity": float(row["connectivity"]),
        "bias_scaling": float(row["bias_scaling"]),
    }


def frame_indices(sample_count: int, video_fps: int, playback_speed: float) -> np.ndarray:
    if sample_count < 1:
        raise ValueError("Sample count must be positive")
    if video_fps < 1 or playback_speed <= 0.0:
        raise ValueError("Video FPS and playback speed must be positive")
    sample_step = SAMPLE_RATE_HZ * playback_speed / video_fps
    indices = np.round(np.arange(0.0, sample_count, sample_step)).astype(int)
    indices = np.unique(np.clip(indices, 0, sample_count - 1))
    if indices[-1] != sample_count - 1:
        indices = np.append(indices, sample_count - 1)
    return indices


def rolling_state_window(
    states: np.ndarray, end_index: int, window_samples: int
) -> tuple[np.ndarray, int]:
    if states.ndim != 2 or len(states) == 0:
        raise ValueError("Reservoir states must be a non-empty 2D array")
    if not 0 <= end_index < len(states):
        raise ValueError("End index is outside the reservoir state sequence")
    if window_samples < 1:
        raise ValueError("Window samples must be positive")
    start = max(0, end_index - window_samples + 1)
    values = states[start : end_index + 1]
    if len(values) < window_samples:
        padding = np.full((window_samples - len(values), states.shape[1]), np.nan)
        values = np.vstack([padding, values])
    return values.T, start


def animate_candidate(
    row: pd.Series,
    trajectory,
    scaled_inputs: np.ndarray,
    motion_score: np.ndarray,
    motion_threshold: float,
    joint_names: list[str],
    output_path: Path,
    video_fps: int,
    playback_speed: float,
    window_seconds: float,
    ffmpeg_path: Path,
) -> dict[str, int | float | str]:
    config = candidate_config(row)
    esn = make_esn(config, scaled_inputs.shape[1])
    run = run_reservoir(esn, scaled_inputs)
    indices = frame_indices(len(scaled_inputs), video_fps, playback_speed)
    window_samples = max(2, int(round(window_seconds * SAMPLE_RATE_HZ)))
    relative_time = trajectory.time - trajectory.time[0]
    future = trajectory.inputs[:, EXPECTED_JOINTS:]
    instantaneous_saturation = np.mean(np.abs(run.activations) > 0.95, axis=1)

    figure = plt.figure(figsize=(14, 12), constrained_layout=True)
    grid = figure.add_gridspec(4, 4, height_ratios=(1.0, 0.82, 0.65, 0.20))
    joint_axes = [figure.add_subplot(grid[0, column]) for column in range(4)]
    state_axis = figure.add_subplot(grid[1, :])
    trace_axis = figure.add_subplot(grid[2, :], sharex=state_axis)
    saturation_axis = figure.add_subplot(grid[3, :], sharex=state_axis)

    current_markers = []
    target_markers = []
    cursor_lines = []
    for finger_index, (finger, axis) in enumerate(zip(FINGER_NAMES, joint_axes)):
        base = finger_index * 3
        for local_index in range(3):
            joint_index = base + local_index
            color = JOINT_COLORS[local_index]
            axis.plot(
                relative_time,
                trajectory.qpos[:, joint_index],
                color=color,
                linewidth=1.25,
                label=f"joint{local_index + 1}",
            )
            current, = axis.plot([], [], marker="o", color=color, markersize=5, linestyle="none")
            target, = axis.plot(
                [], [], marker="x", color=color, markersize=6, linestyle="none", markeredgewidth=1.4
            )
            current_markers.append(current)
            target_markers.append(target)
        cursor = axis.axvline(
            0.0, color=TIME_CURSOR_COLOR, linewidth=1.2, alpha=0.9
        )
        cursor_lines.append(cursor)
        axis.set_title(finger)
        axis.set_xlabel("Time [s]")
        if finger_index == 0:
            axis.set_ylabel("Joint angle [rad]")
        axis.grid(alpha=0.18)
        axis.legend(loc="upper right", fontsize=8)

    status = str(row["screening_status"])
    status_color = STATUS_COLORS[status]
    title = figure.suptitle(
        f"Candidate {int(row['candidate_id'])} | {status.upper()} | "
        f"N={int(row['reservoir_size'])}, SR={row['spectral_radius']:.3f}, "
        f"leak={row['leak_rate']:.3f}, input scale={row['input_scaling']:.3f}\n"
        "circle: current q(t)   cross: target q(t+0.1s)",
        color=status_color,
        fontsize=13,
    )

    initial_window, _ = rolling_state_window(run.states, 0, window_samples)
    image = state_axis.imshow(
        initial_window,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        extent=(-window_seconds, 0.0, 0, esn.Nr),
    )
    state_axis.set_ylabel("Reservoir neuron")
    state_axis.set_title("Rolling reservoir state x_i(t)")
    colorbar = figure.colorbar(image, ax=state_axis, pad=0.01, fraction=0.025)
    colorbar.set_label("Neuron state")

    trace_collection = LineCollection(
        [],
        colors=plt.colormaps["turbo"](np.linspace(0.04, 0.96, esn.Nr)),
        linewidths=0.55,
        alpha=0.34,
        rasterized=True,
    )
    trace_axis.add_collection(trace_collection)
    trace_axis.set_ylim(-1.05, 1.05)
    trace_axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    trace_axis.axhline(0.0, color="0.35", linewidth=0.7, alpha=0.6)
    trace_axis.set_ylabel("Neuron state")
    trace_axis.set_title("All reservoir neuron trajectories x_i(t)")
    trace_axis.grid(alpha=0.15)

    saturation_line, = saturation_axis.plot([], [], color="#c43c39", linewidth=1.2)
    saturation_fill = None
    saturation_axis.set_ylim(-0.02, 1.02)
    saturation_axis.axhline(0.30, color="black", linestyle="--", linewidth=0.8)
    saturation_axis.set_ylabel("Saturation")
    saturation_axis.set_xlabel("Rolling physical time [s]")
    saturation_axis.grid(alpha=0.15)

    state_cursor = state_axis.axvline(
        0.0, color=TIME_CURSOR_COLOR, linewidth=1.4, alpha=0.95
    )
    trace_cursor = trace_axis.axvline(
        0.0, color=TIME_CURSOR_COLOR, linewidth=1.4, alpha=0.95
    )
    saturation_cursor = saturation_axis.axvline(
        0.0, color=TIME_CURSOR_COLOR, linewidth=1.4, alpha=0.95
    )

    info = state_axis.text(
        0.01,
        0.98,
        "",
        transform=state_axis.transAxes,
        ha="left",
        va="top",
        color="black",
        bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.88, "pad": 4},
    )

    def update(frame_number: int):
        nonlocal saturation_fill
        index = int(indices[frame_number])
        now = float(relative_time[index])
        for joint_index, (current, target) in enumerate(zip(current_markers, target_markers)):
            current.set_data([now], [trajectory.qpos[index, joint_index]])
            target.set_data([now], [future[index, joint_index]])
        for cursor in cursor_lines:
            cursor.set_xdata([now, now])

        state_window, _ = rolling_state_window(run.states, index, window_samples)
        image.set_data(state_window)
        image.set_extent((now - window_seconds, now, 0, esn.Nr))
        right_padding = 0.06 * window_seconds
        rolling_limits = (now - window_seconds, now + right_padding)
        state_axis.set_xlim(*rolling_limits)

        window_start = max(0, index - window_samples + 1)
        trace_time = relative_time[window_start : index + 1]
        trace_states = run.states[window_start : index + 1]
        trace_collection.set_segments(
            [
                np.column_stack((trace_time, trace_states[:, neuron_index]))
                for neuron_index in range(esn.Nr)
            ]
        )
        state_cursor.set_xdata([now, now])
        trace_cursor.set_xdata([now, now])
        saturation_cursor.set_xdata([now, now])

        sat_time = relative_time[window_start : index + 1]
        sat_values = instantaneous_saturation[window_start : index + 1]
        saturation_line.set_data(sat_time, sat_values)
        saturation_axis.set_xlim(*rolling_limits)
        if saturation_fill is not None:
            saturation_fill.remove()
        saturation_fill = saturation_axis.fill_between(
            sat_time, 0.0, sat_values, color="#c43c39", alpha=0.22
        )
        phase = "MOTION" if motion_score[index] > motion_threshold else "HOLD"
        info.set_text(
            f"t={now:5.2f} s   {phase}\n"
            f"instant saturation={instantaneous_saturation[index]:.1%}\n"
            f"global participation={row['effective_participation_motion']:.3f}   "
            f"response rank={row['response_effective_rank_motion']:.2f}"
        )
        return [
            *current_markers,
            *target_markers,
            *cursor_lines,
            image,
            trace_collection,
            saturation_line,
            saturation_fill,
            state_cursor,
            trace_cursor,
            saturation_cursor,
            info,
            title,
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["animation.ffmpeg_path"] = str(ffmpeg_path)
    writer = animation.FFMpegWriter(
        fps=video_fps,
        codec="libx264",
        bitrate=2500,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        metadata={"title": f"Reservoir candidate {int(row['candidate_id'])} dynamics"},
    )
    movie = animation.FuncAnimation(
        figure,
        update,
        frames=len(indices),
        interval=1000.0 / video_fps,
        blit=False,
    )
    movie.save(output_path, writer=writer, dpi=120)
    plt.close(figure)
    return {
        "candidate_id": int(row["candidate_id"]),
        "status": status,
        "output": str(output_path),
        "frames": int(len(indices)),
        "video_fps": int(video_fps),
        "playback_speed": float(playback_speed),
        "physical_duration_seconds": float(relative_time[-1]),
        "video_duration_seconds": float(len(indices) / video_fps),
        "trajectory": trajectory.path.name,
        "joint_names": joint_names,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    candidates = parser.add_mutually_exclusive_group()
    candidates.add_argument("--candidate-ids", type=int, nargs="+")
    candidates.add_argument(
        "--all-retained",
        action="store_true",
        help="animate every PASS+Pareto and REVIEW candidate",
    )
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--playback-speed", type=float, default=2.0)
    parser.add_argument("--window-seconds", type=float, default=2.5)
    parser.add_argument(
        "--jobs", type=int, default=1, help="parallel video encoding processes"
    )
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ffmpeg.is_file():
        raise FileNotFoundError(f"ffmpeg executable not found: {args.ffmpeg}")
    if args.jobs < 1:
        raise ValueError("jobs must be positive")
    trajectory, scaled_inputs, motion_score, threshold, qpos_columns = prepare_trajectory(
        args.data_dir, args.trajectory_index
    )
    if args.all_retained:
        candidate_ids = retained_candidate_ids(args.results_dir)
    else:
        candidate_ids = args.candidate_ids or list(DEFAULT_CANDIDATES)
    rows = load_candidate_rows(args.results_dir, candidate_ids)
    joint_names = [name.removeprefix("qpos_") for name in qpos_columns]
    jobs = []
    for _, row in rows.iterrows():
        candidate_id = int(row["candidate_id"])
        status = str(row["screening_status"])
        output = args.output_dir / f"candidate_{candidate_id:03d}_{status}_dynamics.mp4"
        jobs.append(
            (
                row,
                trajectory,
                scaled_inputs,
                motion_score,
                threshold,
                joint_names,
                output,
                args.video_fps,
                args.playback_speed,
                args.window_seconds,
                args.ffmpeg,
            )
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    if args.jobs == 1:
        for job in jobs:
            print(f"Animating candidate {int(job[0]['candidate_id'])} -> {job[6]}", flush=True)
            manifest.append(animate_candidate(*job))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as executor:
            future_to_id = {
                executor.submit(animate_candidate, *job): int(job[0]["candidate_id"])
                for job in jobs
            }
            for future in concurrent.futures.as_completed(future_to_id):
                candidate_id = future_to_id[future]
                manifest.append(future.result())
                print(
                    f"Finished candidate {candidate_id} "
                    f"({len(manifest)}/{len(jobs)})",
                    flush=True,
                )
    manifest.sort(key=lambda item: int(item["candidate_id"]))
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(manifest)} animations to {args.output_dir}")


if __name__ == "__main__":
    main()
