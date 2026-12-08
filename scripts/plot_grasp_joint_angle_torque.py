#!/usr/bin/env python3
"""Plot joint angles and inverse-dynamics torques from grasp CSV files."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FINGERS = ("thumb", "index", "middle", "ring", "little")


def read_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No data rows in {path}")

    elapsed_time = np.asarray([float(row["sim_time"]) for row in rows])
    elapsed_time -= elapsed_time[0]
    angles = {
        column.removeprefix("qpos_"): np.degrees(
            np.asarray([float(row[column]) for row in rows])
        )
        for column in rows[0]
        if column.startswith("qpos_")
    }
    torques = {
        column.removeprefix("tau_inverse_"): np.asarray(
            [float(row[column]) for row in rows]
        )
        for column in rows[0]
        if column.startswith("tau_inverse_")
    }
    if angles.keys() != torques.keys():
        raise ValueError("Angle and torque joint columns do not match")
    return elapsed_time, angles, torques


def plot_angle_torque(input_path: Path, output_path: Path) -> None:
    time, angles, torques = read_csv(input_path)
    joint_names = list(angles)
    max_joints = max(
        sum(name.startswith(f"{finger}_") for name in joint_names)
        for finger in FINGERS
    )
    section_rows = len(FINGERS)
    fig, axes = plt.subplots(
        section_rows * 2,
        max_joints,
        figsize=(16, 21),
        constrained_layout=True,
        squeeze=False,
    )

    for finger_row, finger in enumerate(FINGERS):
        names = [name for name in joint_names if name.startswith(f"{finger}_")]
        for col in range(max_joints):
            angle_ax = axes[finger_row, col]
            torque_ax = axes[finger_row + section_rows, col]
            if col >= len(names):
                angle_ax.set_visible(False)
                torque_ax.set_visible(False)
                continue

            name = names[col]
            title = name.replace("_", " ")
            angle_ax.plot(time, angles[name], color="#2166ac", linewidth=1.8)
            torque_ax.plot(time, torques[name], color="#b2182b", linewidth=1.8)
            angle_ax.set_title(title, fontsize=10)
            torque_ax.set_title(title, fontsize=10)

            for ax in (angle_ax, torque_ax):
                ax.grid(True, alpha=0.28, linewidth=0.6)
                ax.margins(x=0)
            if col == 0:
                angle_ax.set_ylabel(f"{finger.title()}\nAngle (deg)")
                torque_ax.set_ylabel(f"{finger.title()}\nTorque (N m)")
            if finger_row == section_rows - 1:
                angle_ax.set_xlabel("Elapsed time (s)")
                torque_ax.set_xlabel("Elapsed time (s)")

    fig.suptitle(
        "Joint Angles (top) and Inverse-Dynamics Torques (bottom)\n"
        f"{input_path.name}",
        fontsize=16,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_paired_angle_torque(input_path: Path, output_path: Path) -> None:
    time, angles, torques = read_csv(input_path)
    joint_names = list(angles)
    max_joints = max(
        sum(name.startswith(f"{finger}_") for name in joint_names)
        for finger in FINGERS
    )
    fig, axes = plt.subplots(
        len(FINGERS),
        max_joints,
        figsize=(18, 13),
        constrained_layout=True,
        squeeze=False,
    )
    angle_color = "#2166ac"
    torque_color = "#b2182b"
    legend_handles = None

    for row, finger in enumerate(FINGERS):
        names = [name for name in joint_names if name.startswith(f"{finger}_")]
        for col in range(max_joints):
            angle_ax = axes[row, col]
            if col >= len(names):
                angle_ax.set_visible(False)
                continue

            name = names[col]
            torque_ax = angle_ax.twinx()
            angle_line = angle_ax.plot(
                time,
                angles[name],
                color=angle_color,
                linewidth=1.6,
                label="Angle",
            )[0]
            torque_line = torque_ax.plot(
                time,
                torques[name],
                color=torque_color,
                linewidth=1.3,
                alpha=0.82,
                label="Torque",
            )[0]
            legend_handles = (angle_line, torque_line)

            angle_ax.set_title(name.replace("_", " "), fontsize=10)
            angle_ax.grid(True, alpha=0.28, linewidth=0.6)
            angle_ax.margins(x=0)
            torque_ax.margins(x=0)
            angle_ax.tick_params(axis="y", colors=angle_color)
            torque_ax.tick_params(axis="y", colors=torque_color)
            if col == 0:
                angle_ax.set_ylabel(f"{finger.title()}\nAngle (deg)", color=angle_color)
            if col == len(names) - 1:
                torque_ax.set_ylabel("Torque (N m)", color=torque_color)
            if row == len(FINGERS) - 1:
                angle_ax.set_xlabel("Elapsed time (s)")

    if legend_handles is not None:
        fig.legend(
            legend_handles,
            ["Angle (deg, left axis)", "Torque (N m, right axis)"],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
    fig.suptitle(
        "Joint Angles and Corresponding Inverse-Dynamics Torques\n"
        f"{input_path.name}",
        fontsize=16,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_overview(input_paths: list[Path], output_path: Path) -> None:
    recordings = [(path, *read_csv(path)) for path in input_paths]
    joint_names = list(recordings[0][2])
    inconsistent = [
        path.name
        for path, _, angles, torques in recordings
        if list(angles) != joint_names or list(torques) != joint_names
    ]
    if inconsistent:
        raise ValueError(
            "Inconsistent angle/torque columns in: " + ", ".join(inconsistent)
        )

    max_joints = max(
        sum(name.startswith(f"{finger}_") for name in joint_names)
        for finger in FINGERS
    )
    section_rows = len(FINGERS)
    fig, axes = plt.subplots(
        section_rows * 2,
        max_joints,
        figsize=(16, 21),
        constrained_layout=True,
        squeeze=False,
    )
    colors = plt.colormaps["tab20"](np.linspace(0, 1, len(recordings)))

    for finger_row, finger in enumerate(FINGERS):
        names = [name for name in joint_names if name.startswith(f"{finger}_")]
        for col in range(max_joints):
            angle_ax = axes[finger_row, col]
            torque_ax = axes[finger_row + section_rows, col]
            if col >= len(names):
                angle_ax.set_visible(False)
                torque_ax.set_visible(False)
                continue

            name = names[col]
            for color, (path, time, angles, torques) in zip(colors, recordings):
                label = path.stem.split("_100hz_")[0].removeprefix("l20_right_")
                angle_ax.plot(
                    time,
                    angles[name],
                    color=color,
                    linewidth=0.9,
                    alpha=0.78,
                    label=label,
                )
                torque_ax.plot(
                    time,
                    torques[name],
                    color=color,
                    linewidth=0.8,
                    alpha=0.68,
                )

            title = name.replace("_", " ")
            angle_ax.set_title(title, fontsize=10)
            torque_ax.set_title(title, fontsize=10)
            for ax in (angle_ax, torque_ax):
                ax.grid(True, alpha=0.28, linewidth=0.6)
                ax.margins(x=0)
            if col == 0:
                angle_ax.set_ylabel(f"{finger.title()}\nAngle (deg)")
                torque_ax.set_ylabel(f"{finger.title()}\nTorque (N m)")
            if finger_row == section_rows - 1:
                angle_ax.set_xlabel("Elapsed time (s)")
                torque_ax.set_xlabel("Elapsed time (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        f"Joint Angles (top) and Inverse-Dynamics Torques (bottom)\n"
        f"{len(recordings)} recordings",
        fontsize=16,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_directory(input_dir: Path, output_dir: Path) -> list[Path]:
    input_paths = sorted(input_dir.glob("*.csv"))
    if not input_paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "all_recordings_joint_angles_torques.png"]
    plot_overview(input_paths, outputs[0])
    for input_path in input_paths:
        output_path = output_dir / f"{input_path.stem}_joint_angles_torques.png"
        plot_angle_torque(input_path, output_path)
        outputs.append(output_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Plot each joint's angle and torque together using two y axes",
    )
    args = parser.parse_args()
    if args.input.is_dir():
        if args.output is not None:
            parser.error("--output is only valid when input is a CSV file")
        if args.paired:
            parser.error("--paired is only valid when input is a CSV file")
        output_dir = args.output_dir or args.input.with_name(
            f"{args.input.name}_visualizations"
        )
        outputs = plot_directory(args.input, output_dir)
        print(f"Saved {len(outputs)} figures to {output_dir}")
    else:
        if args.output_dir is not None:
            parser.error("--output-dir is only valid when input is a directory")
        output = args.output or args.input.with_name(
            f"{args.input.stem}_{'paired_' if args.paired else ''}"
            "joint_angles_torques.png"
        )
        plotter = plot_paired_angle_torque if args.paired else plot_angle_torque
        plotter(args.input, output)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
