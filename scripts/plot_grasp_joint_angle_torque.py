#!/usr/bin/env python3
"""Plot joint angles above inverse-dynamics torques for one grasp CSV."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input.with_name(
        f"{args.input.stem}_joint_angles_torques.png"
    )
    plot_angle_torque(args.input, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
