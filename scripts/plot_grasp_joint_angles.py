#!/usr/bin/env python3
"""Plot joint-angle trajectories from grasp CSV recordings."""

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


def read_recording(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No data rows in {path}")

    time = np.asarray([float(row["sim_time"]) for row in rows])
    time -= time[0]
    angles = {
        name.removeprefix("qpos_"): np.degrees(
            np.asarray([float(row[name]) for row in rows])
        )
        for name in rows[0]
        if name.startswith("qpos_")
    }
    return time, angles


def plot_recordings(input_dir: Path, output: Path) -> None:
    paths = sorted(input_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    recordings = [(path, *read_recording(path)) for path in paths]
    joint_names = list(recordings[0][2])
    missing = [
        path.name
        for path, _, angles in recordings
        if list(angles) != joint_names
    ]
    if missing:
        raise ValueError(f"Inconsistent qpos columns in: {', '.join(missing)}")

    max_joints = max(
        sum(name.startswith(f"{finger}_") for name in joint_names)
        for finger in FINGERS
    )
    fig, axes = plt.subplots(
        len(FINGERS),
        max_joints,
        figsize=(16, 12),
        constrained_layout=True,
        squeeze=False,
    )
    colors = plt.colormaps["tab20"](np.linspace(0, 1, len(recordings)))
    mean_progress = np.linspace(0, 1, 200)

    for row, finger in enumerate(FINGERS):
        names = [name for name in joint_names if name.startswith(f"{finger}_")]
        for col in range(max_joints):
            ax = axes[row, col]
            if col >= len(names):
                ax.set_visible(False)
                continue

            name = names[col]
            normalized = []
            for color, (_, time, angles) in zip(colors, recordings):
                ax.plot(time, angles[name], color=color, alpha=0.42, linewidth=0.9)
                progress = np.linspace(0, 1, len(time))
                normalized.append(np.interp(mean_progress, progress, angles[name]))

            mean_angle = np.mean(normalized, axis=0)
            mean_time = mean_progress * np.mean([time[-1] for _, time, _ in recordings])
            ax.plot(mean_time, mean_angle, color="black", linewidth=2.2, label="Mean")
            ax.set_title(name.replace("_", " "), fontsize=10)
            ax.grid(True, alpha=0.25, linewidth=0.6)
            if col == 0:
                ax.set_ylabel("Angle (deg)")
            if row == len(FINGERS) - 1:
                ax.set_xlabel("Elapsed time (s)")

    fig.suptitle(
        f"Grasp Joint Angle Trajectories ({len(recordings)} recordings)",
        fontsize=16,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/grasp"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/grasp/grasp_joint_angles.png"),
    )
    args = parser.parse_args()
    plot_recordings(args.input_dir, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
