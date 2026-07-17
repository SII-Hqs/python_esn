#!/usr/bin/env python3
"""Interpolate l20a_dynamics_torque.csv to a denser timestamp grid.

Default behavior:
- timestamp: 1000 Hz grid, starting at the first source timestamp
- frame_idx: renumbered from 0
- contact_point_count: nearest-neighbor interpolation, rounded to int
- fsr_force_g: linear interpolation
- qpos/qvel/qacc/tau and other continuous columns: cubic spline interpolation
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_INPUT = Path(__file__).resolve().parent.parent / "data" / "l20a_dynamics_torque.csv"
DISCRETE_COLUMNS = {"frame_idx", "contact_point_count"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interpolate dynamics torque CSV data to a higher sampling rate."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input CSV path. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path. Default: <input_stem>_interp_<hz>hz.csv",
    )
    parser.add_argument(
        "--target-hz",
        type=float,
        default=1000.0,
        help="Target sampling frequency in Hz. Default: 1000",
    )
    parser.add_argument(
        "--method",
        choices=("cubic", "linear", "quintic"),
        default="cubic",
        help="Interpolation method for continuous physical columns. Default: cubic",
    )
    parser.add_argument(
        "--fsr-method",
        choices=("linear", "cubic", "quintic", "nearest"),
        default="linear",
        help="Interpolation method for fsr_force_g. Default: linear",
    )
    parser.add_argument(
        "--timestamp-decimals",
        type=int,
        default=6,
        help="Decimal places for timestamp output. Default: 6",
    )
    return parser.parse_args()


def read_csv_numeric(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} does not contain a CSV header")

        columns = reader.fieldnames
        values: dict[str, list[float]] = {name: [] for name in columns}
        for line_no, row in enumerate(reader, start=2):
            for name in columns:
                raw = row.get(name, "")
                try:
                    values[name].append(float(raw))
                except ValueError as exc:
                    raise ValueError(
                        f"Column {name!r} has non-numeric value {raw!r} at line {line_no}"
                    ) from exc

    if not values or not columns or len(values[columns[0]]) == 0:
        raise ValueError(f"{path} does not contain any data rows")

    return columns, {name: np.asarray(col, dtype=float) for name, col in values.items()}


def validate_timestamps(x: np.ndarray) -> None:
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("Need at least two timestamp values for interpolation")
    if not np.all(np.isfinite(x)):
        raise ValueError("timestamp contains non-finite values")
    if not np.all(np.diff(x) > 0):
        raise ValueError("timestamp must be strictly increasing")


def make_timestamp_grid(x: np.ndarray, target_hz: float) -> np.ndarray:
    if not math.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("--target-hz must be a positive finite number")

    dt = 1.0 / target_hz
    duration = x[-1] - x[0]
    sample_count = int(math.floor(duration / dt)) + 1
    return x[0] + np.arange(sample_count, dtype=float) * dt


def linear_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    return np.interp(x_new, x, y)


def nearest_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    right = np.searchsorted(x, x_new, side="left")
    right = np.clip(right, 0, len(x) - 1)
    left = np.clip(right - 1, 0, len(x) - 1)
    use_left = np.abs(x_new - x[left]) <= np.abs(x[right] - x_new)
    nearest = np.where(use_left, left, right)
    return y[nearest]


def cubic_spline_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Natural cubic spline interpolation without scipy."""
    n = len(x)
    if n < 3:
        return linear_interpolate(x, y, x_new)

    a = y.astype(float, copy=True)
    h = np.diff(x)
    alpha = np.zeros(n, dtype=float)
    alpha[1:-1] = (
        3.0 / h[1:] * (a[2:] - a[1:-1])
        - 3.0 / h[:-1] * (a[1:-1] - a[:-2])
    )

    l = np.ones(n, dtype=float)
    mu = np.zeros(n, dtype=float)
    z = np.zeros(n, dtype=float)

    for i in range(1, n - 1):
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]

    b = np.zeros(n - 1, dtype=float)
    c = np.zeros(n, dtype=float)
    d = np.zeros(n - 1, dtype=float)

    for j in range(n - 2, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])

    intervals = np.searchsorted(x, x_new, side="right") - 1
    intervals = np.clip(intervals, 0, n - 2)
    dx = x_new - x[intervals]
    return a[intervals] + b[intervals] * dx + c[intervals] * dx**2 + d[intervals] * dx**3


def local_polynomial_interpolate(
    x: np.ndarray, y: np.ndarray, x_new: np.ndarray, degree: int
) -> np.ndarray:
    """Local Lagrange interpolation using degree + 1 neighboring samples."""
    n = len(x)
    window = degree + 1
    if n < window:
        return linear_interpolate(x, y, x_new)

    starts = np.searchsorted(x, x_new, side="left") - window // 2
    starts = np.clip(starts, 0, n - window)
    out = np.empty_like(x_new, dtype=float)

    for start in np.unique(starts):
        mask = starts == start
        nodes_x = x[start : start + window]
        nodes_y = y[start : start + window]
        targets = x_new[mask]
        values = np.zeros_like(targets, dtype=float)

        for j in range(window):
            basis = np.ones_like(targets, dtype=float)
            for m in range(window):
                if m == j:
                    continue
                basis *= (targets - nodes_x[m]) / (nodes_x[j] - nodes_x[m])
            values += nodes_y[j] * basis

        out[mask] = values

    return out


def interpolate_column(
    x: np.ndarray, y: np.ndarray, x_new: np.ndarray, method: str
) -> np.ndarray:
    if method == "linear":
        return linear_interpolate(x, y, x_new)
    if method == "nearest":
        return nearest_interpolate(x, y, x_new)
    if method == "cubic":
        return cubic_spline_interpolate(x, y, x_new)
    if method == "quintic":
        return local_polynomial_interpolate(x, y, x_new, degree=5)
    raise ValueError(f"Unsupported interpolation method: {method}")


def default_output_path(input_path: Path, target_hz: float) -> Path:
    hz_label = f"{target_hz:g}".replace(".", "p")
    return input_path.with_name(f"{input_path.stem}_interp_{hz_label}hz{input_path.suffix}")


def format_float(value: float) -> str:
    if abs(value) < 5e-15:
        value = 0.0
    return f"{value:.12g}"


def write_csv(
    path: Path,
    columns: Iterable[str],
    data: dict[str, np.ndarray],
    timestamp_decimals: int,
) -> None:
    timestamp_format = f"{{:.{timestamp_decimals}f}}"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        columns = list(columns)
        writer.writerow(columns)
        row_count = len(data["timestamp"])

        for i in range(row_count):
            row: list[str | int] = []
            for name in columns:
                value = data[name][i]
                if name in DISCRETE_COLUMNS:
                    row.append(int(round(value)))
                elif name == "timestamp":
                    row.append(timestamp_format.format(value))
                else:
                    row.append(format_float(float(value)))
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else default_output_path(input_path, args.target_hz)
    )

    columns, source = read_csv_numeric(input_path)
    if "timestamp" not in source:
        raise ValueError("Input CSV must contain a 'timestamp' column")

    timestamps = source["timestamp"]
    validate_timestamps(timestamps)
    new_timestamps = make_timestamp_grid(timestamps, args.target_hz)

    result: dict[str, np.ndarray] = {}
    for name in columns:
        if name == "frame_idx":
            result[name] = np.arange(len(new_timestamps), dtype=float)
        elif name == "timestamp":
            result[name] = new_timestamps
        elif name == "contact_point_count":
            result[name] = nearest_interpolate(timestamps, source[name], new_timestamps)
        elif name == "fsr_force_g":
            result[name] = interpolate_column(
                timestamps, source[name], new_timestamps, args.fsr_method
            )
        else:
            result[name] = interpolate_column(timestamps, source[name], new_timestamps, args.method)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, columns, result, args.timestamp_decimals)

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Rows:   {len(timestamps)} -> {len(new_timestamps)}")
    print(f"Grid:   {args.target_hz:g} Hz, dt={1.0 / args.target_hz:.9f}s")
    print(f"Method: physical={args.method}, fsr_force_g={args.fsr_method}")


if __name__ == "__main__":
    main()
