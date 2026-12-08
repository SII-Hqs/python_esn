"""Append the mean of each CSV's trailing frames as a new final sample."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_tail_mean"
TIME_COLUMNS = ("sim_time", "wall_time")


def process_csv(input_path: Path, output_path: Path, frames: int) -> None:
    dataframe = pd.read_csv(input_path)
    if len(dataframe) < frames:
        raise ValueError(
            f"{input_path} has {len(dataframe)} rows; at least {frames} are required"
        )

    value_columns = [column for column in dataframe.columns if column not in TIME_COLUMNS]
    non_numeric = [
        column
        for column in value_columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]
    if non_numeric:
        raise ValueError(f"{input_path} has non-numeric data columns: {non_numeric}")

    # Reuse the last timestamp while averaging only the recorded state values.
    averaged_row = dataframe.iloc[-1].copy()
    averaged_row[value_columns] = dataframe[value_columns].tail(frames).mean()
    dataframe = pd.concat([dataframe, averaged_row.to_frame().T], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append each CSV's trailing-frame average as a new final row."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Number of trailing frames to average (default: 10)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frames <= 0:
        raise ValueError("--frames must be greater than zero")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    csv_paths = sorted(input_dir.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {input_dir}")

    for input_path in csv_paths:
        output_path = output_dir / input_path.relative_to(input_dir)
        process_csv(input_path, output_path, args.frames)

    print(f"Processed {len(csv_paths)} CSV files into {output_dir}")


if __name__ == "__main__":
    main()
