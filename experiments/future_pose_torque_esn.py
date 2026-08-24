"""Train an ESN for current torque from current and 0.01 s future poses.

For every valid timestamp t in each 1000 Hz trajectory:

    input  = [q(t), q(t + 0.01 s)]
    target = tau_inverse(t)

Only index, middle, ring, and little finger joints 1-3 are used. Thumb
joints and every joint0 are explicitly rejected from the selected columns.
Files, rather than individual samples, are split into train/validation/test.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ESN import ESN


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "movement_without_thumb_joint0"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "future_pose_10ms_torque_esn"
FUTURE_HORIZON_SECONDS = 0.01
EXPECTED_SAMPLE_RATE_HZ = 1000.0
EXPECTED_JOINTS = 12
TEST_FILES = 3
VALIDATION_FILES = 2
WASHOUT = 100
TIME_ALIGNMENT_TOLERANCE_SECONDS = 2e-6
SEARCH_SEED = 20260819
DEFAULT_BASE_CANDIDATES = 12

RESERVOIR_SIZES = (50, 75, 100, 150)
RESERVOIR_SEEDS = tuple(range(42, 92))
REGULARIZATIONS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SPECTRAL_RADII = (0.3, 0.6, 0.9, 1.2)
LEAK_DTS = (0.05, 0.1, 0.3, 0.5)
INPUT_SCALINGS = (0.03, 0.1, 0.3, 1.0)
CONNECTIVITIES = (0.05, 0.1, 0.2)
BIAS_SCALING = 0.1


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0.0] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class Trajectory:
    path: Path
    inputs: np.ndarray
    targets: np.ndarray
    source_time: np.ndarray
    future_time: np.ndarray
    sample_index: np.ndarray
    sample_period: float
    offset_frames: int


@dataclass(frozen=True)
class ColumnLayout:
    qpos: list[str]
    torque: list[str]

    @property
    def joint_names(self) -> list[str]:
        return [column.removeprefix("qpos_") for column in self.qpos]


def _is_selected_joint_column(column: str, prefix: str) -> bool:
    if not column.startswith(prefix):
        return False
    joint_name = column.removeprefix(prefix)
    return not joint_name.startswith("thumb_") and not joint_name.endswith("joint0")


def selected_columns(path: Path) -> ColumnLayout:
    """Return matching qpos/torque columns after explicit joint exclusion."""
    columns = list(pd.read_csv(path, nrows=0).columns)
    qpos = [
        column
        for column in columns
        if _is_selected_joint_column(column, "qpos_")
    ]
    torque_lookup = set(columns)
    torque = [
        f"tau_inverse_{column.removeprefix('qpos_')}"
        for column in qpos
    ]
    missing = [column for column in torque if column not in torque_lookup]

    if missing:
        raise ValueError(f"{path} is missing torque columns: {', '.join(missing)}")
    if len(qpos) != EXPECTED_JOINTS:
        raise ValueError(
            f"Expected {EXPECTED_JOINTS} non-thumb, non-joint0 joints in {path}; "
            f"found {len(qpos)}: {qpos}"
        )
    rejected = [*qpos, *torque]
    if any("thumb" in column or column.endswith("joint0") for column in rejected):
        raise AssertionError("Joint exclusion invariant was violated")
    return ColumnLayout(qpos=qpos, torque=torque)


def validate_layouts(paths: Iterable[Path], expected: ColumnLayout) -> None:
    for path in paths:
        layout = selected_columns(path)
        if layout != expected:
            raise ValueError(f"Joint column order in {path} differs from {expected}")


def load_trajectory(path: Path, layout: ColumnLayout) -> Trajectory:
    usecols = ["sim_time", *layout.qpos, *layout.torque]
    frame = pd.read_csv(path, usecols=usecols)
    if frame[usecols].isna().any().any():
        raise ValueError(f"{path} contains missing time, position, or torque values")

    time = frame["sim_time"].to_numpy(dtype=float)
    if len(time) < 3 or np.any(np.diff(time) <= 0.0):
        raise ValueError(f"{path} must contain a strictly increasing trajectory")

    sample_period = float(np.median(np.diff(time)))
    offset_frames = int(round(FUTURE_HORIZON_SECONDS / sample_period))
    if offset_frames <= 0 or len(time) <= offset_frames:
        raise ValueError(f"{path} is too short for a {FUTURE_HORIZON_SECONDS}s target")
    expected_period = 1.0 / EXPECTED_SAMPLE_RATE_HZ
    if not np.isclose(sample_period, expected_period, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"{path} has median dt={sample_period:.12g}s; expected "
            f"{expected_period:.12g}s"
        )

    horizon = time[offset_frames:] - time[:-offset_frames]
    max_alignment_error = float(
        np.max(np.abs(horizon - FUTURE_HORIZON_SECONDS))
    )
    if max_alignment_error > TIME_ALIGNMENT_TOLERANCE_SECONDS:
        raise ValueError(
            f"{path} cannot align t+{FUTURE_HORIZON_SECONDS}s within tolerance; "
            f"maximum error is {max_alignment_error:.9g}s"
        )

    qpos = frame[layout.qpos].to_numpy(dtype=float)
    torque = frame[layout.torque].to_numpy(dtype=float)
    sample_count = len(frame) - offset_frames
    return Trajectory(
        path=path,
        inputs=np.hstack([qpos[:-offset_frames], qpos[offset_frames:]]),
        targets=torque[:-offset_frames],
        source_time=time[:-offset_frames],
        future_time=time[offset_frames:],
        sample_index=np.arange(sample_count),
        sample_period=sample_period,
        offset_frames=offset_frames,
    )


def split_files(data_dir: Path) -> dict[str, list[Path]]:
    files = sorted(data_dir.glob("*.csv"))
    minimum_files = TEST_FILES + VALIDATION_FILES + 1
    if len(files) < minimum_files:
        raise ValueError(
            f"Need at least {minimum_files} CSV files in {data_dir}; found {len(files)}"
        )
    train = files[:-TEST_FILES]
    return {
        "seed_train": train[:-VALIDATION_FILES],
        "validation": train[-VALIDATION_FILES:],
        "train": train,
        "test": files[-TEST_FILES:],
    }


def load_splits(
    files_by_split: dict[str, list[Path]], layout: ColumnLayout
) -> dict[str, list[Trajectory]]:
    unique_paths = dict.fromkeys(
        path for split in ("train", "test") for path in files_by_split[split]
    )
    loaded = {path: load_trajectory(path, layout) for path in unique_paths}
    return {
        split: [loaded[path] for path in paths]
        for split, paths in files_by_split.items()
    }


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def standardize(
    raw: dict[str, list[Trajectory]], fit_split: str
) -> tuple[dict[str, list[Trajectory]], Standardizer, Standardizer]:
    input_scaler = Standardizer.fit(stack(item.inputs for item in raw[fit_split]))
    target_scaler = Standardizer.fit(stack(item.targets for item in raw[fit_split]))
    transformed: dict[str, list[Trajectory]] = {}
    cache: dict[Path, Trajectory] = {}

    for split, trajectories in raw.items():
        transformed[split] = []
        for item in trajectories:
            if item.path not in cache:
                cache[item.path] = Trajectory(
                    path=item.path,
                    inputs=input_scaler.transform(item.inputs),
                    targets=target_scaler.transform(item.targets),
                    source_time=item.source_time,
                    future_time=item.future_time,
                    sample_index=item.sample_index,
                    sample_period=item.sample_period,
                    offset_frames=item.offset_frames,
                )
            transformed[split].append(cache[item.path])
    return transformed, input_scaler, target_scaler


def search_configs(count: int) -> list[dict[str, int | float]]:
    """Create reservoir configurations; regularization is swept separately."""
    if count < 1:
        raise ValueError("Base candidate count must be positive")
    baselines: list[dict[str, int | float]] = [
        {
            "reservoir_size": 50,
            "seed": 86,
            "spectral_radius": 1.2,
            "dt": 0.1,
            "input_scaling": 1.0,
            "connectivity": 0.1,
        },
        {
            "reservoir_size": 100,
            "seed": 74,
            "spectral_radius": 0.6,
            "dt": 0.05,
            "input_scaling": 0.1,
            "connectivity": 0.1,
        },
    ]
    configs = baselines[:count]
    seen = {tuple(config.values()) for config in configs}
    rng = np.random.default_rng(SEARCH_SEED)
    while len(configs) < count:
        config: dict[str, int | float] = {
            "reservoir_size": int(rng.choice(RESERVOIR_SIZES)),
            "seed": int(rng.choice(RESERVOIR_SEEDS)),
            "spectral_radius": float(rng.choice(SPECTRAL_RADII)),
            "dt": float(rng.choice(LEAK_DTS)),
            "input_scaling": float(rng.choice(INPUT_SCALINGS)),
            "connectivity": float(rng.choice(CONNECTIVITIES)),
        }
        key = tuple(config.values())
        if key not in seen:
            seen.add(key)
            configs.append(config)
    return configs


def regularized_configs(
    base_config: dict[str, int | float],
    regularizations: Iterable[float] = REGULARIZATIONS,
) -> list[dict[str, int | float]]:
    """Expand one reservoir configuration over every regularization value."""
    return [
        {**base_config, "regularization": regularization}
        for regularization in regularizations
    ]


def make_esn(config: dict[str, int | float], input_dimension: int) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        inputDimension=input_dimension,
        regularization=float(config.get("regularization", REGULARIZATIONS[0])),
        spectralRadius=float(config["spectral_radius"]),
        dt=float(config["dt"]),
        inputScaling=float(config["input_scaling"]),
        connectivity=float(config["connectivity"]),
        biasScaling=BIAS_SCALING,
    )


def reservoir_states(esn: ESN, inputs: np.ndarray) -> np.ndarray:
    """Generate one trajectory's readout states with a zero initial state."""
    state = np.zeros(esn.Nr, dtype=float)
    states = np.empty((len(inputs), 1 + esn.inputDim + esn.Nr), dtype=float)
    bias = esn.Wb.ravel()
    for index, value in enumerate(inputs):
        derivative = -state + np.tanh(esn.Win @ value + esn.Wr @ state + bias)
        state = state + derivative * esn.dt
        states[index, 0] = 1.0
        states[index, 1 : 1 + esn.inputDim] = value
        states[index, 1 + esn.inputDim :] = state
    return states


def readout_normal_equations(
    esn: ESN, trajectories: list[Trajectory]
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate readout normal equations once for one reservoir."""
    feature_count = 1 + esn.inputDim + esn.Nr
    output_count = trajectories[0].targets.shape[1]
    gram = np.zeros((feature_count, feature_count), dtype=float)
    rhs = np.zeros((feature_count, output_count), dtype=float)

    for trajectory in trajectories:
        states = reservoir_states(esn, trajectory.inputs)[WASHOUT:]
        targets = trajectory.targets[WASHOUT:]
        gram += states.T @ states
        rhs += states.T @ targets
    return gram, rhs


def solve_readout(
    esn: ESN,
    gram: np.ndarray,
    rhs: np.ndarray,
    regularization_value: float,
) -> None:
    esn.lambda_ = regularization_value
    regularization = regularization_value * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + regularization, rhs).T


def fit_readout(esn: ESN, trajectories: list[Trajectory]) -> None:
    """Fit one Ridge readout using the ESN's configured regularization."""
    gram, rhs = readout_normal_equations(esn, trajectories)
    solve_readout(esn, gram, rhs, esn.lambda_)


def scaled_mse(esn: ESN, trajectories: list[Trajectory]) -> float:
    squared_error = 0.0
    value_count = 0
    for trajectory in trajectories:
        states = reservoir_states(esn, trajectory.inputs)
        prediction = states[WASHOUT:] @ esn.Wout.T
        error = prediction - trajectory.targets[WASHOUT:]
        squared_error += float(np.sum(error**2))
        value_count += error.size
    return squared_error / value_count


def validation_state_blocks(
    esn: ESN, trajectories: list[Trajectory]
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            reservoir_states(esn, trajectory.inputs)[WASHOUT:],
            trajectory.targets[WASHOUT:],
        )
        for trajectory in trajectories
    ]


def scaled_mse_from_states(
    esn: ESN, blocks: list[tuple[np.ndarray, np.ndarray]]
) -> float:
    squared_error = 0.0
    value_count = 0
    for states, targets in blocks:
        error = states @ esn.Wout.T - targets
        squared_error += float(np.sum(error**2))
        value_count += error.size
    return squared_error / value_count


def select_reservoir(
    raw: dict[str, list[Trajectory]],
    base_candidate_count: int,
    regularizations: tuple[float, ...],
) -> tuple[dict[str, int | float], pd.DataFrame]:
    scaled, _, _ = standardize(raw, "seed_train")
    base_configs = search_configs(base_candidate_count)
    input_dimension = scaled["seed_train"][0].inputs.shape[1]
    rows = []
    total_candidates = len(base_configs) * len(regularizations)
    candidate_index = 0

    for base_index, base_config in enumerate(base_configs, start=1):
        esn = make_esn(base_config, input_dimension)
        gram, rhs = readout_normal_equations(esn, scaled["seed_train"])
        validation_blocks = validation_state_blocks(esn, scaled["validation"])
        for config in regularized_configs(base_config, regularizations):
            candidate_index += 1
            regularization = float(config["regularization"])
            solve_readout(esn, gram, rhs, regularization)
            validation_mse = scaled_mse_from_states(esn, validation_blocks)
            rows.append(
                {
                    "candidate_index": candidate_index,
                    "base_candidate_index": base_index,
                    **config,
                    "validation_scaled_mse": validation_mse,
                }
            )
            print(
                f"Candidate {candidate_index:02d}/{total_candidates}: "
                f"base={base_index}, Nr={config['reservoir_size']}, "
                f"seed={config['seed']}, regularization={regularization:g}, "
                f"validation_scaled_mse={validation_mse:.8g}",
                flush=True,
            )

    candidates = pd.DataFrame(rows).sort_values(
        "validation_scaled_mse"
    ).reset_index(drop=True)
    best_row = candidates.iloc[0]
    best = {
        "reservoir_size": int(best_row["reservoir_size"]),
        "seed": int(best_row["seed"]),
        "regularization": float(best_row["regularization"]),
        "spectral_radius": float(best_row["spectral_radius"]),
        "dt": float(best_row["dt"]),
        "input_scaling": float(best_row["input_scaling"]),
        "connectivity": float(best_row["connectivity"]),
    }
    return best, candidates


def predict_raw(
    esn: ESN,
    trajectories: list[Trajectory],
    target_scaler: Standardizer,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    truths = []
    predictions = []
    per_trajectory_predictions = []
    for trajectory in trajectories:
        states = reservoir_states(esn, trajectory.inputs)
        predicted = target_scaler.inverse_transform(states @ esn.Wout.T)
        truth = target_scaler.inverse_transform(trajectory.targets)
        truths.append(truth[WASHOUT:])
        predictions.append(predicted[WASHOUT:])
        per_trajectory_predictions.append(predicted)
    return stack(truths), stack(predictions), per_trajectory_predictions


def metric_values(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    error = prediction - truth
    mse = float(np.mean(error**2))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((truth - truth.mean(axis=0)) ** 2))
    return {
        "samples": int(len(truth)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan"),
    }


def joint_metrics(
    split: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    layout: ColumnLayout,
) -> pd.DataFrame:
    rows = []
    for index, joint_name in enumerate(layout.joint_names):
        values = metric_values(truth[:, [index]], prediction[:, [index]])
        rows.append(
            {
                "split": split,
                "joint_index": index,
                "joint_name": joint_name,
                **values,
            }
        )
    return pd.DataFrame(rows)


def test_prediction_frame(
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    target_scaler: Standardizer,
    layout: ColumnLayout,
) -> pd.DataFrame:
    frames = []
    for trajectory, prediction in zip(trajectories, predictions, strict=True):
        truth = target_scaler.inverse_transform(trajectory.targets)
        data: dict[str, np.ndarray | list[str]] = {
            "file": [trajectory.path.name] * len(trajectory.inputs),
            "sample_index": trajectory.sample_index,
            "source_time": trajectory.source_time,
            "future_time": trajectory.future_time,
            "after_washout": trajectory.sample_index >= WASHOUT,
        }
        for index, torque_column in enumerate(layout.torque):
            data[f"true_{torque_column}"] = truth[:, index]
            data[f"pred_{torque_column}"] = prediction[:, index]
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def plot_test_predictions(
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    target_scaler: Standardizer,
    layout: ColumnLayout,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(4, 3, figsize=(16, 13), sharex=False)
    axes_flat = axes.ravel()
    colors = plt.colormaps["tab10"]
    for joint_index, (axis, joint_name) in enumerate(
        zip(axes_flat, layout.joint_names, strict=True)
    ):
        for trajectory_index, (trajectory, prediction) in enumerate(
            zip(trajectories, predictions, strict=True)
        ):
            truth = target_scaler.inverse_transform(trajectory.targets)
            x = trajectory.source_time - trajectory.source_time[0]
            color = colors(trajectory_index)
            axis.plot(x, truth[:, joint_index], color=color, linewidth=0.7, alpha=0.55)
            axis.plot(
                x,
                prediction[:, joint_index],
                color=color,
                linewidth=0.8,
                linestyle="--",
                alpha=0.9,
            )
        axis.set_title(joint_name, fontsize=9)
        axis.grid(alpha=0.25)
    figure.suptitle("Test torque: truth (solid) and ESN prediction (dashed)")
    figure.supxlabel("time from trajectory start (s)")
    figure.supylabel("torque (N m)")
    figure.tight_layout(rect=(0.02, 0.02, 1.0, 0.97))
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_model(
    path: Path,
    esn: ESN,
    config: dict[str, int | float],
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    layout: ColumnLayout,
) -> None:
    np.savez_compressed(
        path,
        format_version=np.asarray(1),
        Win=esn.Win,
        Wb=esn.Wb,
        Wr=esn.Wr.toarray(),
        Wout=esn.Wout,
        reservoir_size=np.asarray(config["reservoir_size"]),
        seed=np.asarray(config["seed"]),
        regularization=np.asarray(config["regularization"]),
        spectral_radius=np.asarray(config["spectral_radius"]),
        dt=np.asarray(config["dt"]),
        input_scaling=np.asarray(config["input_scaling"]),
        connectivity=np.asarray(config["connectivity"]),
        bias_scaling=np.asarray(BIAS_SCALING),
        input_dimension=np.asarray(len(layout.qpos) * 2),
        output_dimension=np.asarray(len(layout.torque)),
        washout=np.asarray(WASHOUT),
        sample_rate_hz=np.asarray(EXPECTED_SAMPLE_RATE_HZ),
        future_horizon_seconds=np.asarray(FUTURE_HORIZON_SECONDS),
        future_offset_frames=np.asarray(
            round(FUTURE_HORIZON_SECONDS * EXPECTED_SAMPLE_RATE_HZ)
        ),
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(layout.qpos),
        tau_cols=np.asarray(layout.torque),
        joint_names=np.asarray(layout.joint_names),
        input_layout=np.asarray(["qpos(t)", "qpos(t+0.01s)"]),
        target_layout=np.asarray("tau_inverse(t)"),
    )


def save_file_splits(
    path: Path,
    files_by_split: dict[str, list[Path]],
    trajectories: dict[str, list[Trajectory]],
) -> None:
    loaded = {
        trajectory.path: trajectory
        for split in ("train", "test")
        for trajectory in trajectories[split]
    }
    rows = []
    for split in ("seed_train", "validation", "test"):
        for source in files_by_split[split]:
            trajectory = loaded[source]
            rows.append(
                {
                    "split": split,
                    "file": source.name,
                    "raw_rows": len(trajectory.inputs) + trajectory.offset_frames,
                    "samples": len(trajectory.inputs),
                    "sample_period_seconds": trajectory.sample_period,
                    "future_offset_frames": trajectory.offset_frames,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--base-candidates",
        "--candidates",
        dest="base_candidates",
        type=int,
        default=DEFAULT_BASE_CANDIDATES,
        help=(
            "number of deterministic reservoir configurations; every one is "
            "evaluated with all regularization values (default: 12)"
        ),
    )
    parser.add_argument(
        "--regularizations",
        type=float,
        nargs="+",
        default=list(REGULARIZATIONS),
        help=(
            "Ridge regularization values scanned for every reservoir "
            "configuration (default: 1e-4 1e-3 1e-2 1e-1 1)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regularizations = tuple(dict.fromkeys(args.regularizations))
    if not regularizations or any(value <= 0.0 for value in regularizations):
        raise ValueError("All regularization candidates must be positive")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    files_by_split = split_files(args.data_dir)
    first_path = files_by_split["train"][0]
    layout = selected_columns(first_path)
    validate_layouts(
        [*files_by_split["train"], *files_by_split["test"]], layout
    )
    raw = load_splits(files_by_split, layout)

    print(f"Selected joints ({len(layout.joint_names)}): {layout.joint_names}")
    print(
        "File split: "
        f"seed_train={len(files_by_split['seed_train'])}, "
        f"validation={len(files_by_split['validation'])}, "
        f"train={len(files_by_split['train'])}, test={len(files_by_split['test'])}"
    )
    best, candidates = select_reservoir(
        raw, args.base_candidates, regularizations
    )

    scaled, input_scaler, target_scaler = standardize(raw, "train")
    input_dimension = scaled["train"][0].inputs.shape[1]
    esn = make_esn(best, input_dimension)
    fit_readout(esn, scaled["train"])

    train_truth, train_prediction, _ = predict_raw(
        esn, scaled["train"], target_scaler
    )
    test_truth, test_prediction, test_by_trajectory = predict_raw(
        esn, scaled["test"], target_scaler
    )
    train_metrics = metric_values(train_truth, train_prediction)
    test_metrics = metric_values(test_truth, test_prediction)

    model_path = args.results_dir / "future_pose_10ms_torque_esn_model.npz"
    save_model(
        model_path, esn, best, input_scaler, target_scaler, layout
    )
    candidates.to_csv(args.results_dir / "reservoir_candidates.csv", index=False)
    candidates.groupby("regularization", as_index=False).agg(
        candidate_count=("validation_scaled_mse", "size"),
        best_validation_scaled_mse=("validation_scaled_mse", "min"),
        median_validation_scaled_mse=("validation_scaled_mse", "median"),
        mean_validation_scaled_mse=("validation_scaled_mse", "mean"),
    ).sort_values("best_validation_scaled_mse").to_csv(
        args.results_dir / "regularization_comparison.csv", index=False
    )
    save_file_splits(
        args.results_dir / "file_splits.csv", files_by_split, raw
    )
    pd.concat(
        [
            joint_metrics("train", train_truth, train_prediction, layout),
            joint_metrics("test", test_truth, test_prediction, layout),
        ],
        ignore_index=True,
    ).to_csv(args.results_dir / "joint_metrics.csv", index=False)
    test_prediction_frame(
        scaled["test"], test_by_trajectory, target_scaler, layout
    ).to_csv(args.results_dir / "test_predictions.csv.gz", index=False)
    plot_test_predictions(
        scaled["test"],
        test_by_trajectory,
        target_scaler,
        layout,
        args.results_dir / "test_predictions.png",
    )

    summary = {
        "model": "future_pose_10ms_torque_esn",
        "data_dir": str(args.data_dir),
        "relationship": "[q(t), q(t+0.01s)] -> tau_inverse(t)",
        "excluded_joints": ["all thumb joints", "all joint0"],
        "joint_names": layout.joint_names,
        "input_dimension": input_dimension,
        "output_dimension": len(layout.torque),
        "sample_rate_hz": EXPECTED_SAMPLE_RATE_HZ,
        "future_horizon_seconds": FUTURE_HORIZON_SECONDS,
        "future_offset_frames": raw["train"][0].offset_frames,
        "washout_frames": WASHOUT,
        "file_counts": {
            split: len(files_by_split[split])
            for split in ("seed_train", "validation", "train", "test")
        },
        "selection": {
            "rule": "minimum validation_scaled_mse; test not used for selection",
            "base_candidate_count": args.base_candidates,
            "regularization_values": list(regularizations),
            "candidate_count": int(len(candidates)),
            "best_validation_scaled_mse": float(
                candidates.iloc[0]["validation_scaled_mse"]
            ),
        },
        "best_hyperparameters": best,
        "train": train_metrics,
        "test": test_metrics,
        "model_path": str(model_path),
    }
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved model and reports to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
