"""Train torque readouts for retained 100 ms future-pose reservoirs.

The supervised relationship is::

    [q(t), q(t + 0.1 s)] -> tau_inverse(t)

Only index, middle, ring, and little finger joints 1-3 are used. Candidate
reservoirs are the union of PASS+Pareto and REVIEW instances from the preceding
training-free screening experiment. Reservoir and Ridge regularization are
selected on trajectory-held-out validation files; locked test files are opened
only after the winner is fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.reservoir_screening_100ms import make_esn, validated_sample_time


DEFAULT_DATA_DIR = Path(
    "/home/maker4090/Code/python_esn/data/movement_without_thumb_joint0_100hz"
)
DEFAULT_SCREENING_DIR = PROJECT_ROOT / "results" / "reservoir_screening_100ms"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "screened_reservoir_torque_esn_100ms"
SAMPLE_RATE_HZ = 100.0
SAMPLE_PERIOD_SECONDS = 1.0 / SAMPLE_RATE_HZ
FUTURE_HORIZON_SECONDS = 0.1
FUTURE_OFFSET_FRAMES = 10
EXPECTED_JOINTS = 12
SEED_TRAIN_FILES = 7
VALIDATION_FILES = 2
TEST_FILES = 3
WASHOUT_SECONDS = 1.5
WASHOUT_FRAMES = int(round(WASHOUT_SECONDS * SAMPLE_RATE_HZ))
REGULARIZATIONS = (1e-6, 1e-4, 1e-2, 1.0, 100.0)
STATUS_COLORS = {"pass": "#258d5b", "review": "#d99a00"}


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        values = np.asarray(values, dtype=float)
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0.0] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class ColumnLayout:
    qpos: list[str]
    torque: list[str]

    @property
    def joint_names(self) -> list[str]:
        return [column.removeprefix("qpos_") for column in self.qpos]


@dataclass(frozen=True)
class Trajectory:
    path: Path
    inputs: np.ndarray
    targets: np.ndarray
    source_time: np.ndarray
    future_time: np.ndarray
    sample_index: np.ndarray
    source_timestamp_reconstructed: bool = False


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def is_selected_joint_column(column: str, prefix: str) -> bool:
    if not column.startswith(prefix):
        return False
    name = column.removeprefix(prefix)
    return not name.startswith("thumb_") and not name.endswith("joint0")


def selected_columns(path: Path) -> ColumnLayout:
    columns = list(pd.read_csv(path, nrows=0).columns)
    qpos = [
        column
        for column in columns
        if is_selected_joint_column(column, "qpos_")
    ]
    torque = [
        f"tau_inverse_{column.removeprefix('qpos_')}" for column in qpos
    ]
    missing = [column for column in torque if column not in columns]
    if missing:
        raise ValueError(f"{path} is missing torque columns: {missing}")
    if len(qpos) != EXPECTED_JOINTS:
        raise ValueError(
            f"Expected {EXPECTED_JOINTS} non-thumb, non-joint0 joints in {path}; "
            f"found {len(qpos)}: {qpos}"
        )
    return ColumnLayout(qpos=qpos, torque=torque)


def load_trajectory(path: Path, layout: ColumnLayout) -> Trajectory:
    columns = ["sim_time", *layout.qpos, *layout.torque]
    frame = pd.read_csv(path, usecols=columns)
    if frame[columns].isna().any().any():
        raise ValueError(f"{path} contains missing values")
    time, timestamp_reconstructed = validated_sample_time(
        frame["sim_time"].to_numpy(dtype=float), path
    )
    horizon = time[FUTURE_OFFSET_FRAMES:] - time[:-FUTURE_OFFSET_FRAMES]
    if not np.allclose(horizon, FUTURE_HORIZON_SECONDS, rtol=0.0, atol=1e-7):
        raise ValueError(f"{path} does not align t+0.1s at a 10-frame offset")

    qpos = frame[layout.qpos].to_numpy(dtype=float)
    torque = frame[layout.torque].to_numpy(dtype=float)
    count = len(frame) - FUTURE_OFFSET_FRAMES
    return Trajectory(
        path=path,
        inputs=np.hstack(
            [qpos[:-FUTURE_OFFSET_FRAMES], qpos[FUTURE_OFFSET_FRAMES:]]
        ),
        targets=torque[:-FUTURE_OFFSET_FRAMES],
        source_time=time[:-FUTURE_OFFSET_FRAMES],
        future_time=time[FUTURE_OFFSET_FRAMES:],
        sample_index=np.arange(count),
        source_timestamp_reconstructed=timestamp_reconstructed,
    )


def split_files(data_dir: Path) -> dict[str, list[Path]]:
    files = sorted(data_dir.glob("*.csv"))
    expected = SEED_TRAIN_FILES + VALIDATION_FILES + TEST_FILES
    if len(files) != expected:
        raise ValueError(f"Expected exactly {expected} CSV files in {data_dir}; found {len(files)}")
    development = files[: SEED_TRAIN_FILES + VALIDATION_FILES]
    return {
        "seed_train": development[:SEED_TRAIN_FILES],
        "validation": development[SEED_TRAIN_FILES:],
        "development": development,
        "test_locked": files[-TEST_FILES:],
    }


def load_splits(
    files_by_split: dict[str, list[Path]], layout: ColumnLayout
) -> dict[str, list[Trajectory]]:
    unique_paths = dict.fromkeys(
        path
        for split in ("development", "test_locked")
        for path in files_by_split[split]
    )
    loaded = {path: load_trajectory(path, layout) for path in unique_paths}
    return {
        name: [loaded[path] for path in paths]
        for name, paths in files_by_split.items()
    }


def standardize_splits(
    raw: dict[str, list[Trajectory]], fit_split: str
) -> tuple[dict[str, list[Trajectory]], Standardizer, Standardizer]:
    input_scaler = Standardizer.fit(stack(item.inputs for item in raw[fit_split]))
    target_scaler = Standardizer.fit(stack(item.targets for item in raw[fit_split]))
    cache: dict[Path, Trajectory] = {}
    transformed: dict[str, list[Trajectory]] = {}
    for name, trajectories in raw.items():
        transformed[name] = []
        for item in trajectories:
            if item.path not in cache:
                cache[item.path] = Trajectory(
                    path=item.path,
                    inputs=input_scaler.transform(item.inputs),
                    targets=target_scaler.transform(item.targets),
                    source_time=item.source_time,
                    future_time=item.future_time,
                    sample_index=item.sample_index,
                    source_timestamp_reconstructed=item.source_timestamp_reconstructed,
                )
            transformed[name].append(cache[item.path])
    return transformed, input_scaler, target_scaler


def selected_candidate_rows(path: Path) -> pd.DataFrame:
    metrics = pd.read_csv(path)
    required = {
        "candidate_id",
        "screening_status",
        "pareto_core",
        "reservoir_size",
        "seed",
        "spectral_radius",
        "leak_rate",
        "input_scaling",
        "connectivity",
        "bias_scaling",
    }
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"{path} is missing candidate columns: {missing}")
    selected = metrics[
        metrics["screening_status"].eq("review")
        | (metrics["screening_status"].eq("pass") & metrics["pareto_core"])
    ].copy()
    if selected.empty:
        raise ValueError(f"No PASS+Pareto or REVIEW candidates found in {path}")
    return selected.sort_values("candidate_id").reset_index(drop=True)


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


def readout_features(esn, inputs: np.ndarray) -> np.ndarray:
    state = np.zeros(esn.Nr, dtype=float)
    features = np.empty((len(inputs), 1 + esn.inputDim + esn.Nr), dtype=float)
    bias = esn.Wb.ravel()
    for index, value in enumerate(inputs):
        activation = np.tanh(
            esn.Win @ value + np.asarray(esn.Wr @ state).ravel() + bias
        )
        state += esn.dt * (-state + activation)
        features[index, 0] = 1.0
        features[index, 1 : 1 + esn.inputDim] = value
        features[index, 1 + esn.inputDim :] = state
    return features


def feature_blocks(esn, trajectories: list[Trajectory]) -> list[np.ndarray]:
    return [readout_features(esn, item.inputs) for item in trajectories]


def normal_equations(
    blocks: list[np.ndarray], trajectories: list[Trajectory], washout: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(blocks) != len(trajectories) or not blocks:
        raise ValueError("Feature blocks and trajectories must be non-empty and aligned")
    feature_count = blocks[0].shape[1]
    output_count = trajectories[0].targets.shape[1]
    gram = np.zeros((feature_count, feature_count), dtype=float)
    rhs = np.zeros((feature_count, output_count), dtype=float)
    for features, trajectory in zip(blocks, trajectories, strict=True):
        if len(features) <= washout:
            raise ValueError(f"Trajectory {trajectory.path} is shorter than washout")
        values = features[washout:]
        targets = trajectory.targets[washout:]
        gram += values.T @ values
        rhs += values.T @ targets
    return gram, rhs


def solve_readout(
    gram: np.ndarray, rhs: np.ndarray, regularization: float
) -> np.ndarray:
    if regularization <= 0.0:
        raise ValueError("Regularization must be positive")
    system = gram + regularization * np.eye(gram.shape[0])
    try:
        return np.linalg.solve(system, rhs).T
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(system, rhs, rcond=None)[0].T


def scaled_mse(
    wout: np.ndarray,
    blocks: list[np.ndarray],
    trajectories: list[Trajectory],
    washout: int,
) -> float:
    squared_error = 0.0
    value_count = 0
    for features, trajectory in zip(blocks, trajectories, strict=True):
        error = features[washout:] @ wout.T - trajectory.targets[washout:]
        squared_error += float(np.sum(error**2))
        value_count += error.size
    return squared_error / value_count


def raw_predictions(
    wout: np.ndarray,
    blocks: list[np.ndarray],
    trajectories: list[Trajectory],
    target_scaler: Standardizer,
) -> list[np.ndarray]:
    return [
        target_scaler.inverse_transform(features @ wout.T)
        for features in blocks
    ]


def feature_mode_blocks(
    blocks: list[np.ndarray], input_dimension: int, mode: str
) -> list[np.ndarray]:
    if mode == "full_esn":
        return blocks
    if mode == "input_only":
        return [values[:, : 1 + input_dimension] for values in blocks]
    if mode == "reservoir_only":
        return [
            np.hstack([values[:, [0]], values[:, 1 + input_dimension :]])
            for values in blocks
        ]
    raise ValueError(f"Unknown feature mode: {mode}")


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


def aggregate_raw_metrics(
    predictions: list[np.ndarray], trajectories: list[Trajectory], washout: int
) -> dict[str, float | int]:
    truth = stack(item.targets[washout:] for item in trajectories)
    prediction = stack(values[washout:] for values in predictions)
    return metric_values(truth, prediction)


def evaluate_candidates(
    candidates: pd.DataFrame,
    scaled: dict[str, list[Trajectory]],
    target_scaler: Standardizer,
    regularizations: tuple[float, ...],
    washout: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_dimension = scaled["seed_train"][0].inputs.shape[1]
    all_rows: list[dict[str, float | int | str | bool]] = []
    total = len(candidates)
    for position, (_, row) in enumerate(candidates.iterrows(), start=1):
        config = candidate_config(row)
        esn = make_esn(config, input_dimension)
        train_blocks = feature_blocks(esn, scaled["seed_train"])
        validation_blocks = feature_blocks(esn, scaled["validation"])
        gram, rhs = normal_equations(train_blocks, scaled["seed_train"], washout)
        for regularization in regularizations:
            wout = solve_readout(gram, rhs, regularization)
            validation_scaled_mse = scaled_mse(
                wout, validation_blocks, scaled["validation"], washout
            )
            validation_predictions = raw_predictions(
                wout, validation_blocks, scaled["validation"], target_scaler
            )
            validation_truth = stack(
                target_scaler.inverse_transform(item.targets[washout:])
                for item in scaled["validation"]
            )
            raw_metric = metric_values(
                validation_truth,
                stack(values[washout:] for values in validation_predictions),
            )
            all_rows.append(
                {
                    "candidate_id": int(row["candidate_id"]),
                    "screening_status": str(row["screening_status"]),
                    "pareto_core": bool(row["pareto_core"]),
                    **config,
                    "regularization": float(regularization),
                    "washout_frames": washout,
                    "validation_scaled_mse": validation_scaled_mse,
                    "validation_scaled_rmse": float(np.sqrt(validation_scaled_mse)),
                    "validation_rmse_nm": raw_metric["rmse"],
                    "validation_mae_nm": raw_metric["mae"],
                    "validation_r2": raw_metric["r2"],
                    "readout_frobenius_norm": float(np.linalg.norm(wout)),
                }
            )
        best_so_far = min(
            item["validation_scaled_mse"]
            for item in all_rows
            if item["candidate_id"] == int(row["candidate_id"])
        )
        print(
            f"Reservoir {position:02d}/{total}: candidate={int(row['candidate_id'])}, "
            f"status={row['screening_status']}, best validation scaled MSE={best_so_far:.6g}",
            flush=True,
        )

    trials = pd.DataFrame(all_rows).sort_values(
        ["validation_scaled_mse", "regularization", "candidate_id"]
    ).reset_index(drop=True)
    best_indices = trials.groupby("candidate_id")["validation_scaled_mse"].idxmin()
    best_by_candidate = trials.loc[best_indices].copy()
    structural_columns = [
        "candidate_id",
        "drive_energy_motion",
        "effective_participation_motion",
        "saturation_motion",
        "response_effective_rank_motion",
        "response_rank_adequacy",
        "normalized_state_rank_motion",
        "hold_state_drift",
        "recurrent_to_input_energy_motion",
        "espi_settling_1pct_seconds",
    ]
    available = [column for column in structural_columns if column in candidates.columns]
    best_by_candidate = best_by_candidate.merge(
        candidates[available], on="candidate_id", how="left", validate="one_to_one"
    ).sort_values("validation_scaled_mse").reset_index(drop=True)
    best_by_candidate.insert(0, "validation_rank", np.arange(1, len(best_by_candidate) + 1))
    return trials, best_by_candidate


def trajectory_metric_rows(
    split: str,
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    washout: int,
) -> pd.DataFrame:
    rows = []
    for trajectory, prediction in zip(trajectories, predictions, strict=True):
        rows.append(
            {
                "split": split,
                "file": trajectory.path.name,
                **metric_values(
                    trajectory.targets[washout:], prediction[washout:]
                ),
            }
        )
    return pd.DataFrame(rows)


def joint_metric_rows(
    split: str,
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    layout: ColumnLayout,
    washout: int,
) -> pd.DataFrame:
    truth = stack(item.targets[washout:] for item in trajectories)
    prediction = stack(values[washout:] for values in predictions)
    rows = []
    for joint_index, joint_name in enumerate(layout.joint_names):
        rows.append(
            {
                "split": split,
                "joint_index": joint_index,
                "joint_name": joint_name,
                **metric_values(
                    truth[:, [joint_index]], prediction[:, [joint_index]]
                ),
            }
        )
    return pd.DataFrame(rows)


def prediction_frame(
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    layout: ColumnLayout,
    washout: int,
) -> pd.DataFrame:
    frames = []
    for trajectory, prediction in zip(trajectories, predictions, strict=True):
        data: dict[str, np.ndarray | list[str]] = {
            "file": [trajectory.path.name] * len(trajectory.inputs),
            "sample_index": trajectory.sample_index,
            "source_time": trajectory.source_time,
            "future_time": trajectory.future_time,
            "after_washout": trajectory.sample_index >= washout,
        }
        for index, torque_column in enumerate(layout.torque):
            data[f"true_{torque_column}"] = trajectory.targets[:, index]
            data[f"pred_{torque_column}"] = prediction[:, index]
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def plot_candidate_ranking(best: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    colors = [STATUS_COLORS[value] for value in best["screening_status"]]
    axes[0].scatter(best["validation_rank"], best["validation_scaled_rmse"], c=colors, s=32)
    winner = best.iloc[0]
    axes[0].scatter(
        [winner["validation_rank"]],
        [winner["validation_scaled_rmse"]],
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        s=130,
        label=f"winner: candidate {int(winner['candidate_id'])}",
    )
    axes[0].set_xlabel("Validation rank")
    axes[0].set_ylabel("Validation scaled RMSE")
    axes[0].set_title("All retained reservoir candidates")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    groups = [
        best.loc[best["screening_status"].eq(status), "validation_scaled_rmse"]
        for status in ("pass", "review")
    ]
    boxes = axes[1].boxplot(
        groups, tick_labels=["PASS + Pareto", "REVIEW"], patch_artist=True
    )
    for patch, status in zip(boxes["boxes"], ("pass", "review"), strict=True):
        patch.set_facecolor(STATUS_COLORS[status])
        patch.set_alpha(0.45)
    axes[1].set_ylabel("Best validation scaled RMSE")
    axes[1].set_title("Supervised result by screening status")
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_regularization(trials: pd.DataFrame, output: Path) -> None:
    summary = trials.groupby("regularization")["validation_scaled_rmse"].agg(
        ["min", "median", "mean"]
    )
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for _, group in trials.groupby("candidate_id"):
        group = group.sort_values("regularization")
        axis.plot(
            group["regularization"],
            group["validation_scaled_rmse"],
            color="0.78",
            linewidth=0.45,
            alpha=0.35,
        )
    axis.plot(summary.index, summary["median"], marker="o", linewidth=2.0, label="median")
    axis.plot(summary.index, summary["min"], marker="o", linewidth=2.0, label="best")
    axis.set_xscale("log")
    axis.set_xlabel("Ridge regularization")
    axis.set_ylabel("Validation scaled RMSE")
    axis.set_title("Regularization is selected jointly with the reservoir")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_structural_relationships(best: pd.DataFrame, output: Path) -> None:
    plots = [
        ("effective_participation_motion", "Participation"),
        ("saturation_motion", "Motion saturation"),
        ("response_effective_rank_motion", "Response effective rank"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = [STATUS_COLORS[value] for value in best["screening_status"]]
    for axis, (column, label) in zip(axes, plots, strict=True):
        axis.scatter(best[column], best["validation_scaled_rmse"], c=colors, s=34, alpha=0.8)
        axis.set_xlabel(label)
        axis.set_ylabel("Validation scaled RMSE")
        axis.grid(alpha=0.2)
    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=color, label=status)
            for status, color in STATUS_COLORS.items()
        ]
    )
    figure.suptitle("Training-free structure versus supervised torque error")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_test_predictions(
    trajectories: list[Trajectory],
    predictions: list[np.ndarray],
    layout: ColumnLayout,
    output: Path,
) -> None:
    figure, axes = plt.subplots(4, 3, figsize=(16, 13))
    colors = plt.colormaps["tab10"]
    for joint_index, (axis, name) in enumerate(zip(axes.ravel(), layout.joint_names, strict=True)):
        for trajectory_index, (trajectory, prediction) in enumerate(
            zip(trajectories, predictions, strict=True)
        ):
            time = trajectory.source_time - trajectory.source_time[0]
            color = colors(trajectory_index)
            axis.plot(time, trajectory.targets[:, joint_index], color=color, linewidth=0.75, alpha=0.55)
            axis.plot(time, prediction[:, joint_index], color=color, linewidth=0.9, linestyle="--")
        axis.axvspan(0.0, WASHOUT_SECONDS, color="0.85", alpha=0.45)
        axis.set_title(name, fontsize=9)
        axis.grid(alpha=0.2)
    handles = [
        Line2D([], [], color=colors(index), label=f"test trajectory {index + 1}")
        for index in range(len(trajectories))
    ]
    handles.extend(
        [
            Line2D([], [], color="0.25", linestyle="-", label="truth"),
            Line2D([], [], color="0.25", linestyle="--", label="prediction"),
        ]
    )
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=5)
    figure.suptitle("Locked test torque: truth (solid) and ESN prediction (dashed)")
    figure.supxlabel("Time from trajectory start [s]")
    figure.supylabel("Torque [N m]")
    figure.tight_layout(rect=(0.02, 0.02, 1.0, 0.94))
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_joint_metrics(metrics: pd.DataFrame, output: Path) -> None:
    train = metrics[metrics["split"].eq("development")]
    test = metrics[metrics["split"].eq("test_locked")]
    x = np.arange(len(train))
    width = 0.38
    figure, axis = plt.subplots(figsize=(14, 5.3))
    axis.bar(x - width / 2, train["rmse"], width, label="development")
    axis.bar(x + width / 2, test["rmse"], width, label="test locked")
    axis.set_xticks(x, train["joint_name"], rotation=42, ha="right")
    axis.set_ylabel("Torque RMSE [N m]")
    axis.set_title("Per-joint offline prediction error")
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def evaluate_feature_ablation(
    winner: pd.Series,
    selection_scaled: dict[str, list[Trajectory]],
    selection_target_scaler: Standardizer,
    final_scaled: dict[str, list[Trajectory]],
    final_target_scaler: Standardizer,
    raw: dict[str, list[Trajectory]],
    regularizations: tuple[float, ...],
    washout: int,
) -> pd.DataFrame:
    input_dimension = selection_scaled["seed_train"][0].inputs.shape[1]
    selection_esn = make_esn(candidate_config(winner), input_dimension)
    selection_train_full = feature_blocks(selection_esn, selection_scaled["seed_train"])
    selection_validation_full = feature_blocks(selection_esn, selection_scaled["validation"])
    validation_truth = stack(
        selection_target_scaler.inverse_transform(item.targets[washout:])
        for item in selection_scaled["validation"]
    )

    final_esn = make_esn(candidate_config(winner), input_dimension)
    final_development_full = feature_blocks(final_esn, final_scaled["development"])
    final_test_full = feature_blocks(final_esn, final_scaled["test_locked"])
    rows = []
    for mode in ("input_only", "reservoir_only", "full_esn"):
        train_blocks = feature_mode_blocks(selection_train_full, input_dimension, mode)
        validation_blocks = feature_mode_blocks(
            selection_validation_full, input_dimension, mode
        )
        gram, rhs = normal_equations(
            train_blocks, selection_scaled["seed_train"], washout
        )
        validation_trials = []
        for regularization in regularizations:
            wout = solve_readout(gram, rhs, regularization)
            score = scaled_mse(
                wout, validation_blocks, selection_scaled["validation"], washout
            )
            validation_prediction = raw_predictions(
                wout,
                validation_blocks,
                selection_scaled["validation"],
                selection_target_scaler,
            )
            validation_metric = metric_values(
                validation_truth,
                stack(values[washout:] for values in validation_prediction),
            )
            validation_trials.append(
                (score, regularization, validation_metric, float(np.linalg.norm(wout)))
            )
        score, regularization, validation_metric, _ = min(
            validation_trials, key=lambda values: (values[0], values[1])
        )

        development_blocks = feature_mode_blocks(
            final_development_full, input_dimension, mode
        )
        test_blocks = feature_mode_blocks(final_test_full, input_dimension, mode)
        gram, rhs = normal_equations(
            development_blocks, final_scaled["development"], washout
        )
        final_wout = solve_readout(gram, rhs, regularization)
        development_prediction = raw_predictions(
            final_wout,
            development_blocks,
            final_scaled["development"],
            final_target_scaler,
        )
        test_prediction = raw_predictions(
            final_wout,
            test_blocks,
            final_scaled["test_locked"],
            final_target_scaler,
        )
        development_metric = aggregate_raw_metrics(
            development_prediction, raw["development"], washout
        )
        test_metric = aggregate_raw_metrics(
            test_prediction, raw["test_locked"], washout
        )
        rows.append(
            {
                "feature_mode": mode,
                "feature_count": int(development_blocks[0].shape[1]),
                "regularization": float(regularization),
                "validation_scaled_mse": float(score),
                "validation_scaled_rmse": float(np.sqrt(score)),
                "validation_rmse_nm": float(validation_metric["rmse"]),
                "validation_r2": float(validation_metric["r2"]),
                "development_rmse_nm": float(development_metric["rmse"]),
                "development_r2": float(development_metric["r2"]),
                "test_rmse_nm": float(test_metric["rmse"]),
                "test_mae_nm": float(test_metric["mae"]),
                "test_r2": float(test_metric["r2"]),
                "readout_frobenius_norm": float(np.linalg.norm(final_wout)),
            }
        )
    return pd.DataFrame(rows)


def plot_feature_ablation(metrics: pd.DataFrame, output: Path) -> None:
    labels = {
        "input_only": "Input only",
        "reservoir_only": "Reservoir only",
        "full_esn": "Full ESN",
    }
    x = np.arange(len(metrics))
    width = 0.38
    figure, axis = plt.subplots(figsize=(9, 5.2))
    axis.bar(
        x - width / 2,
        metrics["validation_rmse_nm"],
        width,
        label="validation",
    )
    axis.bar(x + width / 2, metrics["test_rmse_nm"], width, label="test locked")
    axis.set_xticks(x, [labels[value] for value in metrics["feature_mode"]])
    axis.set_ylabel("Torque RMSE [N m]")
    axis.set_title("Does the selected reservoir add predictive information?")
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def save_model(
    path: Path,
    esn,
    wout: np.ndarray,
    winner: pd.Series,
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    layout: ColumnLayout,
) -> None:
    np.savez_compressed(
        path,
        format_version=np.asarray(2),
        model_name=np.asarray("screened_reservoir_torque_esn_100ms"),
        Win=esn.Win,
        Wb=esn.Wb,
        Wr=esn.Wr.toarray(),
        Wout=wout,
        candidate_id=np.asarray(int(winner["candidate_id"])),
        screening_status=np.asarray(str(winner["screening_status"])),
        pareto_core=np.asarray(bool(winner["pareto_core"])),
        reservoir_size=np.asarray(int(winner["reservoir_size"])),
        seed=np.asarray(int(winner["seed"])),
        regularization=np.asarray(float(winner["regularization"])),
        spectral_radius=np.asarray(float(winner["spectral_radius"])),
        leak_rate=np.asarray(float(winner["leak_rate"])),
        input_scaling=np.asarray(float(winner["input_scaling"])),
        connectivity=np.asarray(float(winner["connectivity"])),
        bias_scaling=np.asarray(float(winner["bias_scaling"])),
        input_dimension=np.asarray(2 * EXPECTED_JOINTS),
        output_dimension=np.asarray(EXPECTED_JOINTS),
        washout_frames=np.asarray(WASHOUT_FRAMES),
        washout_seconds=np.asarray(WASHOUT_SECONDS),
        sample_rate_hz=np.asarray(SAMPLE_RATE_HZ),
        future_horizon_seconds=np.asarray(FUTURE_HORIZON_SECONDS),
        future_offset_frames=np.asarray(FUTURE_OFFSET_FRAMES),
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(layout.qpos),
        tau_cols=np.asarray(layout.torque),
        joint_names=np.asarray(layout.joint_names),
        input_layout=np.asarray(["qpos(t)", "qpos(t+0.1s)"]),
        target_layout=np.asarray("tau_inverse(t)"),
    )


def export_candidate_models(
    output_dir: Path,
    best_by_candidate: pd.DataFrame,
    scaled_development: list[Trajectory],
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    layout: ColumnLayout,
    washout: int = WASHOUT_FRAMES,
) -> pd.DataFrame:
    """Refit and export one deployable model per retained reservoir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    for _, row in best_by_candidate.sort_values("candidate_id").iterrows():
        esn = make_esn(candidate_config(row), 2 * EXPECTED_JOINTS)
        blocks = feature_blocks(esn, scaled_development)
        gram, rhs = normal_equations(blocks, scaled_development, washout)
        wout = solve_readout(gram, rhs, float(row["regularization"]))
        esn.Wout = wout

        status = str(row["screening_status"]).lower()
        filename = f"candidate_{int(row['candidate_id']):04d}_{status}.npz"
        model_path = output_dir / filename
        save_model(
            model_path,
            esn,
            wout,
            row,
            input_scaler,
            target_scaler,
            layout,
        )
        manifest_row = row.to_dict()
        manifest_row.update(
            {
                "final_readout_frobenius_norm": float(np.linalg.norm(wout)),
                "model_file": str(Path(output_dir.name) / filename),
                "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            }
        )
        manifest_rows.append(manifest_row)

    manifest = pd.DataFrame(manifest_rows).sort_values("validation_rank")
    if len(manifest) != len(best_by_candidate):
        raise RuntimeError("Candidate model export count does not match manifest")
    return manifest.reset_index(drop=True)


def save_file_splits(
    path: Path,
    files_by_split: dict[str, list[Path]],
    raw: dict[str, list[Trajectory]],
) -> None:
    loaded = {
        item.path: item
        for split in ("development", "test_locked")
        for item in raw[split]
    }
    rows = []
    for split in ("seed_train", "validation", "test_locked"):
        for source in files_by_split[split]:
            trajectory = loaded[source]
            rows.append(
                {
                    "split": split,
                    "file": source.name,
                    "raw_rows": len(trajectory.inputs) + FUTURE_OFFSET_FRAMES,
                    "aligned_samples": len(trajectory.inputs),
                    "usable_after_washout": len(trajectory.inputs) - WASHOUT_FRAMES,
                    "duration_seconds": float(
                        trajectory.source_time[-1] - trajectory.source_time[0]
                    ),
                    "source_timestamp_reconstructed": (
                        trajectory.source_timestamp_reconstructed
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_report(
    path: Path,
    candidates: pd.DataFrame,
    best_by_candidate: pd.DataFrame,
    winner: pd.Series,
    development_metrics: dict[str, float | int],
    test_metrics: dict[str, float | int],
    ablation: pd.DataFrame,
) -> None:
    status_summary = best_by_candidate.groupby("screening_status")[
        "validation_scaled_rmse"
    ].agg(["count", "median", "min"])
    structural_columns = [
        "drive_energy_motion",
        "effective_participation_motion",
        "saturation_motion",
        "response_effective_rank_motion",
        "espi_settling_1pct_seconds",
    ]
    structural_correlations = best_by_candidate[
        [*structural_columns, "validation_scaled_rmse"]
    ].corr(method="spearman")["validation_scaled_rmse"]
    comparison_lines = [
        "| status | count | median validation scaled RMSE | best validation scaled RMSE |",
        "|---|---:|---:|---:|",
    ]
    for status, values in status_summary.iterrows():
        comparison_lines.append(
            f"| {status} | {int(values['count'])} | {values['median']:.6g} | {values['min']:.6g} |"
        )
    ablation_lines = [
        "| feature mode | regularization | validation RMSE [N m] | locked-test RMSE [N m] | locked-test R2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, values in ablation.iterrows():
        ablation_lines.append(
            f"| {values['feature_mode']} | {values['regularization']:g} | "
            f"{values['validation_rmse_nm']:.6g} | {values['test_rmse_nm']:.6g} | "
            f"{values['test_r2']:.6g} |"
        )
    lines = [
        "# Screened 100 ms Reservoir Torque Training",
        "",
        "## Protocol",
        "",
        "- Input: `[q(t), q(t+0.1s)]` for 12 non-thumb, non-joint0 joints.",
        "- Target: current inverse-dynamics torque `tau_inverse(t)`.",
        f"- Candidates: {len(candidates)} (PASS+Pareto union REVIEW).",
        f"- Uniform per-trajectory washout: {WASHOUT_SECONDS:.1f} s ({WASHOUT_FRAMES} frames).",
        "- Seven trajectories train candidate readouts; two select reservoir and Ridge regularization.",
        "- The winning readout is refit on all nine development trajectories before one locked-test evaluation.",
        "",
        "## Winner",
        "",
        f"- Candidate: {int(winner['candidate_id'])} ({winner['screening_status']}).",
        f"- Reservoir size: {int(winner['reservoir_size'])}.",
        f"- Ridge regularization: {float(winner['regularization']):g}.",
        f"- Validation scaled RMSE: {float(winner['validation_scaled_rmse']):.6g}.",
        f"- Development torque RMSE: {float(development_metrics['rmse']):.6g} N m.",
        f"- Locked-test torque RMSE: {float(test_metrics['rmse']):.6g} N m.",
        f"- Locked-test torque MAE: {float(test_metrics['mae']):.6g} N m.",
        f"- Locked-test R2: {float(test_metrics['r2']):.6g}.",
        "",
        "## Status Comparison",
        "",
        *comparison_lines,
        "",
        "## Structural Metrics versus Validation Error",
        "",
        *[
            f"- Spearman({column}, validation scaled RMSE): {structural_correlations[column]:.4f}."
            for column in structural_columns
        ],
        "",
        "## Feature Ablation",
        "",
        *ablation_lines,
        "",
        "Test results describe offline inverse-torque prediction only; they do not establish closed-loop stability.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--screening-dir", type=Path, default=DEFAULT_SCREENING_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--regularizations",
        type=float,
        nargs="+",
        default=list(REGULARIZATIONS),
        help="Ridge values evaluated for every retained reservoir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regularizations = tuple(dict.fromkeys(float(value) for value in args.regularizations))
    if not regularizations or any(value <= 0.0 for value in regularizations):
        raise ValueError("All regularization candidates must be positive")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.results_dir / "visualizations"
    figures_dir.mkdir(parents=True, exist_ok=True)

    files_by_split = split_files(args.data_dir)
    layout = selected_columns(files_by_split["development"][0])
    for path in [*files_by_split["development"], *files_by_split["test_locked"]]:
        if selected_columns(path) != layout:
            raise ValueError(f"Joint column order differs in {path}")
    raw = load_splits(files_by_split, layout)
    candidates = selected_candidate_rows(args.screening_dir / "candidate_diagnostics.csv")

    print(f"Selected candidate reservoirs: {len(candidates)}")
    print(candidates["screening_status"].value_counts().to_string())
    print(
        f"Files: seed_train={len(raw['seed_train'])}, validation={len(raw['validation'])}, "
        f"test_locked={len(raw['test_locked'])}"
    )

    selection_scaled, _, selection_target_scaler = standardize_splits(raw, "seed_train")
    trials, best_by_candidate = evaluate_candidates(
        candidates,
        selection_scaled,
        selection_target_scaler,
        regularizations,
        WASHOUT_FRAMES,
    )
    winner = best_by_candidate.iloc[0]

    final_scaled, input_scaler, target_scaler = standardize_splits(raw, "development")
    winner_config = candidate_config(winner)
    esn = make_esn(winner_config, 2 * EXPECTED_JOINTS)
    development_blocks = feature_blocks(esn, final_scaled["development"])
    gram, rhs = normal_equations(
        development_blocks, final_scaled["development"], WASHOUT_FRAMES
    )
    wout = solve_readout(gram, rhs, float(winner["regularization"]))
    esn.Wout = wout
    test_blocks = feature_blocks(esn, final_scaled["test_locked"])

    development_predictions = raw_predictions(
        wout, development_blocks, final_scaled["development"], target_scaler
    )
    test_predictions = raw_predictions(
        wout, test_blocks, final_scaled["test_locked"], target_scaler
    )
    development_raw = raw["development"]
    test_raw = raw["test_locked"]
    development_metrics = aggregate_raw_metrics(
        development_predictions, development_raw, WASHOUT_FRAMES
    )
    test_metrics = aggregate_raw_metrics(
        test_predictions, test_raw, WASHOUT_FRAMES
    )
    ablation = evaluate_feature_ablation(
        winner,
        selection_scaled,
        selection_target_scaler,
        final_scaled,
        target_scaler,
        raw,
        regularizations,
        WASHOUT_FRAMES,
    )

    trials.to_csv(args.results_dir / "regularization_trials.csv", index=False)
    best_by_candidate.to_csv(args.results_dir / "candidate_validation_results.csv", index=False)
    trials.groupby("regularization", as_index=False).agg(
        reservoir_count=("candidate_id", "nunique"),
        best_validation_scaled_rmse=("validation_scaled_rmse", "min"),
        median_validation_scaled_rmse=("validation_scaled_rmse", "median"),
        mean_validation_scaled_rmse=("validation_scaled_rmse", "mean"),
    ).sort_values("best_validation_scaled_rmse").to_csv(
        args.results_dir / "regularization_summary.csv", index=False
    )
    trajectory_metrics = pd.concat(
        [
            trajectory_metric_rows(
                "development", development_raw, development_predictions, WASHOUT_FRAMES
            ),
            trajectory_metric_rows(
                "test_locked", test_raw, test_predictions, WASHOUT_FRAMES
            ),
        ],
        ignore_index=True,
    )
    trajectory_metrics.to_csv(args.results_dir / "trajectory_metrics.csv", index=False)
    joint_metrics = pd.concat(
        [
            joint_metric_rows(
                "development", development_raw, development_predictions, layout, WASHOUT_FRAMES
            ),
            joint_metric_rows(
                "test_locked", test_raw, test_predictions, layout, WASHOUT_FRAMES
            ),
        ],
        ignore_index=True,
    )
    joint_metrics.to_csv(args.results_dir / "joint_metrics.csv", index=False)
    ablation.to_csv(args.results_dir / "feature_ablation.csv", index=False)
    prediction_frame(test_raw, test_predictions, layout, WASHOUT_FRAMES).to_csv(
        args.results_dir / "test_predictions.csv.gz", index=False
    )
    save_file_splits(args.results_dir / "file_splits.csv", files_by_split, raw)
    candidate_models_dir = args.results_dir / "candidate_models"
    model_manifest = export_candidate_models(
        candidate_models_dir,
        best_by_candidate,
        final_scaled["development"],
        input_scaler,
        target_scaler,
        layout,
        WASHOUT_FRAMES,
    )
    manifest_path = args.results_dir / "all_models_manifest.csv"
    model_manifest.to_csv(manifest_path, index=False)
    winner_manifest = model_manifest.loc[
        model_manifest["candidate_id"].eq(int(winner["candidate_id"]))
    ].iloc[0]
    winner_export_path = args.results_dir / str(winner_manifest["model_file"])
    model_path = args.results_dir / "screened_reservoir_torque_esn_100ms_model.npz"
    shutil.copyfile(winner_export_path, model_path)

    plot_candidate_ranking(best_by_candidate, figures_dir / "candidate_validation_ranking.png")
    plot_regularization(trials, figures_dir / "regularization_effect.png")
    plot_structural_relationships(
        best_by_candidate, figures_dir / "structural_metrics_vs_torque_error.png"
    )
    plot_test_predictions(test_raw, test_predictions, layout, figures_dir / "test_predictions.png")
    plot_joint_metrics(joint_metrics, figures_dir / "joint_test_metrics.png")
    plot_feature_ablation(ablation, figures_dir / "feature_ablation.png")

    summary = {
        "model": "screened_reservoir_torque_esn_100ms",
        "relationship": "[q(t), q(t+0.1s)] -> tau_inverse(t)",
        "data_dir": str(args.data_dir),
        "screening_dir": str(args.screening_dir),
        "candidate_rule": "PASS and pareto_core, union REVIEW",
        "candidate_count": int(len(candidates)),
        "candidate_status_counts": {
            str(key): int(value)
            for key, value in candidates["screening_status"].value_counts().items()
        },
        "regularization_values": list(regularizations),
        "selection_trial_count": int(len(trials)),
        "selection_rule": "minimum validation scaled MSE; locked test unused for selection",
        "exported_model_count": int(len(model_manifest)),
        "all_models_manifest": str(manifest_path),
        "candidate_models_dir": str(candidate_models_dir),
        "file_counts": {
            name: len(files_by_split[name])
            for name in ("seed_train", "validation", "development", "test_locked")
        },
        "timestamp_reconstruction": {
            "file_count": int(
                sum(
                    item.source_timestamp_reconstructed
                    for item in raw["development"] + raw["test_locked"]
                )
            ),
            "method": "100 Hz frame index for an appended hold tail with constant sim_time",
            "source_csv_files_modified": False,
        },
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "future_horizon_seconds": FUTURE_HORIZON_SECONDS,
        "future_offset_frames": FUTURE_OFFSET_FRAMES,
        "washout_seconds": WASHOUT_SECONDS,
        "washout_frames": WASHOUT_FRAMES,
        "input_dimension": 2 * EXPECTED_JOINTS,
        "output_dimension": EXPECTED_JOINTS,
        "joint_names": layout.joint_names,
        "excluded_joints": ["all thumb joints", "all joint0"],
        "winner": {
            key: (
                int(winner[key])
                if key in {"candidate_id", "reservoir_size", "seed"}
                else bool(winner[key])
                if key == "pareto_core"
                else str(winner[key])
                if key == "screening_status"
                else float(winner[key])
            )
            for key in (
                "candidate_id",
                "screening_status",
                "pareto_core",
                "reservoir_size",
                "seed",
                "regularization",
                "spectral_radius",
                "leak_rate",
                "input_scaling",
                "connectivity",
                "bias_scaling",
                "validation_scaled_mse",
                "validation_scaled_rmse",
                "validation_rmse_nm",
                "validation_mae_nm",
                "validation_r2",
            )
        },
        "development": development_metrics,
        "test_locked": test_metrics,
        "structural_validation_spearman": {
            column: float(value)
            for column, value in best_by_candidate[
                [
                    "drive_energy_motion",
                    "effective_participation_motion",
                    "saturation_motion",
                    "response_effective_rank_motion",
                    "espi_settling_1pct_seconds",
                    "validation_scaled_rmse",
                ]
            ]
            .corr(method="spearman")["validation_scaled_rmse"]
            .drop("validation_scaled_rmse")
            .items()
        },
        "feature_ablation": ablation.to_dict(orient="records"),
        "model_path": str(model_path),
        "winner_candidate_model_path": str(winner_export_path),
        "limitations": [
            "Offline inverse-torque prediction does not establish closed-loop stability.",
            "The input omits explicit velocity, acceleration, and contact state.",
        ],
    }
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_report(
        args.results_dir / "report.md",
        candidates,
        best_by_candidate,
        winner,
        development_metrics,
        test_metrics,
        ablation,
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved supervised training results to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
