"""Torque-free diagnostics for reservoirs driven by 100 ms future poses.

This experiment observes candidate reservoirs under the task input
``[q(t), q(t + 0.1 s)]``. It deliberately does not train a torque readout,
define screening thresholds, or select a best candidate.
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


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "movement_without_thumb_joint0_100hz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "reservoir_diagnostics_100ms"
SAMPLE_RATE_HZ = 100.0
FUTURE_HORIZON_SECONDS = 0.1
FUTURE_OFFSET_FRAMES = 10
EXPECTED_JOINTS = 12
SEED_TRAIN_FILES = 7
VALIDATION_FILES = 2
SEARCH_SEED = 20260823
BIAS_SCALING = 0.1

RESERVOIR_SIZES = (50, 75, 100, 150)
SPECTRAL_RADII = (0.3, 0.6, 0.9, 1.2)
LEAK_DTS = (0.05, 0.1, 0.3, 0.5)
INPUT_SCALINGS = (0.03, 0.1, 0.3, 1.0)
CONNECTIVITIES = (0.05, 0.1, 0.2)


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0.0] = 1.0
        return cls(mean, std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass(frozen=True)
class PoseTrajectory:
    path: Path
    time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    inputs: np.ndarray


@dataclass(frozen=True)
class ReservoirRun:
    states: np.ndarray
    activations: np.ndarray
    input_energy: float
    recurrent_energy: float
    bias_energy: float


def is_selected_joint_column(column: str, prefix: str) -> bool:
    if not column.startswith(prefix):
        return False
    joint_name = column.removeprefix(prefix)
    return not joint_name.startswith("thumb_") and not joint_name.endswith("joint0")


def selected_columns(path: Path) -> tuple[list[str], list[str]]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    qpos = [name for name in columns if is_selected_joint_column(name, "qpos_")]
    column_set = set(columns)
    qvel = [f"qvel_{name.removeprefix('qpos_')}" for name in qpos]
    missing = [name for name in qvel if name not in column_set]
    if missing:
        raise ValueError(f"{path} is missing velocity columns: {missing}")
    if len(qpos) != EXPECTED_JOINTS:
        raise ValueError(
            f"Expected {EXPECTED_JOINTS} non-thumb, non-joint0 joints in {path}; "
            f"found {len(qpos)}: {qpos}"
        )
    return qpos, qvel


def load_trajectory(
    path: Path, qpos_columns: list[str], qvel_columns: list[str]
) -> PoseTrajectory:
    frame = pd.read_csv(path, usecols=["sim_time", *qpos_columns, *qvel_columns])
    if frame.isna().any().any():
        raise ValueError(f"{path} contains missing values")
    time = frame["sim_time"].to_numpy(dtype=float)
    if len(time) < 3 or np.any(np.diff(time) <= 0.0):
        raise ValueError(f"{path} must contain strictly increasing sim_time")
    sample_period = float(np.median(np.diff(time)))
    expected_period = 1.0 / SAMPLE_RATE_HZ
    if not np.isclose(sample_period, expected_period, rtol=0.0, atol=1e-8):
        raise ValueError(
            f"{path} has median dt={sample_period:.12g}s; expected {expected_period}s"
        )
    horizon = time[FUTURE_OFFSET_FRAMES:] - time[:-FUTURE_OFFSET_FRAMES]
    if not np.allclose(horizon, FUTURE_HORIZON_SECONDS, rtol=0.0, atol=1e-7):
        raise ValueError(f"{path} does not align t+0.1s at a 10-frame offset")
    qpos_all = frame[qpos_columns].to_numpy(dtype=float)
    qvel_all = frame[qvel_columns].to_numpy(dtype=float)
    qpos = qpos_all[:-FUTURE_OFFSET_FRAMES]
    qvel = qvel_all[:-FUTURE_OFFSET_FRAMES]
    inputs = np.hstack([qpos, qpos_all[FUTURE_OFFSET_FRAMES:]])
    return PoseTrajectory(path, time[:-FUTURE_OFFSET_FRAMES], qpos, qvel, inputs)


def split_files(data_dir: Path) -> dict[str, list[Path]]:
    files = sorted(data_dir.glob("*.csv"))
    minimum = SEED_TRAIN_FILES + VALIDATION_FILES + 1
    if len(files) < minimum:
        raise ValueError(f"Need at least {minimum} CSV files; found {len(files)}")
    return {
        "seed_train": files[:SEED_TRAIN_FILES],
        "validation": files[SEED_TRAIN_FILES : SEED_TRAIN_FILES + VALIDATION_FILES],
        "holdout": files[SEED_TRAIN_FILES + VALIDATION_FILES :],
    }


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def candidate_configs(count: int) -> list[dict[str, int | float]]:
    if count < 1:
        raise ValueError("Candidate count must be positive")
    rng = np.random.default_rng(SEARCH_SEED)
    configs: list[dict[str, int | float]] = []
    seen: set[tuple[int | float, ...]] = set()
    while len(configs) < count:
        config: dict[str, int | float] = {
            "reservoir_size": int(rng.choice(RESERVOIR_SIZES)),
            "seed": int(rng.integers(0, 10000)),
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


def make_esn(config: dict[str, int | float], input_dimension: int) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        inputDimension=input_dimension,
        spectralRadius=float(config["spectral_radius"]),
        dt=float(config["dt"]),
        inputScaling=float(config["input_scaling"]),
        connectivity=float(config["connectivity"]),
        biasScaling=BIAS_SCALING,
    )


def run_reservoir(
    esn: ESN, inputs: np.ndarray, initial_state: np.ndarray | None = None
) -> ReservoirRun:
    state = (
        np.zeros(esn.Nr, dtype=float)
        if initial_state is None
        else np.asarray(initial_state, dtype=float).copy()
    )
    states = np.empty((len(inputs), esn.Nr), dtype=float)
    activations = np.empty_like(states)
    input_energy = 0.0
    recurrent_energy = 0.0
    bias = esn.Wb.ravel()
    bias_energy = float(np.mean(bias**2))
    for index, value in enumerate(inputs):
        input_term = esn.Win @ value
        recurrent_term = np.asarray(esn.Wr @ state).ravel()
        activation = np.tanh(input_term + recurrent_term + bias)
        state += (-state + activation) * esn.dt
        states[index] = state
        activations[index] = activation
        input_energy += float(np.mean(input_term**2))
        recurrent_energy += float(np.mean(recurrent_term**2))
    sample_count = max(len(inputs), 1)
    return ReservoirRun(
        states,
        activations,
        input_energy / sample_count,
        recurrent_energy / sample_count,
        bias_energy,
    )


def effective_rank(values: np.ndarray) -> float:
    centered = values - values.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    energy = singular_values**2
    if float(energy.sum()) == 0.0:
        return 0.0
    probabilities = energy[energy > 0.0] / energy.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def participation_fraction(node_energy: np.ndarray) -> float:
    total = float(node_energy.sum())
    denominator = float(len(node_energy) * np.sum(node_energy**2))
    return 0.0 if denominator == 0.0 else total**2 / denominator


def diagnostic_metrics(real: ReservoirRun, zero: ReservoirRun) -> dict[str, float]:
    driven = real.states - zero.states
    driven_node_energy = np.mean(driven**2, axis=0)
    rank = effective_rank(real.states)
    return {
        "input_driven_energy": float(np.mean(driven**2)),
        "driven_node_fraction": participation_fraction(driven_node_energy),
        "activation_saturation_fraction": float(
            np.mean(np.abs(real.activations) > 0.95)
        ),
        "median_state_std": float(np.median(np.std(real.states, axis=0))),
        "state_effective_rank": rank,
        "normalized_effective_rank": rank / real.states.shape[1],
        "input_term_energy": real.input_energy,
        "recurrent_term_energy": real.recurrent_energy,
        "bias_term_energy": real.bias_energy,
        "recurrent_to_input_energy": real.recurrent_energy
        / (real.input_energy + np.finfo(float).eps),
    }


def espi_curve(
    esn: ESN,
    inputs: np.ndarray,
    initial_state_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    baseline = run_reservoir(esn, inputs).states
    errors = []
    for _ in range(initial_state_count):
        initial_state = rng.uniform(-1.0, 1.0, esn.Nr)
        alternative = run_reservoir(esn, inputs, initial_state).states
        errors.append(np.mean((alternative - baseline) ** 2, axis=1))
    return np.mean(errors, axis=0)


def first_index_below(values: np.ndarray, threshold: float) -> int | None:
    indices = np.flatnonzero(values <= threshold)
    return None if len(indices) == 0 else int(indices[0])


def principal_components(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = values - values.mean(axis=0, keepdims=True)
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values**2
    return variance / variance.sum(), components


def evaluate_candidates(
    configs: list[dict[str, int | float]],
    train_inputs: list[np.ndarray],
    espi_inputs: np.ndarray,
    initial_state_count: int,
) -> tuple[pd.DataFrame, dict[int, np.ndarray], dict[int, np.ndarray]]:
    rows: list[dict[str, int | float]] = []
    curves: dict[int, np.ndarray] = {}
    driven_examples: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(SEARCH_SEED + 1)
    input_dimension = train_inputs[0].shape[1]

    for candidate_id, config in enumerate(configs, start=1):
        esn = make_esn(config, input_dimension)
        real_runs = [run_reservoir(esn, values) for values in train_inputs]
        zero_runs = [run_reservoir(esn, np.zeros_like(values)) for values in train_inputs]
        real = ReservoirRun(
            stack(run.states for run in real_runs),
            stack(run.activations for run in real_runs),
            float(np.mean([run.input_energy for run in real_runs])),
            float(np.mean([run.recurrent_energy for run in real_runs])),
            real_runs[0].bias_energy,
        )
        zero = ReservoirRun(
            stack(run.states for run in zero_runs),
            stack(run.activations for run in zero_runs),
            0.0,
            float(np.mean([run.recurrent_energy for run in zero_runs])),
            zero_runs[0].bias_energy,
        )
        metrics = diagnostic_metrics(real, zero)
        curve = espi_curve(esn, espi_inputs, initial_state_count, rng)
        relative_curve = curve / max(float(curve[0]), np.finfo(float).eps)
        convergence = first_index_below(relative_curve, 0.01)
        rows.append(
            {
                "candidate_id": candidate_id,
                **config,
                **metrics,
                "espi_100ms": float(curve[min(9, len(curve) - 1)]),
                "espi_500ms": float(curve[min(49, len(curve) - 1)]),
                "espi_1s": float(curve[min(99, len(curve) - 1)]),
                "espi_relative_1s": float(relative_curve[min(99, len(curve) - 1)]),
                "espi_convergence_seconds": (
                    np.nan if convergence is None else convergence / SAMPLE_RATE_HZ
                ),
            }
        )
        curves[candidate_id] = curve
        driven_examples[candidate_id] = real_runs[0].states - zero_runs[0].states
        print(
            f"Candidate {candidate_id:02d}/{len(configs)}: "
            f"participation={metrics['driven_node_fraction']:.3f}, "
            f"rank={metrics['normalized_effective_rank']:.3f}, "
            f"saturation={metrics['activation_saturation_fraction']:.3f}",
            flush=True,
        )
    return pd.DataFrame(rows), curves, driven_examples


def save_file_splits(
    files_by_split: dict[str, list[Path]],
    trajectories: dict[Path, PoseTrajectory],
    output: Path,
) -> None:
    rows = []
    for split, paths in files_by_split.items():
        for path in paths:
            trajectory = trajectories[path]
            rows.append(
                {
                    "split": split,
                    "file": path.name,
                    "aligned_samples": len(trajectory.inputs),
                    "duration_seconds": float(trajectory.time[-1] - trajectory.time[0]),
                }
            )
    pd.DataFrame(rows).to_csv(output, index=False)


def plot_data_overview(
    trajectory: PoseTrajectory, joint_names: list[str], output: Path
) -> None:
    future = trajectory.inputs[:, EXPECTED_JOINTS:]
    delta = future - trajectory.qpos
    time = trajectory.time - trajectory.time[0]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for index, name in enumerate(joint_names):
        axes[0].plot(time, trajectory.qpos[:, index], linewidth=1.0, label=name)
        axes[1].plot(time, delta[:, index], linewidth=1.0)
    axes[0].set_title("Representative 100 Hz joint trajectory")
    axes[0].set_ylabel("q(t) [rad]")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].set_ylabel("q(t+0.1s) - q(t) [rad]")
    axes[1].set_xlabel("Time [s]")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_joint_correlations(delta: np.ndarray, joint_names: list[str], output: Path) -> None:
    correlation = np.corrcoef(delta, rowvar=False)
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    positions = np.arange(len(joint_names))
    axis.set_xticks(positions, joint_names, rotation=45, ha="right")
    axis.set_yticks(positions, joint_names)
    axis.set_title("Correlation of 100 ms joint displacement")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_motion_pca(
    explained: np.ndarray,
    components: np.ndarray,
    joint_names: list[str],
    output: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    indices = np.arange(1, len(explained) + 1)
    axes[0].bar(indices, explained, color="tab:blue")
    axes[0].plot(indices, np.cumsum(explained), color="tab:red", marker="o")
    axes[0].set_xlabel("PCA mode")
    axes[0].set_ylabel("Explained / cumulative variance")
    axes[0].set_ylim(0.0, 1.05)
    x = np.arange(len(joint_names))
    width = 0.25
    for mode in range(min(3, len(components))):
        axes[1].bar(x + (mode - 1) * width, components[mode], width, label=f"mode {mode + 1}")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_xticks(x, joint_names, rotation=45, ha="right")
    axes[1].set_ylabel("PCA loading")
    axes[1].set_title("Exploratory modes, not a screening rule")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def representative_ids(metrics: pd.DataFrame) -> list[int]:
    ordered = metrics.sort_values("driven_node_fraction")
    positions = sorted({0, len(ordered) // 2, len(ordered) - 1})
    return [int(ordered.iloc[position]["candidate_id"]) for position in positions]


def plot_candidate_metrics(metrics: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    first = axes[0].scatter(
        metrics["driven_node_fraction"],
        metrics["normalized_effective_rank"],
        c=metrics["activation_saturation_fraction"],
        cmap="viridis",
        s=60,
    )
    axes[0].set_xlabel("Input-driven node participation fraction")
    axes[0].set_ylabel("Normalized state effective rank")
    axes[0].set_title("Candidate response and state richness")
    figure.colorbar(first, ax=axes[0], label="tanh saturation fraction")
    second = axes[1].scatter(
        metrics["recurrent_to_input_energy"],
        metrics["espi_relative_1s"],
        c=metrics["spectral_radius"],
        cmap="plasma",
        s=60,
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Recurrent/input term energy")
    axes[1].set_ylabel("Relative initial-state MSE at 1 s")
    axes[1].set_title("Recurrence and initial-state forgetting")
    figure.colorbar(second, ax=axes[1], label="Spectral radius")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_espi(metrics: pd.DataFrame, curves: dict[int, np.ndarray], output: Path) -> None:
    selected = set(representative_ids(metrics))
    figure, axis = plt.subplots(figsize=(11, 5))
    for candidate_id, curve in curves.items():
        relative = curve / max(float(curve[0]), np.finfo(float).eps)
        time = np.arange(len(curve)) / SAMPLE_RATE_HZ
        if candidate_id in selected:
            axis.plot(time, relative, linewidth=2.0, label=f"candidate {candidate_id}")
        else:
            axis.plot(time, relative, color="0.75", linewidth=0.7, alpha=0.6)
    axis.axhline(0.01, color="black", linestyle="--", linewidth=1.0, label="1%")
    axis.set_yscale("log")
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Relative initial-state MSE")
    axis.set_title("ESPI decay under identical joint input")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_driven_states(
    metrics: pd.DataFrame, examples: dict[int, np.ndarray], output: Path
) -> None:
    selected = representative_ids(metrics)
    figure, axes = plt.subplots(len(selected), 1, figsize=(13, 8), squeeze=False)
    for axis, candidate_id in zip(axes[:, 0], selected):
        values = examples[candidate_id]
        stride = max(1, len(values) // 700)
        limit = float(np.percentile(np.abs(values), 99))
        image = axis.imshow(
            values[::stride].T,
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )
        row = metrics.loc[metrics["candidate_id"] == candidate_id].iloc[0]
        axis.set_ylabel(f"candidate {candidate_id}\nnode")
        axis.set_title(
            f"participation={row['driven_node_fraction']:.3f}, "
            f"rank={row['normalized_effective_rank']:.3f}, "
            f"saturation={row['activation_saturation_fraction']:.3f}",
            fontsize=10,
        )
        figure.colorbar(image, ax=axis, fraction=0.02, pad=0.01)
    axes[-1, 0].set_xlabel("Downsampled time index")
    figure.suptitle("Input-driven state: real-input state minus zero-input state")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--candidate-count", type=int, default=24)
    parser.add_argument("--espi-seconds", type=float, default=3.0)
    parser.add_argument("--espi-initial-states", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.espi_seconds < 1.0:
        raise ValueError("--espi-seconds must be at least 1.0")
    if args.espi_initial_states < 1:
        raise ValueError("--espi-initial-states must be positive")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.results_dir / "visualizations"
    figures_dir.mkdir(parents=True, exist_ok=True)

    files_by_split = split_files(args.data_dir)
    all_files = [path for paths in files_by_split.values() for path in paths]
    qpos_columns, qvel_columns = selected_columns(all_files[0])
    trajectories = {
        path: load_trajectory(path, qpos_columns, qvel_columns) for path in all_files
    }
    for path in all_files[1:]:
        if selected_columns(path) != (qpos_columns, qvel_columns):
            raise ValueError(f"Joint column order differs in {path}")

    seed_train = [trajectories[path] for path in files_by_split["seed_train"]]
    input_scaler = Standardizer.fit(stack(item.inputs for item in seed_train))
    train_inputs = [input_scaler.transform(item.inputs) for item in seed_train]
    espi_sample_count = min(
        int(round(args.espi_seconds * SAMPLE_RATE_HZ)), len(train_inputs[0])
    )

    configs = candidate_configs(args.candidate_count)
    metrics, curves, examples = evaluate_candidates(
        configs,
        train_inputs,
        train_inputs[0][:espi_sample_count],
        args.espi_initial_states,
    )
    metrics.to_csv(args.results_dir / "candidate_diagnostics.csv", index=False)
    save_file_splits(files_by_split, trajectories, args.results_dir / "file_splits.csv")

    delta = stack(
        item.inputs[:, EXPECTED_JOINTS:] - item.inputs[:, :EXPECTED_JOINTS]
        for item in seed_train
    )
    delta_scaler = Standardizer.fit(delta)
    explained, components = principal_components(delta_scaler.transform(delta))
    pd.DataFrame(
        {
            "mode": np.arange(1, len(explained) + 1),
            "explained_variance": explained,
            "cumulative_variance": np.cumsum(explained),
        }
    ).to_csv(args.results_dir / "joint_motion_pca.csv", index=False)
    joint_names = [name.removeprefix("qpos_") for name in qpos_columns]

    plot_data_overview(seed_train[0], joint_names, figures_dir / "data_overview.png")
    plot_joint_correlations(delta, joint_names, figures_dir / "joint_correlation.png")
    plot_motion_pca(explained, components, joint_names, figures_dir / "motion_pca.png")
    plot_candidate_metrics(metrics, figures_dir / "candidate_metrics.png")
    plot_espi(metrics, curves, figures_dir / "espi_decay.png")
    plot_driven_states(metrics, examples, figures_dir / "driven_state_heatmaps.png")

    summary = {
        "analysis": "torque-free reservoir diagnostics; no candidate selected",
        "input_relationship": "[q(t), q(t+0.1s)]",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "future_horizon_seconds": FUTURE_HORIZON_SECONDS,
        "future_offset_frames": FUTURE_OFFSET_FRAMES,
        "joint_names": joint_names,
        "input_dimension": 2 * len(joint_names),
        "file_counts": {name: len(paths) for name, paths in files_by_split.items()},
        "candidate_count": len(metrics),
        "espi_seconds": espi_sample_count / SAMPLE_RATE_HZ,
        "espi_initial_state_count": args.espi_initial_states,
        "selection_rule": None,
        "notes": [
            "No torque targets are required or read.",
            "No per-input-channel perturbation or coverage metric is computed.",
            "PCA and correlations are exploratory and do not rank candidates.",
            "Only seed_train trajectories drive candidate diagnostics.",
            "Validation and holdout trajectories are not used for selection.",
        ],
    }
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved diagnostics to {args.results_dir}")


if __name__ == "__main__":
    main()
