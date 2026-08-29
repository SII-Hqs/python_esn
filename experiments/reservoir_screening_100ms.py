"""Training-free reservoir screening for 100 ms future-pose hand control.

The task input is ``[q(t), q(t + 0.1 s)]`` for the 12 non-thumb,
non-joint0 finger joints. This experiment does not require torque labels and
does not choose a final controller. It measures whether each random reservoir
has sufficiently distributed, non-saturated, diverse, and reproducible
responses under the real coupled hand trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ESN import ESN


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "movement_without_thumb_joint0_100hz"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "reservoir_screening_100ms"
SAMPLE_RATE_HZ = 100.0
SAMPLE_PERIOD_SECONDS = 1.0 / SAMPLE_RATE_HZ
FUTURE_HORIZON_SECONDS = 0.1
FUTURE_OFFSET_FRAMES = 10
EXPECTED_JOINTS = 12
DEVELOPMENT_FILES = 9
TEST_FILES = 3
SEARCH_SEED = 20260824

RESERVOIR_SIZES = (50, 75, 100, 150)
CONTROL_INPUT_SCALINGS = (0.03, 1.0)
CONTROL_SPECTRAL_RADII = (0.3, 1.2)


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


@dataclass(frozen=True)
class PoseTrajectory:
    path: Path
    time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    inputs: np.ndarray
    delta_q: np.ndarray
    source_timestamp_reconstructed: bool


@dataclass(frozen=True)
class ReservoirRun:
    states: np.ndarray
    activations: np.ndarray
    input_contribution: np.ndarray
    input_power: np.ndarray
    recurrent_power: np.ndarray


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def is_selected_joint_column(column: str, prefix: str) -> bool:
    if not column.startswith(prefix):
        return False
    joint_name = column.removeprefix(prefix)
    return not joint_name.startswith("thumb_") and not joint_name.endswith("joint0")


def selected_columns(path: Path) -> tuple[list[str], list[str]]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    qpos = [name for name in columns if is_selected_joint_column(name, "qpos_")]
    qvel = [f"qvel_{name.removeprefix('qpos_')}" for name in qpos]
    missing = [name for name in qvel if name not in columns]
    if missing:
        raise ValueError(f"{path} is missing velocity columns: {missing}")
    if len(qpos) != EXPECTED_JOINTS:
        raise ValueError(
            f"Expected {EXPECTED_JOINTS} non-thumb, non-joint0 joints in {path}; "
            f"found {len(qpos)}: {qpos}"
        )
    return qpos, qvel


def validated_sample_time(time: np.ndarray, path: Path) -> tuple[np.ndarray, bool]:
    """Validate 100 Hz time, repairing only a constant timestamp in an appended tail."""
    values = np.asarray(time, dtype=float)
    if len(values) <= FUTURE_OFFSET_FRAMES or not np.all(np.isfinite(values)):
        raise ValueError(f"{path} must contain a sufficiently long finite timeline")
    differences = np.diff(values)
    regular = np.isclose(
        differences, SAMPLE_PERIOD_SECONDS, rtol=0.0, atol=1e-8
    )
    if np.all(regular):
        return values, False

    first_irregular = int(np.flatnonzero(~regular)[0])
    appended_constant_tail = (
        first_irregular > 0
        and np.all(regular[:first_irregular])
        and np.allclose(differences[first_irregular:], 0.0, rtol=0.0, atol=1e-12)
    )
    if not appended_constant_tail:
        raise ValueError(
            f"{path} must use a regular 100 Hz timeline; only a constant timestamp "
            "in an appended hold tail can be reconstructed"
        )
    reconstructed = values[0] + np.arange(len(values), dtype=float) * SAMPLE_PERIOD_SECONDS
    return reconstructed, True


def load_trajectory(
    path: Path, qpos_columns: list[str], qvel_columns: list[str]
) -> PoseTrajectory:
    columns = ["sim_time", *qpos_columns, *qvel_columns]
    frame = pd.read_csv(path, usecols=columns)
    if frame[columns].isna().any().any():
        raise ValueError(f"{path} contains missing values")
    time, timestamp_reconstructed = validated_sample_time(
        frame["sim_time"].to_numpy(dtype=float), path
    )
    horizon = time[FUTURE_OFFSET_FRAMES:] - time[:-FUTURE_OFFSET_FRAMES]
    if not np.allclose(horizon, FUTURE_HORIZON_SECONDS, rtol=0.0, atol=1e-7):
        raise ValueError(f"{path} does not align t+0.1s at a 10-frame offset")

    qpos_all = frame[qpos_columns].to_numpy(dtype=float)
    qvel_all = frame[qvel_columns].to_numpy(dtype=float)
    current = qpos_all[:-FUTURE_OFFSET_FRAMES]
    future = qpos_all[FUTURE_OFFSET_FRAMES:]
    return PoseTrajectory(
        path=path,
        time=time[:-FUTURE_OFFSET_FRAMES],
        qpos=current,
        qvel=qvel_all[:-FUTURE_OFFSET_FRAMES],
        inputs=np.hstack([current, future]),
        delta_q=future - current,
        source_timestamp_reconstructed=timestamp_reconstructed,
    )


def split_files(data_dir: Path) -> dict[str, list[Path]]:
    files = sorted(data_dir.glob("*.csv"))
    required = DEVELOPMENT_FILES + TEST_FILES
    if len(files) != required:
        raise ValueError(f"Expected exactly {required} CSV files in {data_dir}; found {len(files)}")
    return {"development": files[:DEVELOPMENT_FILES], "test_locked": files[-TEST_FILES:]}


def robust_motion_threshold(scores: np.ndarray) -> float:
    """Estimate the nonzero hold-noise ceiling without exact holds collapsing MAD."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) < 5 or not np.all(np.isfinite(values)):
        raise ValueError("Motion scores must be a finite one-dimensional array")
    zero_tolerance = max(
        np.finfo(float).eps,
        float(np.max(np.abs(values))) * 1e-12,
    )
    nonzero = values[values > zero_tolerance]
    if len(nonzero) == 0:
        return zero_tolerance
    reference = nonzero[nonzero <= np.quantile(nonzero, 0.2)]
    median = float(np.median(reference))
    mad = float(np.median(np.abs(reference - median)))
    threshold = median + 3.0 * 1.4826 * mad
    return max(threshold, zero_tolerance)


def principal_components(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = values - values.mean(axis=0, keepdims=True)
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values**2
    if float(variance.sum()) == 0.0:
        return np.zeros_like(variance), components
    return variance / variance.sum(), components


def components_for_variance(explained: np.ndarray, target: float = 0.99) -> int:
    if not 0.0 < target <= 1.0:
        raise ValueError("PCA target must be in (0, 1]")
    cumulative = np.cumsum(explained)
    reached = np.flatnonzero(cumulative >= target - 1e-12)
    return len(explained) if len(reached) == 0 else int(reached[0] + 1)


def generate_base_configs(count: int) -> list[dict[str, int | float]]:
    if count < 1:
        raise ValueError("Configuration count must be positive")
    controls: list[dict[str, int | float]] = [
        {
            "reservoir_size": 100,
            "spectral_radius": 0.6,
            "leak_rate": 0.1,
            "input_scaling": 0.03,
            "connectivity": 0.1,
            "bias_scaling": 0.1,
            "search_region": "low_input_control",
        },
        {
            "reservoir_size": 100,
            "spectral_radius": 0.6,
            "leak_rate": 0.1,
            "input_scaling": 1.0,
            "connectivity": 0.1,
            "bias_scaling": 0.1,
            "search_region": "high_input_control",
        },
        {
            "reservoir_size": 100,
            "spectral_radius": 0.3,
            "leak_rate": 0.1,
            "input_scaling": 0.15,
            "connectivity": 0.1,
            "bias_scaling": 0.1,
            "search_region": "low_radius_control",
        },
        {
            "reservoir_size": 100,
            "spectral_radius": 1.2,
            "leak_rate": 0.1,
            "input_scaling": 0.15,
            "connectivity": 0.1,
            "bias_scaling": 0.1,
            "search_region": "high_radius_control",
        },
    ]
    configs = controls[:count]
    rng = np.random.default_rng(SEARCH_SEED)
    while len(configs) < count:
        configs.append(
            {
                "reservoir_size": int(rng.choice(RESERVOIR_SIZES)),
                "spectral_radius": float(rng.uniform(0.4, 0.8)),
                "leak_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.5)))),
                "input_scaling": float(np.exp(rng.uniform(np.log(0.08), np.log(0.35)))),
                "connectivity": float(rng.uniform(0.05, 0.3)),
                "bias_scaling": float(rng.uniform(0.0, 0.15)),
                "search_region": "focused",
            }
        )
    return [{"base_config_id": index + 1, **config} for index, config in enumerate(configs)]


def expand_seeds(
    base_configs: list[dict[str, int | float]], seeds_per_config: int
) -> list[dict[str, int | float]]:
    if seeds_per_config < 1:
        raise ValueError("Seeds per configuration must be positive")
    rng = np.random.default_rng(SEARCH_SEED + 1)
    candidates: list[dict[str, int | float]] = []
    used: set[int] = set()
    for config in base_configs:
        for _ in range(seeds_per_config):
            seed = int(rng.integers(0, 2**31 - 1))
            while seed in used:
                seed = int(rng.integers(0, 2**31 - 1))
            used.add(seed)
            candidates.append(
                {"candidate_id": len(candidates) + 1, **config, "seed": seed}
            )
    return candidates


def make_esn(config: dict[str, int | float], input_dimension: int) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        inputDimension=input_dimension,
        spectralRadius=float(config["spectral_radius"]),
        dt=float(config["leak_rate"]),
        inputScaling=float(config["input_scaling"]),
        connectivity=float(config["connectivity"]),
        biasScaling=float(config["bias_scaling"]),
    )


def run_reservoir(
    esn: ESN, inputs: np.ndarray, initial_state: np.ndarray | None = None
) -> ReservoirRun:
    state = (
        np.zeros(esn.Nr, dtype=float)
        if initial_state is None
        else np.asarray(initial_state, dtype=float).copy()
    )
    if state.shape != (esn.Nr,):
        raise ValueError(f"Initial state must have shape ({esn.Nr},)")
    sample_count = len(inputs)
    states = np.empty((sample_count, esn.Nr), dtype=float)
    activations = np.empty_like(states)
    input_contribution = np.empty_like(states)
    input_power = np.empty(sample_count, dtype=float)
    recurrent_power = np.empty(sample_count, dtype=float)
    bias = esn.Wb.ravel()

    for index, value in enumerate(inputs):
        input_term = esn.Win @ value
        recurrent_term = np.asarray(esn.Wr @ state).ravel()
        activation = np.tanh(input_term + recurrent_term + bias)
        activation_without_input = np.tanh(recurrent_term + bias)
        input_contribution[index] = esn.dt * (activation - activation_without_input)
        state += esn.dt * (-state + activation)
        states[index] = state
        activations[index] = activation
        input_power[index] = float(np.mean(input_term**2))
        recurrent_power[index] = float(np.mean(recurrent_term**2))

    return ReservoirRun(
        states=states,
        activations=activations,
        input_contribution=input_contribution,
        input_power=input_power,
        recurrent_power=recurrent_power,
    )


def effective_rank(values: np.ndarray, max_rows: int = 2000) -> float:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return 0.0
    if len(matrix) > max_rows:
        indices = np.linspace(0, len(matrix) - 1, max_rows, dtype=int)
        matrix = matrix[indices]
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    energy = np.linalg.eigvalsh(centered.T @ centered)
    energy = np.clip(energy, 0.0, None)
    total = float(energy.sum())
    if total == 0.0:
        return 0.0
    probabilities = energy[energy > total * np.finfo(float).eps] / total
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def participation_fraction(node_response: np.ndarray) -> float:
    response = np.asarray(node_response, dtype=float)
    total = float(response.sum())
    denominator = float(len(response) * np.sum(response**2))
    return 0.0 if denominator == 0.0 else total**2 / denominator


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(values[mask])) if np.any(mask) else float("nan")


def trajectory_metrics(
    run: ReservoirRun,
    motion_mask: np.ndarray,
    motion_dimension_99: int,
) -> dict[str, float | int]:
    hold_mask = ~motion_mask
    driven = run.input_contribution
    if np.any(motion_mask):
        node_rms = np.sqrt(np.mean(driven[motion_mask] ** 2, axis=0))
        response_rank = effective_rank(driven[motion_mask])
        state_rank = effective_rank(run.states[motion_mask])
    else:
        node_rms = np.zeros(run.states.shape[1])
        response_rank = float("nan")
        state_rank = float("nan")

    adjacent_hold = hold_mask[1:] & hold_mask[:-1]
    state_step = np.diff(run.states, axis=0)
    hold_drift = (
        float(np.sqrt(np.mean(state_step[adjacent_hold] ** 2)))
        if np.any(adjacent_hold)
        else float("nan")
    )
    saturation = np.abs(run.activations) > 0.95
    input_power = masked_mean(run.input_power, motion_mask)
    recurrent_power = masked_mean(run.recurrent_power, motion_mask)
    return {
        "motion_samples": int(np.sum(motion_mask)),
        "hold_samples": int(np.sum(hold_mask)),
        "drive_energy_motion": float(np.mean(driven[motion_mask] ** 2))
        if np.any(motion_mask)
        else float("nan"),
        "effective_participation_motion": participation_fraction(node_rms),
        "saturation_motion": masked_mean(saturation, motion_mask),
        "saturation_hold": masked_mean(saturation, hold_mask),
        "response_effective_rank_motion": response_rank,
        "response_rank_adequacy": response_rank / max(motion_dimension_99, 1),
        "state_effective_rank_motion": state_rank,
        "normalized_state_rank_motion": state_rank / run.states.shape[1],
        "hold_state_drift": hold_drift,
        "input_term_energy_motion": input_power,
        "recurrent_term_energy_motion": recurrent_power,
        "recurrent_to_input_energy_motion": recurrent_power
        / (input_power + np.finfo(float).eps),
    }


def settling_index_below(values: np.ndarray, threshold: float) -> int | None:
    suffix_maximum = np.maximum.accumulate(np.asarray(values)[::-1])[::-1]
    indices = np.flatnonzero(suffix_maximum <= threshold)
    return None if len(indices) == 0 else int(indices[0])


def espi_relative_curve(
    esn: ESN,
    inputs_by_trajectory: list[np.ndarray],
    initial_state_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    relative_curves = []
    for inputs in inputs_by_trajectory:
        baseline = run_reservoir(esn, inputs).states
        errors = []
        for _ in range(initial_state_count):
            initial_state = rng.uniform(-1.0, 1.0, esn.Nr)
            alternative = run_reservoir(esn, inputs, initial_state).states
            errors.append(np.mean((alternative - baseline) ** 2, axis=1))
        curve = np.mean(errors, axis=0)
        relative_curves.append(curve / max(float(curve[0]), np.finfo(float).eps))
    return np.max(np.vstack(relative_curves), axis=0)


def aggregate_trajectory_metrics(rows: list[dict[str, float | int]]) -> dict[str, float]:
    frame = pd.DataFrame(rows)
    metrics = [column for column in frame.columns if column not in {"trajectory"}]
    aggregated = {column: float(frame[column].mean()) for column in metrics}
    aggregated.update(
        {
            "min_participation_trajectory": float(
                frame["effective_participation_motion"].min()
            ),
            "max_saturation_motion_trajectory": float(frame["saturation_motion"].max()),
            "max_saturation_hold_trajectory": float(frame["saturation_hold"].max()),
            "max_hold_state_drift_trajectory": float(frame["hold_state_drift"].max()),
        }
    )
    return aggregated


def pareto_mask(values: np.ndarray, maximize: tuple[bool, ...]) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(maximize):
        raise ValueError("Pareto values and direction count do not match")
    transformed = matrix.copy()
    for column, should_maximize in enumerate(maximize):
        if should_maximize:
            transformed[:, column] *= -1.0
    result = np.ones(len(transformed), dtype=bool)
    for index, row in enumerate(transformed):
        dominated = np.all(transformed <= row, axis=1) & np.any(
            transformed < row, axis=1
        )
        dominated[index] = False
        if np.any(dominated):
            result[index] = False
    return result


def apply_screening_flags(
    metrics: pd.DataFrame,
    max_saturation: float,
    max_espi_seconds: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    result = metrics.copy()
    drive_floor = float(result["drive_energy_motion"].quantile(0.05))
    result["flag_low_drive"] = result["drive_energy_motion"] <= drive_floor
    result["flag_high_saturation"] = (
        result["max_saturation_motion_trajectory"] > max_saturation
    )
    result["flag_espi_too_slow"] = (
        result["espi_settling_1pct_seconds"].isna()
        | (result["espi_settling_1pct_seconds"] > max_espi_seconds)
    )
    finite_columns = [
        "drive_energy_motion",
        "effective_participation_motion",
        "saturation_motion",
        "response_effective_rank_motion",
        "hold_state_drift",
    ]
    result["flag_nonfinite"] = ~np.isfinite(result[finite_columns]).all(axis=1)
    hard_reject = (
        result["flag_high_saturation"]
        | result["flag_espi_too_slow"]
        | result["flag_nonfinite"]
    )
    result["screening_status"] = np.where(
        hard_reject,
        "reject",
        np.where(result["flag_low_drive"], "review", "pass"),
    )
    result["pareto_core"] = False
    eligible = result["screening_status"] != "reject"
    if np.any(eligible):
        core = result.loc[
            eligible,
            [
                "effective_participation_motion",
                "saturation_motion",
                "response_rank_adequacy",
            ],
        ].to_numpy()
        result.loc[eligible, "pareto_core"] = pareto_mask(
            core, maximize=(True, False, True)
        )
    return result, {
        "drive_energy_5pct_review_floor": drive_floor,
        "hard_max_motion_saturation": max_saturation,
        "hard_max_espi_settling_seconds": max_espi_seconds,
    }


def evaluate_candidates(
    candidates: list[dict[str, int | float]],
    scaled_inputs: list[np.ndarray],
    motion_masks: list[np.ndarray],
    trajectory_names: list[str],
    motion_dimension_99: int,
    espi_inputs: list[np.ndarray],
    initial_state_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], dict[int, np.ndarray]]:
    candidate_rows: list[dict[str, int | float]] = []
    trajectory_rows: list[dict[str, int | float | str]] = []
    curves: dict[int, np.ndarray] = {}
    examples: dict[int, np.ndarray] = {}
    input_dimension = scaled_inputs[0].shape[1]

    for candidate in candidates:
        candidate_id = int(candidate["candidate_id"])
        esn = make_esn(candidate, input_dimension)
        runs = [run_reservoir(esn, values) for values in scaled_inputs]
        per_trajectory = []
        for name, run, mask in zip(trajectory_names, runs, motion_masks):
            values = trajectory_metrics(run, mask, motion_dimension_99)
            per_trajectory.append(values)
            trajectory_rows.append(
                {"candidate_id": candidate_id, "trajectory": name, **candidate, **values}
            )

        curve_rng = np.random.default_rng(SEARCH_SEED + 1000 + candidate_id)
        relative_curve = espi_relative_curve(
            esn, espi_inputs, initial_state_count, curve_rng
        )
        settling = settling_index_below(relative_curve, 0.01)
        aggregated = aggregate_trajectory_metrics(per_trajectory)
        candidate_rows.append(
            {
                **candidate,
                **aggregated,
                "espi_relative_100ms": float(
                    relative_curve[min(9, len(relative_curve) - 1)]
                ),
                "espi_relative_500ms": float(
                    relative_curve[min(49, len(relative_curve) - 1)]
                ),
                "espi_relative_1s": float(
                    relative_curve[min(99, len(relative_curve) - 1)]
                ),
                "espi_settling_1pct_seconds": (
                    np.nan if settling is None else (settling + 1) / SAMPLE_RATE_HZ
                ),
            }
        )
        curves[candidate_id] = relative_curve
        examples[candidate_id] = runs[0].input_contribution
        print(
            f"Candidate {candidate_id:03d}/{len(candidates)}: "
            f"participation={aggregated['effective_participation_motion']:.3f}, "
            f"saturation={aggregated['saturation_motion']:.3f}, "
            f"response_rank={aggregated['response_effective_rank_motion']:.2f}, "
            f"ESPI={candidate_rows[-1]['espi_settling_1pct_seconds']}",
            flush=True,
        )

    return (
        pd.DataFrame(candidate_rows),
        pd.DataFrame(trajectory_rows),
        curves,
        examples,
    )


def save_file_splits(
    files_by_split: dict[str, list[Path]],
    trajectories: dict[Path, PoseTrajectory],
    output: Path,
) -> None:
    rows = []
    for split, paths in files_by_split.items():
        for path in paths:
            item = trajectories[path]
            rows.append(
                {
                    "split": split,
                    "file": path.name,
                    "aligned_samples": len(item.inputs),
                    "duration_seconds": float(item.time[-1] - item.time[0]),
                }
            )
    pd.DataFrame(rows).to_csv(output, index=False)


def plot_data_segmentation(
    trajectory: PoseTrajectory,
    motion_score: np.ndarray,
    threshold: float,
    joint_names: list[str],
    output: Path,
) -> None:
    time = trajectory.time - trajectory.time[0]
    figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for index, name in enumerate(joint_names):
        axes[0].plot(time, trajectory.qpos[:, index], linewidth=0.9, label=name)
        axes[1].plot(time, trajectory.delta_q[:, index], linewidth=0.9)
    axes[0].set_ylabel("q(t) [rad]")
    axes[0].set_title("Representative coupled hand trajectory")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].set_ylabel("q(t+0.1s) - q(t) [rad]")
    axes[2].plot(time, motion_score, color="black", linewidth=1.0)
    axes[2].axhline(threshold, color="tab:red", linestyle="--", label="motion threshold")
    axes[2].fill_between(
        time,
        0.0,
        motion_score,
        where=motion_score > threshold,
        color="tab:green",
        alpha=0.25,
        label="motion",
    )
    axes[2].set_ylabel("Standardized joint-motion norm")
    axes[2].set_xlabel("Time [s]")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_dataset_structure(
    delta: np.ndarray,
    explained: np.ndarray,
    components: np.ndarray,
    joint_names: list[str],
    output: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    correlation = np.corrcoef(delta, rowvar=False)
    image = axes[0].imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    positions = np.arange(len(joint_names))
    axes[0].set_xticks(positions, joint_names, rotation=55, ha="right", fontsize=7)
    axes[0].set_yticks(positions, joint_names, fontsize=7)
    axes[0].set_title("100 ms displacement correlation")
    figure.colorbar(image, ax=axes[0], fraction=0.046)

    modes = np.arange(1, len(explained) + 1)
    axes[1].bar(modes, explained, color="tab:blue", label="individual")
    axes[1].plot(modes, np.cumsum(explained), color="tab:red", marker="o", label="cumulative")
    axes[1].axhline(0.99, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("PCA mode")
    axes[1].set_ylabel("Explained variance")
    axes[1].set_title("Joint motion is low-dimensional")
    axes[1].legend()

    x = np.arange(len(joint_names))
    width = 0.25
    for mode in range(min(3, len(components))):
        axes[2].bar(
            x + (mode - 1) * width,
            components[mode],
            width,
            label=f"mode {mode + 1}",
        )
    axes[2].axhline(0.0, color="black", linewidth=0.7)
    axes[2].set_xticks(x, joint_names, rotation=55, ha="right", fontsize=7)
    axes[2].set_ylabel("PCA loading")
    axes[2].set_title("Leading coupled-motion modes")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def status_colors(metrics: pd.DataFrame) -> list[str]:
    palette = {"pass": "#198754", "review": "#d99a00", "reject": "#c43c39"}
    return [palette[value] for value in metrics["screening_status"]]


def plot_candidate_tradeoffs(metrics: pd.DataFrame, output: Path) -> None:
    colors = status_colors(metrics)
    status_palette = {"pass": "#198754", "review": "#d99a00", "reject": "#c43c39"}
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    axes[0].scatter(
        metrics["effective_participation_motion"],
        metrics["response_rank_adequacy"],
        c=colors,
        s=28 + metrics["reservoir_size"] * 0.25,
        alpha=0.8,
    )
    pareto = metrics[metrics["pareto_core"]]
    axes[0].scatter(
        pareto["effective_participation_motion"],
        pareto["response_rank_adequacy"],
        facecolors="none",
        edgecolors="black",
        linewidths=1.2,
        s=95,
        label="core Pareto",
    )
    for status, color in status_palette.items():
        axes[0].scatter([], [], color=color, s=45, label=status)
    axes[0].set_xlabel("Effective input-driven participation")
    axes[0].set_ylabel("Response rank / motion PCA K99")
    axes[0].set_title("Participation versus useful diversity")
    axes[0].legend()

    scatter = axes[1].scatter(
        metrics["effective_participation_motion"],
        metrics["saturation_motion"],
        c=metrics["input_scaling"],
        cmap="viridis",
        s=55,
    )
    axes[1].axhline(0.10, color="0.35", linestyle="--", linewidth=0.8, label="priority reference")
    axes[1].axhline(0.30, color="tab:red", linestyle="--", linewidth=0.9, label="hard gate")
    axes[1].set_xlabel("Effective input-driven participation")
    axes[1].set_ylabel("Motion saturation fraction")
    axes[1].set_title("More participation can cost saturation")
    axes[1].legend()
    figure.colorbar(scatter, ax=axes[1], label="Input scaling")

    scatter = axes[2].scatter(
        metrics["response_effective_rank_motion"],
        metrics["saturation_motion"],
        c=metrics["espi_settling_1pct_seconds"],
        cmap="plasma",
        s=55,
    )
    axes[2].set_xlabel("Input-driven response effective rank")
    axes[2].set_ylabel("Motion saturation fraction")
    axes[2].set_title("Diversity, saturation, and stability")
    figure.colorbar(scatter, ax=axes[2], label="ESPI 1% settling [s]")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_motion_hold(metrics: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].scatter(
        metrics["saturation_motion"],
        metrics["saturation_hold"],
        c=metrics["input_scaling"],
        cmap="viridis",
        s=55,
    )
    limit = max(
        float(metrics[["saturation_motion", "saturation_hold"]].max().max()), 0.01
    )
    axes[0].plot([0.0, limit], [0.0, limit], color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Motion saturation")
    axes[0].set_ylabel("Hold saturation")
    axes[0].set_title("Nonlinearity use by task phase")

    scatter = axes[1].scatter(
        metrics["drive_energy_motion"],
        metrics["hold_state_drift"],
        c=metrics["spectral_radius"],
        cmap="plasma",
        s=55,
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Motion input-driven energy")
    axes[1].set_ylabel("Hold state-step RMS")
    axes[1].set_title("Respond during motion, remain quiet during hold")
    figure.colorbar(scatter, ax=axes[1], label="Spectral radius")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_hyperparameter_effects(metrics: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 10))
    plots = [
        ("input_scaling", "effective_participation_motion", "Input scaling", "Participation"),
        ("input_scaling", "saturation_motion", "Input scaling", "Motion saturation"),
        ("spectral_radius", "recurrent_to_input_energy_motion", "Spectral radius", "Recurrent/input energy"),
        ("spectral_radius", "espi_settling_1pct_seconds", "Spectral radius", "ESPI settling [s]"),
    ]
    for axis, (x_column, y_column, x_label, y_label) in zip(axes.ravel(), plots):
        scatter = axis.scatter(
            metrics[x_column],
            metrics[y_column],
            c=metrics["leak_rate"],
            cmap="cividis",
            s=45,
            alpha=0.8,
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        if x_column == "input_scaling":
            axis.set_xscale("log")
        if y_column == "recurrent_to_input_energy_motion":
            axis.set_yscale("log")
        figure.colorbar(scatter, ax=axis, label="Leak rate")
    figure.suptitle("Hyperparameters shape response and stability; no single-axis optimum")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def representative_ids(metrics: pd.DataFrame) -> list[int]:
    chosen: list[int] = []
    selectors = [
        metrics["saturation_motion"].idxmax(),
        metrics["drive_energy_motion"].idxmin(),
    ]
    pareto = metrics[metrics["pareto_core"]].sort_values("saturation_motion")
    if len(pareto):
        selectors.append(pareto.index[len(pareto) // 2])
    for index in selectors:
        candidate_id = int(metrics.loc[index, "candidate_id"])
        if candidate_id not in chosen:
            chosen.append(candidate_id)
    return chosen


def plot_espi(metrics: pd.DataFrame, curves: dict[int, np.ndarray], output: Path) -> None:
    selected = set(representative_ids(metrics))
    selected.add(int(metrics.loc[metrics["espi_relative_1s"].idxmax(), "candidate_id"]))
    figure, axis = plt.subplots(figsize=(12, 5.5))
    for candidate_id, curve in curves.items():
        time = (np.arange(len(curve)) + 1) / SAMPLE_RATE_HZ
        if candidate_id in selected:
            status = metrics.loc[
                metrics["candidate_id"] == candidate_id, "screening_status"
            ].iloc[0]
            axis.plot(time, curve, linewidth=2.0, label=f"candidate {candidate_id} ({status})")
        else:
            axis.plot(time, curve, color="0.78", linewidth=0.55, alpha=0.55)
    axis.axhline(0.01, color="black", linestyle="--", linewidth=1.0, label="1%")
    axis.axvline(1.5, color="tab:red", linestyle=":", linewidth=1.0, label="1.5 s gate")
    axis.set_yscale("log")
    axis.set_xlabel("Physical time [s]")
    axis.set_ylabel("Worst-trajectory relative initial-state MSE")
    axis.set_title("ESPI decay under identical coupled-hand input")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_response_heatmaps(
    metrics: pd.DataFrame,
    examples: dict[int, np.ndarray],
    motion_mask: np.ndarray,
    output: Path,
) -> None:
    selected = representative_ids(metrics)
    figure, axes = plt.subplots(len(selected), 1, figsize=(14, 3.1 * len(selected)), squeeze=False)
    for axis, candidate_id in zip(axes[:, 0], selected):
        values = examples[candidate_id]
        stride = max(1, len(values) // 700)
        sampled = values[::stride].T
        limit = max(float(np.percentile(np.abs(sampled), 99)), np.finfo(float).eps)
        image = axis.imshow(
            sampled,
            aspect="auto",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
        )
        row = metrics.loc[metrics["candidate_id"] == candidate_id].iloc[0]
        axis.set_ylabel(f"candidate {candidate_id}\nnode")
        axis.set_title(
            f"status={row['screening_status']}, participation={row['effective_participation_motion']:.3f}, "
            f"saturation={row['saturation_motion']:.3f}, rank={row['response_effective_rank_motion']:.2f}",
            fontsize=10,
        )
        motion = motion_mask[::stride]
        transitions = np.flatnonzero(np.diff(motion.astype(int)) != 0)
        for transition in transitions:
            axis.axvline(transition, color="black", linewidth=0.25, alpha=0.35)
        figure.colorbar(image, ax=axis, fraction=0.018, pad=0.01)
    axes[-1, 0].set_xlabel("Downsampled time index; thin lines mark motion/hold transitions")
    figure.suptitle("One-step input-driven reservoir response")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_metric_correlations(metrics: pd.DataFrame, output: Path) -> pd.DataFrame:
    columns = [
        "effective_participation_motion",
        "saturation_motion",
        "response_effective_rank_motion",
        "hold_state_drift",
        "recurrent_to_input_energy_motion",
        "espi_settling_1pct_seconds",
    ]
    correlation = metrics[columns].corr(method="spearman")
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    labels = [
        "participation",
        "saturation",
        "response rank",
        "hold drift",
        "recurrent/input",
        "ESPI settling",
    ]
    positions = np.arange(len(labels))
    axis.set_xticks(positions, labels, rotation=40, ha="right")
    axis.set_yticks(positions, labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, f"{correlation.iloc[row, column]:.2f}", ha="center", va="center", fontsize=9)
    axis.set_title("Spearman relationships among training-free metrics")
    figure.colorbar(image, ax=axis, label="Spearman rho")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return correlation


def base_configuration_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "base_config_id",
        "reservoir_size",
        "spectral_radius",
        "leak_rate",
        "input_scaling",
        "connectivity",
        "bias_scaling",
        "search_region",
    ]
    frame = metrics.assign(
        health_gate_pass=metrics["screening_status"] != "reject",
        strict_pass=metrics["screening_status"] == "pass",
    )
    return (
        frame.groupby(group_columns, as_index=False)
        .agg(
            instance_count=("candidate_id", "size"),
            health_gate_pass_rate=("health_gate_pass", "mean"),
            strict_pass_rate=("strict_pass", "mean"),
            pareto_instance_rate=("pareto_core", "mean"),
            median_participation=("effective_participation_motion", "median"),
            median_saturation=("saturation_motion", "median"),
            median_response_rank=("response_effective_rank_motion", "median"),
            median_espi_settling_seconds=("espi_settling_1pct_seconds", "median"),
            worst_espi_settling_seconds=("espi_settling_1pct_seconds", "max"),
        )
        .sort_values(
            ["health_gate_pass_rate", "strict_pass_rate", "pareto_instance_rate"],
            ascending=False,
        )
    )


def write_report(
    metrics: pd.DataFrame,
    correlation: pd.DataFrame,
    motion_dimension_99: int,
    motion_fraction: float,
    output: Path,
) -> None:
    counts = metrics["screening_status"].value_counts()
    participation_saturation = correlation.loc[
        "effective_participation_motion", "saturation_motion"
    ]
    rank_saturation = correlation.loc[
        "response_effective_rank_motion", "saturation_motion"
    ]
    lines = [
        "# 100 ms Reservoir Training-Free Screening",
        "",
        "This report describes structural candidates only. No torque readout was trained,",
        "and no final controller was selected.",
        "",
        "## Run Summary",
        "",
        f"- Candidate instances: {len(metrics)}",
        f"- Pass: {int(counts.get('pass', 0))}",
        f"- Review: {int(counts.get('review', 0))}",
        f"- Reject: {int(counts.get('reject', 0))}",
        f"- Core Pareto candidates: {int(metrics['pareto_core'].sum())}",
        f"- Joint-motion PCA K99: {motion_dimension_99}",
        f"- Samples classified as motion: {motion_fraction:.1%}",
        "",
        "## Current Evidence",
        "",
        f"- Participation versus saturation Spearman rho: {participation_saturation:.3f}",
        f"- Response rank versus saturation Spearman rho: {rank_saturation:.3f}",
        "- High participation and higher response rank frequently come with stronger saturation.",
        "- ESPI remains a separate stability gate; it is not replaced by activity metrics.",
        "- The Pareto file is a diverse structural shortlist, not a best-model ranking.",
        "",
        "## Visualizations",
        "",
        "![Data segmentation](visualizations/data_motion_segmentation.png)",
        "",
        "![Dataset structure](visualizations/dataset_joint_structure.png)",
        "",
        "![Candidate tradeoffs](visualizations/candidate_tradeoffs.png)",
        "",
        "![Motion and hold behavior](visualizations/motion_hold_behavior.png)",
        "",
        "![Hyperparameter effects](visualizations/hyperparameter_effects.png)",
        "",
        "![ESPI decay](visualizations/espi_decay.png)",
        "",
        "![Input-driven heatmaps](visualizations/input_driven_response_heatmaps.png)",
        "",
        "![Metric correlations](visualizations/metric_correlations.png)",
        "",
        "## Next Phase",
        "",
        "After current torque labels are added, fit regularized readouts for the retained and",
        "control candidates, compare input-only/reservoir-only/full ESN models using",
        "trajectory-level cross-validation, and calibrate these provisional gates against",
        "MuJoCo closed-loop success.",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--config-count", type=int, default=60)
    parser.add_argument("--seeds-per-config", type=int, default=4)
    parser.add_argument("--espi-seconds", type=float, default=3.0)
    parser.add_argument("--espi-trajectories", type=int, default=3)
    parser.add_argument("--espi-initial-states", type=int, default=5)
    parser.add_argument("--max-saturation", type=float, default=0.30)
    parser.add_argument("--max-espi-settling-seconds", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.espi_seconds < args.max_espi_settling_seconds:
        raise ValueError("ESPI observation time must cover the settling-time gate")
    if args.espi_trajectories < 1 or args.espi_initial_states < 1:
        raise ValueError("ESPI trajectory and initial-state counts must be positive")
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

    development = [trajectories[path] for path in files_by_split["development"]]
    input_scaler = Standardizer.fit(stack(item.inputs for item in development))
    delta_scaler = Standardizer.fit(stack(item.delta_q for item in development))
    scaled_inputs = [input_scaler.transform(item.inputs) for item in development]
    # Preserve the physical meaning of zero motion; centering would map delta_q=0
    # to a nonzero score whenever the trajectory has a small directional mean.
    scaled_delta = [item.delta_q / delta_scaler.std for item in development]
    motion_scores = [np.linalg.norm(values, axis=1) for values in scaled_delta]
    threshold = robust_motion_threshold(np.concatenate(motion_scores))
    motion_masks = [values > threshold for values in motion_scores]

    explained, components = principal_components(stack(scaled_delta))
    motion_dimension_99 = components_for_variance(explained, 0.99)
    base_configs = generate_base_configs(args.config_count)
    candidates = expand_seeds(base_configs, args.seeds_per_config)
    espi_sample_count = min(
        int(round(args.espi_seconds * SAMPLE_RATE_HZ)),
        min(len(values) for values in scaled_inputs),
    )
    espi_count = min(args.espi_trajectories, len(scaled_inputs))
    espi_inputs = [values[:espi_sample_count] for values in scaled_inputs[:espi_count]]

    metrics, per_trajectory, curves, examples = evaluate_candidates(
        candidates=candidates,
        scaled_inputs=scaled_inputs,
        motion_masks=motion_masks,
        trajectory_names=[item.path.name for item in development],
        motion_dimension_99=motion_dimension_99,
        espi_inputs=espi_inputs,
        initial_state_count=args.espi_initial_states,
    )
    metrics, screening_thresholds = apply_screening_flags(
        metrics,
        max_saturation=args.max_saturation,
        max_espi_seconds=args.max_espi_settling_seconds,
    )

    metrics.to_csv(args.results_dir / "candidate_diagnostics.csv", index=False)
    per_trajectory.to_csv(args.results_dir / "candidate_trajectory_diagnostics.csv", index=False)
    pd.DataFrame(base_configs).to_csv(args.results_dir / "base_configurations.csv", index=False)
    metrics[metrics["pareto_core"]].to_csv(
        args.results_dir / "structural_pareto_candidates.csv", index=False
    )
    retained = metrics[
        metrics["screening_status"].eq("review")
        | (metrics["screening_status"].eq("pass") & metrics["pareto_core"])
    ].sort_values("candidate_id")
    retained.to_csv(args.results_dir / "retained_candidates.csv", index=False)
    base_configuration_summary(metrics).to_csv(
        args.results_dir / "base_configuration_summary.csv", index=False
    )
    save_file_splits(files_by_split, trajectories, args.results_dir / "file_splits.csv")
    pd.DataFrame(
        {
            "mode": np.arange(1, len(explained) + 1),
            "explained_variance": explained,
            "cumulative_variance": np.cumsum(explained),
        }
    ).to_csv(args.results_dir / "joint_motion_pca.csv", index=False)
    pd.DataFrame(
        [
            {
                "candidate_id": candidate_id,
                "time_seconds": (index + 1) / SAMPLE_RATE_HZ,
                "worst_relative_initial_state_mse": value,
            }
            for candidate_id, curve in curves.items()
            for index, value in enumerate(curve)
        ]
    ).to_csv(args.results_dir / "espi_curves.csv", index=False)

    joint_names = [name.removeprefix("qpos_") for name in qpos_columns]
    plot_data_segmentation(
        development[0],
        motion_scores[0],
        threshold,
        joint_names,
        figures_dir / "data_motion_segmentation.png",
    )
    plot_dataset_structure(
        stack(item.delta_q for item in development),
        explained,
        components,
        joint_names,
        figures_dir / "dataset_joint_structure.png",
    )
    plot_candidate_tradeoffs(metrics, figures_dir / "candidate_tradeoffs.png")
    plot_motion_hold(metrics, figures_dir / "motion_hold_behavior.png")
    plot_hyperparameter_effects(metrics, figures_dir / "hyperparameter_effects.png")
    plot_espi(metrics, curves, figures_dir / "espi_decay.png")
    plot_response_heatmaps(
        metrics,
        examples,
        motion_masks[0],
        figures_dir / "input_driven_response_heatmaps.png",
    )
    correlation = plot_metric_correlations(
        metrics, figures_dir / "metric_correlations.png"
    )
    correlation.to_csv(args.results_dir / "metric_correlations.csv")
    motion_fraction = float(np.mean(np.concatenate(motion_masks)))
    write_report(
        metrics,
        correlation,
        motion_dimension_99,
        motion_fraction,
        args.results_dir / "report.md",
    )

    status_counts = {
        str(key): int(value)
        for key, value in metrics["screening_status"].value_counts().items()
    }
    summary = {
        "analysis": "training-free reservoir screening; no torque readout or final model selection",
        "input_relationship": "[q(t), q(t+0.1s)]",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "future_horizon_seconds": FUTURE_HORIZON_SECONDS,
        "future_offset_frames": FUTURE_OFFSET_FRAMES,
        "joint_names": joint_names,
        "excluded_joints": ["all thumb joints", "all joint0"],
        "input_dimension": 2 * len(joint_names),
        "file_counts": {name: len(paths) for name, paths in files_by_split.items()},
        "timestamp_reconstruction": {
            "file_count": int(
                sum(item.source_timestamp_reconstructed for item in trajectories.values())
            ),
            "method": "100 Hz frame index for an appended hold tail with constant sim_time",
            "source_csv_files_modified": False,
        },
        "candidate_count": len(metrics),
        "base_configuration_count": len(base_configs),
        "seeds_per_configuration": args.seeds_per_config,
        "motion_segmentation": {
            "method": (
                "median + 3 scaled MAD of the lowest 20 percent of nonzero "
                "std-scaled delta-q magnitudes"
            ),
            "threshold": threshold,
            "motion_fraction": motion_fraction,
        },
        "joint_motion_pca_99pct_dimension": motion_dimension_99,
        "espi": {
            "observation_seconds": espi_sample_count / SAMPLE_RATE_HZ,
            "trajectory_count": espi_count,
            "initial_state_count": args.espi_initial_states,
        },
        "provisional_screening_thresholds": screening_thresholds,
        "screening_status_counts": status_counts,
        "pareto_candidate_count": int(metrics["pareto_core"].sum()),
        "retained_rule": "PASS and pareto_core, union REVIEW",
        "retained_candidate_count": int(len(retained)),
        "retained_status_counts": {
            str(key): int(value)
            for key, value in retained["screening_status"].value_counts().items()
        },
        "selection_rule": None,
        "notes": [
            "Torque labels are not required or read in this phase.",
            "No per-joint perturbation or per-input-channel coverage metric is used.",
            "Participation and diversity are computed from the one-step input contribution at the real reservoir state.",
            "Motion and hold samples are evaluated separately.",
            "Hard gates are provisional health checks; Pareto membership is not a final model ranking.",
            "Locked test trajectories are not used to fit scalers, PCA, thresholds, or candidate diagnostics.",
        ],
    }
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved training-free screening results to {args.results_dir}")


if __name__ == "__main__":
    main()
