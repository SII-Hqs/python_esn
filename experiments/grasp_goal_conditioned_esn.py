"""Train a grasp ESN conditioned on each trajectory's averaged final pose.

For every original transition t -> t+1:
    input  = [qpos(t), averaged_final_qpos]
    target = qpos(t+1)

The final row in each input CSV is metadata produced by
``scripts/average_tail_frames.py``. It is used only as an input condition and
is never included in the prediction targets.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ESN import ESN


DATA_DIR = PROJECT_ROOT / "data_tail_mean" / "grasp"
RESULTS_DIR = PROJECT_ROOT / "results" / "grasp_goal_conditioned_esn"
MODEL_PATH = RESULTS_DIR / "grasp_goal_conditioned_esn_model.npz"
TRAIN_FILES = 18
VALIDATION_FILES = 3
WASHOUT = 5
N_SEARCH_CANDIDATES = 200
SEARCH_SEED = 20260817
RESERVOIR_SIZES = (50, 75, 100, 200, 300)
RESERVOIR_SEEDS = tuple(range(42, 92))
REGULARIZATIONS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SPECTRAL_RADII = (0.3, 0.6, 0.9, 1.2)
LEAK_DTS = (0.1, 0.3, 0.5, 0.7)
INPUT_SCALINGS = (0.1, 0.3, 0.5, 0.7, 1.0)
CONNECTIVITIES = (0.05, 0.1, 0.2, 0.3)
ESN_PARAMS = {
    "biasScaling": 0.1,
    "inputDimension": 42,
}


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

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class Trajectory:
    path: Path
    split: str
    inputs: np.ndarray
    targets: np.ndarray
    source_time: np.ndarray
    target_time: np.ndarray


def qpos_columns(path: Path) -> list[str]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    result = [column for column in columns if column.startswith("qpos_")]
    if len(result) != 21:
        raise ValueError(f"Expected 21 qpos columns in {path}, found {len(result)}")
    return result


def load_trajectory(path: Path, split: str, columns: list[str]) -> Trajectory:
    frame = pd.read_csv(path)
    if len(frame) < 3:
        raise ValueError(f"{path} needs two original rows plus one averaged row")
    if frame[columns].isna().any().any():
        raise ValueError(f"{path} contains missing qpos values")

    # The appended row is a goal condition, not part of the temporal sequence.
    original = frame.iloc[:-1].reset_index(drop=True)
    averaged_final_qpos = frame.iloc[-1][columns].to_numpy(dtype=float)
    original_qpos = original[columns].to_numpy(dtype=float)
    goal_features = np.repeat(
        averaged_final_qpos.reshape(1, -1), len(original_qpos) - 1, axis=0
    )

    return Trajectory(
        path=path,
        split=split,
        inputs=np.hstack([original_qpos[:-1], goal_features]),
        targets=original_qpos[1:],
        source_time=original["sim_time"].to_numpy(dtype=float)[:-1],
        target_time=original["sim_time"].to_numpy(dtype=float)[1:],
    )


def stack(arrays: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(arrays))


def split_files() -> dict[str, list[Path]]:
    files = sorted(DATA_DIR.glob("*.csv"))
    if len(files) <= TRAIN_FILES:
        raise ValueError(
            f"Need more than {TRAIN_FILES} grasp CSV files in {DATA_DIR}; found {len(files)}"
        )
    train = files[:TRAIN_FILES]
    return {
        "seed_train": train[:-VALIDATION_FILES],
        "validation": train[-VALIDATION_FILES:],
        "train": train,
        "test": files[TRAIN_FILES:],
    }


def load_splits(
    files_by_split: dict[str, list[Path]], columns: list[str]
) -> dict[str, list[Trajectory]]:
    return {
        split: [load_trajectory(path, split, columns) for path in paths]
        for split, paths in files_by_split.items()
    }


def standardize(
    trajectories: dict[str, list[Trajectory]], fit_split: str
) -> tuple[dict[str, list[Trajectory]], Standardizer, Standardizer]:
    input_scaler = Standardizer.fit(
        stack(item.inputs for item in trajectories[fit_split])
    )
    target_scaler = Standardizer.fit(
        stack(item.targets for item in trajectories[fit_split])
    )
    transformed: dict[str, list[Trajectory]] = {}
    for split, items in trajectories.items():
        transformed[split] = [
            Trajectory(
                path=item.path,
                split=item.split,
                inputs=input_scaler.transform(item.inputs),
                targets=target_scaler.transform(item.targets),
                source_time=item.source_time,
                target_time=item.target_time,
            )
            for item in items
        ]
    return transformed, input_scaler, target_scaler


def make_esn(config: dict[str, int | float]) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        **ESN_PARAMS,
        dt=float(config["dt"]),
        spectralRadius=float(config["spectral_radius"]),
        inputScaling=float(config["input_scaling"]),
        regularization=float(config["regularization"]),
        connectivity=float(config["connectivity"]),
    )


def search_configs() -> list[dict[str, int | float]]:
    """Return a deterministic random sample of the joint hyperparameter space."""
    baseline: dict[str, int | float] = {
        "reservoir_size": 300,
        "seed": 42,
        "regularization": 0.1,
        "spectral_radius": 0.9,
        "dt": 0.3,
        "input_scaling": 0.5,
        "connectivity": 0.1,
    }
    rng = np.random.default_rng(SEARCH_SEED)
    configs = [baseline]
    seen = {tuple(baseline.values())}

    # Guarantee coverage of every reservoir seed before filling the remaining
    # budget with samples from the complete joint search space.
    for seed in RESERVOIR_SEEDS:
        if seed == baseline["seed"]:
            continue
        config: dict[str, int | float] = {
            "reservoir_size": int(rng.choice(RESERVOIR_SIZES)),
            "seed": seed,
            "regularization": float(rng.choice(REGULARIZATIONS)),
            "spectral_radius": float(rng.choice(SPECTRAL_RADII)),
            "dt": float(rng.choice(LEAK_DTS)),
            "input_scaling": float(rng.choice(INPUT_SCALINGS)),
            "connectivity": float(rng.choice(CONNECTIVITIES)),
        }
        seen.add(tuple(config.values()))
        configs.append(config)

    while len(configs) < N_SEARCH_CANDIDATES:
        config: dict[str, int | float] = {
            "reservoir_size": int(rng.choice(RESERVOIR_SIZES)),
            "seed": int(rng.choice(RESERVOIR_SEEDS)),
            "regularization": float(rng.choice(REGULARIZATIONS)),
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


def reservoir_states(esn: ESN, inputs: np.ndarray) -> np.ndarray:
    state = np.zeros((esn.Nr, 1))
    result = np.zeros((len(inputs), 1 + esn.inputDim + esn.Nr))
    for index, row in enumerate(inputs):
        value = row.reshape(-1, 1)
        derivative = -state + np.tanh(esn.Win @ value + esn.Wr @ state + esn.Wb)
        state = state + derivative * esn.dt
        result[index] = np.vstack([1.0, value, state]).ravel()
    return result


def fit_readout(esn: ESN, trajectories: list[Trajectory]) -> None:
    states = stack(reservoir_states(esn, item.inputs)[WASHOUT:] for item in trajectories)
    targets = stack(item.targets[WASHOUT:] for item in trajectories)
    gram = states.T @ states
    regularization = esn.lambda_ * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + regularization, states.T @ targets).T


def scaled_mse(esn: ESN, trajectories: list[Trajectory]) -> float:
    errors = []
    for item in trajectories:
        predictions = reservoir_states(esn, item.inputs) @ esn.Wout.T
        errors.append((predictions[WASHOUT:] - item.targets[WASHOUT:]) ** 2)
    return float(stack(errors).mean())


def select_reservoir(
    raw: dict[str, list[Trajectory]],
) -> tuple[dict[str, int | float], pd.DataFrame]:
    scaled, _, _ = standardize(raw, "seed_train")
    rows = []
    for config in search_configs():
        esn = make_esn(config)
        fit_readout(esn, scaled["seed_train"])
        rows.append(
            {
                **config,
                "validation_scaled_mse": scaled_mse(esn, scaled["validation"]),
            }
        )
    candidates = pd.DataFrame(rows).sort_values("validation_scaled_mse")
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


def predict(
    esn: ESN,
    trajectories: list[Trajectory],
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    columns: list[str],
) -> pd.DataFrame:
    rows = []
    for item in trajectories:
        predicted_scaled = reservoir_states(esn, item.inputs) @ esn.Wout.T
        predicted = target_scaler.inverse_transform(predicted_scaled)
        truth = target_scaler.inverse_transform(item.targets)
        current = input_scaler.inverse_transform(item.inputs)[:, :21]
        for index in range(len(item.inputs)):
            row = {
                "file": item.path.name,
                "sample_idx": index,
                "source_time": item.source_time[index],
                "target_time": item.target_time[index],
                "after_washout": index >= WASHOUT,
            }
            for joint_index, column in enumerate(columns):
                row[f"current_{column}"] = current[index, joint_index]
                row[f"true_{column}"] = truth[index, joint_index]
                row[f"pred_{column}"] = predicted[index, joint_index]
            rows.append(row)
    return pd.DataFrame(rows)


def metrics(predictions: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    evaluated = predictions[predictions["after_washout"]]
    truth = evaluated[[f"true_{column}" for column in columns]].to_numpy()
    predicted = evaluated[[f"pred_{column}" for column in columns]].to_numpy()
    current = evaluated[[f"current_{column}" for column in columns]].to_numpy()
    error = predicted - truth
    mse = float(np.mean(error**2))
    return {
        "samples": int(len(evaluated)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "persistence_mse": float(np.mean((current - truth) ** 2)),
    }


def save_model(
    esn: ESN,
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    columns: list[str],
    config: dict[str, int | float],
) -> None:
    np.savez(
        MODEL_PATH,
        Win=esn.Win,
        Wb=esn.Wb,
        Wr=esn.Wr.toarray(),
        Wout=esn.Wout,
        reservoir_size=config["reservoir_size"],
        seed=config["seed"],
        regularization=config["regularization"],
        spectral_radius=config["spectral_radius"],
        input_scaling=config["input_scaling"],
        connectivity=config["connectivity"],
        dt=esn.dt,
        input_dim=esn.inputDim,
        washout=WASHOUT,
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(columns),
        input_layout=np.asarray(["current_qpos", "averaged_final_qpos"]),
        target_layout="next_original_qpos",
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files_by_split = split_files()
    columns = qpos_columns(files_by_split["train"][0])
    raw = load_splits(files_by_split, columns)

    best_config, candidates = select_reservoir(raw)
    scaled, input_scaler, target_scaler = standardize(raw, "train")
    esn = make_esn(best_config)
    fit_readout(esn, scaled["train"])

    train_predictions = predict(
        esn, scaled["train"], input_scaler, target_scaler, columns
    )
    test_predictions = predict(
        esn, scaled["test"], input_scaler, target_scaler, columns
    )
    train_metrics = metrics(train_predictions, columns)
    test_metrics = metrics(test_predictions, columns)

    candidates.to_csv(RESULTS_DIR / "reservoir_candidates.csv", index=False)
    train_predictions.to_csv(RESULTS_DIR / "train_predictions.csv", index=False)
    test_predictions.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    pd.DataFrame(
        [
            {"file": path.name, "split": split}
            for split in ("train", "test")
            for path in files_by_split[split]
        ]
    ).to_csv(RESULTS_DIR / "file_splits.csv", index=False)
    summary = {
        "search_candidates": N_SEARCH_CANDIDATES,
        "best_hyperparameters": best_config,
        "input_dimension": 42,
        "output_dimension": 21,
        "train": train_metrics,
        "test": test_metrics,
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_model(
        esn,
        input_scaler,
        target_scaler,
        columns,
        best_config,
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved model and reports to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
