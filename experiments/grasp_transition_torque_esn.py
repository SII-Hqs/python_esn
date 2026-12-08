"""Train a grasp inverse-dynamics ESN from consecutive joint positions.

For each original transition t -> t+1:
    input  = [qpos(t), qpos(t+1)]
    target = tau_inverse(t)

The appended average row is removed before samples are formed.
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

from experiments.grasp_goal_conditioned_esn import (
    DATA_DIR,
    N_SEARCH_CANDIDATES,
    Standardizer,
    make_esn,
    qpos_columns,
    reservoir_states,
    search_configs,
    split_files,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "grasp_transition_torque_esn"
MODEL_PATH = RESULTS_DIR / "grasp_transition_torque_esn_model.npz"
WASHOUT = 5


@dataclass(frozen=True)
class TorqueTrajectory:
    path: Path
    split: str
    inputs: np.ndarray
    targets: np.ndarray
    source_time: np.ndarray
    target_time: np.ndarray


def torque_columns(path: Path) -> list[str]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    result = [column for column in columns if column.startswith("tau_inverse_")]
    if len(result) != 21:
        raise ValueError(
            f"Expected 21 tau_inverse columns in {path}, found {len(result)}"
        )
    return result


def load_trajectory(
    path: Path,
    split: str,
    qpos_cols: list[str],
    tau_cols: list[str],
) -> TorqueTrajectory:
    frame = pd.read_csv(path)
    if len(frame) < 3:
        raise ValueError(f"{path} needs two original rows plus one averaged row")
    required = qpos_cols + tau_cols
    if frame[required].isna().any().any():
        raise ValueError(f"{path} contains missing qpos or torque values")

    # The final averaged row is conditioning metadata for the other model and
    # must not enter this transition-to-torque dataset.
    original = frame.iloc[:-1].reset_index(drop=True)
    qpos = original[qpos_cols].to_numpy(dtype=float)
    torque = original[tau_cols].to_numpy(dtype=float)
    time = original["sim_time"].to_numpy(dtype=float)
    return TorqueTrajectory(
        path=path,
        split=split,
        inputs=np.hstack([qpos[:-1], qpos[1:]]),
        targets=torque[:-1],
        source_time=time[:-1],
        target_time=time[1:],
    )


def stack(arrays: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(arrays))


def load_splits(
    files_by_split: dict[str, list[Path]],
    qpos_cols: list[str],
    tau_cols: list[str],
) -> dict[str, list[TorqueTrajectory]]:
    return {
        split: [
            load_trajectory(path, split, qpos_cols, tau_cols) for path in paths
        ]
        for split, paths in files_by_split.items()
    }


def standardize(
    trajectories: dict[str, list[TorqueTrajectory]], fit_split: str
) -> tuple[dict[str, list[TorqueTrajectory]], Standardizer, Standardizer]:
    input_scaler = Standardizer.fit(
        stack(item.inputs for item in trajectories[fit_split])
    )
    target_scaler = Standardizer.fit(
        stack(item.targets for item in trajectories[fit_split])
    )
    transformed: dict[str, list[TorqueTrajectory]] = {}
    for split, items in trajectories.items():
        transformed[split] = [
            TorqueTrajectory(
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


def fit_readout(esn, trajectories: list[TorqueTrajectory]) -> None:
    states = stack(
        reservoir_states(esn, item.inputs)[WASHOUT:] for item in trajectories
    )
    targets = stack(item.targets[WASHOUT:] for item in trajectories)
    gram = states.T @ states
    reg = esn.lambda_ * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + reg, states.T @ targets).T


def scaled_mse(esn, trajectories: list[TorqueTrajectory]) -> float:
    errors = []
    for item in trajectories:
        predicted = reservoir_states(esn, item.inputs) @ esn.Wout.T
        errors.append((predicted[WASHOUT:] - item.targets[WASHOUT:]) ** 2)
    return float(stack(errors).mean())


def select_reservoir(
    raw: dict[str, list[TorqueTrajectory]],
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
    row = candidates.iloc[0]
    best = {
        "reservoir_size": int(row["reservoir_size"]),
        "seed": int(row["seed"]),
        "regularization": float(row["regularization"]),
        "spectral_radius": float(row["spectral_radius"]),
        "dt": float(row["dt"]),
        "input_scaling": float(row["input_scaling"]),
        "connectivity": float(row["connectivity"]),
    }
    return best, candidates


def predict(
    esn,
    trajectories: list[TorqueTrajectory],
    target_scaler: Standardizer,
    tau_cols: list[str],
) -> pd.DataFrame:
    rows = []
    for item in trajectories:
        scaled = reservoir_states(esn, item.inputs) @ esn.Wout.T
        predicted = target_scaler.inverse_transform(scaled)
        truth = target_scaler.inverse_transform(item.targets)
        for index in range(len(item.inputs)):
            row = {
                "file": item.path.name,
                "sample_idx": index,
                "source_time": item.source_time[index],
                "target_time": item.target_time[index],
                "after_washout": index >= WASHOUT,
            }
            for joint_index, column in enumerate(tau_cols):
                row[f"true_{column}"] = truth[index, joint_index]
                row[f"pred_{column}"] = predicted[index, joint_index]
            rows.append(row)
    return pd.DataFrame(rows)


def metrics(predictions: pd.DataFrame, tau_cols: list[str]) -> dict[str, float]:
    evaluated = predictions[predictions["after_washout"]]
    truth = evaluated[[f"true_{column}" for column in tau_cols]].to_numpy()
    predicted = evaluated[[f"pred_{column}" for column in tau_cols]].to_numpy()
    error = predicted - truth
    mse = float(np.mean(error**2))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((truth - truth.mean(axis=0)) ** 2))
    return {
        "samples": int(len(evaluated)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan"),
    }


def save_model(
    esn,
    config: dict[str, int | float],
    input_scaler: Standardizer,
    target_scaler: Standardizer,
    qpos_cols: list[str],
    tau_cols: list[str],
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
        dt=config["dt"],
        input_scaling=config["input_scaling"],
        connectivity=config["connectivity"],
        input_dim=42,
        washout=WASHOUT,
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(qpos_cols),
        tau_cols=np.asarray(tau_cols),
        input_layout=np.asarray(["current_qpos", "next_qpos"]),
        target_layout="current_original_tau_inverse",
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files_by_split = split_files()
    first = files_by_split["train"][0]
    qpos_cols = qpos_columns(first)
    tau_cols = torque_columns(first)
    raw = load_splits(files_by_split, qpos_cols, tau_cols)

    best, candidates = select_reservoir(raw)
    scaled, input_scaler, target_scaler = standardize(raw, "train")
    esn = make_esn(best)
    fit_readout(esn, scaled["train"])
    train_predictions = predict(esn, scaled["train"], target_scaler, tau_cols)
    test_predictions = predict(esn, scaled["test"], target_scaler, tau_cols)
    summary = {
        "search_candidates": N_SEARCH_CANDIDATES,
        "best_hyperparameters": best,
        "input_dimension": 42,
        "output_dimension": 21,
        "target_alignment": "tau_inverse(t)",
        "train": metrics(train_predictions, tau_cols),
        "test": metrics(test_predictions, tau_cols),
    }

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
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_model(esn, best, input_scaler, target_scaler, qpos_cols, tau_cols)
    print(json.dumps(summary, indent=2))
    print(f"Saved model and reports to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
