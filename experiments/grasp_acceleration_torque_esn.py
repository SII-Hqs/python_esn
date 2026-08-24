"""Train ESN2.2 with ESN1 next-pose predictions and current acceleration.

For each original transition t -> t+1:
    ESN1 input   = [qpos(t), averaged_final_qpos]
    ESN2.2 input = [qpos(t), ESN1_prediction(t+1), qacc(t)]
    target       = tau_inverse(t)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ESN import ESN
from deployment.cascaded_grasp_esn_controller import DEFAULT_ESN1_MODEL, _LoadedESN
from experiments.grasp_goal_conditioned_esn import (
    N_SEARCH_CANDIDATES,
    reservoir_states,
    search_configs,
)
from experiments.grasp_transition_torque_esn import (
    TorqueTrajectory,
    metrics,
    predict,
    qpos_columns,
    split_files,
    standardize,
    torque_columns,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "grasp_acceleration_torque_esn"
MODEL_PATH = RESULTS_DIR / "grasp_acceleration_torque_esn_model.npz"
INPUT_DIMENSION = 63
WASHOUT = 5


def acceleration_columns(path: Path) -> list[str]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    result = [column for column in columns if column.startswith("qacc_")]
    if len(result) != 21:
        raise ValueError(f"Expected 21 qacc columns in {path}, found {len(result)}")
    return result


def load_trajectory(
    path: Path,
    split: str,
    qpos_cols: list[str],
    qacc_cols: list[str],
    tau_cols: list[str],
    esn1: _LoadedESN,
) -> TorqueTrajectory:
    frame = pd.read_csv(path)
    if len(frame) < 3:
        raise ValueError(f"{path} needs two original rows plus one averaged row")
    required = qpos_cols + qacc_cols + tau_cols
    if frame[required].isna().any().any():
        raise ValueError(f"{path} contains missing training values")

    original = frame.iloc[:-1].reset_index(drop=True)
    qpos = original[qpos_cols].to_numpy(dtype=float)
    qacc = original[qacc_cols].to_numpy(dtype=float)
    torque = original[tau_cols].to_numpy(dtype=float)
    goal = frame.iloc[-1][qpos_cols].to_numpy(dtype=float)
    time = original["sim_time"].to_numpy(dtype=float)

    esn1.reset()
    predicted_next = np.vstack(
        [esn1.predict(np.concatenate([current, goal])) for current in qpos[:-1]]
    )
    return TorqueTrajectory(
        path=path,
        split=split,
        inputs=np.hstack([qpos[:-1], predicted_next, qacc[:-1]]),
        targets=torque[:-1],
        source_time=time[:-1],
        target_time=time[1:],
    )


def load_splits(
    files: dict[str, list[Path]],
    qpos_cols: list[str],
    qacc_cols: list[str],
    tau_cols: list[str],
) -> dict[str, list[TorqueTrajectory]]:
    esn1 = _LoadedESN(DEFAULT_ESN1_MODEL)
    return {
        split: [
            load_trajectory(path, split, qpos_cols, qacc_cols, tau_cols, esn1)
            for path in paths
        ]
        for split, paths in files.items()
    }


def stack(values) -> np.ndarray:
    return np.vstack(list(values))


def make_esn(config: dict[str, int | float]) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        inputDimension=INPUT_DIMENSION,
        regularization=float(config["regularization"]),
        spectralRadius=float(config["spectral_radius"]),
        dt=float(config["dt"]),
        inputScaling=float(config["input_scaling"]),
        connectivity=float(config["connectivity"]),
        biasScaling=0.1,
    )


def fit_readout(esn: ESN, trajectories: list[TorqueTrajectory]) -> None:
    states = stack(reservoir_states(esn, item.inputs)[WASHOUT:] for item in trajectories)
    targets = stack(item.targets[WASHOUT:] for item in trajectories)
    gram = states.T @ states
    reg = esn.lambda_ * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + reg, states.T @ targets).T


def scaled_mse(esn: ESN, trajectories: list[TorqueTrajectory]) -> float:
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


def save_model(
    esn: ESN,
    config: dict[str, int | float],
    input_scaler,
    target_scaler,
    qpos_cols: list[str],
    qacc_cols: list[str],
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
        input_dim=INPUT_DIMENSION,
        washout=WASHOUT,
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(qpos_cols),
        qacc_cols=np.asarray(qacc_cols),
        tau_cols=np.asarray(tau_cols),
        input_layout=np.asarray(
            ["current_qpos", "esn1_predicted_next_qpos", "current_qacc"]
        ),
        target_layout="current_original_tau_inverse",
        upstream_model=str(DEFAULT_ESN1_MODEL),
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files = split_files()
    first = files["train"][0]
    qpos_cols = qpos_columns(first)
    qacc_cols = acceleration_columns(first)
    tau_cols = torque_columns(first)
    raw = load_splits(files, qpos_cols, qacc_cols, tau_cols)

    best, candidates = select_reservoir(raw)
    scaled, input_scaler, target_scaler = standardize(raw, "train")
    esn = make_esn(best)
    fit_readout(esn, scaled["train"])
    train_predictions = predict(esn, scaled["train"], target_scaler, tau_cols)
    test_predictions = predict(esn, scaled["test"], target_scaler, tau_cols)
    summary = {
        "model_name": "ESN2.2",
        "search_candidates": N_SEARCH_CANDIDATES,
        "best_hyperparameters": best,
        "input_dimension": INPUT_DIMENSION,
        "output_dimension": 21,
        "input_alignment": (
            "[qpos(t), ESN1_predicted_qpos(t+1), qacc(t)]"
        ),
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
            for path in files[split]
        ]
    ).to_csv(RESULTS_DIR / "file_splits.csv", index=False)
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_model(
        esn, best, input_scaler, target_scaler, qpos_cols, qacc_cols, tau_cols
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved ESN2.2 model and reports to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
