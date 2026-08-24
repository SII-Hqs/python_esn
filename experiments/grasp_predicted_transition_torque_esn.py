"""Train ESN2.1 on the next-pose predictions produced by the fixed ESN1.

For each original transition t -> t+1:
    ESN1 input  = [qpos(t), averaged_final_qpos]
    ESN2.1 input = [qpos(t), ESN1_prediction(t+1)]
    target       = tau_inverse(t)

The existing ESN2 model and artifacts are not modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deployment.cascaded_grasp_esn_controller import (
    DEFAULT_ESN1_MODEL,
    _LoadedESN,
)
from experiments.grasp_goal_conditioned_esn import N_SEARCH_CANDIDATES, qpos_columns
from experiments.grasp_transition_torque_esn import (
    TorqueTrajectory,
    fit_readout,
    metrics,
    predict,
    select_reservoir,
    split_files,
    standardize,
    torque_columns,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "grasp_predicted_transition_torque_esn"
MODEL_PATH = RESULTS_DIR / "grasp_predicted_transition_torque_esn_model.npz"
WASHOUT = 5


def load_trajectory(
    path: Path,
    split: str,
    qpos_cols: list[str],
    tau_cols: list[str],
    esn1: _LoadedESN,
) -> TorqueTrajectory:
    frame = pd.read_csv(path)
    if len(frame) < 3:
        raise ValueError(f"{path} needs two original rows plus one averaged row")
    required = qpos_cols + tau_cols
    if frame[required].isna().any().any():
        raise ValueError(f"{path} contains missing qpos or torque values")

    original = frame.iloc[:-1].reset_index(drop=True)
    qpos = original[qpos_cols].to_numpy(dtype=float)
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
        inputs=np.hstack([qpos[:-1], predicted_next]),
        targets=torque[:-1],
        source_time=time[:-1],
        target_time=time[1:],
    )


def load_splits(
    files_by_split: dict[str, list[Path]],
    qpos_cols: list[str],
    tau_cols: list[str],
) -> dict[str, list[TorqueTrajectory]]:
    esn1 = _LoadedESN(DEFAULT_ESN1_MODEL)
    if [str(value) for value in esn1.params["qpos_cols"]] != qpos_cols:
        raise ValueError("ESN1 and ESN2.1 training data use different joint orders")
    return {
        split: [
            load_trajectory(path, split, qpos_cols, tau_cols, esn1)
            for path in paths
        ]
        for split, paths in files_by_split.items()
    }


def save_model(
    esn,
    config: dict[str, int | float],
    input_scaler,
    target_scaler,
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
        input_layout=np.asarray(["current_qpos", "esn1_predicted_next_qpos"]),
        target_layout="current_original_tau_inverse",
        upstream_model=str(DEFAULT_ESN1_MODEL),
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
    from experiments.grasp_goal_conditioned_esn import make_esn

    esn = make_esn(best)
    fit_readout(esn, scaled["train"])
    train_predictions = predict(esn, scaled["train"], target_scaler, tau_cols)
    test_predictions = predict(esn, scaled["test"], target_scaler, tau_cols)
    summary = {
        "search_candidates": N_SEARCH_CANDIDATES,
        "best_hyperparameters": best,
        "input_dimension": 42,
        "output_dimension": 21,
        "input_alignment": "[qpos(t), ESN1_predicted_qpos(t+1)]",
        "target_alignment": "tau_inverse(t)",
        "upstream_model": str(DEFAULT_ESN1_MODEL),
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
    print(f"Saved ESN2.1 model and reports to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
