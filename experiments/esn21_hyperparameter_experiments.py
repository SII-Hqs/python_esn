"""Compare broader ESN2.1 hyperparameter regimes without test-set selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ESN import ESN
from experiments.grasp_goal_conditioned_esn import reservoir_states
from experiments.grasp_predicted_transition_torque_esn import load_splits
from experiments.grasp_transition_torque_esn import (
    TorqueTrajectory,
    qpos_columns,
    split_files,
    standardize,
    torque_columns,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "esn21_hyperparameter_experiments"
MODEL_PATH = RESULTS_DIR / "grasp_predicted_transition_torque_esn_tuned_model.npz"
CANDIDATES_PER_GROUP = 40
SEARCH_SEED = 20260817
EVALUATION_WASHOUT = 15

COMMON = {
    "reservoir_size": (50, 100, 200, 300),
    "seed": tuple(range(42, 92)),
    "regularization": (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    "spectral_radius": (0.3, 0.6, 0.9, 1.2),
    "dt": (0.05, 0.1, 0.3, 0.5),
    "input_scaling": (0.03, 0.1, 0.3, 0.5, 1.0),
    "connectivity": (0.05, 0.1, 0.2, 0.3),
    "bias_scaling": (0.1,),
    "washout": (5,),
}

REGIMES = {
    "baseline_range": COMMON,
    "small_reservoir": {
        **COMMON,
        "reservoir_size": (25, 50, 75, 100),
        "regularization": (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    },
    "large_reservoir": {
        **COMMON,
        "reservoir_size": (300, 400, 500),
        "regularization": (1e-2, 1e-1, 1.0, 10.0),
        "connectivity": (0.02, 0.05, 0.1),
    },
    "slow_low_gain": {
        **COMMON,
        "spectral_radius": (0.1, 0.3, 0.6, 0.9),
        "dt": (0.02, 0.05, 0.1, 0.2),
        "input_scaling": (0.01, 0.03, 0.1, 0.2),
        "regularization": (1e-2, 1e-1, 1.0, 10.0),
    },
    "high_memory_gain": {
        **COMMON,
        "spectral_radius": (0.9, 1.2, 1.5, 1.8),
        "dt": (0.05, 0.1, 0.2, 0.3),
        "input_scaling": (0.1, 0.3, 0.7, 1.0, 2.0),
        "regularization": (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    },
    "bias_washout": {
        **COMMON,
        "bias_scaling": (0.01, 0.03, 0.1, 0.3, 0.5),
        "washout": (0, 2, 5, 10, 15),
        "regularization": (1e-2, 1e-1, 1.0, 10.0, 100.0),
    },
}


def sample_configs() -> list[dict[str, int | float | str]]:
    rng = np.random.default_rng(SEARCH_SEED)
    configs = []
    for regime, space in REGIMES.items():
        seen = set()
        while len(seen) < CANDIDATES_PER_GROUP:
            config = {
                key: int(rng.choice(values))
                if key in {"reservoir_size", "seed", "washout"}
                else float(rng.choice(values))
                for key, values in space.items()
            }
            key = tuple(config.items())
            if key in seen:
                continue
            seen.add(key)
            configs.append({"regime": regime, **config})
    return configs


def make_esn(config: dict[str, int | float | str]) -> ESN:
    np.random.seed(int(config["seed"]))
    return ESN(
        int(config["reservoir_size"]),
        inputDimension=42,
        regularization=float(config["regularization"]),
        spectralRadius=float(config["spectral_radius"]),
        dt=float(config["dt"]),
        inputScaling=float(config["input_scaling"]),
        connectivity=float(config["connectivity"]),
        biasScaling=float(config["bias_scaling"]),
    )


def stack(values) -> np.ndarray:
    return np.vstack(list(values))


def fit_readout(
    esn: ESN, trajectories: list[TorqueTrajectory], washout: int
) -> None:
    states = stack(reservoir_states(esn, item.inputs)[washout:] for item in trajectories)
    targets = stack(item.targets[washout:] for item in trajectories)
    gram = states.T @ states
    reg = esn.lambda_ * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + reg, states.T @ targets).T


def mse(
    esn: ESN, trajectories: list[TorqueTrajectory], washout: int
) -> float:
    errors = []
    for item in trajectories:
        predicted = reservoir_states(esn, item.inputs) @ esn.Wout.T
        errors.append((predicted[washout:] - item.targets[washout:]) ** 2)
    return float(stack(errors).mean())


def raw_metrics(
    esn: ESN,
    trajectories: list[TorqueTrajectory],
    target_scaler,
) -> dict[str, float]:
    truth_blocks = []
    prediction_blocks = []
    for item in trajectories:
        scaled = reservoir_states(esn, item.inputs) @ esn.Wout.T
        prediction_blocks.append(
            target_scaler.inverse_transform(scaled[EVALUATION_WASHOUT:])
        )
        truth_blocks.append(
            target_scaler.inverse_transform(item.targets[EVALUATION_WASHOUT:])
        )
    truth = stack(truth_blocks)
    predicted = stack(prediction_blocks)
    error = predicted - truth
    value_mse = float(np.mean(error**2))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((truth - truth.mean(axis=0)) ** 2))
    return {
        "samples": int(len(truth)),
        "mse": value_mse,
        "rmse": float(np.sqrt(value_mse)),
        "mae": float(np.mean(np.abs(error))),
        "r2": 1.0 - ss_res / ss_tot,
    }


def normalized_config(row: pd.Series) -> dict[str, int | float | str]:
    return {
        "regime": str(row["regime"]),
        "reservoir_size": int(row["reservoir_size"]),
        "seed": int(row["seed"]),
        "regularization": float(row["regularization"]),
        "spectral_radius": float(row["spectral_radius"]),
        "dt": float(row["dt"]),
        "input_scaling": float(row["input_scaling"]),
        "connectivity": float(row["connectivity"]),
        "bias_scaling": float(row["bias_scaling"]),
        "washout": int(row["washout"]),
    }


def save_model(
    esn: ESN,
    config: dict[str, int | float | str],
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
        bias_scaling=config["bias_scaling"],
        input_dim=42,
        washout=config["washout"],
        input_mean=input_scaler.mean,
        input_std=input_scaler.std,
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        qpos_cols=np.asarray(qpos_cols),
        tau_cols=np.asarray(tau_cols),
        input_layout=np.asarray(["current_qpos", "esn1_predicted_next_qpos"]),
        target_layout="current_original_tau_inverse",
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files = split_files()
    qpos_cols = qpos_columns(files["train"][0])
    tau_cols = torque_columns(files["train"][0])
    raw = load_splits(files, qpos_cols, tau_cols)
    search_scaled, _, _ = standardize(raw, "seed_train")

    candidate_rows = []
    for index, config in enumerate(sample_configs(), start=1):
        esn = make_esn(config)
        fit_readout(esn, search_scaled["seed_train"], int(config["washout"]))
        candidate_rows.append(
            {
                **config,
                "validation_scaled_mse": mse(
                    esn, search_scaled["validation"], EVALUATION_WASHOUT
                ),
            }
        )
        if index % 40 == 0:
            print(f"Evaluated {index}/{len(REGIMES) * CANDIDATES_PER_GROUP} candidates")

    candidates = pd.DataFrame(candidate_rows).sort_values("validation_scaled_mse")
    scaled, input_scaler, target_scaler = standardize(raw, "train")
    comparison_rows = []
    trained = {}
    for regime, group in candidates.groupby("regime", sort=False):
        config = normalized_config(group.iloc[0])
        esn = make_esn(config)
        fit_readout(esn, scaled["train"], int(config["washout"]))
        train = raw_metrics(esn, scaled["train"], target_scaler)
        test = raw_metrics(esn, scaled["test"], target_scaler)
        comparison_rows.append(
            {
                **config,
                "validation_scaled_mse": float(group.iloc[0]["validation_scaled_mse"]),
                **{f"train_{key}": value for key, value in train.items()},
                **{f"test_{key}": value for key, value in test.items()},
            }
        )
        trained[regime] = (esn, config, train, test)

    best = normalized_config(candidates.iloc[0])
    best_esn, _, best_train, best_test = trained[str(best["regime"])]
    save_model(best_esn, best, input_scaler, target_scaler, qpos_cols, tau_cols)
    candidates.to_csv(RESULTS_DIR / "all_candidates.csv", index=False)
    comparison = pd.DataFrame(comparison_rows).sort_values("validation_scaled_mse")
    comparison.to_csv(RESULTS_DIR / "regime_comparison.csv", index=False)
    summary = {
        "selection_rule": "minimum validation_scaled_mse; test metrics not used",
        "candidate_count": int(len(candidates)),
        "evaluation_washout": EVALUATION_WASHOUT,
        "best_hyperparameters": best,
        "train": best_train,
        "test": best_test,
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
