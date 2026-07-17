"""Fixed 50-reservoir ESN prediction of current required torque.

This is the current-torque counterpart of
contact_torque_esn_with_F_no_tau_history_random_reservoir_50.py.

Inputs are unchanged:
- qpos joint1~3
- filtered qvel joint1~3
- filtered F

Output is the current required torque at the same 60 Hz tick:
- tau_required_with_fsr_index_joint1~3
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ESN import ESN


SEED = 4
CSV_PATH = _PROJECT_ROOT / "data" / "l20a_dynamics_torque_interp_60hz.csv"
RESULTS_DIR = _PROJECT_ROOT / "results"
FIGURES_DIR = (
    RESULTS_DIR / "esn_torque_with_F_no_tau_history_current_random_reservoir50_figures_60hz"
)
METRICS_CSV = (
    RESULTS_DIR / "esn_torque_with_F_no_tau_history_current_random_reservoir50_metrics_60hz.csv"
)
CANDIDATES_CSV = (
    RESULTS_DIR / "esn_torque_with_F_no_tau_history_current_random_reservoir50_candidates_60hz.csv"
)
PREDICTIONS_CSV = (
    RESULTS_DIR / "esn_torque_with_F_no_tau_history_current_pred_vs_true_data_60hz.csv"
)

TRAIN_RATIO = 0.55
VAL_RATIO = 0.15

FS_HZ = 60.0
FORCE_CUTOFF_HZ = 5.0
FILTER_ORDER = 4
WASHOUT = 50

FORCE_COL = "fsr_force_g"
TARGET_COLS = [
    "tau_required_with_fsr_index_joint1",
    "tau_required_with_fsr_index_joint2",
    "tau_required_with_fsr_index_joint3",
]
JOINT_IDS = (1, 2, 3)

FIXED_NR = 50
N_RESERVOIR_CANDIDATES = 100
RESERVOIR_SEEDS = tuple(range(SEED, SEED + N_RESERVOIR_CANDIDATES))

ESN_PARAMS = {
    "leakRate": 0.3,
    "spectralRadius": 1.5,
    "regularization": 1e-6,
    "biasScaling": 0.1,
    "inputDimension": 7,
}


@dataclass
class SplitData:
    """ESN inputs and current required-torque labels for one time segment."""

    name: str
    X: np.ndarray
    Y: np.ndarray
    frame_idx: np.ndarray


@dataclass
class Standardizer:
    """Z-score standardizer fit only on the training segment."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize input features."""
        return (X - self.mean) / self.std


def ensure_dirs() -> None:
    """Create output directories."""
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    """Read CSV and sort by frame index."""
    return pd.read_csv(path).sort_values("frame_idx").reset_index(drop=True)


def lowpass(values: np.ndarray) -> np.ndarray:
    """5 Hz zero-phase Butterworth low-pass filter, preserving units."""
    b, a = signal.butter(FILTER_ORDER, FORCE_CUTOFF_HZ, btype="low", fs=FS_HZ)
    return signal.filtfilt(b, a, values)


def split_frames(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split train/val/test in time order, with no shuffle."""
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    return {
        "train": df.iloc[:train_end].copy(),
        "val": df.iloc[train_end:val_end].copy(),
        "test": df.iloc[val_end:].copy(),
    }


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    """Filter F in gram-force and qdot in rad/s. Targets stay unfiltered."""
    out = frame.copy()
    out["F_filtered_g"] = lowpass(out[FORCE_COL].to_numpy())
    for joint in JOINT_IDS:
        col = f"qvel_index_joint{joint}"
        out[f"{col}_filtered"] = lowpass(out[col].to_numpy())
    return out


def feature_columns() -> List[str]:
    """Return the 7 input columns: q, filtered qdot, and filtered F."""
    q_cols = [f"qpos_index_joint{joint}" for joint in JOINT_IDS]
    qdot_cols = [f"qvel_index_joint{joint}_filtered" for joint in JOINT_IDS]
    return q_cols + qdot_cols + ["F_filtered_g"]


def build_samples(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 7-D u(t) and current required-torque labels in N*m."""
    X = frame[feature_columns()].to_numpy()
    Y = frame[TARGET_COLS].to_numpy()
    frame_idx = frame["frame_idx"].to_numpy()
    return X, Y, frame_idx


def fit_standardizer(X_train: np.ndarray) -> Standardizer:
    """Fit input standardizer using only the training segment."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return Standardizer(mean=mean, std=std)


def prepare_data(df: pd.DataFrame) -> Dict[str, SplitData]:
    """Split, filter, build samples, and standardize inputs."""
    processed = {name: preprocess(part) for name, part in split_frames(df).items()}
    built = {name: build_samples(part) for name, part in processed.items()}
    standardizer = fit_standardizer(built["train"][0])
    splits = {}

    for name, (X, Y, frame_idx) in built.items():
        splits[name] = SplitData(
            name=name,
            X=standardizer.transform(X),
            Y=Y,
            frame_idx=frame_idx,
        )
    return splits


def train_one_esn(seed: int, train: SplitData) -> ESN:
    """Create one fixed-size reservoir with the requested seed and train readout."""
    np.random.seed(seed)
    esn = ESN(FIXED_NR, **ESN_PARAMS)
    esn.train(train.X, train.Y, WASHOUT)
    return esn


def make_train_val_split(train: SplitData, val: SplitData) -> SplitData:
    """Concatenate train and validation segments for final training."""
    return SplitData(
        name="train_val",
        X=np.vstack([train.X, val.X]),
        Y=np.vstack([train.Y, val.Y]),
        frame_idx=np.concatenate([train.frame_idx, val.frame_idx]),
    )


def select_esn(train: SplitData, val: SplitData) -> Tuple[ESN, int, float]:
    """Select the best seed by validation MSE with fixed Nr=50."""
    rows = []
    best_seed = RESERVOIR_SEEDS[0]
    best_mse = np.inf

    for idx, seed in enumerate(RESERVOIR_SEEDS, start=1):
        esn = train_one_esn(seed, train)
        pred = esn.predict(val.X, val.Y)
        mse = np.mean((pred[WASHOUT:] - val.Y[WASHOUT:]) ** 2)
        rows.append({
            "candidate_index": idx,
            "seed": seed,
            "Nr": FIXED_NR,
            "val_mse": mse,
        })

        if mse < best_mse:
            best_mse = mse
            best_seed = seed

        print(
            f"Candidate {idx:03d}/{len(RESERVOIR_SEEDS)}: "
            f"seed={seed}, val_mse={mse:.8g}"
        )

    pd.DataFrame(rows).to_csv(CANDIDATES_CSV, index=False)
    train_val = make_train_val_split(train, val)
    return train_one_esn(best_seed, train_val), best_seed, best_mse


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Compute RMSE, NRMSE, and R2 for each joint."""
    rows = []

    for j_pos, joint in enumerate(JOINT_IDS):
        err = y_pred[:, j_pos] - y_true[:, j_pos]
        rmse = np.sqrt(np.mean(err ** 2))
        col_std = y_true[:, j_pos].std()
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((y_true[:, j_pos] - y_true[:, j_pos].mean()) ** 2)
        rows.append({
            "k": 0,
            "joint": joint,
            "horizon_ms": 0.0,
            "RMSE": rmse,
            "NRMSE": rmse / col_std if col_std > 0 else np.nan,
            "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_CSV, index=False)
    return metrics


def save_prediction_data(test: SplitData, pred: np.ndarray) -> None:
    """Save test-segment true torque and predicted torque."""
    data = {"frame_idx": test.frame_idx}
    for j_pos, joint in enumerate(JOINT_IDS):
        data[f"true_tau_joint{joint}"] = test.Y[:, j_pos]
        data[f"pred_tau_joint{joint}"] = pred[:, j_pos]
    pd.DataFrame(data).to_csv(PREDICTIONS_CSV, index=False)


def plot_predictions(test: SplitData, pred: np.ndarray) -> None:
    """Save true-vs-predicted current torque plot for the test segment."""
    joint_colors = ["tab:blue", "tab:orange", "tab:green"]
    plt.figure(figsize=(10, 4))

    for j_pos, joint in enumerate(JOINT_IDS):
        plt.plot(
            test.frame_idx,
            test.Y[:, j_pos],
            color=joint_colors[j_pos],
            alpha=0.45,
            linestyle="--",
            linewidth=1.5,
            label=f"true tau joint{joint}",
        )
        plt.plot(
            test.frame_idx,
            pred[:, j_pos],
            color=joint_colors[j_pos],
            linewidth=1.6,
            label=f"pred tau joint{joint}",
        )

    plt.xlabel("frame")
    plt.ylabel("torque (N*m)")
    plt.title("ESN current required-torque prediction (with F, no tau history, Nr=50)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "esn_current_torque_pred_vs_true.png", dpi=160)
    plt.close()


def print_metrics(metrics: pd.DataFrame) -> None:
    """Print a compact metrics table."""
    display = metrics.copy()
    display["horizon_ms"] = display["horizon_ms"].map(lambda x: f"{x:.1f}")
    display["RMSE"] = display["RMSE"].map(lambda x: f"{x:.4f}")
    display["NRMSE"] = display["NRMSE"].map(lambda x: f"{x:.4f}")
    display["R2"] = display["R2"].map(lambda x: f"{x:.4f}")
    print(display.to_string(index=False))


def main() -> None:
    """Run seed search, evaluate on test, and save outputs."""
    np.random.seed(SEED)
    ensure_dirs()
    df = load_data(CSV_PATH)
    splits = prepare_data(df)
    esn, best_seed, best_val_mse = select_esn(splits["train"], splits["val"])
    pred = esn.predict(splits["test"].X, splits["test"].Y)
    metrics = compute_metrics(splits["test"].Y, pred)
    save_prediction_data(splits["test"], pred)
    plot_predictions(splits["test"], pred)
    print_metrics(metrics)
    print(f"\nFixed ESN Nr: {FIXED_NR}")
    print(f"Reservoir candidates: {len(RESERVOIR_SEEDS)}")
    print(f"Best reservoir seed: {best_seed}")
    print(f"Best validation MSE: {best_val_mse:.8g}")
    print(f"Candidate scores saved to: {CANDIDATES_CSV}")
    print(f"Metrics saved to: {METRICS_CSV}")
    print(f"Prediction data saved to: {PREDICTIONS_CSV}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
