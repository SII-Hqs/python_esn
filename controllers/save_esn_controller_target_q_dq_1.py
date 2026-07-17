"""Export the selected target q/qdot t+1 ESN as a reusable controller model.

The exported .npz contains the trained ESN matrices, the train-set
standardizer, feature metadata, and timing information needed by
mujoco_esn_controller_target_q_dq_1.py.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ESN import ESN


SEED = 4
CSV_PATH = _PROJECT_ROOT / "data" / "l20a_dynamics_torque_interp_60hz.csv"
RESULTS_DIR = _PROJECT_ROOT / "results"
CANDIDATES_CSV = (
    RESULTS_DIR / "esn_torque_target_q_dq_1_random_reservoir50_candidates_60hz.csv"
)

TRAIN_RATIO = 0.55
VAL_RATIO = 0.15

FS_HZ = 60.0
FORCE_CUTOFF_HZ = 5.0
FILTER_ORDER = 4
TARGET_STATE_OFFSET = 1
WASHOUT = 50

FORCE_COL = "fsr_force_g"
TARGET_COLS = [
    "tau_required_with_fsr_index_joint1",
    "tau_required_with_fsr_index_joint2",
    "tau_required_with_fsr_index_joint3",
]
JOINT_IDS = (1, 2, 3)

FIXED_NR = 50
ESN_PARAMS = {
    "leakRate": 0.3,
    "spectralRadius": 1.5,
    "regularization": 1e-6,
    "biasScaling": 0.1,
    "inputDimension": 13,
}


@dataclass
class SplitData:
    """ESN inputs and required-torque labels for one time segment."""

    name: str
    X: np.ndarray
    Y: np.ndarray
    frame_idx: np.ndarray


@dataclass
class Standardizer:
    """Z-score standardizer fitted only on the training segment."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize input features."""
        return (X - self.mean) / self.std


def ensure_dirs() -> None:
    """Create result directories."""
    RESULTS_DIR.mkdir(exist_ok=True)


def load_best_reservoir_seed(path: Path) -> int:
    """Read the candidate table and return the seed with minimum val_mse."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run contact_torque_esn_target_q_dq_1.py first."
        )
    candidates = pd.read_csv(path)
    best = candidates.loc[candidates["val_mse"].idxmin()]
    return int(best["seed"])


def model_path_for_seed(seed: int) -> Path:
    """Return the exported controller path for the selected seed."""
    return RESULTS_DIR / f"esn_controller_target_q_dq_1_seed{seed}_60hz.npz"


def load_data(path: Path) -> pd.DataFrame:
    """Read CSV and sort by frame_idx."""
    return pd.read_csv(path).sort_values("frame_idx").reset_index(drop=True)


def lowpass(values: np.ndarray) -> np.ndarray:
    """5 Hz Butterworth zero-phase low-pass filter."""
    b, a = signal.butter(FILTER_ORDER, FORCE_CUTOFF_HZ, btype="low", fs=FS_HZ)
    return signal.filtfilt(b, a, values)


def split_frames(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Chronological train/val/test split without shuffling."""
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    return {
        "train": df.iloc[:train_end].copy(),
        "val": df.iloc[train_end:val_end].copy(),
        "test": df.iloc[val_end:].copy(),
    }


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    """Filter F and qdot; keep target torque unchanged."""
    out = frame.copy()
    out["F_filtered_g"] = lowpass(out[FORCE_COL].to_numpy())
    for joint in JOINT_IDS:
        col = f"qvel_index_joint{joint}"
        out[f"{col}_filtered"] = lowpass(out[col].to_numpy())
    return out


def feature_columns() -> List[str]:
    """Return q, filtered qdot, and filtered F input columns."""
    q_cols = [f"qpos_index_joint{joint}" for joint in JOINT_IDS]
    qdot_cols = [f"qvel_index_joint{joint}_filtered" for joint in JOINT_IDS]
    return q_cols + qdot_cols + ["F_filtered_g"]


def build_samples(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 13-D u(t) and current-frame required torque labels."""
    base = frame[feature_columns()].to_numpy()
    target_q_dq = frame[feature_columns()[:6]].to_numpy()
    tau = frame[TARGET_COLS].to_numpy()
    X_rows = []
    Y_rows = []
    frame_ids = []

    for t in range(0, len(frame) - TARGET_STATE_OFFSET):
        X_rows.append(np.concatenate([base[t], target_q_dq[t + TARGET_STATE_OFFSET]]))
        Y_rows.append(tau[t, :])
        frame_ids.append(frame["frame_idx"].iloc[t])

    return np.asarray(X_rows), np.asarray(Y_rows), np.asarray(frame_ids)


def fit_standardizer(X_train: np.ndarray) -> Standardizer:
    """Fit the input standardizer using only training inputs."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return Standardizer(mean=mean, std=std)


def prepare_data(df: pd.DataFrame) -> Tuple[Dict[str, SplitData], Standardizer]:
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
    return splits, standardizer


def make_train_val_split(train: SplitData, val: SplitData) -> SplitData:
    """Concatenate train and val for final controller training."""
    return SplitData(
        name="train_val",
        X=np.vstack([train.X, val.X]),
        Y=np.vstack([train.Y, val.Y]),
        frame_idx=np.concatenate([train.frame_idx, val.frame_idx]),
    )


def train_esn(seed: int, train: SplitData) -> ESN:
    """Create one fixed-size random reservoir and train its readout."""
    np.random.seed(seed)
    esn = ESN(FIXED_NR, **ESN_PARAMS)
    esn.train(train.X, train.Y, WASHOUT)
    return esn


def compute_test_mse(esn: ESN, test: SplitData) -> float:
    """Compute overall test MSE before export as a quick sanity check."""
    pred = esn.predict(test.X, test.Y)
    return float(np.mean((pred[WASHOUT:] - test.Y[WASHOUT:]) ** 2))


def save_controller(
    esn: ESN,
    standardizer: Standardizer,
    path: Path,
    reservoir_seed: int,
) -> None:
    """Save all parameters needed by the runtime ESN controller."""
    np.savez(
        path,
        Win=esn.Win,
        Wr=esn.Wr.toarray(),
        Wb=esn.Wb,
        Wout=esn.Wout,
        standardizer_mean=standardizer.mean,
        standardizer_std=standardizer.std,
        reservoir_seed=np.asarray(reservoir_seed, dtype=np.int64),
        Nr=np.asarray(FIXED_NR, dtype=np.int64),
        input_dimension=np.asarray(ESN_PARAMS["inputDimension"], dtype=np.int64),
        output_dimension=np.asarray(len(JOINT_IDS), dtype=np.int64),
        leak_rate=np.asarray(esn.alpha, dtype=float),
        dt=np.asarray(esn.dt, dtype=float),
        spectral_radius=np.asarray(esn.rho, dtype=float),
        regularization=np.asarray(esn.lambda_, dtype=float),
        input_scaling=np.asarray(esn.inputScaling, dtype=float),
        bias_scaling=np.asarray(esn.biasScaling, dtype=float),
        connectivity=np.asarray(esn.connectivity, dtype=float),
        fs_hz=np.asarray(FS_HZ, dtype=float),
        force_cutoff_hz=np.asarray(FORCE_CUTOFF_HZ, dtype=float),
        filter_order=np.asarray(FILTER_ORDER, dtype=np.int64),
        target_state_offset=np.asarray(TARGET_STATE_OFFSET, dtype=np.int64),
        horizons=np.asarray([0], dtype=np.int64),
        joint_ids=np.asarray(JOINT_IDS, dtype=np.int64),
        feature_columns=np.asarray(feature_columns(), dtype=str),
        target_columns=np.asarray(TARGET_COLS, dtype=str),
        source_csv=np.asarray(str(CSV_PATH), dtype=str),
    )


def main() -> None:
    """Train the selected target q/qdot t+1 controller and export .npz."""
    ensure_dirs()
    best_seed = load_best_reservoir_seed(CANDIDATES_CSV)
    model_path = model_path_for_seed(best_seed)
    df = load_data(CSV_PATH)
    splits, standardizer = prepare_data(df)
    train_val = make_train_val_split(splits["train"], splits["val"])
    esn = train_esn(best_seed, train_val)
    test_mse = compute_test_mse(esn, splits["test"])
    save_controller(esn, standardizer, model_path, best_seed)

    print(f"Saved ESN controller to: {model_path}")
    print(f"Reservoir seed: {best_seed}")
    print(f"Nr: {FIXED_NR}")
    print(f"Input dimension: {ESN_PARAMS['inputDimension']}")
    print(f"Output dimension: {len(JOINT_IDS)}")
    print(f"Target state offset: {TARGET_STATE_OFFSET}")
    print(f"Sanity-check test MSE: {test_mse:.8g}")


if __name__ == "__main__":
    main()
