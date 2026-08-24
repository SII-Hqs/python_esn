"""Train an ESN on open/grasp trajectories with one-hot action state.

Inputs at time t:
- 21 joint positions
- 21 joint velocities
- one-hot action state: [is_open, is_grasp]

Target:
- 21 inverse torques at time t+1
"""

import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ESN import ESN


SEED = 42
TRAIN_FILES_PER_STATE = 18
VALIDATION_FILES_PER_STATE = 3
N_RESERVOIR_CANDIDATES = 100
RESERVOIR_SEEDS = tuple(range(SEED, SEED + N_RESERVOIR_CANDIDATES))
RESERVOIR_SIZES = (50, 100, 200, 300)
TARGET_OFFSET = 1
WASHOUT = 5
USE_LOWPASS_FILTER = True
FILTER_SAMPLE_RATE_HZ = 1.0 / 0.018
FILTER_CUTOFF_HZ = 6.0
FILTER_ORDER = 2
FILTER_QPOS = False
FILTER_QVEL = True
FILTER_TAU = True

OPEN_DIR = _PROJECT_ROOT / "data" / "open"
GRASP_DIR = _PROJECT_ROOT / "data" / "grasp"
RESULTS_DIR = _PROJECT_ROOT / "results" / "open_grasp_onehot_esn"
FIGURES_DIR = RESULTS_DIR / "figures"
TEST_TRAJECTORY_FIGURES_DIR = FIGURES_DIR / "test_trajectories"
TRAIN_METRICS_CSV = RESULTS_DIR / "train_joint_metrics.csv"
TEST_METRICS_CSV = RESULTS_DIR / "test_joint_metrics.csv"
TRAIN_STATE_METRICS_CSV = RESULTS_DIR / "train_state_metrics.csv"
TEST_STATE_METRICS_CSV = RESULTS_DIR / "test_state_metrics.csv"
TRAIN_PREDICTIONS_CSV = RESULTS_DIR / "train_predictions.csv"
TEST_PREDICTIONS_CSV = RESULTS_DIR / "test_predictions.csv"
TRAIN_SEGMENTS_CSV = RESULTS_DIR / "train_trajectory_segments.csv"
TEST_SEGMENTS_CSV = RESULTS_DIR / "test_trajectory_segments.csv"
SPLITS_CSV = RESULTS_DIR / "file_splits.csv"
MODEL_NPZ = RESULTS_DIR / "open_grasp_onehot_esn_model.npz"
CANDIDATES_CSV = RESULTS_DIR / "reservoir_seed_candidates.csv"
FILTER_CONFIG_CSV = RESULTS_DIR / "filter_config.csv"
HAND_MODEL_URDF = (
    _PROJECT_ROOT / "L20" / "linker_hand_l20_right" / "linker_hand_l20_right.urdf"
)
QPOS_BOUND_TOLERANCE = 1e-3

STATE_ONE_HOT = {
    "open": np.array([1.0, 0.0]),
    "grasp": np.array([0.0, 1.0]),
}

ESN_PARAMS = {
    "dt": 0.3,
    "spectralRadius": 0.9,
    "inputScaling": 0.5,
    "biasScaling": 0.1,
    "regularization": 1e-4,
    "connectivity": 0.1,
    "inputDimension": 44,
}


@dataclass
class Standardizer:
    """Z-score transform fitted on training data."""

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

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass
class Trajectory:
    """One CSV trajectory converted to ESN samples."""

    path: Path
    state: str
    split: str
    X: np.ndarray
    Y: np.ndarray
    source_time: np.ndarray
    target_time: np.ndarray
    sample_idx: np.ndarray


@dataclass
class InputNormalizer:
    """Physical qpos scaling plus train-only qvel Z-score scaling."""

    qpos_lower: np.ndarray
    qpos_upper: np.ndarray
    qvel_standardizer: Standardizer

    @property
    def continuous_mean(self) -> np.ndarray:
        qpos_center = 0.5 * (self.qpos_lower + self.qpos_upper)
        return np.concatenate([qpos_center, self.qvel_standardizer.mean])

    @property
    def continuous_scale(self) -> np.ndarray:
        qpos_half_range = 0.5 * (self.qpos_upper - self.qpos_lower)
        return np.concatenate([qpos_half_range, self.qvel_standardizer.std])

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = values.copy()
        qpos = transformed[:, :21]
        below = qpos < self.qpos_lower - QPOS_BOUND_TOLERANCE
        above = qpos > self.qpos_upper + QPOS_BOUND_TOLERANCE
        if np.any(below) or np.any(above):
            max_violation = max(
                float(np.max(self.qpos_lower - qpos, initial=0.0)),
                float(np.max(qpos - self.qpos_upper, initial=0.0)),
            )
            raise ValueError(
                "qpos exceeds URDF joint limits by up to "
                f"{max_violation:.6g} rad"
            )

        qpos = np.clip(qpos, self.qpos_lower, self.qpos_upper)
        transformed[:, :21] = (
            2.0 * (qpos - self.qpos_lower) / (self.qpos_upper - self.qpos_lower)
            - 1.0
        )
        transformed[:, 21:42] = self.qvel_standardizer.transform(
            transformed[:, 21:42]
        )
        return transformed


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TEST_TRAJECTORY_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def sorted_csvs(directory: Path) -> List[Path]:
    files = sorted(directory.glob("*.csv"))
    if len(files) <= TRAIN_FILES_PER_STATE:
        raise ValueError(
            f"{directory} has {len(files)} CSV files; need more than "
            f"{TRAIN_FILES_PER_STATE} to leave test files."
        )
    return files


def split_files() -> Dict[str, List[Tuple[Path, str, str]]]:
    """Return deterministic file-level splits for seed selection and final test."""
    rows: Dict[str, List[Tuple[Path, str, str]]] = {
        "seed_train": [],
        "validation": [],
        "train": [],
        "test": [],
    }
    for state, directory in (("open", OPEN_DIR), ("grasp", GRASP_DIR)):
        files = sorted_csvs(directory)
        train_files = files[:TRAIN_FILES_PER_STATE]
        seed_train_files = train_files[:-VALIDATION_FILES_PER_STATE]
        validation_files = train_files[-VALIDATION_FILES_PER_STATE:]
        test_files = files[TRAIN_FILES_PER_STATE:]
        rows["seed_train"].extend((path, state, "seed_train") for path in seed_train_files)
        rows["validation"].extend(
            (path, state, "validation") for path in validation_files
        )
        rows["train"].extend((path, state, "train") for path in train_files)
        rows["test"].extend((path, state, "test") for path in test_files)
    return rows


def column_groups(path: Path) -> Tuple[List[str], List[str], List[str]]:
    columns = list(pd.read_csv(path, nrows=0).columns)
    qpos_cols = [col for col in columns if col.startswith("qpos_")]
    qvel_cols = [col for col in columns if col.startswith("qvel_")]
    tau_cols = [col for col in columns if col.startswith("tau_inverse_")]

    if len(qpos_cols) != 21 or len(qvel_cols) != 21 or len(tau_cols) != 21:
        raise ValueError(
            f"Expected 21 qpos/qvel/tau columns in {path.name}, got "
            f"{len(qpos_cols)}/{len(qvel_cols)}/{len(tau_cols)}."
        )
    return qpos_cols, qvel_cols, tau_cols


def load_qpos_limits(qpos_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Load qpos lower/upper limits in CSV column order from the hand URDF."""
    root = ET.parse(HAND_MODEL_URDF).getroot()
    ranges: Dict[str, Tuple[float, float]] = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if name is None or limit is None:
            continue
        lower_text = limit.get("lower")
        upper_text = limit.get("upper")
        if lower_text is None or upper_text is None:
            continue
        ranges[name] = (float(lower_text), float(upper_text))

    missing = [col for col in qpos_cols if col.removeprefix("qpos_") not in ranges]
    if missing:
        raise ValueError(
            f"Missing URDF joint limits for qpos columns: {', '.join(missing)}"
        )

    ordered = [ranges[col.removeprefix("qpos_")] for col in qpos_cols]
    lower = np.asarray([limits[0] for limits in ordered], dtype=float)
    upper = np.asarray([limits[1] for limits in ordered], dtype=float)
    if np.any(upper <= lower):
        raise ValueError("MuJoCo qpos upper limits must exceed lower limits")
    return lower, upper


def lowpass(values: np.ndarray) -> np.ndarray:
    """Apply per-trajectory zero-phase low-pass filtering."""
    if not USE_LOWPASS_FILTER or len(values) < 4:
        return values.copy()

    sos = signal.butter(
        FILTER_ORDER,
        FILTER_CUTOFF_HZ,
        btype="lowpass",
        fs=FILTER_SAMPLE_RATE_HZ,
        output="sos",
    )
    return signal.sosfiltfilt(sos, values, axis=0)


def load_trajectory(
    path: Path,
    state: str,
    split: str,
    qpos_cols: List[str],
    qvel_cols: List[str],
    tau_cols: List[str],
) -> Trajectory:
    """Load one CSV and create x(t) -> tau(t+1) samples."""
    df = pd.read_csv(path).sort_values("sim_time").reset_index(drop=True)
    if len(df) <= TARGET_OFFSET:
        raise ValueError(f"{path} is too short for target offset {TARGET_OFFSET}.")

    qpos = df[qpos_cols].to_numpy(dtype=float)
    qvel = df[qvel_cols].to_numpy(dtype=float)
    tau = df[tau_cols].to_numpy(dtype=float)
    if FILTER_QPOS:
        qpos = lowpass(qpos)
    if FILTER_QVEL:
        qvel = lowpass(qvel)
    if FILTER_TAU:
        tau = lowpass(tau)

    continuous = np.hstack([qpos, qvel])
    state_features = np.repeat(
        STATE_ONE_HOT[state].reshape(1, -1),
        len(df) - TARGET_OFFSET,
        axis=0,
    )
    X = np.hstack([continuous[:-TARGET_OFFSET], state_features])
    Y = tau[TARGET_OFFSET:]

    return Trajectory(
        path=path,
        state=state,
        split=split,
        X=X,
        Y=Y,
        source_time=df["sim_time"].to_numpy(dtype=float)[:-TARGET_OFFSET],
        target_time=df["sim_time"].to_numpy(dtype=float)[TARGET_OFFSET:],
        sample_idx=np.arange(len(df) - TARGET_OFFSET),
    )


def load_split_trajectories(
    files_by_split: Dict[str, List[Tuple[Path, str, str]]],
    qpos_cols: List[str],
    qvel_cols: List[str],
    tau_cols: List[str],
) -> Dict[str, List[Trajectory]]:
    trajectories: Dict[str, List[Trajectory]] = {
        split: [] for split in files_by_split
    }
    for split, rows in files_by_split.items():
        for path, state, _ in rows:
            trajectories[split].append(
                load_trajectory(path, state, split, qpos_cols, qvel_cols, tau_cols)
            )
    return trajectories


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def normalize_trajectories(
    trajectories: Dict[str, List[Trajectory]],
    fit_split: str,
    qpos_lower: np.ndarray,
    qpos_upper: np.ndarray,
) -> Tuple[Dict[str, List[Trajectory]], InputNormalizer, Standardizer]:
    """Physically scale qpos and Z-score qvel/targets using one fit split."""
    train_qvel = stack(traj.X[:, 21:42] for traj in trajectories[fit_split])
    train_targets = stack(traj.Y for traj in trajectories[fit_split])
    input_normalizer = InputNormalizer(
        qpos_lower=qpos_lower,
        qpos_upper=qpos_upper,
        qvel_standardizer=Standardizer.fit(train_qvel),
    )
    target_standardizer = Standardizer.fit(train_targets)

    transformed: Dict[str, List[Trajectory]] = {split: [] for split in trajectories}
    for split, items in trajectories.items():
        for traj in items:
            X = input_normalizer.transform(traj.X)
            Y = target_standardizer.transform(traj.Y)
            transformed[split].append(
                Trajectory(
                    path=traj.path,
                    state=traj.state,
                    split=traj.split,
                    X=X,
                    Y=Y,
                    source_time=traj.source_time,
                    target_time=traj.target_time,
                    sample_idx=traj.sample_idx,
                )
            )
    return transformed, input_normalizer, target_standardizer


def reservoir_states(esn: ESN, inputs: np.ndarray) -> np.ndarray:
    """Generate readout states for one trajectory, resetting reservoir to zero."""
    x = np.zeros((esn.Nr, 1))
    states = np.zeros((len(inputs), 1 + esn.inputDim + esn.Nr))

    for i, row in enumerate(inputs):
        u = row.reshape(-1, 1)
        x_dot = -x + np.tanh(esn.Win @ u + esn.Wr @ x + esn.Wb)
        x = x + x_dot * esn.dt
        states[i, :] = np.vstack([1.0, u, x]).ravel()

    return states


def fit_readout(esn: ESN, trajectories: List[Trajectory]) -> None:
    """Train readout with per-trajectory washout and ridge regression."""
    state_blocks = []
    target_blocks = []
    for traj in trajectories:
        states = reservoir_states(esn, traj.X)
        state_blocks.append(states[WASHOUT:])
        target_blocks.append(traj.Y[WASHOUT:])

    readout_states = stack(state_blocks)
    targets = stack(target_blocks)
    gram = readout_states.T @ readout_states
    rhs = readout_states.T @ targets
    reg = esn.lambda_ * np.eye(gram.shape[0])
    esn.Wout = np.linalg.solve(gram + reg, rhs).T


def make_esn(seed: int, reservoir_size: int) -> ESN:
    """Create one deterministic random reservoir."""
    np.random.seed(seed)
    return ESN(reservoir_size, **ESN_PARAMS)


def predict_trajectories(
    esn: ESN,
    trajectories: List[Trajectory],
    target_standardizer: Standardizer,
) -> pd.DataFrame:
    """Predict every sample in every trajectory and return raw-unit rows."""
    rows = []
    for traj in trajectories:
        states = reservoir_states(esn, traj.X)
        pred_scaled = states @ esn.Wout.T
        pred = target_standardizer.inverse_transform(pred_scaled)
        truth = target_standardizer.inverse_transform(traj.Y)

        for i in range(len(traj.X)):
            row = {
                "file": traj.path.name,
                "state": traj.state,
                "sample_idx": int(traj.sample_idx[i]),
                "source_time": traj.source_time[i],
                "target_time": traj.target_time[i],
                "after_washout": bool(traj.sample_idx[i] >= WASHOUT),
            }
            for joint_idx in range(truth.shape[1]):
                row[f"true_tau_{joint_idx:02d}"] = truth[i, joint_idx]
                row[f"pred_tau_{joint_idx:02d}"] = pred[i, joint_idx]
            rows.append(row)
    return pd.DataFrame(rows)


def prediction_mse(predictions: pd.DataFrame) -> float:
    """Return raw-unit MSE over all post-washout predicted torque values."""
    eval_rows = predictions[predictions["after_washout"]]
    true = eval_rows[value_columns(eval_rows, "true_tau_")].to_numpy()
    pred = eval_rows[value_columns(eval_rows, "pred_tau_")].to_numpy()
    return float(np.mean((pred - true) ** 2))


def select_reservoir_seed(
    raw_trajectories: Dict[str, List[Trajectory]],
    qpos_lower: np.ndarray,
    qpos_upper: np.ndarray,
) -> Tuple[int, int, pd.DataFrame]:
    """Choose the reservoir size and seed with the lowest validation MSE."""
    selection_trajectories, _, selection_target_standardizer = normalize_trajectories(
        raw_trajectories,
        fit_split="seed_train",
        qpos_lower=qpos_lower,
        qpos_upper=qpos_upper,
    )
    rows = []
    best_reservoir_size = RESERVOIR_SIZES[0]
    best_seed = RESERVOIR_SEEDS[0]
    best_mse = np.inf
    total_candidates = len(RESERVOIR_SIZES) * len(RESERVOIR_SEEDS)
    candidate_idx = 0

    for reservoir_size in RESERVOIR_SIZES:
        for seed in RESERVOIR_SEEDS:
            candidate_idx += 1
            esn = make_esn(seed, reservoir_size)
            fit_readout(esn, selection_trajectories["seed_train"])
            val_predictions = predict_trajectories(
                esn,
                selection_trajectories["validation"],
                selection_target_standardizer,
            )
            val_mse = prediction_mse(val_predictions)
            rows.append(
                {
                    "candidate_index": candidate_idx,
                    "seed": seed,
                    "reservoir_size": reservoir_size,
                    "validation_mse": val_mse,
                }
            )

            if val_mse < best_mse:
                best_mse = val_mse
                best_seed = seed
                best_reservoir_size = reservoir_size

            print(
                f"Candidate {candidate_idx:03d}/{total_candidates}: "
                f"Nr={reservoir_size}, seed={seed}, validation_mse={val_mse:.8g}"
            )

    candidates = pd.DataFrame(rows).sort_values("validation_mse").reset_index(drop=True)
    return best_reservoir_size, best_seed, candidates


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    std = float(np.std(y_true))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "MSE": mse,
        "RMSE": rmse,
        "NRMSE": rmse / std if std > 0.0 else np.nan,
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan,
    }


def compute_joint_metrics(predictions: pd.DataFrame, tau_cols: List[str]) -> pd.DataFrame:
    """Compute per-joint metrics on post-washout samples."""
    eval_rows = predictions[predictions["after_washout"]].copy()
    rows = []
    for joint_idx, tau_col in enumerate(tau_cols):
        true = eval_rows[f"true_tau_{joint_idx:02d}"].to_numpy()
        pred = eval_rows[f"pred_tau_{joint_idx:02d}"].to_numpy()
        rows.append(
            {
                "joint_index": joint_idx,
                "joint_name": tau_col.removeprefix("tau_inverse_"),
                "samples": len(eval_rows),
                **metric_values(true, pred),
            }
        )
    return pd.DataFrame(rows)


def compute_state_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate metrics for each one-hot action state."""
    rows = []
    for state, group in predictions[predictions["after_washout"]].groupby("state"):
        true_cols = [col for col in group.columns if col.startswith("true_tau_")]
        pred_cols = [col for col in group.columns if col.startswith("pred_tau_")]
        true = group[true_cols].to_numpy()
        pred = group[pred_cols].to_numpy()
        rows.append(
            {
                "state": state,
                "trajectories": group["file"].nunique(),
                "samples": len(group),
                **metric_values(true, pred),
            }
        )
    return pd.DataFrame(rows)


def save_file_splits(files_by_split: Dict[str, List[Tuple[Path, str, str]]]) -> None:
    rows = []
    for split, items in files_by_split.items():
        for path, state, _ in items:
            rows.append({"split": split, "state": state, "file": path.name})
    pd.DataFrame(rows).to_csv(SPLITS_CSV, index=False)


def save_filter_config() -> None:
    row = {
        "use_lowpass_filter": USE_LOWPASS_FILTER,
        "sample_rate_hz": FILTER_SAMPLE_RATE_HZ,
        "cutoff_hz": FILTER_CUTOFF_HZ,
        "order": FILTER_ORDER,
        "filter_qpos": FILTER_QPOS,
        "filter_qvel": FILTER_QVEL,
        "filter_tau": FILTER_TAU,
        "filter_type": "butterworth_sosfiltfilt_zero_phase",
    }
    pd.DataFrame([row]).to_csv(FILTER_CONFIG_CSV, index=False)


def save_model(
    esn: ESN,
    input_normalizer: InputNormalizer,
    target_standardizer: Standardizer,
    qpos_cols: List[str],
    qvel_cols: List[str],
    tau_cols: List[str],
) -> None:
    """Save enough data to run the trained model later."""
    np.savez(
        MODEL_NPZ,
        Win=esn.Win,
        Wb=esn.Wb,
        Wr=esn.Wr.toarray(),
        Wout=esn.Wout,
        reservoir_size=esn.Nr,
        dt=esn.dt,
        input_dim=esn.inputDim,
        input_normalization=np.asarray("qpos_physical_qvel_zscore"),
        continuous_input_mean=input_normalizer.continuous_mean,
        continuous_input_std=input_normalizer.continuous_scale,
        qpos_lower=input_normalizer.qpos_lower,
        qpos_upper=input_normalizer.qpos_upper,
        qvel_mean=input_normalizer.qvel_standardizer.mean,
        qvel_std=input_normalizer.qvel_standardizer.std,
        qpos_bound_tolerance=np.asarray(QPOS_BOUND_TOLERANCE),
        hand_model_urdf=np.asarray(str(HAND_MODEL_URDF.relative_to(_PROJECT_ROOT))),
        target_mean=target_standardizer.mean,
        target_std=target_standardizer.std,
        qpos_cols=np.asarray(qpos_cols),
        qvel_cols=np.asarray(qvel_cols),
        tau_cols=np.asarray(tau_cols),
        state_names=np.asarray(["open", "grasp"]),
        state_one_hot=np.asarray([STATE_ONE_HOT["open"], STATE_ONE_HOT["grasp"]]),
        use_lowpass_filter=USE_LOWPASS_FILTER,
        filter_sample_rate_hz=FILTER_SAMPLE_RATE_HZ,
        filter_cutoff_hz=FILTER_CUTOFF_HZ,
        filter_order=FILTER_ORDER,
        filter_qpos=FILTER_QPOS,
        filter_qvel=FILTER_QVEL,
        filter_tau=FILTER_TAU,
    )


def value_columns(predictions: pd.DataFrame, prefix: str) -> List[str]:
    return sorted(col for col in predictions.columns if col.startswith(prefix))


def trajectory_segments(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return concatenated x-axis ranges for each trajectory, preserving order."""
    eval_rows = predictions[predictions["after_washout"]].copy()
    rows = []
    start = 0

    for trajectory_idx, ((state, file_name), group) in enumerate(
        eval_rows.groupby(["state", "file"], sort=False),
        start=1,
    ):
        samples = len(group)
        rows.append(
            {
                "trajectory_idx": trajectory_idx,
                "state": state,
                "file": file_name,
                "start_x": start,
                "end_x": start + samples - 1,
                "samples": samples,
            }
        )
        start += samples

    return pd.DataFrame(rows)


def plot_timeseries(
    predictions: pd.DataFrame,
    tau_cols: List[str],
    split: str,
) -> Path:
    """Plot true vs predicted torque for all joints in one grid."""
    eval_rows = predictions[predictions["after_washout"]].reset_index(drop=True)
    segments = trajectory_segments(predictions)
    x = np.arange(len(eval_rows))
    fig, axes = plt.subplots(7, 3, figsize=(17, 20), sharex=True)
    axes_flat = axes.ravel()

    for joint_idx, tau_col in enumerate(tau_cols):
        ax = axes_flat[joint_idx]
        joint_name = tau_col.removeprefix("tau_inverse_")
        true = eval_rows[f"true_tau_{joint_idx:02d}"].to_numpy()
        pred = eval_rows[f"pred_tau_{joint_idx:02d}"].to_numpy()
        ax.plot(x, true, color="tab:blue", linewidth=0.9, alpha=0.75, label="true")
        ax.plot(x, pred, color="tab:orange", linewidth=0.9, alpha=0.85, label="pred")
        for boundary in segments["end_x"].iloc[:-1]:
            ax.axvline(boundary + 0.5, color="0.25", linewidth=0.7, linestyle="--", alpha=0.45)
        ax.set_title(joint_name, fontsize=9)
        ax.grid(True, alpha=0.25)
        if joint_idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"{split} torque prediction after washout; dashed lines mark trajectory boundaries",
        fontsize=14,
    )
    fig.supxlabel("concatenated post-washout sample index")
    fig.supylabel("torque (N*m)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    path = FIGURES_DIR / f"{split}_all_joints_timeseries.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_single_trajectory_timeseries(
    group: pd.DataFrame,
    tau_cols: List[str],
    trajectory_idx: int,
    state: str,
    file_name: str,
) -> Path:
    """Plot all joints for one test trajectory."""
    group = group[group["after_washout"]].reset_index(drop=True)
    x = group["sample_idx"].to_numpy()
    fig, axes = plt.subplots(7, 3, figsize=(17, 20), sharex=True)
    axes_flat = axes.ravel()

    for joint_idx, tau_col in enumerate(tau_cols):
        ax = axes_flat[joint_idx]
        joint_name = tau_col.removeprefix("tau_inverse_")
        true = group[f"true_tau_{joint_idx:02d}"].to_numpy()
        pred = group[f"pred_tau_{joint_idx:02d}"].to_numpy()
        ax.plot(x, true, color="tab:blue", linewidth=1.0, alpha=0.78, label="true")
        ax.plot(x, pred, color="tab:orange", linewidth=1.0, alpha=0.88, label="pred")
        ax.set_title(joint_name, fontsize=9)
        ax.grid(True, alpha=0.25)
        if joint_idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"test trajectory {trajectory_idx}: {state} | {file_name}",
        fontsize=12,
    )
    fig.supxlabel("sample index in this CSV after washout")
    fig.supylabel("torque (N*m)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    safe_stem = Path(file_name).stem
    path = TEST_TRAJECTORY_FIGURES_DIR / (
        f"test_{trajectory_idx:02d}_{state}_{safe_stem}.png"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_test_trajectories(
    test_predictions: pd.DataFrame,
    tau_cols: List[str],
) -> List[Path]:
    """Create one all-joint plot for each test CSV."""
    paths = []
    eval_rows = test_predictions[test_predictions["after_washout"]]
    grouped = eval_rows.groupby(["state", "file"], sort=False)

    for trajectory_idx, ((state, file_name), group) in enumerate(grouped, start=1):
        paths.append(
            plot_single_trajectory_timeseries(
                group,
                tau_cols,
                trajectory_idx,
                state,
                file_name,
            )
        )

    return paths


def plot_scatter(predictions: pd.DataFrame, split: str) -> Path:
    """Plot flattened true-vs-predicted torque values."""
    eval_rows = predictions[predictions["after_washout"]]
    true = eval_rows[value_columns(eval_rows, "true_tau_")].to_numpy().ravel()
    pred = eval_rows[value_columns(eval_rows, "pred_tau_")].to_numpy().ravel()

    max_points = 20000
    if len(true) > max_points:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(true), size=max_points, replace=False)
        true = true[idx]
        pred = pred[idx]

    min_value = min(float(true.min()), float(pred.min()))
    max_value = max(float(true.max()), float(pred.max()))
    pad = 0.05 * (max_value - min_value if max_value > min_value else 1.0)
    lo = min_value - pad
    hi = max_value + pad

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(true, pred, s=8, alpha=0.25, color="tab:purple", edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.0, linestyle="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("true torque (N*m)")
    ax.set_ylabel("predicted torque (N*m)")
    ax.set_title(f"{split} true vs predicted torque")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / f"{split}_true_vs_pred_scatter.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_state_rmse(
    train_state_metrics: pd.DataFrame,
    test_state_metrics: pd.DataFrame,
) -> Path:
    """Plot open/grasp RMSE comparison for train and test splits."""
    train = train_state_metrics.assign(split="train")
    test = test_state_metrics.assign(split="test")
    metrics = pd.concat([train, test], ignore_index=True)
    states = ["open", "grasp"]
    x = np.arange(len(states))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for offset, split in ((-width / 2, "train"), (width / 2, "test")):
        values = [
            metrics[(metrics["split"] == split) & (metrics["state"] == state)][
                "RMSE"
            ].iloc[0]
            for state in states
        ]
        ax.bar(x + offset, values, width=width, label=split)

    ax.set_xticks(x, states)
    ax.set_ylabel("RMSE (N*m)")
    ax.set_title("State-level RMSE after washout")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "state_rmse_train_vs_test.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_plots(
    train_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    tau_cols: List[str],
    train_state_metrics: pd.DataFrame,
    test_state_metrics: pd.DataFrame,
) -> List[Path]:
    paths = [
        plot_timeseries(train_predictions, tau_cols, "train"),
        plot_timeseries(test_predictions, tau_cols, "test"),
        plot_scatter(train_predictions, "train"),
        plot_scatter(test_predictions, "test"),
        plot_state_rmse(train_state_metrics, test_state_metrics),
    ]
    paths.extend(plot_test_trajectories(test_predictions, tau_cols))
    return paths


def print_summary(
    trajectories: Dict[str, List[Trajectory]],
    train_joint_metrics: pd.DataFrame,
    test_joint_metrics: pd.DataFrame,
    train_state_metrics: pd.DataFrame,
    test_state_metrics: pd.DataFrame,
    best_reservoir_size: int,
    best_seed: int,
    best_validation_mse: float,
) -> None:
    print("Dataset split:")
    for split in ("seed_train", "validation", "train", "test"):
        items = trajectories[split]
        counts = pd.Series([traj.state for traj in items]).value_counts().to_dict()
        samples = sum(len(traj.X) for traj in items)
        print(f"  {split}: {len(items)} files, {samples} samples, states={counts}")

    print(f"\nBest reservoir size: {best_reservoir_size}")
    print(f"Best reservoir seed: {best_seed}")
    print(f"Best validation MSE: {best_validation_mse:.8g}")

    for split, state_metrics in (
        ("train", train_state_metrics),
        ("test", test_state_metrics),
    ):
        print(f"\n{split.title()} state metrics after per-trajectory washout:")
        display = state_metrics.copy()
        for col in ("MSE", "RMSE", "NRMSE", "R2"):
            display[col] = display[col].map(lambda value: f"{value:.6g}")
        print(display.to_string(index=False))

    for split, joint_metrics in (
        ("train", train_joint_metrics),
        ("test", test_joint_metrics),
    ):
        print(f"\n{split.title()} mean joint metrics after per-trajectory washout:")
        mean_metrics = joint_metrics[["MSE", "RMSE", "NRMSE", "R2"]].mean()
        for name, value in mean_metrics.items():
            print(f"  {name}: {value:.6g}")


def main() -> None:
    ensure_results_dir()
    files_by_split = split_files()
    qpos_cols, qvel_cols, tau_cols = column_groups(files_by_split["train"][0][0])
    qpos_lower, qpos_upper = load_qpos_limits(qpos_cols)
    raw_trajectories = load_split_trajectories(
        files_by_split, qpos_cols, qvel_cols, tau_cols
    )
    best_reservoir_size, best_seed, candidates = select_reservoir_seed(
        raw_trajectories,
        qpos_lower,
        qpos_upper,
    )
    best_validation_mse = float(candidates.iloc[0]["validation_mse"])
    trajectories, input_normalizer, target_standardizer = normalize_trajectories(
        raw_trajectories,
        fit_split="train",
        qpos_lower=qpos_lower,
        qpos_upper=qpos_upper,
    )

    esn = make_esn(best_seed, best_reservoir_size)
    fit_readout(esn, trajectories["train"])

    train_predictions = predict_trajectories(
        esn, trajectories["train"], target_standardizer
    )
    test_predictions = predict_trajectories(
        esn, trajectories["test"], target_standardizer
    )
    train_joint_metrics = compute_joint_metrics(train_predictions, tau_cols)
    test_joint_metrics = compute_joint_metrics(test_predictions, tau_cols)
    train_state_metrics = compute_state_metrics(train_predictions)
    test_state_metrics = compute_state_metrics(test_predictions)
    figure_paths = make_plots(
        train_predictions,
        test_predictions,
        tau_cols,
        train_state_metrics,
        test_state_metrics,
    )

    save_file_splits(files_by_split)
    candidates.to_csv(CANDIDATES_CSV, index=False)
    save_filter_config()
    trajectory_segments(train_predictions).to_csv(TRAIN_SEGMENTS_CSV, index=False)
    trajectory_segments(test_predictions).to_csv(TEST_SEGMENTS_CSV, index=False)
    train_predictions.to_csv(TRAIN_PREDICTIONS_CSV, index=False)
    test_predictions.to_csv(TEST_PREDICTIONS_CSV, index=False)
    train_joint_metrics.to_csv(TRAIN_METRICS_CSV, index=False)
    test_joint_metrics.to_csv(TEST_METRICS_CSV, index=False)
    train_state_metrics.to_csv(TRAIN_STATE_METRICS_CSV, index=False)
    test_state_metrics.to_csv(TEST_STATE_METRICS_CSV, index=False)
    save_model(esn, input_normalizer, target_standardizer, qpos_cols, qvel_cols, tau_cols)
    print_summary(
        trajectories,
        train_joint_metrics,
        test_joint_metrics,
        train_state_metrics,
        test_state_metrics,
        best_reservoir_size,
        best_seed,
        best_validation_mse,
    )
    print(f"\nSaved candidate seed scores: {CANDIDATES_CSV}")
    print(f"\nSaved train predictions: {TRAIN_PREDICTIONS_CSV}")
    print(f"Saved test predictions: {TEST_PREDICTIONS_CSV}")
    print(f"Saved train joint metrics: {TRAIN_METRICS_CSV}")
    print(f"Saved test joint metrics: {TEST_METRICS_CSV}")
    print(f"Saved train state metrics: {TRAIN_STATE_METRICS_CSV}")
    print(f"Saved test state metrics: {TEST_STATE_METRICS_CSV}")
    print(f"Saved train trajectory segments: {TRAIN_SEGMENTS_CSV}")
    print(f"Saved test trajectory segments: {TEST_SEGMENTS_CSV}")
    print(f"Saved file splits: {SPLITS_CSV}")
    print(f"Saved filter config: {FILTER_CONFIG_CSV}")
    print(f"Saved model: {MODEL_NPZ}")
    print("Saved figures:")
    for path in figure_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
