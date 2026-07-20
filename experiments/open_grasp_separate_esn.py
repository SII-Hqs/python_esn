"""Train separate single-task ESNs for open and grasp trajectories.

Each task gets its own reservoir and readout:
- open ESN:  qpos/qvel/action_one_hot -> next-step tau_inverse for open trajectories
- grasp ESN: qpos/qvel/action_one_hot -> next-step tau_inverse for grasp trajectories

The one-hot action input is still included so the runtime input protocol can
stay identical to the multi-task ESN and an upper-level policy can route by
action state.
"""

import os
import sys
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

STATE_DIRS = {
    "open": _PROJECT_ROOT / "data" / "open",
    "grasp": _PROJECT_ROOT / "data" / "grasp",
}
STATE_ONE_HOT = {
    "open": np.array([1.0, 0.0]),
    "grasp": np.array([0.0, 1.0]),
}
RESULTS_DIR = _PROJECT_ROOT / "results" / "open_grasp_separate_esn"
FIGURES_DIR = RESULTS_DIR / "figures"
SUMMARY_CSV = RESULTS_DIR / "summary_metrics.csv"
CANDIDATES_CSV = RESULTS_DIR / "reservoir_size_seed_candidates.csv"
SPLITS_CSV = RESULTS_DIR / "file_splits.csv"
FILTER_CONFIG_CSV = RESULTS_DIR / "filter_config.csv"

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
    """Z-score transform fitted on one split."""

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
class TaskResult:
    """Outputs from one single-task ESN training run."""

    state: str
    best_reservoir_size: int
    best_seed: int
    best_validation_mse: float
    train_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    train_joint_metrics: pd.DataFrame
    test_joint_metrics: pd.DataFrame
    train_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    candidate_scores: pd.DataFrame


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for state in STATE_DIRS:
        state_dir(state).mkdir(parents=True, exist_ok=True)
        state_figures_dir(state).mkdir(parents=True, exist_ok=True)
        test_trajectory_figures_dir(state).mkdir(parents=True, exist_ok=True)


def state_dir(state: str) -> Path:
    return RESULTS_DIR / state


def state_figures_dir(state: str) -> Path:
    return FIGURES_DIR / state


def test_trajectory_figures_dir(state: str) -> Path:
    return state_figures_dir(state) / "test_trajectories"


def sorted_csvs(directory: Path) -> List[Path]:
    files = sorted(directory.glob("*.csv"))
    if len(files) <= TRAIN_FILES_PER_STATE:
        raise ValueError(
            f"{directory} has {len(files)} CSV files; need more than "
            f"{TRAIN_FILES_PER_STATE} to leave test files."
        )
    return files


def split_state_files(state: str) -> Dict[str, List[Tuple[Path, str, str]]]:
    """Return deterministic file-level split for one state."""
    files = sorted_csvs(STATE_DIRS[state])
    train_files = files[:TRAIN_FILES_PER_STATE]
    seed_train_files = train_files[:-VALIDATION_FILES_PER_STATE]
    validation_files = train_files[-VALIDATION_FILES_PER_STATE:]
    test_files = files[TRAIN_FILES_PER_STATE:]

    return {
        "seed_train": [(path, state, "seed_train") for path in seed_train_files],
        "validation": [(path, state, "validation") for path in validation_files],
        "train": [(path, state, "train") for path in train_files],
        "test": [(path, state, "test") for path in test_files],
    }


def all_file_splits() -> Dict[str, Dict[str, List[Tuple[Path, str, str]]]]:
    return {state: split_state_files(state) for state in STATE_DIRS}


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
    return Trajectory(
        path=path,
        state=state,
        split=split,
        X=np.hstack([continuous[:-TARGET_OFFSET], state_features]),
        Y=tau[TARGET_OFFSET:],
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
    trajectories = {split: [] for split in files_by_split}
    for split, rows in files_by_split.items():
        for path, state, _ in rows:
            trajectories[split].append(
                load_trajectory(path, state, split, qpos_cols, qvel_cols, tau_cols)
            )
    return trajectories


def stack(values: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack(list(values))


def standardize_trajectories(
    trajectories: Dict[str, List[Trajectory]],
    fit_split: str,
) -> Tuple[Dict[str, List[Trajectory]], Standardizer, Standardizer]:
    """Standardize q/qdot and targets using one split's statistics only."""
    input_standardizer = Standardizer.fit(
        stack(traj.X[:, :42] for traj in trajectories[fit_split])
    )
    target_standardizer = Standardizer.fit(
        stack(traj.Y for traj in trajectories[fit_split])
    )

    transformed = {split: [] for split in trajectories}
    for split, items in trajectories.items():
        for traj in items:
            X = traj.X.copy()
            X[:, :42] = input_standardizer.transform(X[:, :42])
            transformed[split].append(
                Trajectory(
                    path=traj.path,
                    state=traj.state,
                    split=traj.split,
                    X=X,
                    Y=target_standardizer.transform(traj.Y),
                    source_time=traj.source_time,
                    target_time=traj.target_time,
                    sample_idx=traj.sample_idx,
                )
            )

    return transformed, input_standardizer, target_standardizer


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
                "state": traj.state,
                "file": traj.path.name,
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


def value_columns(predictions: pd.DataFrame, prefix: str) -> List[str]:
    return sorted(col for col in predictions.columns if col.startswith(prefix))


def prediction_mse(predictions: pd.DataFrame) -> float:
    eval_rows = predictions[predictions["after_washout"]]
    true = eval_rows[value_columns(eval_rows, "true_tau_")].to_numpy()
    pred = eval_rows[value_columns(eval_rows, "pred_tau_")].to_numpy()
    return float(np.mean((pred - true) ** 2))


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


def aggregate_metrics(predictions: pd.DataFrame) -> Dict[str, float]:
    eval_rows = predictions[predictions["after_washout"]]
    true = eval_rows[value_columns(eval_rows, "true_tau_")].to_numpy()
    pred = eval_rows[value_columns(eval_rows, "pred_tau_")].to_numpy()
    return metric_values(true, pred)


def compute_joint_metrics(predictions: pd.DataFrame, tau_cols: List[str]) -> pd.DataFrame:
    eval_rows = predictions[predictions["after_washout"]]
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


def compute_trajectory_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate metrics separately for each trajectory CSV."""
    rows = []
    eval_rows = predictions[predictions["after_washout"]]
    for trajectory_idx, ((state, file_name), group) in enumerate(
        eval_rows.groupby(["state", "file"], sort=False),
        start=1,
    ):
        true = group[value_columns(group, "true_tau_")].to_numpy()
        pred = group[value_columns(group, "pred_tau_")].to_numpy()
        rows.append(
            {
                "trajectory_idx": trajectory_idx,
                "state": state,
                "file": file_name,
                "samples": len(group),
                **metric_values(true, pred),
            }
        )
    return pd.DataFrame(rows)


def select_best_reservoir(
    state: str,
    raw_trajectories: Dict[str, List[Trajectory]],
) -> Tuple[int, int, pd.DataFrame]:
    """Select reservoir size and seed for one task using validation MSE."""
    selection_trajectories, _, target_standardizer = standardize_trajectories(
        raw_trajectories,
        fit_split="seed_train",
    )
    total_candidates = len(RESERVOIR_SIZES) * len(RESERVOIR_SEEDS)
    rows = []
    best_size = RESERVOIR_SIZES[0]
    best_seed = RESERVOIR_SEEDS[0]
    best_mse = np.inf
    candidate_index = 0

    for reservoir_size in RESERVOIR_SIZES:
        for seed in RESERVOIR_SEEDS:
            candidate_index += 1
            esn = make_esn(seed, reservoir_size)
            fit_readout(esn, selection_trajectories["seed_train"])
            val_predictions = predict_trajectories(
                esn,
                selection_trajectories["validation"],
                target_standardizer,
            )
            val_mse = prediction_mse(val_predictions)
            rows.append(
                {
                    "state": state,
                    "candidate_index": candidate_index,
                    "seed": seed,
                    "reservoir_size": reservoir_size,
                    "validation_mse": val_mse,
                }
            )

            if val_mse < best_mse:
                best_mse = val_mse
                best_size = reservoir_size
                best_seed = seed

            if candidate_index == 1 or candidate_index % 50 == 0:
                print(
                    f"{state}: candidate {candidate_index:03d}/{total_candidates}, "
                    f"Nr={reservoir_size}, seed={seed}, "
                    f"validation_mse={val_mse:.8g}"
                )

    candidates = pd.DataFrame(rows).sort_values("validation_mse").reset_index(drop=True)
    print(
        f"{state}: best Nr={best_size}, seed={best_seed}, "
        f"validation_mse={candidates.iloc[0]['validation_mse']:.8g}"
    )
    return best_size, best_seed, candidates


def trajectory_segments(predictions: pd.DataFrame) -> pd.DataFrame:
    eval_rows = predictions[predictions["after_washout"]]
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
    state: str,
    predictions: pd.DataFrame,
    tau_cols: List[str],
    split: str,
) -> Path:
    eval_rows = predictions[predictions["after_washout"]].reset_index(drop=True)
    segments = trajectory_segments(predictions)
    x = np.arange(len(eval_rows))
    fig, axes = plt.subplots(7, 3, figsize=(17, 20), sharex=True)
    axes_flat = axes.ravel()

    for joint_idx, tau_col in enumerate(tau_cols):
        ax = axes_flat[joint_idx]
        true = eval_rows[f"true_tau_{joint_idx:02d}"].to_numpy()
        pred = eval_rows[f"pred_tau_{joint_idx:02d}"].to_numpy()
        ax.plot(x, true, color="tab:blue", linewidth=0.9, alpha=0.75, label="true")
        ax.plot(x, pred, color="tab:orange", linewidth=0.9, alpha=0.85, label="pred")
        for boundary in segments["end_x"].iloc[:-1]:
            ax.axvline(
                boundary + 0.5,
                color="0.25",
                linewidth=0.7,
                linestyle="--",
                alpha=0.45,
            )
        ax.set_title(tau_col.removeprefix("tau_inverse_"), fontsize=9)
        ax.grid(True, alpha=0.25)
        if joint_idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"{state} {split} prediction; dashed lines mark trajectory boundaries",
        fontsize=14,
    )
    fig.supxlabel("concatenated post-washout sample index")
    fig.supylabel("torque (N*m)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    path = state_figures_dir(state) / f"{split}_all_joints_timeseries.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_scatter(state: str, predictions: pd.DataFrame, split: str) -> Path:
    eval_rows = predictions[predictions["after_washout"]]
    trajectory_metrics = compute_trajectory_metrics(predictions)
    true_cols = value_columns(eval_rows, "true_tau_")
    pred_cols = value_columns(eval_rows, "pred_tau_")
    all_true = eval_rows[true_cols].to_numpy().ravel()
    all_pred = eval_rows[pred_cols].to_numpy().ravel()

    min_value = min(float(all_true.min()), float(all_pred.min()))
    max_value = max(float(all_true.max()), float(all_pred.max()))
    pad = 0.05 * (max_value - min_value if max_value > min_value else 1.0)
    lo = min_value - pad
    hi = max_value + pad

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    cmap = plt.get_cmap("tab20")
    for color_idx, ((_, file_name), group) in enumerate(
        eval_rows.groupby(["state", "file"], sort=False),
    ):
        true = group[true_cols].to_numpy().ravel()
        pred = group[pred_cols].to_numpy().ravel()
        traj_metrics = trajectory_metrics[trajectory_metrics["file"] == file_name].iloc[0]
        label = (
            f"{int(traj_metrics['trajectory_idx'])}: "
            f"{Path(file_name).stem[-22:]} "
            f"RMSE={traj_metrics['RMSE']:.3g}"
        )
        ax.scatter(
            true,
            pred,
            s=8,
            alpha=0.38,
            color=cmap(color_idx % cmap.N),
            edgecolors="none",
            label=label,
        )
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.0, linestyle="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("true torque (N*m)")
    ax.set_ylabel("predicted torque (N*m)")
    ax.set_title(f"{state} {split} true vs predicted torque by trajectory")
    ax.grid(True, alpha=0.25)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=7,
        frameon=True,
    )
    fig.tight_layout()
    path = state_figures_dir(state) / f"{split}_true_vs_pred_scatter.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectory_metric_bars(
    state: str,
    trajectory_metrics: pd.DataFrame,
    split: str,
) -> Path:
    """Plot per-trajectory RMSE and R2."""
    labels = [
        f"{int(row.trajectory_idx)}\n{Path(row.file).stem[-11:]}"
        for row in trajectory_metrics.itertuples()
    ]
    x = np.arange(len(trajectory_metrics))

    fig, ax1 = plt.subplots(figsize=(max(7, 1.1 * len(labels)), 4.8))
    ax1.bar(
        x - 0.18,
        trajectory_metrics["RMSE"],
        width=0.36,
        color="tab:blue",
        label="RMSE",
    )
    ax1.set_ylabel("RMSE (N*m)")
    ax1.set_xticks(x, labels)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.bar(
        x + 0.18,
        trajectory_metrics["R2"],
        width=0.36,
        color="tab:orange",
        label="R2",
    )
    ax2.set_ylabel("R2")
    ax2.set_ylim(min(0.0, float(trajectory_metrics["R2"].min()) - 0.05), 1.05)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    ax1.set_title(f"{state} {split} metrics by trajectory")
    fig.tight_layout()
    path = state_figures_dir(state) / f"{split}_trajectory_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_single_test_trajectory(
    state: str,
    group: pd.DataFrame,
    tau_cols: List[str],
    trajectory_idx: int,
    file_name: str,
) -> Path:
    group = group[group["after_washout"]].reset_index(drop=True)
    x = group["sample_idx"].to_numpy()
    fig, axes = plt.subplots(7, 3, figsize=(17, 20), sharex=True)
    axes_flat = axes.ravel()

    for joint_idx, tau_col in enumerate(tau_cols):
        ax = axes_flat[joint_idx]
        true = group[f"true_tau_{joint_idx:02d}"].to_numpy()
        pred = group[f"pred_tau_{joint_idx:02d}"].to_numpy()
        ax.plot(x, true, color="tab:blue", linewidth=1.0, alpha=0.78, label="true")
        ax.plot(x, pred, color="tab:orange", linewidth=1.0, alpha=0.88, label="pred")
        ax.set_title(tau_col.removeprefix("tau_inverse_"), fontsize=9)
        ax.grid(True, alpha=0.25)
        if joint_idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"{state} test trajectory {trajectory_idx}: {file_name}", fontsize=12)
    fig.supxlabel("sample index in this CSV after washout")
    fig.supylabel("torque (N*m)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    path = test_trajectory_figures_dir(state) / (
        f"test_{trajectory_idx:02d}_{Path(file_name).stem}.png"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_plots(
    state: str,
    train_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    tau_cols: List[str],
    train_trajectory_metrics: pd.DataFrame,
    test_trajectory_metrics: pd.DataFrame,
) -> List[Path]:
    paths = [
        plot_timeseries(state, train_predictions, tau_cols, "train"),
        plot_timeseries(state, test_predictions, tau_cols, "test"),
        plot_scatter(state, train_predictions, "train"),
        plot_scatter(state, test_predictions, "test"),
        plot_trajectory_metric_bars(state, train_trajectory_metrics, "train"),
        plot_trajectory_metric_bars(state, test_trajectory_metrics, "test"),
    ]

    for trajectory_idx, ((_, file_name), group) in enumerate(
        test_predictions[test_predictions["after_washout"]].groupby(
            ["state", "file"], sort=False
        ),
        start=1,
    ):
        paths.append(
            plot_single_test_trajectory(state, group, tau_cols, trajectory_idx, file_name)
        )

    return paths


def save_model(
    state: str,
    esn: ESN,
    input_standardizer: Standardizer,
    target_standardizer: Standardizer,
    qpos_cols: List[str],
    qvel_cols: List[str],
    tau_cols: List[str],
) -> Path:
    path = state_dir(state) / f"{state}_separate_esn_model.npz"
    np.savez(
        path,
        state=state,
        Win=esn.Win,
        Wb=esn.Wb,
        Wr=esn.Wr.toarray(),
        Wout=esn.Wout,
        reservoir_size=esn.Nr,
        dt=esn.dt,
        input_dim=esn.inputDim,
        continuous_input_mean=input_standardizer.mean,
        continuous_input_std=input_standardizer.std,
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
    return path


def train_one_state(
    state: str,
    files_by_split: Dict[str, List[Tuple[Path, str, str]]],
    qpos_cols: List[str],
    qvel_cols: List[str],
    tau_cols: List[str],
) -> Tuple[TaskResult, List[Path]]:
    """Select, retrain, evaluate, and save one single-task ESN."""
    raw_trajectories = load_split_trajectories(
        files_by_split,
        qpos_cols,
        qvel_cols,
        tau_cols,
    )
    best_size, best_seed, candidates = select_best_reservoir(state, raw_trajectories)
    best_validation_mse = float(candidates.iloc[0]["validation_mse"])

    trajectories, input_standardizer, target_standardizer = standardize_trajectories(
        raw_trajectories,
        fit_split="train",
    )
    esn = make_esn(best_seed, best_size)
    fit_readout(esn, trajectories["train"])

    train_predictions = predict_trajectories(
        esn,
        trajectories["train"],
        target_standardizer,
    )
    test_predictions = predict_trajectories(
        esn,
        trajectories["test"],
        target_standardizer,
    )
    train_joint_metrics = compute_joint_metrics(train_predictions, tau_cols)
    test_joint_metrics = compute_joint_metrics(test_predictions, tau_cols)
    train_trajectory_metrics = compute_trajectory_metrics(train_predictions)
    test_trajectory_metrics = compute_trajectory_metrics(test_predictions)
    train_metrics = aggregate_metrics(train_predictions)
    test_metrics = aggregate_metrics(test_predictions)

    train_predictions.to_csv(state_dir(state) / "train_predictions.csv", index=False)
    test_predictions.to_csv(state_dir(state) / "test_predictions.csv", index=False)
    train_joint_metrics.to_csv(state_dir(state) / "train_joint_metrics.csv", index=False)
    test_joint_metrics.to_csv(state_dir(state) / "test_joint_metrics.csv", index=False)
    train_trajectory_metrics.to_csv(
        state_dir(state) / "train_trajectory_metrics.csv",
        index=False,
    )
    test_trajectory_metrics.to_csv(
        state_dir(state) / "test_trajectory_metrics.csv",
        index=False,
    )
    trajectory_segments(train_predictions).to_csv(
        state_dir(state) / "train_trajectory_segments.csv",
        index=False,
    )
    trajectory_segments(test_predictions).to_csv(
        state_dir(state) / "test_trajectory_segments.csv",
        index=False,
    )
    candidates.to_csv(state_dir(state) / "reservoir_size_seed_candidates.csv", index=False)
    save_model(
        state,
        esn,
        input_standardizer,
        target_standardizer,
        qpos_cols,
        qvel_cols,
        tau_cols,
    )
    figure_paths = make_plots(
        state,
        train_predictions,
        test_predictions,
        tau_cols,
        train_trajectory_metrics,
        test_trajectory_metrics,
    )

    return (
        TaskResult(
            state=state,
            best_reservoir_size=best_size,
            best_seed=best_seed,
            best_validation_mse=best_validation_mse,
            train_predictions=train_predictions,
            test_predictions=test_predictions,
            train_joint_metrics=train_joint_metrics,
            test_joint_metrics=test_joint_metrics,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            candidate_scores=candidates,
        ),
        figure_paths,
    )


def save_file_splits(splits_by_state: Dict[str, Dict[str, List[Tuple[Path, str, str]]]]) -> None:
    rows = []
    for state, splits in splits_by_state.items():
        for split, items in splits.items():
            for path, _, _ in items:
                rows.append({"state": state, "split": split, "file": path.name})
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


def save_summary(results: List[TaskResult]) -> None:
    summary_rows = []
    candidate_frames = []
    for result in results:
        row = {
            "state": result.state,
            "best_reservoir_size": result.best_reservoir_size,
            "best_seed": result.best_seed,
            "best_validation_mse": result.best_validation_mse,
        }
        for prefix, metrics in (
            ("train", result.train_metrics),
            ("test", result.test_metrics),
        ):
            for name, value in metrics.items():
                row[f"{prefix}_{name}"] = value
        summary_rows.append(row)
        candidate_frames.append(result.candidate_scores)

    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
    pd.concat(candidate_frames, ignore_index=True).to_csv(CANDIDATES_CSV, index=False)


def print_summary(results: List[TaskResult]) -> None:
    print("\nSingle-task ESN summary:")
    for result in results:
        train_samples = int(result.train_predictions["after_washout"].sum())
        test_samples = int(result.test_predictions["after_washout"].sum())
        print(
            f"  {result.state}: Nr={result.best_reservoir_size}, "
            f"seed={result.best_seed}, val_mse={result.best_validation_mse:.8g}, "
            f"train_R2={result.train_metrics['R2']:.6g}, "
            f"test_R2={result.test_metrics['R2']:.6g}, "
            f"test_RMSE={result.test_metrics['RMSE']:.6g}, "
            f"samples train/test={train_samples}/{test_samples}"
        )


def main() -> None:
    ensure_dirs()
    splits_by_state = all_file_splits()
    first_train_file = splits_by_state["open"]["train"][0][0]
    qpos_cols, qvel_cols, tau_cols = column_groups(first_train_file)

    results = []
    all_figure_paths = []
    for state in ("open", "grasp"):
        print(f"\nTraining separate ESN for state: {state}")
        result, figure_paths = train_one_state(
            state,
            splits_by_state[state],
            qpos_cols,
            qvel_cols,
            tau_cols,
        )
        results.append(result)
        all_figure_paths.extend(figure_paths)

    save_file_splits(splits_by_state)
    save_filter_config()
    save_summary(results)
    print_summary(results)
    print(f"\nSaved summary: {SUMMARY_CSV}")
    print(f"Saved candidate scores: {CANDIDATES_CSV}")
    print(f"Saved file splits: {SPLITS_CSV}")
    print(f"Saved filter config: {FILTER_CONFIG_CSV}")
    print("Saved figures:")
    for path in all_figure_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
