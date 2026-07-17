"""Export the selected seed=30 target q/qdot ESN as a reusable controller model.

The exported .npz contains the trained ESN matrices, the train-set
standardizer, feature metadata, and timing information needed by
mujoco_esn_controller_target_q_dq.py.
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
BEST_RESERVOIR_SEED = 30
CSV_PATH = _PROJECT_ROOT / "data" / "l20a_dynamics_torque_interp_60hz.csv"
RESULTS_DIR = _PROJECT_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "esn_controller_target_q_dq_7_seed30_60hz.npz"

TRAIN_RATIO = 0.55
VAL_RATIO = 0.15

FS_HZ = 60.0
FORCE_CUTOFF_HZ = 5.0
FILTER_ORDER = 4
TARGET_STATE_OFFSET = 7
HORIZONS = (1, 3, 5)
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
    """一个时间段内的 ESN 输入和 required torque 标签。"""

    name: str
    X: np.ndarray
    Y: np.ndarray
    frame_idx: np.ndarray


@dataclass
class Standardizer:
    """仅使用训练段统计量的 z-score 标准化器。"""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        """对输入特征做标准化。"""
        return (X - self.mean) / self.std


def ensure_dirs() -> None:
    """创建结果目录。"""
    RESULTS_DIR.mkdir(exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    """读取 CSV，并按 frame_idx 排序。"""
    return pd.read_csv(path).sort_values("frame_idx").reset_index(drop=True)


def lowpass(values: np.ndarray) -> np.ndarray:
    """5 Hz Butterworth 零相位低通滤波，单位不变。"""
    b, a = signal.butter(FILTER_ORDER, FORCE_CUTOFF_HZ, btype="low", fs=FS_HZ)
    return signal.filtfilt(b, a, values)


def split_frames(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """按时间顺序切分 train/val/test，禁止 shuffle。"""
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    return {
        "train": df.iloc[:train_end].copy(),
        "val": df.iloc[train_end:val_end].copy(),
        "test": df.iloc[val_end:].copy(),
    }


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    """滤波 F(克力) 和 qdot(弧度/秒)，target torque(N·m) 保持原始值。"""
    out = frame.copy()
    out["F_filtered_g"] = lowpass(out[FORCE_COL].to_numpy())
    for joint in JOINT_IDS:
        col = f"qvel_index_joint{joint}"
        out[f"{col}_filtered"] = lowpass(out[col].to_numpy())
    return out


def feature_columns() -> List[str]:
    """返回 q(弧度)、qdot(弧度/秒)、F(克力) 的 7 个输入列。"""
    q_cols = [f"qpos_index_joint{joint}" for joint in JOINT_IDS]
    qdot_cols = [f"qvel_index_joint{joint}_filtered" for joint in JOINT_IDS]
    return q_cols + qdot_cols + ["F_filtered_g"]


def build_samples(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 13 维输入 u(t) 和未来 required torque 标签，torque 单位为 N·m。"""
    base = frame[feature_columns()].to_numpy()
    target_q_dq = frame[feature_columns()[:6]].to_numpy()
    tau = frame[TARGET_COLS].to_numpy()
    X_rows = []
    Y_rows = []
    frame_ids = []
    max_offset = max(max(HORIZONS), TARGET_STATE_OFFSET)

    for t in range(0, len(frame) - max_offset):
        X_rows.append(np.concatenate([base[t], target_q_dq[t + TARGET_STATE_OFFSET]]))
        # Y ordering: for each horizon k, store [tau_joint1, tau_joint2, tau_joint3].
        Y_rows.append(np.concatenate([tau[t + k, :] for k in HORIZONS]))
        frame_ids.append(frame["frame_idx"].iloc[t])

    return np.asarray(X_rows), np.asarray(Y_rows), np.asarray(frame_ids)


def fit_standardizer(X_train: np.ndarray) -> Standardizer:
    """只用训练集输入统计量拟合标准化器。"""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return Standardizer(mean=mean, std=std)


def prepare_data(df: pd.DataFrame) -> Tuple[Dict[str, SplitData], Standardizer]:
    """完成切分、滤波、样本构造和输入标准化。"""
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
    """拼接 train 和 val，用于训练最终控制器。"""
    return SplitData(
        name="train_val",
        X=np.vstack([train.X, val.X]),
        Y=np.vstack([train.Y, val.Y]),
        frame_idx=np.concatenate([train.frame_idx, val.frame_idx]),
    )


def train_esn(seed: int, train: SplitData) -> ESN:
    """使用指定 seed 生成固定 50 神经元 reservoir 并训练 readout。"""
    np.random.seed(seed)
    esn = ESN(FIXED_NR, **ESN_PARAMS)
    esn.train(train.X, train.Y, WASHOUT)
    return esn


def compute_test_mse(esn: ESN, test: SplitData) -> float:
    """计算导出前的测试集整体 MSE，作为快速 sanity check。"""
    pred = esn.predict(test.X, test.Y)
    return float(np.mean((pred[WASHOUT:] - test.Y[WASHOUT:]) ** 2))


def save_controller(esn: ESN, standardizer: Standardizer, path: Path) -> None:
    """保存 ESN 控制器运行所需的全部参数。"""
    np.savez(
        path,
        Win=esn.Win,
        Wr=esn.Wr.toarray(),
        Wb=esn.Wb,
        Wout=esn.Wout,
        standardizer_mean=standardizer.mean,
        standardizer_std=standardizer.std,
        reservoir_seed=np.asarray(BEST_RESERVOIR_SEED, dtype=np.int64),
        Nr=np.asarray(FIXED_NR, dtype=np.int64),
        input_dimension=np.asarray(ESN_PARAMS["inputDimension"], dtype=np.int64),
        output_dimension=np.asarray(len(HORIZONS) * len(JOINT_IDS), dtype=np.int64),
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
        horizons=np.asarray(HORIZONS, dtype=np.int64),
        joint_ids=np.asarray(JOINT_IDS, dtype=np.int64),
        feature_columns=np.asarray(feature_columns(), dtype=str),
        target_columns=np.asarray(TARGET_COLS, dtype=str),
        source_csv=np.asarray(str(CSV_PATH), dtype=str),
    )


def main() -> None:
    """训练 seed=30 target q/qdot 控制器并导出 .npz。"""
    ensure_dirs()
    df = load_data(CSV_PATH)
    splits, standardizer = prepare_data(df)
    train_val = make_train_val_split(splits["train"], splits["val"])
    esn = train_esn(BEST_RESERVOIR_SEED, train_val)
    test_mse = compute_test_mse(esn, splits["test"])
    save_controller(esn, standardizer, MODEL_PATH)

    print(f"Saved ESN controller to: {MODEL_PATH}")
    print(f"Reservoir seed: {BEST_RESERVOIR_SEED}")
    print(f"Nr: {FIXED_NR}")
    print(f"Input dimension: {ESN_PARAMS['inputDimension']}")
    print(f"Output dimension: {len(HORIZONS) * len(JOINT_IDS)}")
    print(f"Sanity-check test MSE: {test_mse:.8g}")


if __name__ == "__main__":
    main()
