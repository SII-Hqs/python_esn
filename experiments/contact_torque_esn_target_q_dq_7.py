"""固定 50 个 reservoir 神经元，使用目标 q/qdot 搜索随机 reservoir 的 ESN torque 预测实验。

这个版本不把历史 required torque 作为输入特征，输入包含:
- 当前帧 qpos joint1~3
- 当前帧 filtered qvel joint1~3
- 当前帧 filtered F
- 未来第 7 帧的 qpos joint1~3
- 未来第 7 帧的 filtered qvel joint1~3

输出为未来 1、3、5 步的 required torque。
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
FIGURES_DIR = RESULTS_DIR / "esn_torque_target_q_dq_7_random_reservoir50_figures_60hz"
METRICS_CSV = RESULTS_DIR / "esn_torque_target_q_dq_7_random_reservoir50_metrics_60hz.csv"
CANDIDATES_CSV = (
    RESULTS_DIR / "esn_torque_target_q_dq_7_random_reservoir50_candidates_60hz.csv"
)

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
N_RESERVOIR_CANDIDATES = 100
RESERVOIR_SEEDS = tuple(range(SEED, SEED + N_RESERVOIR_CANDIDATES))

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
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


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


def prepare_data(df: pd.DataFrame) -> Dict[str, SplitData]:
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
    return splits


def train_one_esn(seed: int, train: SplitData) -> ESN:
    """使用指定随机 seed 生成一个固定 50 神经元 reservoir 并训练 readout。"""
    np.random.seed(seed)
    esn = ESN(FIXED_NR, **ESN_PARAMS)
    esn.train(train.X, train.Y, WASHOUT)
    return esn


def make_train_val_split(train: SplitData, val: SplitData) -> SplitData:
    """拼接 train 和 val，用于最终重训选中的 reservoir。"""
    return SplitData(
        name="train_val",
        X=np.vstack([train.X, val.X]),
        Y=np.vstack([train.Y, val.Y]),
        frame_idx=np.concatenate([train.frame_idx, val.frame_idx]),
    )


def select_esn(train: SplitData, val: SplitData) -> Tuple[ESN, int, float]:
    """固定 Nr=50，用验证集 MSE 选择最优 reservoir seed。"""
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
    """分别计算每个预测步长、每个关节的 RMSE、NRMSE 和 R²。"""
    rows = []

    for k_pos, k in enumerate(HORIZONS):
        for j_pos, joint in enumerate(JOINT_IDS):
            col = k_pos * len(JOINT_IDS) + j_pos
            err = y_pred[:, col] - y_true[:, col]
            rmse = np.sqrt(np.mean(err ** 2))
            col_std = y_true[:, col].std()
            ss_res = np.sum(err ** 2)
            ss_tot = np.sum((y_true[:, col] - y_true[:, col].mean()) ** 2)
            rows.append({
                "k": k,
                "joint": joint,
                "horizon_ms": round(1000.0 * k / FS_HZ, 1),
                "RMSE": rmse,
                "NRMSE": rmse / col_std if col_std > 0 else np.nan,
                "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
            })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_CSV, index=False)
    return metrics


def plot_predictions(test: SplitData, pred: np.ndarray) -> None:
    """保存 test 段真实 torque 与 ESN 预测 torque 的时序图。"""
    joint_colors = ["tab:blue", "tab:orange", "tab:green"]

    for k_pos, k in enumerate(HORIZONS):
        plt.figure(figsize=(10, 4))

        for j_pos, joint in enumerate(JOINT_IDS):
            col = k_pos * len(JOINT_IDS) + j_pos
            plt.plot(
                test.frame_idx,
                test.Y[:, col],
                color=joint_colors[j_pos],
                alpha=0.45,
                linestyle="--",
                linewidth=1.5,
                label=f"true τ joint{joint}",
            )
            plt.plot(
                test.frame_idx,
                pred[:, col],
                color=joint_colors[j_pos],
                linewidth=1.6,
                label=f"pred τ joint{joint}",
            )

        plt.xlabel("frame")
        plt.ylabel("torque (N·m)")
        plt.title(f"ESN torque prediction (target q/qdot t+7, Nr=50), k={k}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"esn_target_q_dq_7_pred_vs_true_k{k}.png", dpi=160)
        plt.close()


def print_metrics(metrics: pd.DataFrame) -> None:
    """打印指标表。"""
    display = metrics.copy()
    display["horizon_ms"] = display["horizon_ms"].map(lambda x: f"{x:.1f}")
    display["RMSE"] = display["RMSE"].map(lambda x: f"{x:.4f}")
    display["NRMSE"] = display["NRMSE"].map(lambda x: f"{x:.4f}")
    display["R2"] = display["R2"].map(lambda x: f"{x:.4f}")
    print(display.to_string(index=False))


def main() -> None:
    """主流程：读取数据、选择 reservoir seed、测试并保存结果。"""
    np.random.seed(SEED)
    ensure_dirs()
    df = load_data(CSV_PATH)
    splits = prepare_data(df)
    esn, best_seed, best_val_mse = select_esn(splits["train"], splits["val"])
    pred = esn.predict(splits["test"].X, splits["test"].Y)
    metrics = compute_metrics(splits["test"].Y, pred)
    plot_predictions(splits["test"], pred)
    print_metrics(metrics)
    print(f"\nFixed ESN Nr: {FIXED_NR}")
    print(f"Reservoir candidates: {len(RESERVOIR_SEEDS)}")
    print(f"Best reservoir seed: {best_seed}")
    print(f"Best validation MSE: {best_val_mse:.8g}")
    print(f"Candidate scores saved to: {CANDIDATES_CSV}")
    print(f"Metrics saved to: {METRICS_CSV}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
