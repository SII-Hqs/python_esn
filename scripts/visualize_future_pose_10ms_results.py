#!/usr/bin/env python3
"""Create diagnostic figures for the 10 ms future-pose torque ESN."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results/future_pose_10ms_torque_esn"
OUTPUT_DIR = RESULTS_DIR / "visualizations"

FINGER_COLORS = {
    "index": "#2563eb",
    "middle": "#0f9d78",
    "ring": "#e07a21",
    "little": "#c24167",
}
TRUE_COLOR = "#2563eb"
PRED_COLOR = "#e4572e"
ERROR_COLOR = "#7c5cfc"
GRID_COLOR = "#d7dce2"


def joint_label(name: str) -> str:
    finger, joint = name.split("_")
    return f"{finger.title()} J{joint.removeprefix('joint')}"


def joint_color(name: str) -> str:
    return FINGER_COLORS[name.split("_")[0]]


def style_axis(axis) -> None:
    axis.grid(True, color=GRID_COLOR, linewidth=0.7, alpha=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def load_results():
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(RESULTS_DIR / "joint_metrics.csv")
    candidates = pd.read_csv(RESULTS_DIR / "reservoir_candidates.csv")
    regularization = pd.read_csv(RESULTS_DIR / "regularization_comparison.csv")
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv.gz")
    return summary, metrics, candidates, regularization, predictions


def overview_figure(summary, metrics, candidates, regularization) -> Path:
    test = metrics[metrics["split"] == "test"].copy()
    labels = [joint_label(name) for name in test["joint_name"]]
    colors = [joint_color(name) for name in test["joint_name"]]
    positions = np.arange(len(test))

    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    figure.suptitle(
        "10 ms Future-Pose ESN Training Overview",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )
    test_summary = summary["test"]
    figure.text(
        0.5,
        0.944,
        (
            f"[q(t), q(t+0.01s)] -> tau(t)    |    "
            f"Test RMSE {test_summary['rmse']:.4f} N m    |    "
            f"MAE {test_summary['mae']:.4f} N m    |    "
            f"R2 {test_summary['r2']:.6f}"
        ),
        ha="center",
        fontsize=11,
        color="#394150",
    )

    axis = axes[0, 0]
    axis.barh(positions, test["rmse"], color=colors, height=0.68)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("RMSE (N m)")
    axis.set_title("Test RMSE by joint", loc="left", fontweight="bold")
    axis.bar_label(axis.containers[0], fmt="%.4f", padding=3, fontsize=8)
    axis.set_xlim(0.0, float(test["rmse"].max()) * 1.2)
    style_axis(axis)

    axis = axes[0, 1]
    axis.barh(positions, test["r2"], color=colors, height=0.68)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    lower = min(0.9975, float(test["r2"].min()) - 0.0002)
    axis.set_xlim(lower, 1.0)
    axis.set_xlabel("R2")
    axis.set_title("Test R2 by joint", loc="left", fontweight="bold")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4f}"))
    style_axis(axis)

    axis = axes[1, 0]
    ordered = regularization.sort_values("regularization")
    axis.plot(
        ordered["regularization"],
        ordered["best_validation_scaled_mse"],
        marker="o",
        linewidth=2.0,
        color=TRUE_COLOR,
        label="Best",
    )
    axis.plot(
        ordered["regularization"],
        ordered["median_validation_scaled_mse"],
        marker="s",
        linewidth=1.8,
        color=PRED_COLOR,
        label="Median",
    )
    axis.fill_between(
        ordered["regularization"],
        ordered["best_validation_scaled_mse"],
        ordered["median_validation_scaled_mse"],
        color=TRUE_COLOR,
        alpha=0.1,
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Ridge regularization")
    axis.set_ylabel("Validation scaled MSE")
    axis.set_title("Regularization sweep", loc="left", fontweight="bold")
    axis.legend(frameon=False)
    style_axis(axis)

    axis = axes[1, 1]
    reservoir_sizes = sorted(candidates["reservoir_size"].unique())
    reservoir_colors = {
        size: color
        for size, color in zip(
            reservoir_sizes,
            ("#2563eb", "#0f9d78", "#e07a21", "#c24167"),
            strict=False,
        )
    }
    for size in reservoir_sizes:
        group = candidates[candidates["reservoir_size"] == size]
        axis.scatter(
            group["candidate_index"],
            group["validation_scaled_mse"],
            s=30,
            alpha=0.82,
            color=reservoir_colors[size],
            label=f"Nr={size}",
        )
    best = candidates.iloc[candidates["validation_scaled_mse"].argmin()]
    axis.scatter(
        [best["candidate_index"]],
        [best["validation_scaled_mse"]],
        s=130,
        marker="*",
        color="#111827",
        zorder=5,
        label="Selected",
    )
    axis.set_yscale("log")
    axis.set_xlabel("Candidate index")
    axis.set_ylabel("Validation scaled MSE")
    axis.set_title("Reservoir candidates", loc="left", fontweight="bold")
    axis.legend(frameon=False, ncol=2, fontsize=8)
    style_axis(axis)

    finger_legend = [
        Line2D([0], [0], color=color, lw=6, label=finger.title())
        for finger, color in FINGER_COLORS.items()
    ]
    figure.legend(
        handles=finger_legend,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.tight_layout(rect=(0.02, 0.045, 0.98, 0.925), h_pad=2.4, w_pad=2.0)
    path = OUTPUT_DIR / "training_overview.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def scatter_figure(metrics, predictions) -> Path:
    test_metrics = metrics[metrics["split"] == "test"].sort_values("joint_index")
    evaluated = predictions[predictions["after_washout"]]
    figure, axes = plt.subplots(4, 3, figsize=(14, 16))
    figure.suptitle(
        "Test Torque: Predicted vs True",
        fontsize=18,
        fontweight="bold",
        y=0.995,
    )

    for axis, row in zip(axes.ravel(), test_metrics.itertuples(), strict=True):
        torque_name = f"tau_inverse_{row.joint_name}"
        truth = evaluated[f"true_{torque_name}"].to_numpy()
        predicted = evaluated[f"pred_{torque_name}"].to_numpy()
        low = float(min(truth.min(), predicted.min()))
        high = float(max(truth.max(), predicted.max()))
        padding = max((high - low) * 0.04, 1e-4)
        bounds = (low - padding, high + padding)
        axis.hexbin(
            truth,
            predicted,
            gridsize=45,
            mincnt=1,
            bins="log",
            cmap="viridis",
            linewidths=0.0,
        )
        axis.plot(bounds, bounds, color=PRED_COLOR, linewidth=1.4, linestyle="--")
        axis.set_xlim(bounds)
        axis.set_ylim(bounds)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(
            f"{joint_label(row.joint_name)}   R2={row.r2:.5f}",
            fontsize=10,
            fontweight="bold",
        )
        axis.set_xlabel("True torque (N m)")
        axis.set_ylabel("Predicted torque (N m)")
        style_axis(axis)

    figure.tight_layout(rect=(0.02, 0.01, 0.98, 0.975), h_pad=2.0, w_pad=1.5)
    path = OUTPUT_DIR / "test_true_vs_predicted.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def error_distribution_figure(metrics, predictions) -> Path:
    test_metrics = metrics[metrics["split"] == "test"].sort_values("joint_index")
    evaluated = predictions[predictions["after_washout"]]
    errors = []
    labels = []
    colors = []
    for row in test_metrics.itertuples():
        torque_name = f"tau_inverse_{row.joint_name}"
        errors.append(
            evaluated[f"pred_{torque_name}"].to_numpy()
            - evaluated[f"true_{torque_name}"].to_numpy()
        )
        labels.append(joint_label(row.joint_name))
        colors.append(joint_color(row.joint_name))

    figure, axis = plt.subplots(figsize=(13, 7.5))
    boxes = axis.boxplot(
        errors,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111827", "linewidth": 1.2},
        whiskerprops={"color": "#5f6875"},
        capprops={"color": "#5f6875"},
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor(color)
    axis.axhline(0.0, color="#111827", linewidth=1.0)
    axis.set_title("Test Torque Error Distribution", loc="left", fontsize=17, fontweight="bold")
    axis.set_ylabel("Prediction error (N m)")
    axis.set_xlabel("Joint")
    axis.tick_params(axis="x", rotation=35)
    style_axis(axis)
    figure.tight_layout()
    path = OUTPUT_DIR / "test_error_distribution.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def trajectory_figures(metrics, predictions) -> list[Path]:
    test_metrics = metrics[metrics["split"] == "test"].sort_values("joint_index")
    paths = []
    for trajectory_index, (file_name, group) in enumerate(
        predictions.groupby("file", sort=False), start=1
    ):
        group = group[group["after_washout"]].reset_index(drop=True)
        stride = max(1, len(group) // 4000)
        plotted = group.iloc[::stride]
        relative_time = plotted["source_time"] - plotted["source_time"].iloc[0]
        figure, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True)
        figure.suptitle(
            f"Test Trajectory {trajectory_index}: True vs Predicted Torque",
            fontsize=17,
            fontweight="bold",
            y=0.99,
        )
        figure.text(0.5, 0.958, file_name, ha="center", fontsize=9, color="#4b5563")

        for axis, row in zip(axes.ravel(), test_metrics.itertuples(), strict=True):
            torque_name = f"tau_inverse_{row.joint_name}"
            axis.plot(
                relative_time,
                plotted[f"true_{torque_name}"],
                color=TRUE_COLOR,
                linewidth=1.0,
                label="True",
            )
            axis.plot(
                relative_time,
                plotted[f"pred_{torque_name}"],
                color=PRED_COLOR,
                linewidth=0.9,
                alpha=0.9,
                label="Predicted",
            )
            axis.set_title(joint_label(row.joint_name), fontsize=9, fontweight="bold")
            axis.set_ylabel("N m")
            style_axis(axis)

        for axis in axes[-1, :]:
            axis.set_xlabel("Time (s)")
        handles = [
            Line2D([0], [0], color=TRUE_COLOR, lw=2, label="True"),
            Line2D([0], [0], color=PRED_COLOR, lw=2, label="Predicted"),
        ]
        figure.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.006),
        )
        figure.tight_layout(rect=(0.02, 0.04, 0.98, 0.94), h_pad=1.4)
        path = OUTPUT_DIR / f"test_trajectory_{trajectory_index:02d}.png"
        figure.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(figure)
        paths.append(path)
    return paths


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, metrics, candidates, regularization, predictions = load_results()
    paths = [
        overview_figure(summary, metrics, candidates, regularization),
        scatter_figure(metrics, predictions),
        error_distribution_figure(metrics, predictions),
        *trajectory_figures(metrics, predictions),
    ]
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
