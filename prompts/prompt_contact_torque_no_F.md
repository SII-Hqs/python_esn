# Codex Prompt — contact_torque_esn_no_F.py

把下面三个反引号之间的内容完整复制给 Codex 即可。

本脚本与 `contact_torque_esn_with_F.py` 唯一的区别:**输入中不包含接触力 `F`**,
用作消融实验,对比"是否使用接触力"对力矩预测的影响。

---

````
# Task

In the project `/home/maker4090/Code/python_esn/`, create a NEW script
named `contact_torque_esn_no_F.py` that uses an Echo State Network to
predict the future required motor torque of a 3-joint finger, given
ONLY its current motion state (NO contact force input).

This is the ablation counterpart of `contact_torque_esn_with_F.py`.

DO NOT modify any existing file (`ESN.py`, `example.py`,
`compare_reservoirs.py`, `compare_reservoirs_2input.py`,
`contact_force_esn.py`, `contact_torque_esn_with_F.py`). Only create
the new file.

# Reference

Use `contact_torque_esn_with_F.py` as the structural template — it
already implements the entire pipeline (dataclasses, helpers, training,
metrics, plotting). Reuse the exact same code organization. Only
change what is explicitly described below.

# Project context

- Data file: `l20a_dynamics_torque.csv`, 30 Hz, MuJoCo single-finger
  simulation. Joint indices 1/2/3 are the active joints (joint 0 is a
  fixed/degenerate joint and must be ignored).
- `ESN.py` exposes `ESN(Nr, **kwargs)`. Multi-dimensional output is
  supported via 2-D `Y` arrays. Calling `np.random.seed(SEED)`
  immediately before constructing the ESN makes reservoir weights
  deterministic.

# Prediction task

Identical to `contact_torque_esn_with_F.py`:
- Targets: `tau_required_with_fsr_index_joint{1,2,3}` at future
  timesteps t+k for k in HORIZONS, raw (unfiltered).
- Output Y is a 15-dim vector per sample, ordered as:
    for each k in HORIZONS:
        [tau1(t+k), tau2(t+k), tau3(t+k)]
  (inner index = joint, outer index = horizon).

# Configuration constants (top of file)

```python
SEED = 4
CSV_PATH = Path("l20a_dynamics_torque.csv")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "esn_torque_no_F_figures"
METRICS_CSV = RESULTS_DIR / "esn_torque_no_F_metrics.csv"

TRAIN_RATIO = 0.55
VAL_RATIO   = 0.15

FS_HZ           = 30.0
FORCE_CUTOFF_HZ = 5.0
FILTER_ORDER    = 4
HORIZONS        = (1, 3, 5, 10, 15)
WASHOUT         = 50

TARGET_COLS = [
    "tau_required_with_fsr_index_joint1",
    "tau_required_with_fsr_index_joint2",
    "tau_required_with_fsr_index_joint3",
]
JOINT_IDS = (1, 2, 3)

ESN_NR_LIST = (50, 100, 200, 300)
ESN_PARAMS = {
    "leakRate":       0.3,
    "spectralRadius": 1.5,
    "regularization": 1e-6,
    "biasScaling":    0.1,
    "inputDimension": 15,   # NOTE: 15, not 16 — F is removed
}
```

Note: `FORCE_COL` constant from the with_F version is NOT used here
(F is not an input). You may omit it entirely.

# Preprocessing

`preprocess(frame)` must:
- low-pass filter `qvel_index_joint{1,2,3}` ->
  `qvel_index_joint{1,2,3}_filtered`  (5 Hz Butterworth, zero-phase,
  same as before)
- DO NOT compute `F_filtered_g` — the contact force is not used at all
  in this ablation script. You may still leave the raw `fsr_force_g`
  column untouched in the dataframe; just never reference it
  downstream.
- DO NOT filter the target torque columns. They are used as-is.

# Feature construction

`feature_columns()` returns the 6 base columns for input u(t) (NO F):
- q:    `qpos_index_joint{1,2,3}`            (3 dims)
- qdot: `qvel_index_joint{1,2,3}_filtered`   (3 dims)

`build_samples(frame)` constructs (X, Y, frame_idx) where:

For each valid t (must satisfy t >= 2 AND t + max(HORIZONS) < len):
- Base feature vector at t: the 6 columns above.
- Torque history at t (9 dims), identical to the with_F version:
    [tau1(t),   tau1(t-1),   tau1(t-2),
     tau2(t),   tau2(t-1),   tau2(t-2),
     tau3(t),   tau3(t-1),   tau3(t-2)]
  where tauJ refers to `tau_required_with_fsr_index_jointJ` (raw,
  unfiltered).
- Concatenated input row (15 dims total): base(6) + torque_history(9).
- Target row Y[t] is identical to the with_F version (15 dims, same
  ordering).

X shape: (n_samples, 15)
Y shape: (n_samples, 15)

# Standardization

Identical to the with_F version: z-score on inputs only, statistics fit
ONLY on the training split, applied to all three splits. Targets Y are
left unchanged.

# Training and model selection

Identical to the with_F version:
1. For each Nr in ESN_NR_LIST:
   - `np.random.seed(SEED)`, build ESN with the params above (note
     `inputDimension=15`), train on the training split, evaluate
     `mean((pred[WASHOUT:] - val.Y[WASHOUT:])**2)` on the validation
     split.
2. Pick the Nr with the lowest validation MSE.
3. Concatenate train + val splits, retrain a fresh ESN with that Nr
   (again `np.random.seed(SEED)` before construction).
4. Predict on the test split.

# Metrics (15 rows)

Identical to the with_F version. ONE row per (k, joint) combination,
ordered first by k then by joint. Columns:

| k | joint | horizon_ms | RMSE | NRMSE | R2 |

- horizon_ms = round(1000.0 * k / FS_HZ, 1)
- RMSE  = sqrt(mean((y_true_col - y_pred_col)**2))
- NRMSE = RMSE / std(y_true_col)   (per-column std, not global)
- R2    = 1 - SS_res / SS_tot   (per-column mean for SS_tot)

Save the dataframe to METRICS_CSV. Also print it aligned with 4
decimal places.

# Plotting (5 figures, "Plan Y")

`plot_predictions(test, pred)` must produce ONE figure per horizon k
in HORIZONS (5 figures total):

- Filename: `FIGURES_DIR / f"esn_pred_vs_true_k{k}.png"`
- Title:    f"ESN required-torque prediction (no F), k={k}"
              ↑ NOTE the "(no F)" suffix in the title
- x-axis:   `test.frame_idx`
- y-axis:   "torque (N·m)"
- For each horizon k, draw 6 lines:
    * 3 ground-truth lines, ALL in the same neutral background color
      (light gray), solid line, alpha~0.4. Only ONE "true τ" legend
      entry must appear (use `label="true τ"` on the first joint and
      `label=None` on the other two).
    * 3 predicted lines, ONE distinctive color per joint (joint1, 2, 3
      get three clearly different colors, consistent across all 5
      figures). Solid line, full alpha. Legend entries:
      "pred τ joint1", "pred τ joint2", "pred τ joint3".
- Use `plt.figure(figsize=(10, 4))`, `plt.tight_layout()`,
  `plt.savefig(..., dpi=160)`, `plt.close()`.
- The y-vs-joint mapping MUST match the Y column ordering defined in
  `build_samples`:
      column_index_for(k_pos, j_pos) = k_pos * 3 + j_pos
  where k_pos is the index of k inside HORIZONS and j_pos is 0/1/2 for
  joints 1/2/3.

# Output to terminal

After running:
- Print the 15-row metrics table.
- Print the chosen best Nr.
- Print the metrics CSV path and the figures directory path.

# Code style

- Follow the exact style of `contact_torque_esn_with_F.py` (and by
  extension `contact_force_esn.py`): type hints on helpers, Chinese
  docstrings where the originals use Chinese, dataclasses,
  `from pathlib import Path`, etc.
- Imports: numpy, pandas, matplotlib.pyplot, scipy.signal,
  `from ESN import ESN`, dataclasses, pathlib, typing. No new
  dependencies.

# Acceptance criteria

- `python contact_torque_esn_no_F.py` runs end-to-end without
  modifying any other file.
- Produces `results/esn_torque_no_F_metrics.csv` with 15 rows and the
  columns above.
- Produces 5 PNG files under `results/esn_torque_no_F_figures/`
  named `esn_pred_vs_true_k{1,3,5,10,15}.png`, each containing 3 gray
  ground-truth curves and 3 colored prediction curves with a clean
  legend (one "true τ" entry plus three per-joint "pred τ jointX"
  entries).
- Re-running the script gives identical numbers (full reproducibility
  via `np.random.seed(SEED)` resets before every ESN construction).
- The 15-dim Y ordering in this script is byte-identical to the
  with_F version, so the two scripts' metrics CSVs can be compared
  row-by-row directly.
- All other scripts remain untouched.
````

---

## 跑完后的对比建议

把两个脚本的指标 CSV 拉出来做差值,按 `(k, joint)` 对齐,得到:

```
ΔRMSE = RMSE_no_F - RMSE_with_F      (越大说明 F 帮助越大)
ΔR²   = R²_with_F - R²_no_F          (越大说明 F 帮助越大)
```

预期现象:

- **k=1**:F 帮助最明显(`tau_contact = J^T · F`,F 直接进入目标)
- **k=15**:F 帮助衰减(因为当前 F 对 0.5 秒后的力矩信息量有限)
- **R² 整体**:`with_F` 应该全面占优,但差距大小才是真正的"F 信息价值"
