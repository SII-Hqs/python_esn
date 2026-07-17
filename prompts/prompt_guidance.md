# 任务：基于 `contact_torque_esn_target_q_dq_1.py` 的最优控制器，编写保存脚本和 MuJoCo 运行时控制器

需要产出两个文件：

---

## 文件 1：`save_esn_controller_target_q_dq_1.py`

### 参考模板

`save_esn_controller_target_q_dq_7.py`

### 与模板的差异

| 项目 | 模板 (target_q_dq_7) | 新脚本 (target_q_dq_1) |
|------|---------------------|------------------------|
| `BEST_RESERVOIR_SEED` | 30 | 从 `contact_torque_esn_target_q_dq_1.py` 运行结果的 `candidates csv` 中找到 val_mse 最小的 seed |
| `TARGET_STATE_OFFSET` | 7 | 1 |
| `HORIZONS` | `(1, 3, 5)` | **删除**，不再使用 |
| `MODEL_PATH` | `esn_controller_target_q_dq_7_seed30_60hz.npz` | `esn_controller_target_q_dq_1_seed{BEST_SEED}_60hz.npz` |
| `build_samples` 中 Y | `np.concatenate([tau[t+k] for k in HORIZONS])` → 9 维 | `tau[t, :]` → 3 维（当前帧 torque） |
| `build_samples` 循环范围 | `range(0, len(frame) - max(max(HORIZONS), TARGET_STATE_OFFSET))` | `range(0, len(frame) - TARGET_STATE_OFFSET)` |
| `save_controller` 中 `output_dimension` | `len(HORIZONS) * len(JOINT_IDS)` = 9 | `len(JOINT_IDS)` = 3 |
| `save_controller` 中 `horizons` 字段 | `np.asarray(HORIZONS)` | `np.asarray([0])` 或直接不保存；推荐保存 `horizons=np.asarray([0])` 表示预测当前帧 |

### 其余保持不变

- 数据源、滤波、标准化、train/val/test 切分
- ESN 超参（Nr=50, leakRate=0.3, spectralRadius=1.5, regularization=1e-6, biasScaling=0.1, inputDimension=13）
- train+val 合并重训最终模型
- `compute_test_mse` sanity check
- 保存的 npz 字段结构（Win, Wr, Wb, Wout, standardizer_mean, standardizer_std, 各元数据）

---

## 文件 2：`mujoco_esn_controller_target_q_dq_1.py`

### 参考模板

`mujoco_esn_controller_target_q_dq.py`

### 与模板的差异

| 项目 | 模板 (target_q_dq) | 新脚本 (target_q_dq_1) |
|------|-------------------|------------------------|
| 输出维度 | 9（3 horizons × 3 joints） | 3（当前帧 3 joints） |
| `predict_all_horizons` | 返回 9 维 | 重命名为 `predict` 或保留名字，返回 3 维 |
| `step()` 参数 | 需要 `horizon` 参数 | **去掉 `horizon` 参数**，直接返回 3 维 torque |
| `select_horizon()` | 从 9 维中按 horizon 索引取 3 维 | **删除此方法**，不再需要 |
| `__init__` 中 `self.horizons` | 从 npz 加载 `(1,3,5)` | 加载 `[0]` 或不使用 |
| `__init__` 中 Wout shape 校验 | `Wout.shape[0]` 应为 9 | 应为 3 |
| `ControlRateAdapter.step()` | 传 `horizon` 参数 | 不传 `horizon` |
| `ControlRateAdapter.__init__` | 接受 `horizon` 参数 | **去掉 `horizon` 参数** |

### 使用示例（写在 docstring 中）

```python
controller = ESNTorqueController(
    "results/esn_controller_target_q_dq_1_seed{X}_60hz.npz",
    torque_limit=[2.0, 2.0, 2.0],
)

# Call at 60 Hz
tau = controller.step(qpos3, qvel3, force_g, target_qpos3, target_qvel3)
data.ctrl[actuator_ids] = tau
```

### `step()` 简化后的逻辑

```python
def step(self, qpos, qvel, force_g, target_qpos, target_qvel) -> np.ndarray:
    """Return 3-D torque command for the current frame."""
    tau = self.predict(qpos, qvel, force_g, target_qpos, target_qvel)
    tau = self.apply_safety_limits(tau)
    self.last_tau = tau.copy()
    return tau
```

### 其余保持不变

- `OnePoleLowpass` 类
- `build_input()` 方法（13 维输入构造 + 标准化）
- `apply_safety_limits()`（torque limit + rate limit）
- `ControlRateAdapter` 整体结构（只是去掉 horizon 参数）
- `reset()` 方法

---

## 注意事项

1. 先运行 `contact_torque_esn_target_q_dq_1.py` 获得最优 seed，再填入 `save_esn_controller_target_q_dq_1.py` 的 `BEST_RESERVOIR_SEED`
2. 两个文件的命名约定与现有项目一致（`_target_q_dq_1` 后缀）
3. npz 中保存 `target_state_offset=1` 以便运行时控制器知道需要提供 t+1 的目标状态
