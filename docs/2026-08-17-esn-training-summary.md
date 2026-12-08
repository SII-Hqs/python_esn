# 2026-08-17 ESN 数据处理、模型训练与控制器总结

## 1. 总结

今天完成了 grasp 数据预处理、两级 ESN 控制结构设计、多版本力矩模型训练、超参数实验以及级联控制器实现。

最终控制链路为：

```text
外部输入: qpos(t), 目标 qpos, qacc(t)

ESN1:
[qpos(t), 目标 qpos] -> 预测 qpos(t+1)

ESN2.2:
[qpos(t), ESN1预测 qpos(t+1), qacc(t)] -> tau_inverse(t)
```

当前控制器默认使用 `ESN1 + ESN2.2`。

## 2. 数据预处理

### 2.1 原始数据

- `data/grasp/`：21 条 grasp 轨迹。
- `data/open/`：22 条 open 轨迹。
- 每条 CSV 包含 21 维 `qpos`、21 维 `qvel`、21 维 `qacc` 和 21 维 `tau_inverse`。

### 2.2 末 10 帧平均姿态

处理脚本：`scripts/average_tail_frames.py`

处理规则：

1. 保留 CSV 的全部原始行。
2. 对末 10 帧的非时间数据列取平均。
3. 将平均结果追加为新的一行。
4. 新行时间戳沿用原始最后一帧时间戳。
5. 不覆盖原始 `data/`，结果写入 `data_tail_mean/`。

共处理并验证 43 个 CSV。输出文件均满足：

```text
输出行数 = 原始行数 + 1
```

在后续模型中，追加平均帧的使用规则如下：

- ESN1：平均帧的 21 维 `qpos` 作为目标姿态条件输入。
- ESN1 的预测目标：只使用原始帧，平均帧不进入目标 `Y`。
- ESN2、ESN2.1、ESN2.2：平均帧不作为力矩目标或时序样本。

## 3. 数据划分与训练规则

grasp 共 21 条轨迹，按文件划分：

```text
seed_train: 15 条
validation:  3 条
train:      18 条（包含 seed_train 和 validation）
test:        3 条
```

- 候选模型在 `seed_train` 上拟合，在 validation 上选择。
- 选定超参数后使用完整 18 条 train 轨迹重新训练。
- test 只用于最终评估，不参与候选选择。
- Reservoir 在每条新轨迹开始前重置为零状态。
- 常规模型指标忽略每条轨迹前 5 帧。
- 多模型公平级联对比统一忽略每条轨迹前 15 帧。

## 4. ESN1：目标姿态条件的下一帧预测模型

训练脚本：`experiments/grasp_goal_conditioned_esn.py`

数据关系：

```text
X(t) = [原始 qpos(t), 末10帧平均 qpos]
Y(t) = 原始 qpos(t+1)
```

- 输入维度：42。
- 输出维度：21。
- 平均帧仅作为输入条件，不作为预测目标。
- 搜索候选：200 组。
- 随机种子：50 个，范围为 42 到 91。

最优参数：

```text
reservoir_size = 300
seed = 77
regularization = 1.0
spectral_radius = 0.6
dt = 0.1
input_scaling = 0.1
connectivity = 0.05
```

测试结果：

| 指标 | 数值 |
|---|---:|
| MSE | 4.34537e-5 |
| RMSE | 0.006592 rad |
| MAE | 0.004536 rad |
| Persistence MSE | 6.06323e-5 |

ESN1 的测试 MSE 低于直接沿用当前帧的 persistence 基线约 28.3%。

模型：`results/grasp_goal_conditioned_esn/grasp_goal_conditioned_esn_model.npz`

## 5. ESN2：使用真实下一帧的当前力矩模型

训练脚本：`experiments/grasp_transition_torque_esn.py`

最终确认的时间对齐为：

```text
X(t) = [qpos(t), 真实 qpos(t+1)]
Y(t) = tau_inverse(t)
```

- 输入维度：42。
- 输出维度：21。
- 平均帧完全排除。
- 搜索候选：200 组。
- `reservoir_size=50` 参与 50 组候选，最终被选中。

最优参数：

```text
reservoir_size = 50
seed = 86
regularization = 0.001
spectral_radius = 1.2
dt = 0.1
input_scaling = 1.0
connectivity = 0.1
```

单模型测试结果，即 ESN2 输入真实下一帧时：

| 指标 | 数值 |
|---|---:|
| MSE | 0.000534 |
| RMSE | 0.023099 |
| MAE | 0.013280 |
| R2 | 0.994977 |

模型：`results/grasp_transition_torque_esn/grasp_transition_torque_esn_model.npz`

虽然 ESN2 单独测试表现很好，但它在训练时接收真实下一帧，级联运行时接收 ESN1 的预测下一帧，存在明显输入分布偏移。统一 15 帧 washout 的级联 R2 只有 0.1727。

## 6. ESN2.1：使用 ESN1 预测下一帧的力矩模型

训练脚本：`experiments/grasp_predicted_transition_torque_esn.py`

数据关系：

```text
ESN1:   [qpos(t), 目标 qpos] -> 预测 qpos(t+1)
ESN2.1: [qpos(t), ESN1预测 qpos(t+1)] -> tau_inverse(t)
```

ESN1 在每条轨迹开始时重置，并实际生成 ESN2.1 的训练输入。ESN2.1 因此学习的是级联运行时的输入分布，而不是真实下一帧分布。

初始 ESN2.1 最优参数：

```text
reservoir_size = 300
seed = 77
regularization = 1.0
spectral_radius = 0.6
dt = 0.1
input_scaling = 0.1
connectivity = 0.05
```

初始测试结果：

| 指标 | 数值 |
|---|---:|
| MSE | 0.051390 |
| RMSE | 0.226694 |
| MAE | 0.161124 |
| R2 | 0.516180 |

模型：`results/grasp_predicted_transition_torque_esn/grasp_predicted_transition_torque_esn_model.npz`

## 7. ESN2.1 扩展超参数实验

实验脚本：`experiments/esn21_hyperparameter_experiments.py`

共比较 6 个参数区域，每组 40 个候选，共 240 个候选：

- 基础搜索范围。
- 小 reservoir。
- 大 reservoir。
- 低增益慢动态。
- 高记忆/高增益。
- Bias 与 washout。

各实验组使用统一 15 帧评估 washout：

| 参数区域 | 最佳 Reservoir | 测试 RMSE | 测试 R2 |
|---|---:|---:|---:|
| 小 Reservoir | 75 | 0.174254 | 0.736802 |
| 基础搜索范围 | 300 | 0.193454 | 0.675607 |
| 大 Reservoir | 300 | 0.197817 | 0.660809 |
| 高记忆/高增益 | 50 | 0.208065 | 0.624756 |
| 低增益慢动态 | 50 | 0.269865 | 0.368738 |
| Bias/Washout | 100 | 0.272912 | 0.354401 |

按验证集选出的 tuned ESN2.1 参数：

```text
reservoir_size = 75
seed = 47
regularization = 0.001
spectral_radius = 0.3
dt = 0.5
input_scaling = 0.03
connectivity = 0.05
bias_scaling = 0.1
washout = 5
```

模型：`results/esn21_hyperparameter_experiments/grasp_predicted_transition_torque_esn_tuned_model.npz`

实验表：

- `results/esn21_hyperparameter_experiments/regime_comparison.csv`
- `results/esn21_hyperparameter_experiments/all_candidates.csv`

实验说明较小 reservoir 和较低输入增益更适合当前数据量，较大模型更容易拟合训练轨迹而不是提升跨轨迹泛化。

## 8. ESN2.2：加入当前关节角加速度

训练脚本：`experiments/grasp_acceleration_torque_esn.py`

数据关系：

```text
ESN1:
[qpos(t), 目标 qpos] -> 预测 qpos(t+1)

ESN2.2:
[qpos(t), ESN1预测 qpos(t+1), qacc(t)] -> tau_inverse(t)
```

- 输入维度：63。
- 输出维度：21。
- `qacc(t)` 与 `tau_inverse(t)` 严格同帧对齐。
- 搜索候选：200 组。
- 随机种子：50 个。

最优参数：

```text
reservoir_size = 300
seed = 77
regularization = 1.0
spectral_radius = 0.6
dt = 0.1
input_scaling = 0.1
connectivity = 0.05
```

默认 5 帧 washout 测试结果：

| 指标 | 数值 |
|---|---:|
| MSE | 0.009443 |
| RMSE | 0.097174 |
| MAE | 0.071273 |
| R2 | 0.911099 |

模型：`results/grasp_acceleration_torque_esn/grasp_acceleration_torque_esn_model.npz`

## 9. 级联模型公平对比

以下结果统一使用相同的 3 条测试轨迹，并忽略每条轨迹前 15 帧：

| 级联力矩模型 | 输入特征 | MSE | RMSE | R2 |
|---|---|---:|---:|---:|
| 原 ESN2 | 当前位置 + ESN1 下一帧 | 0.095440 | 0.308933 | 0.172731 |
| 原 ESN2.1 | 当前位置 + ESN1 下一帧 | 0.054356 | 0.233143 | 0.528847 |
| Tuned ESN2.1 | 当前位置 + ESN1 下一帧 | 0.030364 | 0.174254 | 0.736802 |
| ESN2.2 | 当前位置 + ESN1 下一帧 + 当前加速度 | 0.010186 | 0.100925 | 0.911709 |

加入 `qacc(t)` 后，相比 tuned ESN2.1：

```text
MSE 改善约 66%
R2 从 0.7368 提升到 0.9117
```

原因是逆动力学力矩对速度和加速度敏感。仅使用两帧位置时，ESN 只能通过历史状态间接估计动态；显式加入当前加速度后，模型获得了与力矩直接相关的动力学信息。

## 10. 级联控制器

控制器：`deployment/cascaded_grasp_esn_controller.py`

当前默认模型：

```text
ESN1  = grasp_goal_conditioned_esn_model.npz
ESN2  = grasp_acceleration_torque_esn_model.npz  # ESN2.2
```

控制器为 ESN1 和 ESN2.2 分别维护 reservoir 状态。开始新轨迹前必须调用：

```python
controller.reset()
```

单步调用：

```python
from deployment.cascaded_grasp_esn_controller import CascadedGraspESNController

controller = CascadedGraspESNController(torque_limit=1.0)
controller.reset()

torque = controller.compute_torque(
    current_qpos,
    target_qpos,
    current_qacc,
)
```

如需同时读取 ESN1 的中间输出：

```python
result = controller.predict(current_qpos, target_qpos, current_qacc)
predicted_next_qpos = result.predicted_next_qpos
current_torque = result.current_torque
```

ESN2.2 的内部输入顺序必须保持训练时的顺序：

```text
[current_qpos, esn1_predicted_next_qpos, current_qacc]
```

控制器仍支持通过 `esn2_model` 显式加载旧 ESN2、ESN2.1 或 tuned ESN2.1。

## 11. 可视化

ESN1 测试结果可视化构建脚本：

```text
scripts/build_grasp_result_visualization.py
```

可视化包含：

- 测试轨迹和关节选择。
- 真实下一帧与 ESN1 预测曲线。
- 各关节 ESN MSE 与 persistence MSE 对比。
- 测试 RMSE、MAE 和相对基线改善比例。

## 12. 最终产物索引

| 产物 | 路径 |
|---|---|
| 数据平均脚本 | `scripts/average_tail_frames.py` |
| 处理后数据 | `data_tail_mean/` |
| ESN1 训练脚本 | `experiments/grasp_goal_conditioned_esn.py` |
| ESN1 模型 | `results/grasp_goal_conditioned_esn/grasp_goal_conditioned_esn_model.npz` |
| ESN2 训练脚本 | `experiments/grasp_transition_torque_esn.py` |
| ESN2 模型 | `results/grasp_transition_torque_esn/grasp_transition_torque_esn_model.npz` |
| ESN2.1 训练脚本 | `experiments/grasp_predicted_transition_torque_esn.py` |
| ESN2.1 模型 | `results/grasp_predicted_transition_torque_esn/grasp_predicted_transition_torque_esn_model.npz` |
| ESN2.1 调参脚本 | `experiments/esn21_hyperparameter_experiments.py` |
| Tuned ESN2.1 | `results/esn21_hyperparameter_experiments/grasp_predicted_transition_torque_esn_tuned_model.npz` |
| ESN2.2 训练脚本 | `experiments/grasp_acceleration_torque_esn.py` |
| ESN2.2 模型 | `results/grasp_acceleration_torque_esn/grasp_acceleration_torque_esn_model.npz` |
| 级联控制器 | `deployment/cascaded_grasp_esn_controller.py` |

## 13. 后续建议

1. 在实际控制周期中可靠获得或估计 `qacc(t)`，并进行与训练数据一致的滤波和单位检查。
2. 对 ESN2.2 继续进行小 reservoir、输入缩放、正则系数和加速度滤波的专项实验。
3. 增加 grasp 轨迹数量和目标姿态覆盖范围，降低文件级测试集上的分布偏移。
4. 在闭环 MuJoCo 中加入力矩限幅、速度限幅和发散检测，再评估轨迹跟踪误差。
5. 分别报告离线单步预测和闭环 rollout 结果，避免用单步高 R2 代替控制稳定性结论。
