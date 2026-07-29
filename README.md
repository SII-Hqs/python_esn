# Python ESN：接触力与关节力矩预测

本项目使用 Echo State Network（ESN）处理 MuJoCo 单指动力学数据，包含接触力预测、关节力矩预测、开合动作建模、reservoir 对比、数据插值和运行时控制器模型导出。

## 环境复现

项目使用 Conda 环境 `python_esn`。仓库根目录的 `environment.yml` 固定了当前代码实际使用的核心 Python 依赖版本：

- Python 3.10.0
- NumPy 2.2.6
- SciPy 1.15.3
- Pandas 2.3.3
- Matplotlib 3.10.9

首次创建环境：

```bash
conda env create -f environment.yml
conda activate python_esn
```

如果本机已经存在同名环境，可按环境文件补齐或更新核心依赖：

```bash
conda env update -n python_esn -f environment.yml
conda activate python_esn
```

验证核心依赖：

```bash
python -c "import numpy, scipy, pandas, matplotlib; print(numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__)"
```

说明：当前 `python_esn` 环境中可能还安装了 ROS 2、PyBullet、LinkerHand SDK 等系统或本地包，但本仓库 Python 源码没有直接导入它们，因此没有把这些机器相关依赖写入 `environment.yml`。如果将控制器接入外部 MuJoCo、ROS 2 或真实机械手工程，需要在对应工程中另行安装其运行时依赖。

## 项目结构

```text
python_esn/
├── environment.yml        # Conda 可复现环境
├── ESN.py                 # ESN 核心实现
├── example.py             # 基础 ESN 示例
├── data/                  # 原始、插值及开合动作数据（默认不纳入 Git）
├── experiments/           # 接触力、力矩和开合动作实验
├── controllers/           # 模型导出脚本与 NumPy 运行时控制器
├── scripts/               # 数据插值和 reservoir 对比工具
├── docs/                  # 实验记录
├── prompts/               # 实验设计与代码生成提示
└── results/               # 指标、图片和导出模型（默认不纳入 Git）
```

## 数据准备

大部分单轨迹实验使用以下文件之一：

```text
data/l20a_dynamics_torque.csv
data/l20a_dynamics_torque_interp_60hz.csv
```

开合动作实验使用：

```text
data/open/*_inverse_torque.csv
data/grasp/*_inverse_torque.csv
```

`data/` 已在 `.gitignore` 中，因此新机器克隆仓库后需要单独复制数据，且应保持上述目录和文件名。实验输出写入 `results/`，该目录同样默认不提交到 Git。

从原始动力学 CSV 生成插值数据：

```bash
conda activate python_esn
python scripts/interpolate_l20a_dynamics.py --target-hz 60
```

也可以指定输入、输出和采样率：

```bash
python scripts/interpolate_l20a_dynamics.py \
  data/l20a_dynamics_torque.csv \
  --target-hz 60 \
  --output data/l20a_dynamics_torque_interp_60hz.csv
```

## 快速开始

运行基础示例：

```bash
conda activate python_esn
python example.py
```

运行一个 60 Hz 的目标状态力矩预测实验：

```bash
python experiments/contact_torque_esn_target_q_dq_1.py
```

输出通常包括：

- `results/*.csv`：候选参数、指标或预测结果；
- `results/*_figures/`：预测曲线和误差分析图片；
- `results/*.npz`：可供运行时控制器加载的 ESN 模型。

所有命令建议从仓库根目录执行。实验脚本中的数据路径、采样率、随机种子、训练/验证划分、预测步长及 reservoir 参数目前以文件顶部常量的形式配置。

## 实验脚本

### 接触力预测

- `experiments/contact_force_esn.py`：预测未来接触力并与基线比较。

### 关节力矩预测

- `experiments/contact_torque_esn_no_F.py`：仅使用运动状态预测未来 required torque。
- `experiments/contact_torque_esn_only_qqdot.py`：仅使用当前关节角和角速度预测 required torque。
- `experiments/contact_torque_esn_with_F.py`：加入接触力特征的 60 Hz 多步力矩预测。
- `experiments/contact_torque_esn_with_F_no_tau_history.py`：不使用历史 required torque。
- `experiments/contact_torque_esn_with_F_no_tau_history_current_torque.py`：预测当前帧 required torque。
- `experiments/contact_torque_esn_with_F_no_tau_history_random_reservoir_50.py`：固定 50 个 reservoir 神经元并搜索随机 reservoir。
- `experiments/contact_torque_esn_target_q_dq.py`：加入未来目标 q/qdot 的多步预测。
- `experiments/contact_torque_esn_target_q_dq_1.py`：使用 `t+1` 目标 q/qdot 预测当前 required torque。
- `experiments/contact_torque_esn_target_q_dq_7.py`：使用 `t+7` 目标 q/qdot 预测未来多步 required torque。

### 开合动作建模

- `experiments/open_grasp_onehot_esn.py`：使用动作状态 one-hot 输入，联合训练开合动作 ESN。
- `experiments/open_grasp_separate_esn.py`：分别训练 open 和 grasp 两类 ESN。

### 分析工具

- `scripts/compare_reservoirs.py`：比较不同 reservoir 大小与随机种子。
- `scripts/interpolate_l20a_dynamics.py`：将动力学 CSV 插值到指定采样率。

## 控制器模型导出

先运行对应实验生成候选结果，再执行导出脚本：

```bash
python controllers/save_esn_controller_seed67.py
python controllers/save_esn_controller_current_torque.py
python controllers/save_esn_controller_target_q_dq_1.py
python controllers/save_esn_controller_target_q_dq_7.py
```

导出的 `.npz` 包含 ESN 权重、reservoir 状态参数、训练集标准化参数、特征元数据和采样率。对应运行时实现为：

- `controllers/mujoco_esn_controller.py`
- `controllers/mujoco_esn_controller_current_torque.py`
- `controllers/mujoco_esn_controller_target_q_dq.py`
- `controllers/mujoco_esn_controller_target_q_dq_1.py`

控制器本身只依赖 NumPy。调用频率应与训练数据一致，连续 rollout 中应保留 reservoir 状态；只有在开始新序列时才调用 `reset()`。

## 建模注意事项

- 数据按时间顺序划分训练、验证和测试集，不能随机打乱时序样本。
- 预测 future target 时应检查特征构造，避免把目标时刻信息泄漏到输入。
- `tau_contact_fsr_*` 和 `tau_required_with_fsr_*` 是否可作为输入，取决于具体实验定义；预测同类目标时不得直接使用未来值。
- 不同脚本使用 30 Hz 或 60 Hz 数据，比较预测步长时应同时换算实际时间跨度。
- 单轨迹结果主要反映同轨迹时间外推能力，不能直接视为跨场景泛化结论。

## 已有基线结果

早期接触力实验使用随机种子 `42`、reservoir 候选 `[50, 100, 200, 300]`，并按 train 0–60%、validation 60–75%、test 75–100% 切分。记录结果如下：

| model | k | horizon_ms | NRMSE | R2 | improvement_vs_persistence_percent |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESN | 1 | 33.3 | 0.0202 | 0.9996 | 49.08% |
| ESN | 5 | 166.7 | 0.2859 | 0.9192 | -72.89% |
| ESN | 15 | 500.0 | 0.6599 | 0.5567 | -69.22% |
| Ridge | 1 | 33.3 | 0.0115 | 0.9999 | 71.00% |
| Ridge | 5 | 166.7 | 0.1285 | 0.9837 | 22.27% |
| Ridge | 15 | 500.0 | 0.3123 | 0.9007 | 19.90% |
| Persistence | 1 | 33.3 | 0.0396 | 0.9985 | 0.00% |
| Persistence | 5 | 166.7 | 0.1654 | 0.9730 | 0.00% |
| Persistence | 15 | 500.0 | 0.3900 | 0.8452 | 0.00% |

以相对 Persistence 的 NRMSE 提升超过 5% 为显著标准，该次实验中 ESN 仅在 `k=1` 时显著优于 Persistence。该表是已有实验记录，不代表所有当前力矩或开合动作实验的结果。

## 更新环境

新增第三方 Python 依赖后，应同步修改 `environment.yml`，然后验证环境可重新创建：

```bash
conda env create -f environment.yml -n python_esn_reproduce
conda run -n python_esn_reproduce python -c "import numpy, scipy, pandas, matplotlib"
conda env remove -n python_esn_reproduce
```

不要直接提交 `conda env export` 生成的 `prefix:`，也不要把指向本机绝对路径的 wheel 写入环境文件，否则其他机器无法复现。
