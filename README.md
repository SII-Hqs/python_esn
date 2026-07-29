# Python ESN：五指开合动作关节力矩预测

本分支仅保留五指机械手相关实验。项目使用 Echo State Network（ESN），根据五指机械手当前时刻的 21 维关节位置和 21 维关节速度，预测下一时刻的 21 维逆动力学关节力矩。

当前包含两种五指建模方式：

- One-hot 联合模型：使用一个 ESN 同时学习 open 和 grasp，并将动作状态作为 one-hot 输入。
- 分离模型：为 open 和 grasp 分别训练独立 ESN。

## 环境复现

项目使用 Conda 环境 `python_esn`，依赖版本记录在 `environment.yml`：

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

已有同名环境时更新核心依赖：

```bash
conda env update -n python_esn -f environment.yml
conda activate python_esn
```

验证环境：

```bash
python -c "import numpy, scipy, pandas, matplotlib; print(numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__)"
```

## 项目结构

```text
python_esn/
├── environment.yml                    # Conda 环境定义
├── ESN.py                             # ESN 核心实现
├── example.py                         # 通用 ESN 示例
├── data/
│   ├── open/                          # 五指张开动作轨迹
│   └── grasp/                         # 五指抓握动作轨迹
├── experiments/
│   ├── open_grasp_onehot_esn.py       # open/grasp one-hot 联合模型
│   └── open_grasp_separate_esn.py     # open/grasp 独立模型
├── scripts/
│   └── compare_reservoirs.py          # 通用 reservoir 参数对比工具
└── results/                           # 指标、预测、图片和模型输出
```

`data/` 和 `results/` 默认不提交到 Git。克隆仓库后，需要单独复制五指数据并保持目录结构。

## 数据格式

训练数据分别放置在：

```text
data/open/*.csv
data/grasp/*.csv
```

每个 CSV 表示一条完整动作轨迹。脚本使用五指共 21 个关节：

- thumb：5 个关节；
- index：4 个关节；
- middle：4 个关节；
- ring：4 个关节；
- little：4 个关节。

每个关节需要对应的关节位置、关节速度和逆动力学力矩列。列名遵循以下形式：

```text
qpos_<finger>_joint<id>
qvel_<finger>_joint<id>
tau_inverse_<finger>_joint<id>
```

运行前应保证 open 和 grasp 目录中的 CSV 列结构一致。脚本按文件划分训练、验证和测试数据，避免把同一条轨迹的不同时间片随机分散到多个数据集。

## One-hot 联合模型

`experiments/open_grasp_onehot_esn.py` 使用一个 ESN 同时建模 open 和 grasp。

输入维度为 44：

- 当前 21 维关节位置；
- 当前 21 维关节速度；
- 2 维动作状态 one-hot：`[is_open, is_grasp]`。

输出为下一时刻的 21 维逆动力学关节力矩。

运行：

```bash
conda activate python_esn
python experiments/open_grasp_onehot_esn.py
```

主要输出目录：

```text
results/open_grasp_onehot_esn/
```

输出包括：

- reservoir 随机种子候选结果；
- 训练集和测试集逐关节指标；
- open/grasp 分状态指标；
- 预测值和轨迹分段信息；
- 测试轨迹预测图片；
- 可复用的 `open_grasp_onehot_esn_model.npz` 模型。

## Open/Grasp 分离模型

`experiments/open_grasp_separate_esn.py` 分别为 open 和 grasp 训练独立 ESN。每个模型输入当前 21 维关节位置、21 维关节速度和 2 维动作状态 one-hot，输出下一时刻 21 维逆动力学关节力矩。保留 one-hot 输入是为了让两个独立模型与联合模型使用相同的运行时输入协议。

运行：

```bash
conda activate python_esn
python experiments/open_grasp_separate_esn.py
```

主要输出目录：

```text
results/open_grasp_separate_esn/
```

输出包括：

- 文件级训练、验证和测试划分；
- reservoir 大小及随机种子候选结果；
- open 和 grasp 的汇总指标；
- 各动作状态的预测数据、模型和测试轨迹图片。

## 实验配置

两个实验的主要参数均在对应 Python 文件顶部定义，包括：

- 训练文件数和验证文件数；
- reservoir 大小和随机种子候选；
- 预测偏移 `TARGET_OFFSET`；
- washout 长度；
- 低通滤波开关、采样率、截止频率和阶数；
- ESN spectral radius、input scaling、regularization 和 connectivity。

为了复现实验，应同时记录代码版本、输入数据文件、文件划分结果和随机种子候选结果。脚本生成的 `file_splits.csv`、`filter_config.csv` 和候选参数 CSV 应与最终模型一起保存。

## 通用 ESN 示例

运行基础 ESN 示例：

```bash
python example.py
```

比较不同 reservoir 大小和随机种子：

```bash
python scripts/compare_reservoirs.py
```

## 注意事项

- 所有命令建议从仓库根目录运行。
- 时序数据不得逐帧随机打乱后再划分训练和测试集。
- 训练、验证和测试应按轨迹文件隔离，防止相邻时刻信息泄漏。
- 模型部署时的关节顺序、输入列顺序、滤波方式和采样周期必须与训练时一致。
- `results/` 不受 Git 管理，需要自行归档重要指标、图片和 `.npz` 模型。
- 新增第三方依赖时，应同步更新 `environment.yml`。
