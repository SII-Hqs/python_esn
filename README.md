# ESN 接触力预测实验

本项目基于 `l20a_dynamics_torque.csv` 中的 MuJoCo 单指动力学数据，使用 Echo State Network 预测未来接触力变化量。

## 项目结构

```
python_esn/
├── ESN.py                  # ESN 核心库
├── example.py              # ESN 基础 demo
├── data/                   # 数据文件
├── experiments/            # 各种 ESN 实验训练脚本
├── controllers/            # 控制器导出 & MuJoCo 运行时控制器
├── scripts/                # 数据预处理、对比分析工具
├── prompts/                # 给 LLM 的代码生成指导
├── docs/                   # 实验笔记
└── results/                # 输出（gitignore）
```

## 运行方式

```bash
conda activate python_esn
python experiments/contact_torque_esn_target_q_dq_1.py
```

输出文件：

- `results/*.csv`
- `results/*_figures/`

## 输入输出

输入 `u(t)` 为 12 维：joint1-3 的关节角 q（弧度）、关节速度 qdot（弧度/秒）、无接触运动力矩 tau_motion（N·m），以及 `F(t), F(t-1), F(t-2)`（克力）。

输出为 3 维多头变化量：`ΔF(t→t+1)`, `ΔF(t→t+5)`, `ΔF(t→t+15)`。评估时加回 `F(t)` 得到绝对接触力（克力）。

严禁作为输入的泄漏列：`tau_contact_fsr_*` 与 `tau_required_with_fsr_*`。

## 模型设置

- 随机种子：`42`
- ESN reservoir 候选：`[50, 100, 200, 300]`
- 验证集选择的最佳 `Nr`：`50`
- Baseline：Persistence、Ridge
- 时间切分：train 0-60%、val 60-75%、test 75-100%

## 指标表

| model | k | horizon_ms | NRMSE | R2 | improvement_vs_persistence_percent |
| --- | --- | --- | --- | --- | --- |
| ESN | 1 | 33.3 | 0.0202 | 0.9996 | 49.08% |
| ESN | 5 | 166.7 | 0.2859 | 0.9192 | -72.89% |
| ESN | 15 | 500.0 | 0.6599 | 0.5567 | -69.22% |
| Ridge | 1 | 33.3 | 0.0115 | 0.9999 | 71.00% |
| Ridge | 5 | 166.7 | 0.1285 | 0.9837 | 22.27% |
| Ridge | 15 | 500.0 | 0.3123 | 0.9007 | 19.90% |
| Persistence | 1 | 33.3 | 0.0396 | 0.9985 | 0.00% |
| Persistence | 5 | 166.7 | 0.1654 | 0.9730 | 0.00% |
| Persistence | 15 | 500.0 | 0.3900 | 0.8452 | 0.00% |

## ESN 是否显著优于 persistence

判定标准：相对 persistence 的 NRMSE 提升超过 5% 视为显著。

显著优于 persistence 的预测步长：k=1。

## 物理合理性观察

- `residual_spectrum_k*.png` 用于检查残差谱。如果残差 PSD 在低频或某些窄频段仍有峰值，说明模型没有完全解释接触力中的结构性动态。
- `error_vs_dF_k*.png` 用于检查大幅接触力变化时的误差。如果散点随 `|ΔF|` 增大而发散，说明快速接触变化仍是主要难点。
- 由于数据只有一条约 36 秒轨迹，test 段较短；指标应主要作为同轨迹时间外推能力的初步诊断，而不是跨场景泛化结论。
