# ResNet18 Hymenoptera Transfer Learning

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.x-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

基于 PyTorch 官方迁移学习教程的图片分类实验复现 —— 对比 ImageNet 预训练 ResNet18 与随机初始化 ResNet18 在 `ants vs bees` 二分类任务上的表现。

> 课程项目 | Course Project — 所有输出均可直接用于中文课程论文写作。

## 实验概览

| 实验 | 模型 | 最佳验证准确率 | 最终验证准确率 | 训练耗时 (CPU) |
| --- | --- | --- | --- | --- |
| transfer | ResNet18 (ImageNet 预训练, 冻结 Backbone) | **95.42%** | 94.77% | ~178s |
| baseline | ResNet18 (随机初始化) | 70.59% | 64.05% | ~371s |

## 目录结构

```text
resnet18-hymenoptera-transfer/
├── src/
│   └── train.py              # 训练、评估、可视化脚本
├── configs/
│   ├── transfer.yaml          # 迁移学习实验配置
│   └── baseline.yaml          # 基线实验配置
├── data/
│   └── hymenoptera_data/      # 数据集（需自行下载）
├── outputs/                   # 训练产出（checkpoints/figures/logs/reports）
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 快速开始

### 1. 环境搭建

```bash
git clone https://github.com/your-username/resnet18-hymenoptera-transfer.git
cd resnet18-hymenoptera-transfer

# 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install --upgrade pip

# CPU 环境
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# CUDA 环境（请根据实际情况调整 PyTorch 索引）
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# pip install -r requirements.txt
```

> 推荐 Python ≥ 3.10，PyTorch ≥ 2.0

### 2. 下载数据集

```bash
mkdir -p data
cd data
wget https://download.pytorch.org/tutorial/hymenoptera_data.zip
unzip hymenoptera_data.zip
cd ..
```

预期布局：

```text
data/hymenoptera_data/train/ants/
data/hymenoptera_data/train/bees/
data/hymenoptera_data/val/ants/
data/hymenoptera_data/val/bees/
```

### 3. 运行实验

```bash
# 冒烟测试（1 epoch）
python src/train.py --experiment transfer --data-dir data/hymenoptera_data --epochs 1 --batch-size 8

# 完整训练 - 迁移学习
python src/train.py --experiment transfer --data-dir data/hymenoptera_data --epochs 10 --batch-size 16

# 完整训练 - 基线
python src/train.py --experiment baseline --data-dir data/hymenoptera_data --epochs 10 --batch-size 16
```

### 4. 查看结果

训练完成后在 `outputs/` 下生成：

- `checkpoints/` — 模型权重（best / last）
- `logs/` — 逐 epoch 指标 CSV
- `figures/` — 曲线图、混淆矩阵、数据集样本预览、错误案例
- `reports/` — JSON 实验报告

## 命令行参数

| 参数 | 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--experiment` | `transfer`, `baseline` | — | 必选：实验类型 |
| `--data-dir` | path | `data/hymenoptera_data` | 数据集路径 |
| `--epochs` | int | `10` | 训练轮数 |
| `--batch-size` | int | `16` | 批大小 |
| `--lr` | float | `0.001` | Adam 学习率 |
| `--seed` | int | `42` | 随机种子 |
| `--num-workers` | int | `2` | DataLoader 进程数 |
| `--output-dir` | path | `outputs` | 输出根目录 |
| `--save-errors` | int | `12` | 最多保存的错误案例数 |

## 可复现性

- 固定随机种子（默认 42）
- 启用 CuDNN deterministic 模式
- 所有 CLI 参数写入 report JSON

## 参考资料

1. [PyTorch Transfer Learning Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
2. [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
3. He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
