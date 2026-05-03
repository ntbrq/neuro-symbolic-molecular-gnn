# neuro-symbolic-molecular-gnn

面向小分子性质预测的神经符号图推理研究。

## 项目概述

将化学逻辑规则（Lipinski、PAINS、价态约束等）融入GNN消息传递，在小分子数据集上验证"数据越少、规则价值越大"。

## 技术栈

- Python 3.10
- PyTorch + PyTorch Geometric
- RDKit（分子处理+规则提取）
- scikit-learn（评估指标）
- MoleculeNet数据集（BBBP、Tox21、SIDER）

## 运行方式

```bash
# 安装依赖
pip install torch torch-geometric rdkit scikit-learn pandas matplotlib tqdm

# 运行基线实验
python exp/src/main.py --mode baseline

# 运行规则融合实验
python exp/src/main.py --mode rule_fusion

# 运行消融实验
python exp/src/main.py --mode ablation
```

## 验证

每次代码改动后运行：
```bash
python -m pytest exp/src/tests/ -v
```

## 约束

- 无GPU，仅CPU训练
- 数据集<8k样本
- 5折交叉验证，报告ROC-AUC均值±标准差
