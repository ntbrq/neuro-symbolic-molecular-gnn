# neuro-symbolic-molecular-gnn

面向小分子性质预测的神经符号图推理研究。

## 目标

将化学逻辑规则融入GNN消息传递，在MoleculeNet小数据集上验证规则融合对泛化能力的提升。

## 数据集

| 数据集 | 样本数 | 任务 | 指标 |
|--------|--------|------|------|
| BBBP | 2,036 | 血脑屏障穿透（二分类） | ROC-AUC |
| Tox21 | 7,831 | 12种毒性（多标签二分类） | ROC-AUC |
| SIDER | 1,427 | 21种副作用（多标签二分类） | ROC-AUC |

## 方法

- **骨干：** GIN / GCN / GAT
- **规则融合方案①：** 后处理修正（规则校正GNN预测）
- **规则融合方案②：** 规则引导注意力（规则参与特征学习）
- **规则来源：** Lipinski、PAINS、RDKit价态约束、Brenk毒性子结构

## 运行

```bash
pip install torch torch-geometric rdkit scikit-learn pandas matplotlib tqdm
python exp/src/main.py --mode baseline      # 基线
python exp/src/main.py --mode rule_fusion   # 规则融合
python exp/src/main.py --mode ablation      # 消融
```

## 目录结构

```
├── literature/        # 文献矩阵
├── exp/
│   ├── dataset/       # 数据集（gitignore）
│   ├── src/           # 源代码
│   └── results/       # 实验结果
├── paper/             # 论文
└── cc-assist/         # Claude Code辅助
```
