"""MoleculeNet数据集加载器"""

import os
import torch
import numpy as np
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold, StratifiedKFold
from rdkit import Chem


DATASET_CONFIG = {
    "bbbp": {"name": "BBBP", "task_type": "binary", "num_tasks": 1},
    "tox21": {"name": "Tox21", "task_type": "multi_label", "num_tasks": 12},
    "sider": {"name": "SIDER", "task_type": "multi_label", "num_tasks": 27},
}


def load_dataset(dataset_key: str, root: str = "./exp/dataset"):
    """加载MoleculeNet数据集"""
    if dataset_key not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_key}. Choose from {list(DATASET_CONFIG.keys())}")

    dataset = MoleculeNet(root=root, name=dataset_key)
    config = DATASET_CONFIG[dataset_key]
    return dataset, config


def get_smiles_list(dataset) -> list:
    """从数据集中提取SMILES字符串"""
    smiles_list = []
    for data in dataset:
        # PyG MoleculeNet数据集的SMILES存在data.smiles中
        if hasattr(data, 'smiles'):
            smiles_list.append(data.smiles)
        else:
            smiles_list.append("")
    return smiles_list


def compute_mol_features(smiles_list: list) -> np.ndarray:
    """用RDKit计算分子级特征（用于规则检查）"""
    features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            features.append([0] * 8)
            continue
        from rdkit.Chem import Descriptors, rdMolDescriptors
        feat = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.TPSA(mol),
            rdMolDescriptors.CalcNumRings(mol),
            mol.GetNumAtoms(),
        ]
        features.append(feat)
    return np.array(features, dtype=np.float32)


def create_kfold_splits(dataset, n_folds: int = 5, seed: int = 42):
    """创建K折交叉验证划分"""
    indices = np.arange(len(dataset))

    # 获取标签用于分层划分
    labels = []
    for data in dataset:
        y = data.y
        if y.dim() > 1:
            # 多标签：取第一个非nan标签
            valid = y[~torch.isnan(y)]
            labels.append(int(valid[0].item()) if len(valid) > 0 else 0)
        else:
            labels.append(int(y.item()) if not torch.isnan(y).any() else 0)

    labels = np.array(labels)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds = []
    for train_idx, val_idx in skf.split(indices, labels):
        folds.append((train_idx.tolist(), val_idx.tolist()))

    return folds


def get_dataloaders(dataset, train_idx: list, val_idx: list, batch_size: int = 64):
    """根据索引创建DataLoader"""
    train_dataset = [dataset[i] for i in train_idx]
    val_dataset = [dataset[i] for i in val_idx]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
