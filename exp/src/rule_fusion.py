"""规则融合方案：方案①后处理修正、方案②规则引导注意力"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GINConv, GATConv, global_mean_pool, global_add_pool


class RulePostProcess:
    """方案①：后处理修正

    GNN先出预测，若分子违反硬规则，降低置信度。
    """

    def __init__(self, penalty_weight: float = 0.3, hard_rules: list = None):
        """
        Args:
            penalty_weight: 每条规则违反的惩罚权重
            hard_rules: 硬规则索引列表（默认用pains和brenk）
        """
        self.penalty_weight = penalty_weight
        self.hard_rules = hard_rules or [4, 6]  # pains, brenk in rule_names

    def correct(self, predictions: np.ndarray, rule_violations: np.ndarray) -> np.ndarray:
        """对预测进行规则修正

        Args:
            predictions: (n,) or (n, tasks) 原始预测概率
            rule_violations: (n, n_rules) 规则违反矩阵（1=违反）

        Returns:
            修正后的预测概率
        """
        corrected = predictions.copy()
        for rule_idx in self.hard_rules:
            violation_mask = rule_violations[:, rule_idx] > 0
            penalty = self.penalty_weight * np.sum(
                rule_violations[violation_mask][:, self.hard_rules], axis=1
            )
            # 处理多标签情况：penalty是(n_viol,)，corrected可能是(n_viol, tasks)
            if corrected.ndim == 1:
                corrected[violation_mask] -= penalty
            else:
                corrected[violation_mask] -= penalty[:, np.newaxis]
        return np.clip(corrected, 0, 1)


class RuleGuidedGAT(nn.Module):
    """方案②：规则引导注意力GNN

    将化学规则编码为先验权重，在GAT注意力中给规则命中的子结构更高权重。
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64,
                 num_rules: int = 8, num_layers: int = 3,
                 num_classes: int = 1, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.num_rules = num_rules
        self.dropout = dropout

        # 规则编码器：将分子级规则映射为节点级先验权重
        self.rule_encoder = nn.Sequential(
            nn.Linear(num_rules, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid(),
        )

        # GAT层
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels // heads,
                                  heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads,
                                      heads=heads, dropout=dropout))
        self.convs.append(GATConv(hidden_channels, hidden_channels,
                                  heads=1, dropout=dropout))

        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch, rule_features):
        """
        Args:
            x: 节点特征
            edge_index: 边索引
            batch: 批次向量
            rule_features: (batch_size, num_rules) 分子级规则特征
        """
        # 将规则特征映射为节点级注意力先验
        # rule_features: (B, num_rules) -> (B, 1) -> 扩展到节点级
        rule_weights = self.rule_encoder(rule_features)  # (B, 1)

        # 将分子级权重扩展到节点级
        node_rule_weights = rule_weights[batch]  # (num_nodes, 1)

        # GAT前向传播（规则权重作为注意力缩放因子）
        for conv in self.convs:
            x = conv(x, edge_index)
            # 用规则权重调制节点特征
            x = x * node_rule_weights
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = global_mean_pool(x, batch)
        return self.classifier(x)


class RuleGuidedGIN(nn.Module):
    """方案②变体：规则引导GIN

    用规则特征作为GIN消息传递的额外条件。
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64,
                 num_rules: int = 8, num_layers: int = 3,
                 num_classes: int = 1, dropout: float = 0.5):
        super().__init__()
        self.num_rules = num_rules
        self.dropout = dropout

        # 规则编码器
        self.rule_encoder = nn.Sequential(
            nn.Linear(num_rules, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        # GIN层（输入维度包含规则特征拼接）
        self.convs = nn.ModuleList()
        self.convs.append(GINConv(nn.Sequential(
            nn.Linear(in_channels + hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )))
        for _ in range(num_layers - 1):
            self.convs.append(GINConv(nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )))

        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch, rule_features):
        # 规则编码
        rule_embed = self.rule_encoder(rule_features)  # (B, hidden)
        # 扩展到节点级
        node_rule_embed = rule_embed[batch]  # (num_nodes, hidden)

        # 拼接节点特征和规则嵌入
        x_with_rules = torch.cat([x, node_rule_embed], dim=-1)

        for i, conv in enumerate(self.convs):
            if i == 0:
                x = conv(x_with_rules, edge_index)
            else:
                x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = global_add_pool(x, batch)
        return self.classifier(x)


def build_rule_model(model_name: str, in_channels: int, num_rules: int,
                     num_classes: int = 1, hidden_channels: int = 64,
                     num_layers: int = 3, dropout: float = 0.5):
    """构建规则融合模型"""
    if model_name == "rule_gat":
        return RuleGuidedGAT(
            in_channels=in_channels, hidden_channels=hidden_channels,
            num_rules=num_rules, num_layers=num_layers,
            num_classes=num_classes, dropout=dropout,
        )
    elif model_name == "rule_gin":
        return RuleGuidedGIN(
            in_channels=in_channels, hidden_channels=hidden_channels,
            num_rules=num_rules, num_layers=num_layers,
            num_classes=num_classes, dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown rule model: {model_name}")
