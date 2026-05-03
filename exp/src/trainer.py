"""训练器：支持基线GNN和规则融合模型的训练"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


class Trainer:
    """通用训练器"""

    def __init__(self, model, device: str = "cpu", lr: float = 1e-3,
                 weight_decay: float = 1e-5, task_type: str = "binary"):
        self.model = model.to(device)
        self.device = device
        self.task_type = task_type
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.criterion = self._build_criterion()

    def _build_criterion(self):
        if self.task_type == "binary":
            return nn.BCEWithLogitsLoss()
        else:
            return nn.BCEWithLogitsLoss()  # 多标签也用BCE

    def train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0
        n_batches = 0
        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            out = self.model(batch.x.float(), batch.edge_index, batch.batch)
            y = batch.y.float()

            # 处理NaN标签（MoleculeNet常见）
            if self.task_type == "multi_label":
                mask = ~torch.isnan(y)
                if mask.sum() == 0:
                    continue
                loss = nn.functional.binary_cross_entropy_with_logits(
                    out[mask], y[mask]
                )
            else:
                mask = ~torch.isnan(y.squeeze())
                if mask.sum() == 0:
                    continue
                loss = nn.functional.binary_cross_entropy_with_logits(
                    out[mask].squeeze(), y.squeeze()[mask]
                )

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        self.model.eval()
        all_preds = []
        all_labels = []

        for batch in loader:
            batch = batch.to(self.device)
            out = self.model(batch.x.float(), batch.edge_index, batch.batch)
            pred = torch.sigmoid(out).cpu().numpy()
            label = batch.y.cpu().numpy()

            all_preds.append(pred)
            all_labels.append(label)

        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        return self._compute_metrics(all_preds, all_labels)

    def _compute_metrics(self, preds: np.ndarray, labels: np.ndarray) -> dict:
        """计算评估指标"""
        metrics = {}

        if self.task_type == "binary":
            # 二分类：单个ROC-AUC
            mask = ~np.isnan(labels.squeeze())
            if mask.sum() > 0:
                try:
                    auc = roc_auc_score(labels[mask].squeeze(), preds[mask].squeeze())
                except ValueError:
                    auc = 0.5
                metrics["roc_auc"] = auc
                metrics["accuracy"] = ((preds[mask].squeeze() > 0.5) == labels[mask].squeeze()).mean()
        else:
            # 多标签：每个任务的ROC-AUC
            aucs = []
            for task_idx in range(preds.shape[1]):
                mask = ~np.isnan(labels[:, task_idx])
                if mask.sum() > 0 and len(np.unique(labels[mask, task_idx])) > 1:
                    try:
                        auc = roc_auc_score(labels[mask, task_idx], preds[mask, task_idx])
                    except ValueError:
                        auc = 0.5
                    aucs.append(auc)
            metrics["roc_auc"] = np.mean(aucs) if aucs else 0.5
            metrics["per_task_auc"] = aucs

        return metrics

    def fit(self, train_loader, val_loader, epochs: int = 100,
            patience: int = 20, verbose: bool = True) -> dict:
        """完整训练流程，含早停"""
        best_auc = 0
        best_epoch = 0
        no_improve = 0
        history = {"train_loss": [], "val_auc": []}

        for epoch in range(epochs):
            loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            val_auc = val_metrics.get("roc_auc", 0)

            history["train_loss"].append(loss)
            history["val_auc"].append(val_auc)

            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if verbose and epoch % 10 == 0:
                print(f"  Epoch {epoch:3d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f}")

            if no_improve >= patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch}, best AUC: {best_auc:.4f} @ epoch {best_epoch}")
                break

        # 恢复最佳模型
        self.model.load_state_dict(best_state)
        return {"best_auc": best_auc, "best_epoch": best_epoch, "history": history}


class RuleFusedTrainer(Trainer):
    """规则融合模型训练器"""

    def __init__(self, model, device: str = "cpu", lr: float = 1e-3,
                 weight_decay: float = 1e-5, task_type: str = "binary"):
        super().__init__(model, device, lr, weight_decay, task_type)

    def train_epoch_with_rules(self, loader, rule_features_dict: dict) -> float:
        self.model.train()
        total_loss = 0
        n_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            # 获取该批次的规则特征
            batch_rules = []
            for i in range(batch.batch.max().item() + 1):
                node_mask = batch.batch == i
                # 用第一个节点的索引找到对应的分子规则
                mol_idx = node_mask.nonzero(as_tuple=True)[0][0].item()
                # 需要从全局索引映射
                batch_rules.append(torch.zeros(1))  # placeholder

            out = self.model(batch.x.float(), edge_index=batch.edge_index,
                           batch=batch.batch, rule_features=torch.zeros(1))
            # TODO: 修复规则特征传递
            y = batch.y.float()

            mask = ~torch.isnan(y.squeeze()) if y.dim() == 1 else ~torch.isnan(y)
            if mask.sum() == 0:
                continue

            if self.task_type == "binary":
                loss = nn.functional.binary_cross_entropy_with_logits(
                    out[mask].squeeze(), y.squeeze()[mask]
                )
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(out[mask], y[mask])

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)
