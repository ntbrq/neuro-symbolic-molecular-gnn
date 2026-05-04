"""补充实验：RuleGuidedGAT + penalty_weight参数扫描"""

import os
import sys
import json
import time
import numpy as np
import torch
from functools import partial

torch.set_num_threads(os.cpu_count() or 8)
torch.set_num_interop_threads(1)
print = partial(print, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import (load_dataset, get_smiles_list, create_kfold_splits,
                         get_dataloaders, inject_rule_features, get_rule_dataloaders)
from models import build_model
from rules import ChemicalRuleChecker
from rule_fusion import RulePostProcess, build_rule_model
from trainer import Trainer
from sklearn.metrics import roc_auc_score

_dataset_cache = {}

def get_cached_dataset(dataset_key):
    if dataset_key not in _dataset_cache:
        dataset, config = load_dataset(dataset_key)
        _dataset_cache[dataset_key] = (dataset, config)
    return _dataset_cache[dataset_key]


def run_rule_guided_gat(dataset_key, n_folds=5, epochs=50, hidden=64, seed=42):
    """运行RuleGuidedGAT"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"RuleGuidedGAT on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    inject_rule_features(dataset, rule_matrix)
    num_rules = rule_matrix.shape[1]

    folds = create_kfold_splits(dataset, n_folds, seed)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_loader, val_loader = get_rule_dataloaders(dataset, train_idx, val_idx, 64)
        in_channels = dataset[0].x.shape[1]
        num_classes = config["num_tasks"]

        model = build_rule_model("rule_gat", in_channels=in_channels,
                                 num_rules=num_rules, num_classes=num_classes,
                                 hidden_channels=hidden, num_layers=3)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = torch.nn.BCEWithLogitsLoss()

        best_auc = 0
        best_epoch = 0
        best_state = None
        no_improve = 0

        for epoch in range(epochs):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                bs = batch.batch.max().item() + 1
                rf = batch.rule_features.view(bs, -1)
                out = model(batch.x.float(), batch.edge_index, batch.batch, rf)
                y = batch.y.float()
                mask = ~torch.isnan(y.squeeze()) if y.dim() == 1 else ~torch.isnan(y)
                if mask.sum() == 0:
                    continue
                loss = criterion(out[mask].squeeze(), y.squeeze()[mask]) if y.dim() == 1 \
                    else criterion(out[mask], y[mask])
                loss.backward()
                optimizer.step()

            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    bs = batch.batch.max().item() + 1
                    rf = batch.rule_features.view(bs, -1)
                    out = model(batch.x.float(), batch.edge_index, batch.batch, rf)
                    all_preds.append(torch.sigmoid(out).cpu().numpy())
                    all_labels.append(batch.y.cpu().numpy())

            preds = np.concatenate(all_preds, axis=0)
            labels = np.concatenate(all_labels, axis=0)

            if preds.ndim == 1:
                m = ~np.isnan(labels)
                auc = roc_auc_score(labels[m], preds[m]) if m.sum() > 0 and len(np.unique(labels[m])) > 1 else 0.5
            else:
                taucs = []
                for t in range(preds.shape[1]):
                    tm = ~np.isnan(labels[:, t])
                    if tm.sum() > 0 and len(np.unique(labels[tm, t])) > 1:
                        taucs.append(roc_auc_score(labels[tm, t], preds[tm, t]))
                auc = np.mean(taucs) if taucs else 0.5

            if auc > best_auc:
                best_auc = auc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 20:
                break

        fold_results.append({"fold": fold_idx, "best_auc": float(best_auc), "best_epoch": best_epoch})
        print(f"  Fold {fold_idx+1}/{n_folds}: AUC={best_auc:.4f} @ epoch {best_epoch}")

    aucs = [r["best_auc"] for r in fold_results]
    result = {
        "dataset": dataset_key, "model": "rule_gat", "method": "rule_guided_e2e",
        "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
        "folds": fold_results, "time_sec": time.time() - t0,
    }
    print(f"\n>> RuleGuidedGAT on {dataset_key.upper()}: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    return result


def run_penalty_sweep(dataset_key, n_folds=5, epochs=100, hidden=64, seed=42):
    """扫描不同penalty_weight对Scheme I的影响"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"Penalty Weight Sweep on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    violation_matrix = 1.0 - rule_matrix
    folds = create_kfold_splits(dataset, n_folds, seed)

    results = {}
    for pw in [0.1, 0.2, 0.3, 0.5, 0.8]:
        print(f"\n  penalty_weight = {pw}")
        post_processor = RulePostProcess(penalty_weight=pw)
        fold_aucs = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx)
            in_channels = dataset[0].x.shape[1]
            model = build_model("gin", in_channels=in_channels,
                                num_classes=config["num_tasks"], hidden_channels=hidden)
            trainer = Trainer(model, task_type=config["task_type"])
            trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)

            trainer.model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    out = trainer.model(batch.x.float(), batch.edge_index, batch.batch)
                    all_preds.append(torch.sigmoid(out).cpu().numpy())
                    all_labels.append(batch.y.cpu().numpy())

            raw_preds = np.concatenate(all_preds, axis=0)
            labels = np.concatenate(all_labels, axis=0)
            corrected = post_processor.correct(raw_preds, violation_matrix[val_idx])

            if raw_preds.ndim == 1:
                m = ~np.isnan(labels)
                auc = roc_auc_score(labels[m], corrected[m]) if m.sum() > 0 and len(np.unique(labels[m])) > 1 else 0.5
            else:
                taucs = []
                for t in range(raw_preds.shape[1]):
                    tm = ~np.isnan(labels[:, t])
                    if tm.sum() > 0 and len(np.unique(labels[tm, t])) > 1:
                        taucs.append(roc_auc_score(labels[tm, t], corrected[tm, t]))
                auc = np.mean(taucs) if taucs else 0.5
            fold_aucs.append(auc)

        results[str(pw)] = {"mean_auc": float(np.mean(fold_aucs)), "std_auc": float(np.std(fold_aucs))}
        print(f"    AUC: {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")

    return {"dataset": dataset_key, "method": "penalty_sweep", "results": results,
            "time_sec": time.time() - t0}


def main():
    os.makedirs("./exp/results/supplementary", exist_ok=True)

    # 1. RuleGuidedGAT on all 3 datasets
    print("\n" + "="*60)
    print("EXPERIMENT 1: RuleGuidedGAT")
    print("="*60)
    gat_results = {}
    for ds in ["bbbp", "tox21", "sider"]:
        result = run_rule_guided_gat(ds)
        gat_results[f"rule_guided_gat_{ds}"] = result
        with open("./exp/results/supplementary/rule_guided_gat_results.json", "w") as f:
            json.dump(gat_results, f, indent=2)

    # 2. Penalty weight sweep on BBBP
    print("\n" + "="*60)
    print("EXPERIMENT 2: Penalty Weight Sweep")
    print("="*60)
    sweep_result = run_penalty_sweep("bbbp")
    with open("./exp/results/supplementary/penalty_sweep_bbbp.json", "w") as f:
        json.dump(sweep_result, f, indent=2)

    print("\n" + "="*60)
    print("All supplementary experiments completed!")
    print("="*60)


if __name__ == "__main__":
    main()
