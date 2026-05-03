"""主实验入口：基线、规则融合、消融实验"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch

# 确保能找到src模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset, get_smiles_list, compute_mol_features, create_kfold_splits, get_dataloaders
from models import build_model
from rules import ChemicalRuleChecker
from rule_fusion import RulePostProcess, build_rule_model
from trainer import Trainer, RuleFusedTrainer


def run_baseline(dataset_key: str, model_name: str = "gin",
                 n_folds: int = 5, epochs: int = 100, hidden: int = 64,
                 num_layers: int = 3, batch_size: int = 64, seed: int = 42) -> dict:
    """运行基线GNN实验"""
    print(f"\n{'='*60}")
    print(f"基线实验: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = load_dataset(dataset_key)
    folds = create_kfold_splits(dataset, n_folds, seed)

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")

        train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx, batch_size)
        num_classes = config["num_tasks"]
        in_channels = dataset[0].x.shape[1]

        model = build_model(model_name, in_channels=in_channels,
                          num_classes=num_classes, hidden_channels=hidden,
                          num_layers=num_layers)
        trainer = Trainer(model, task_type=config["task_type"])

        result = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)
        val_metrics = trainer.evaluate(val_loader)

        fold_results.append({
            "fold": fold_idx,
            "best_auc": result["best_auc"],
            "best_epoch": result["best_epoch"],
            "val_metrics": val_metrics,
        })
        print(f"  Best AUC: {result['best_auc']:.4f} @ epoch {result['best_epoch']}")

    # 汇总
    aucs = [r["best_auc"] for r in fold_results]
    summary = {
        "dataset": dataset_key,
        "model": model_name,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "folds": fold_results,
    }
    print(f"\n>> {model_name.upper()} on {dataset_key.upper()}: "
          f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    return summary


def run_rule_postprocess(dataset_key: str, model_name: str = "gin",
                         n_folds: int = 5, epochs: int = 100, hidden: int = 64,
                         penalty_weight: float = 0.3, seed: int = 42) -> dict:
    """运行方案①：后处理修正"""
    print(f"\n{'='*60}")
    print(f"规则后处理: {model_name.upper()} + RulePostProcess on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = load_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    folds = create_kfold_splits(dataset, n_folds, seed)

    # 预计算所有分子的规则
    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    violation_matrix = 1.0 - rule_matrix  # 1=违反

    post_processor = RulePostProcess(penalty_weight=penalty_weight)

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")

        train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx)
        num_classes = config["num_tasks"]
        in_channels = dataset[0].x.shape[1]

        model = build_model(model_name, in_channels=in_channels,
                          num_classes=num_classes, hidden_channels=hidden)
        trainer = Trainer(model, task_type=config["task_type"])

        # 训练基线模型
        result = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)

        # 获取原始预测
        trainer.model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                out = trainer.model(batch.x.float(), batch.edge_index, batch.batch)
                pred = torch.sigmoid(out).cpu().numpy()
                all_preds.append(pred)
                all_labels.append(batch.y.cpu().numpy())

        raw_preds = np.concatenate(all_preds, axis=0).squeeze()
        labels = np.concatenate(all_labels, axis=0).squeeze()
        val_violations = violation_matrix[val_idx]

        # 规则修正
        corrected_preds = post_processor.correct(raw_preds, val_violations)

        # 计算修正后的AUC
        mask = ~np.isnan(labels)
        if mask.sum() > 0:
            from sklearn.metrics import roc_auc_score
            raw_auc = roc_auc_score(labels[mask], raw_preds[mask])
            corrected_auc = roc_auc_score(labels[mask], corrected_preds[mask])
        else:
            raw_auc = corrected_auc = 0.5

        fold_results.append({
            "fold": fold_idx,
            "raw_auc": float(raw_auc),
            "corrected_auc": float(corrected_auc),
            "improvement": float(corrected_auc - raw_auc),
        })
        print(f"  Raw AUC: {raw_auc:.4f} → Corrected AUC: {corrected_auc:.4f} "
              f"(Δ={corrected_auc - raw_auc:+.4f})")

    raw_aucs = [r["raw_auc"] for r in fold_results]
    corrected_aucs = [r["corrected_auc"] for r in fold_results]

    summary = {
        "dataset": dataset_key,
        "model": model_name,
        "method": "rule_postprocess",
        "penalty_weight": penalty_weight,
        "raw_mean_auc": float(np.mean(raw_aucs)),
        "raw_std_auc": float(np.std(raw_aucs)),
        "corrected_mean_auc": float(np.mean(corrected_aucs)),
        "corrected_std_auc": float(np.std(corrected_aucs)),
        "mean_improvement": float(np.mean(corrected_aucs) - np.mean(raw_aucs)),
        "folds": fold_results,
    }
    print(f"\n>> 后处理修正: {np.mean(raw_aucs):.4f} → {np.mean(corrected_aucs):.4f} "
          f"(Δ={np.mean(corrected_aucs) - np.mean(raw_aucs):+.4f})")

    return summary


def run_ablation(dataset_key: str, model_name: str = "gin",
                 n_folds: int = 5, epochs: int = 100, seed: int = 42) -> dict:
    """消融实验：逐条移除规则"""
    print(f"\n{'='*60}")
    print(f"消融实验: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = load_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    folds = create_kfold_splits(dataset, n_folds, seed)

    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    violation_matrix = 1.0 - rule_matrix

    rule_names = checker.rule_names
    results = {}

    # 全规则
    print("\n[全规则]")
    full_result = run_rule_postprocess(dataset_key, model_name, n_folds, epochs, seed=seed)
    results["all_rules"] = full_result["corrected_mean_auc"]

    # 逐条移除
    for rule_idx, rule_name in enumerate(rule_names):
        print(f"\n[移除 {rule_name}]")
        # 只用其他规则
        partial_violation = np.delete(violation_matrix, rule_idx, axis=1)
        partial_post = RulePostProcess(penalty_weight=0.3)

        fold_aucs = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx)
            in_channels = dataset[0].x.shape[1]
            model = build_model(model_name, in_channels=in_channels,
                              num_classes=config["num_tasks"])
            trainer = Trainer(model, task_type=config["task_type"])
            trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)

            trainer.model.eval()
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for batch in val_loader:
                    out = trainer.model(batch.x.float(), batch.edge_index, batch.batch)
                    all_preds.append(torch.sigmoid(out).cpu().numpy())
                    all_labels.append(batch.y.cpu().numpy())

            raw_preds = np.concatenate(all_preds, axis=0).squeeze()
            labels = np.concatenate(all_labels, axis=0).squeeze()
            val_viol = partial_violation[val_idx]

            # 用简化后的规则修正
            hard_rules = [i for i in range(len(rule_names) - 1) if i != rule_idx]
            partial_post.hard_rules = [i for i in hard_rules if i in [4, 6]]  # 只保留pains/brenk
            corrected = partial_post.correct(raw_preds, val_viol)

            mask = ~np.isnan(labels)
            if mask.sum() > 0:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(labels[mask], corrected[mask])
            else:
                auc = 0.5
            fold_aucs.append(auc)

        results[f"without_{rule_name}"] = float(np.mean(fold_aucs))
        print(f"  AUC: {np.mean(fold_aucs):.4f}")

    return {"dataset": dataset_key, "model": model_name, "ablation": results}


def main():
    parser = argparse.ArgumentParser(description="Neuro-Symbolic Molecular GNN Experiments")
    parser.add_argument("--mode", choices=["baseline", "rule_fusion", "ablation", "all"],
                        default="all", help="Experiment mode")
    parser.add_argument("--dataset", default="all",
                        help="Dataset: bbbp, tox21, sider, or all")
    parser.add_argument("--model", default="gin",
                        help="GNN backbone: gcn, gin, gat")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    datasets = ["bbbp", "tox21", "sider"] if args.dataset == "all" else [args.dataset]
    os.makedirs("./exp/results", exist_ok=True)

    all_results = {}

    if args.mode in ["baseline", "all"]:
        for ds in datasets:
            for model in ["gcn", "gin", "gat"]:
                result = run_baseline(ds, model, args.folds, args.epochs,
                                     args.hidden, seed=args.seed)
                all_results[f"baseline_{model}_{ds}"] = result

        # 保存基线结果
        with open("./exp/results/baseline_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "baseline" in k},
                     f, indent=2, default=str)

    if args.mode in ["rule_fusion", "all"]:
        for ds in datasets:
            result = run_rule_postprocess(ds, args.model, args.folds,
                                         args.epochs, seed=args.seed)
            all_results[f"rule_postprocess_{args.model}_{ds}"] = result

        with open("./exp/results/rule_fusion_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "rule" in k},
                     f, indent=2, default=str)

    if args.mode in ["ablation", "all"]:
        for ds in datasets:
            result = run_ablation(ds, args.model, args.folds, args.epochs, seed=args.seed)
            all_results[f"ablation_{args.model}_{ds}"] = result

        with open("./exp/results/ablation_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "ablation" in k},
                     f, indent=2, default=str)

    # 保存全部结果
    with open("./exp/results/all_experiments.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("全部实验完成！结果保存在 exp/results/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
