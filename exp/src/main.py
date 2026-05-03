"""主实验入口：基线、规则融合、消融实验（优化版）

优化策略：
1. PyTorch多线程（利用全部CPU核心）
2. 数据集缓存（加载一次复用）
3. torch.compile() 加速模型
4. 规则预计算（一次计算全局共享）
5. 多进程并行折交叉验证
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch

# 利用全部CPU核心
torch.set_num_threads(os.cpu_count() or 8)
torch.set_num_interop_threads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset, get_smiles_list, create_kfold_splits, get_dataloaders
from models import build_model
from rules import ChemicalRuleChecker
from rule_fusion import RulePostProcess
from trainer import Trainer
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp


# ============ 全局数据集缓存 ============
_dataset_cache = {}


def get_cached_dataset(dataset_key: str):
    """缓存数据集，避免重复下载/处理"""
    if dataset_key not in _dataset_cache:
        dataset, config = load_dataset(dataset_key)
        _dataset_cache[dataset_key] = (dataset, config)
    return _dataset_cache[dataset_key]


# ============ 单折训练函数（可并行） ============

def _train_one_fold(args: tuple) -> dict:
    """训练单个折，用于多进程并行"""
    fold_idx, train_idx, val_idx, dataset_key, model_name, hidden, num_layers, epochs, batch_size, task_type, seed = args

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

    dataset, config = get_cached_dataset(dataset_key)
    train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx, batch_size)
    in_channels = dataset[0].x.shape[1]
    num_classes = config["num_tasks"]

    model = build_model(model_name, in_channels=in_channels,
                        num_classes=num_classes, hidden_channels=hidden,
                        num_layers=num_layers)

    # torch.compile加速（PyTorch 2.0+）
    try:
        model = torch.compile(model, mode="reduce-overhead")
    except Exception:
        pass  # 不支持则跳过

    trainer = Trainer(model, task_type=task_type)
    result = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)
    val_metrics = trainer.evaluate(val_loader)

    return {
        "fold": fold_idx,
        "best_auc": result["best_auc"],
        "best_epoch": result["best_epoch"],
        "val_metrics": val_metrics,
    }


# ============ 实验函数 ============

def run_baseline(dataset_key: str, model_name: str = "gin",
                 n_folds: int = 5, epochs: int = 100, hidden: int = 64,
                 num_layers: int = 3, batch_size: int = 64, seed: int = 42) -> dict:
    """运行基线GNN实验（并行折）"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"基线实验: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    folds = create_kfold_splits(dataset, n_folds, seed)

    # 构造参数列表
    task_args = [
        (fold_idx, train_idx, val_idx, dataset_key, model_name,
         hidden, num_layers, epochs, batch_size, config["task_type"], seed)
        for fold_idx, (train_idx, val_idx) in enumerate(folds)
    ]

    # 并行执行各折
    fold_results = []
    max_workers = min(n_folds, max(1, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_train_one_fold, a): a[0] for a in task_args}
        for future in as_completed(futures):
            r = future.result()
            fold_results.append(r)
            print(f"  Fold {r['fold']+1}: AUC={r['best_auc']:.4f} @ epoch {r['best_epoch']}")

    fold_results.sort(key=lambda x: x["fold"])
    aucs = [r["best_auc"] for r in fold_results]

    summary = {
        "dataset": dataset_key,
        "model": model_name,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "folds": fold_results,
        "time_sec": time.time() - t0,
    }
    print(f"\n>> {model_name.upper()} on {dataset_key.upper()}: "
          f"{np.mean(aucs):.4f} +/- {np.std(aucs):.4f} ({summary['time_sec']:.1f}s)")

    return summary


def run_rule_postprocess(dataset_key: str, model_name: str = "gin",
                         n_folds: int = 5, epochs: int = 100, hidden: int = 64,
                         penalty_weight: float = 0.3, seed: int = 42,
                         violation_matrix: np.ndarray = None,
                         smiles_list: list = None) -> dict:
    """运行方案①：后处理修正"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"规则后处理: {model_name.upper()} + RulePostProcess on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)

    if smiles_list is None:
        smiles_list = get_smiles_list(dataset)
    if violation_matrix is None:
        checker = ChemicalRuleChecker()
        rule_matrix = checker.compute_all_rules(smiles_list)
        violation_matrix = 1.0 - rule_matrix

    folds = create_kfold_splits(dataset, n_folds, seed)
    post_processor = RulePostProcess(penalty_weight=penalty_weight)

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx)
        in_channels = dataset[0].x.shape[1]
        model = build_model(model_name, in_channels=in_channels,
                            num_classes=config["num_tasks"], hidden_channels=hidden)
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception:
            pass
        trainer = Trainer(model, task_type=config["task_type"])
        trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)

        trainer.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                out = trainer.model(batch.x.float(), batch.edge_index, batch.batch)
                all_preds.append(torch.sigmoid(out).cpu().numpy())
                all_labels.append(batch.y.cpu().numpy())

        raw_preds = np.concatenate(all_preds, axis=0).squeeze()
        labels = np.concatenate(all_labels, axis=0).squeeze()
        corrected_preds = post_processor.correct(raw_preds, violation_matrix[val_idx])

        mask = ~np.isnan(labels)
        if mask.sum() > 0 and len(np.unique(labels[mask])) > 1:
            raw_auc = roc_auc_score(labels[mask], raw_preds[mask])
            corrected_auc = roc_auc_score(labels[mask], corrected_preds[mask])
        else:
            raw_auc = corrected_auc = 0.5

        fold_results.append({
            "fold": fold_idx, "raw_auc": float(raw_auc),
            "corrected_auc": float(corrected_auc),
            "improvement": float(corrected_auc - raw_auc),
        })
        print(f"  Fold {fold_idx+1}: {raw_auc:.4f} -> {corrected_auc:.4f} "
              f"(d={corrected_auc - raw_auc:+.4f})")

    raw_aucs = [r["raw_auc"] for r in fold_results]
    corrected_aucs = [r["corrected_auc"] for r in fold_results]
    summary = {
        "dataset": dataset_key, "model": model_name,
        "method": "rule_postprocess", "penalty_weight": penalty_weight,
        "raw_mean_auc": float(np.mean(raw_aucs)),
        "corrected_mean_auc": float(np.mean(corrected_aucs)),
        "mean_improvement": float(np.mean(corrected_aucs) - np.mean(raw_aucs)),
        "folds": fold_results, "time_sec": time.time() - t0,
    }
    print(f"\n>> {np.mean(raw_aucs):.4f} -> {np.mean(corrected_aucs):.4f} "
          f"(d={summary['mean_improvement']:+.4f}, {summary['time_sec']:.1f}s)")
    return summary


def run_ablation(dataset_key: str, model_name: str = "gin",
                 n_folds: int = 5, epochs: int = 100, hidden: int = 64,
                 seed: int = 42) -> dict:
    """消融实验：逐条移除规则"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"消融实验: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    folds = create_kfold_splits(dataset, n_folds, seed)

    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    violation_matrix = 1.0 - rule_matrix
    rule_names = checker.rule_names

    # 全规则基线
    print("\n[全规则]")
    full_result = run_rule_postprocess(dataset_key, model_name, n_folds, epochs,
                                       hidden=hidden, seed=seed,
                                       violation_matrix=violation_matrix,
                                       smiles_list=smiles_list)
    results = {"all_rules": full_result["corrected_mean_auc"]}

    # 逐条移除
    for rule_idx, rule_name in enumerate(rule_names):
        print(f"\n[移除 {rule_name}]")
        # 构造移除该规则后的违反矩阵
        partial_violation = np.delete(violation_matrix, rule_idx, axis=1)

        fold_aucs = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx)
            in_channels = dataset[0].x.shape[1]
            model = build_model(model_name, in_channels=in_channels,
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

            raw_preds = np.concatenate(all_preds, axis=0).squeeze()
            labels = np.concatenate(all_labels, axis=0).squeeze()

            # 用剩余规则修正
            post = RulePostProcess(penalty_weight=0.3)
            post.hard_rules = [i for i in range(len(rule_names) - 1)
                               if i != rule_idx and i in [4, 6]]
            corrected = post.correct(raw_preds, partial_violation[val_idx])

            mask = ~np.isnan(labels)
            if mask.sum() > 0 and len(np.unique(labels[mask])) > 1:
                auc = roc_auc_score(labels[mask], corrected[mask])
            else:
                auc = 0.5
            fold_aucs.append(auc)

        results[f"without_{rule_name}"] = float(np.mean(fold_aucs))
        print(f"  AUC: {np.mean(fold_aucs):.4f}")

    return {"dataset": dataset_key, "model": model_name, "ablation": results,
            "time_sec": time.time() - t0}


def main():
    parser = argparse.ArgumentParser(description="Neuro-Symbolic Molecular GNN Experiments")
    parser.add_argument("--mode", choices=["baseline", "rule_fusion", "ablation", "all"],
                        default="all", help="Experiment mode")
    parser.add_argument("--dataset", default="all", help="Dataset: bbbp, tox21, sider, or all")
    parser.add_argument("--model", default="gin", help="GNN backbone: gcn, gin, gat")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    datasets = ["bbbp", "tox21", "sider"] if args.dataset == "all" else [args.dataset]
    os.makedirs("./exp/results", exist_ok=True)

    print(f"CPU线程数: {torch.get_num_threads()}")
    print(f"CPU核心数: {os.cpu_count()}")
    print(f"数据集: {datasets}")
    print(f"模式: {args.mode}")
    t_total = time.time()

    all_results = {}

    if args.mode in ["baseline", "all"]:
        for ds in datasets:
            for model in ["gcn", "gin", "gat"]:
                result = run_baseline(ds, model, args.folds, args.epochs,
                                      args.hidden, seed=args.seed)
                all_results[f"baseline_{model}_{ds}"] = result
        with open("./exp/results/baseline_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "baseline" in k},
                      f, indent=2, default=str)

    if args.mode in ["rule_fusion", "all"]:
        for ds in datasets:
            dataset, _ = get_cached_dataset(ds)
            smiles_list = get_smiles_list(dataset)
            checker = ChemicalRuleChecker()
            rule_matrix = checker.compute_all_rules(smiles_list)
            violation_matrix = 1.0 - rule_matrix

            result = run_rule_postprocess(ds, args.model, args.folds, args.epochs,
                                          hidden=args.hidden, seed=args.seed,
                                          violation_matrix=violation_matrix,
                                          smiles_list=smiles_list)
            all_results[f"rule_postprocess_{args.model}_{ds}"] = result
        with open("./exp/results/rule_fusion_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "rule" in k},
                      f, indent=2, default=str)

    if args.mode in ["ablation", "all"]:
        for ds in datasets:
            result = run_ablation(ds, args.model, args.folds, args.epochs,
                                  args.hidden, seed=args.seed)
            all_results[f"ablation_{args.model}_{ds}"] = result
        with open("./exp/results/ablation_results.json", "w") as f:
            json.dump({k: v for k, v in all_results.items() if "ablation" in k},
                      f, indent=2, default=str)

    with open("./exp/results/all_experiments.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"全部实验完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"结果保存在 exp/results/")
    print(f"{'='*60}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
