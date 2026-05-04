"""主实验入口：基线、规则融合、消融实验"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch
from functools import partial

# 利用全部CPU核心 + 禁用输出缓冲
torch.set_num_threads(os.cpu_count() or 8)
torch.set_num_interop_threads(1)
print = partial(print, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset, get_smiles_list, create_kfold_splits, get_dataloaders, inject_rule_features, get_rule_dataloaders
from models import build_model
from rules import ChemicalRuleChecker
from rule_fusion import RulePostProcess, build_rule_model
from trainer import Trainer
from sklearn.metrics import roc_auc_score

_dataset_cache = {}


def get_cached_dataset(dataset_key: str):
    if dataset_key not in _dataset_cache:
        dataset, config = load_dataset(dataset_key)
        _dataset_cache[dataset_key] = (dataset, config)
    return _dataset_cache[dataset_key]


def run_baseline(dataset_key, model_name="gin", n_folds=5, epochs=100,
                 hidden=64, num_layers=3, batch_size=64, seed=42):
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"基线实验: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    folds = create_kfold_splits(dataset, n_folds, seed)

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_loader, val_loader = get_dataloaders(dataset, train_idx, val_idx, batch_size)
        in_channels = dataset[0].x.shape[1]
        model = build_model(model_name, in_channels=in_channels,
                            num_classes=config["num_tasks"], hidden_channels=hidden,
                            num_layers=num_layers)
        trainer = Trainer(model, task_type=config["task_type"])
        result = trainer.fit(train_loader, val_loader, epochs=epochs, verbose=False)
        val_metrics = trainer.evaluate(val_loader)

        fold_results.append({
            "fold": fold_idx, "best_auc": result["best_auc"],
            "best_epoch": result["best_epoch"], "val_metrics": val_metrics,
        })
        print(f"  Fold {fold_idx+1}/{n_folds}: AUC={result['best_auc']:.4f} @ epoch {result['best_epoch']}")

    aucs = [r["best_auc"] for r in fold_results]
    summary = {
        "dataset": dataset_key, "model": model_name,
        "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
        "folds": fold_results, "time_sec": time.time() - t0,
    }
    print(f"\n>> {model_name.upper()} on {dataset_key.upper()}: "
          f"{np.mean(aucs):.4f} +/- {np.std(aucs):.4f} ({summary['time_sec']:.1f}s)")
    return summary


def run_rule_postprocess(dataset_key, model_name="gin", n_folds=5, epochs=100,
                         hidden=64, penalty_weight=0.3, seed=42,
                         violation_matrix=None, smiles_list=None):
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
        corrected_preds = post_processor.correct(raw_preds, violation_matrix[val_idx])

        mask = ~np.isnan(labels)
        if raw_preds.ndim == 1:
            # 二分类
            if mask.sum() > 0 and len(np.unique(labels[mask])) > 1:
                raw_auc = roc_auc_score(labels[mask], raw_preds[mask])
                corrected_auc = roc_auc_score(labels[mask], corrected_preds[mask])
            else:
                raw_auc = corrected_auc = 0.5
        else:
            # 多标签：逐任务计算AUC再平均
            raw_aucs_list, corr_aucs_list = [], []
            for task_idx in range(raw_preds.shape[1]):
                task_mask = ~np.isnan(labels[:, task_idx])
                if task_mask.sum() > 0 and len(np.unique(labels[task_mask, task_idx])) > 1:
                    raw_aucs_list.append(roc_auc_score(labels[task_mask, task_idx],
                                                       raw_preds[task_mask, task_idx]))
                    corr_aucs_list.append(roc_auc_score(labels[task_mask, task_idx],
                                                        corrected_preds[task_mask, task_idx]))
            raw_auc = np.mean(raw_aucs_list) if raw_aucs_list else 0.5
            corrected_auc = np.mean(corr_aucs_list) if corr_aucs_list else 0.5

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


def run_ablation(dataset_key, model_name="gin", n_folds=5, epochs=100,
                 hidden=64, seed=42):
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

    print("\n[全规则]")
    full_result = run_rule_postprocess(dataset_key, model_name, n_folds, epochs,
                                       hidden=hidden, seed=seed,
                                       violation_matrix=violation_matrix,
                                       smiles_list=smiles_list)
    results = {"all_rules": full_result["corrected_mean_auc"]}

    for rule_idx, rule_name in enumerate(rule_names):
        print(f"\n[移除 {rule_name}]")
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

            raw_preds = np.concatenate(all_preds, axis=0)
            labels = np.concatenate(all_labels, axis=0)

            post = RulePostProcess(penalty_weight=0.3)
            post.hard_rules = [i for i in range(len(rule_names) - 1)
                               if i != rule_idx and i in [4, 6]]
            corrected = post.correct(raw_preds, partial_violation[val_idx])

            if raw_preds.ndim == 1:
                mask = ~np.isnan(labels)
                if mask.sum() > 0 and len(np.unique(labels[mask])) > 1:
                    auc = roc_auc_score(labels[mask], corrected[mask])
                else:
                    auc = 0.5
            else:
                task_aucs = []
                for t in range(raw_preds.shape[1]):
                    tm = ~np.isnan(labels[:, t])
                    if tm.sum() > 0 and len(np.unique(labels[tm, t])) > 1:
                        task_aucs.append(roc_auc_score(labels[tm, t], corrected[tm, t]))
                auc = np.mean(task_aucs) if task_aucs else 0.5
            fold_aucs.append(auc)

        results[f"without_{rule_name}"] = float(np.mean(fold_aucs))
        print(f"  AUC: {np.mean(fold_aucs):.4f}")

    return {"dataset": dataset_key, "model": model_name, "ablation": results,
            "time_sec": time.time() - t0}


def run_rule_guided(dataset_key, model_name="rule_gin", n_folds=5, epochs=100,
                    hidden=64, num_layers=3, batch_size=64, seed=42):
    """方案②：规则引导GNN（端到端训练）"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"规则引导GNN: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)

    # 预计算规则特征并注入数据集
    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    inject_rule_features(dataset, rule_matrix)
    num_rules = rule_matrix.shape[1]

    folds = create_kfold_splits(dataset, n_folds, seed)

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_loader, val_loader = get_rule_dataloaders(dataset, train_idx, val_idx, batch_size)
        in_channels = dataset[0].x.shape[1]
        num_classes = config["num_tasks"]

        model = build_rule_model(model_name, in_channels=in_channels,
                                 num_rules=num_rules, num_classes=num_classes,
                                 hidden_channels=hidden, num_layers=num_layers)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = torch.nn.BCEWithLogitsLoss()

        best_auc = 0
        best_epoch = 0
        best_state = None
        no_improve = 0

        for epoch in range(epochs):
            # 训练
            model.train()
            total_loss = 0
            n_batches = 0
            for batch in train_loader:
                optimizer.zero_grad()
                # rule_features在DataLoader中被PyG按节点拼接了，需要重新聚合为图级
                batch_size = batch.batch.max().item() + 1
                rf = batch.rule_features.view(batch_size, -1)
                out = model(batch.x.float(), batch.edge_index, batch.batch, rf)
                y = batch.y.float()
                mask = ~torch.isnan(y.squeeze()) if y.dim() == 1 else ~torch.isnan(y)
                if mask.sum() == 0:
                    continue
                if y.dim() == 1:
                    loss = criterion(out[mask].squeeze(), y.squeeze()[mask])
                else:
                    loss = criterion(out[mask], y[mask])
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            # 验证
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch_size_v = batch.batch.max().item() + 1
                    rf_v = batch.rule_features.view(batch_size_v, -1)
                    out = model(batch.x.float(), batch.edge_index, batch.batch, rf_v)
                    pred = torch.sigmoid(out).cpu().numpy()
                    all_preds.append(pred)
                    all_labels.append(batch.y.cpu().numpy())

            preds = np.concatenate(all_preds, axis=0)
            labels = np.concatenate(all_labels, axis=0)

            # 计算AUC
            if preds.ndim == 1:
                mask = ~np.isnan(labels)
                if mask.sum() > 0 and len(np.unique(labels[mask])) > 1:
                    auc = roc_auc_score(labels[mask], preds[mask])
                else:
                    auc = 0.5
            else:
                task_aucs = []
                for t in range(preds.shape[1]):
                    tm = ~np.isnan(labels[:, t])
                    if tm.sum() > 0 and len(np.unique(labels[tm, t])) > 1:
                        task_aucs.append(roc_auc_score(labels[tm, t], preds[tm, t]))
                auc = np.mean(task_aucs) if task_aucs else 0.5

            if auc > best_auc:
                best_auc = auc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= 20:
                break

        if best_state:
            model.load_state_dict(best_state)

        fold_results.append({
            "fold": fold_idx, "best_auc": float(best_auc),
            "best_epoch": best_epoch,
        })
        print(f"  Fold {fold_idx+1}/{n_folds}: AUC={best_auc:.4f} @ epoch {best_epoch}")

    aucs = [r["best_auc"] for r in fold_results]
    summary = {
        "dataset": dataset_key, "model": model_name,
        "method": "rule_guided_e2e",
        "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
        "folds": fold_results, "time_sec": time.time() - t0,
    }
    print(f"\n>> {model_name.upper()} on {dataset_key.upper()}: "
          f"{np.mean(aucs):.4f} +/- {np.std(aucs):.4f} ({summary['time_sec']:.1f}s)")
    return summary


def run_rule_guided_ablation(dataset_key, model_name="rule_gin", n_folds=5,
                              epochs=100, hidden=64, seed=42):
    """方案②消融实验：逐条移除规则，观察对RuleGuided GIN的影响"""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"方案②消融: {model_name.upper()} on {dataset_key.upper()}")
    print(f"{'='*60}")

    dataset, config = get_cached_dataset(dataset_key)
    smiles_list = get_smiles_list(dataset)
    checker = ChemicalRuleChecker()
    full_rule_matrix = checker.compute_all_rules(smiles_list)
    rule_names = checker.rule_names

    # 全规则基线
    print("\n[全规则]")
    inject_rule_features(dataset, full_rule_matrix)
    full_result = run_rule_guided(dataset_key, model_name, n_folds, epochs,
                                  hidden=hidden, seed=seed)
    results = {"all_rules": full_result["mean_auc"]}

    # 逐条移除
    for rule_idx, rule_name in enumerate(rule_names):
        print(f"\n[移除 {rule_name}]")
        # 构造移除该规则后的矩阵
        partial_matrix = np.delete(full_rule_matrix, rule_idx, axis=1)
        inject_rule_features(dataset, partial_matrix)

        # 临时修改模型的num_rules
        folds = create_kfold_splits(dataset, n_folds, seed)
        fold_aucs = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            train_loader, val_loader = get_rule_dataloaders(dataset, train_idx, val_idx)
            in_channels = dataset[0].x.shape[1]
            num_classes = config["num_tasks"]
            num_rules_partial = partial_matrix.shape[1]

            model = build_rule_model(model_name, in_channels=in_channels,
                                     num_rules=num_rules_partial, num_classes=num_classes,
                                     hidden_channels=hidden)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
            criterion = torch.nn.BCEWithLogitsLoss()

            best_auc = 0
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
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= 20:
                    break

            fold_aucs.append(best_auc)

        results[f"without_{rule_name}"] = float(np.mean(fold_aucs))
        print(f"  AUC: {np.mean(fold_aucs):.4f}")

    # 恢复全规则矩阵
    inject_rule_features(dataset, full_rule_matrix)

    summary = {
        "dataset": dataset_key, "model": model_name,
        "method": "rule_guided_ablation",
        "ablation": results, "time_sec": time.time() - t0,
    }
    return summary


def save_result(path: str, data: dict):
    """保存结果到JSON文件"""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "rule_fusion", "rule_guided",
                                            "ablation", "rule_guided_ablation", "all"],
                        default="all")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--model", default="gin")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", default=None,
                        help="版本标签，如 v1.4.0-exp4。指定后结果同时保存到版本子目录")
    args = parser.parse_args()

    datasets = ["bbbp", "tox21", "sider"] if args.dataset == "all" else [args.dataset]
    os.makedirs("./exp/results", exist_ok=True)

    # 版本化结果目录
    version_dir = None
    if args.version:
        version_dir = f"./exp/results/{args.version}"
        os.makedirs(version_dir, exist_ok=True)
        print(f"结果将同时保存到: {version_dir}")

    print(f"CPU线程数: {torch.get_num_threads()}")
    print(f"CPU核心数: {os.cpu_count()}")
    print(f"数据集: {datasets}")
    print(f"模式: {args.mode}")
    t_total = time.time()

    all_results = {}

    # 结果文件映射：模式 -> (文件名, 过滤函数)
    result_files = {}

    if args.mode in ["baseline", "all"]:
        for ds in datasets:
            for model in ["gcn", "gin", "gat"]:
                result = run_baseline(ds, model, args.folds, args.epochs,
                                      args.hidden, seed=args.seed)
                all_results[f"baseline_{model}_{ds}"] = result
        result_files["baseline_results.json"] = {k: v for k, v in all_results.items() if "baseline" in k}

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
        result_files["rule_fusion_results.json"] = {k: v for k, v in all_results.items() if k.startswith("rule_postprocess")}

    if args.mode in ["rule_guided", "all"]:
        for ds in datasets:
            result = run_rule_guided(ds, "rule_gin", args.folds, args.epochs,
                                     args.hidden, seed=args.seed)
            all_results[f"rule_guided_gin_{ds}"] = result
        result_files["rule_guided_results.json"] = {k: v for k, v in all_results.items() if k.startswith("rule_guided_gin")}

    if args.mode in ["rule_guided_ablation", "all"]:
        for ds in datasets:
            result = run_rule_guided_ablation(ds, "rule_gin", args.folds,
                                              args.epochs, args.hidden, seed=args.seed)
            all_results[f"rule_guided_ablation_{ds}"] = result
        result_files["rule_guided_ablation_results.json"] = {k: v for k, v in all_results.items() if k.startswith("rule_guided_ablation")}

    if args.mode in ["ablation", "all"]:
        for ds in datasets:
            result = run_ablation(ds, args.model, args.folds, args.epochs,
                                  args.hidden, seed=args.seed)
            all_results[f"ablation_{args.model}_{ds}"] = result
        result_files["ablation_results.json"] = {k: v for k, v in all_results.items() if k.startswith("ablation_")}

    # 保存结果：同时写入平级目录和版本目录
    for filename, data in result_files.items():
        save_result(f"./exp/results/{filename}", data)
        if version_dir:
            save_result(f"{version_dir}/{filename}", data)

    save_result("./exp/results/all_experiments.json", all_results)
    if version_dir:
        save_result(f"{version_dir}/all_experiments.json", all_results)

    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"全部实验完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"结果保存在 exp/results/")
    if version_dir:
        print(f"版本副本: {version_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
