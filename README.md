# Neuro-Symbolic Graph Reasoning for Molecular Property Prediction

Integrating Chemical Logic Rules into Message Passing Neural Networks

## Overview

This repository contains the source code and experimental results for a neuro-symbolic framework that integrates eight domain-specific chemical rules (Lipinski's Rule of Five, PAINS filters, valence constraints, and Brenk toxicity substructures) into GNN-based molecular classification.

### Key Results (ROC-AUC, 5-fold CV)

| Dataset | GIN Baseline | RuleGuidedGIN | Improvement |
|---------|-------------|---------------|-------------|
| BBBP    | 0.7905      | 0.8120        | +2.15 pp    |
| Tox21   | 0.7344      | 0.7457        | +1.13 pp    |
| SIDER   | 0.5815      | 0.6003        | +1.88 pp    |

## Repository Structure

```
├── exp/
│   ├── src/
│   │   ├── main.py                    # Main experiment runner
│   │   ├── data_loader.py             # MoleculeNet data loading + rule injection
│   │   ├── models.py                  # GCN, GIN, GAT architectures
│   │   ├── rules.py                   # Chemical rule checker (8 rules via RDKit)
│   │   ├── rule_fusion.py             # RulePostProcess, RuleGuidedGIN, RuleGuidedGAT
│   │   ├── trainer.py                 # Training loop with early stopping
│   │   ├── generate_figures.py        # Nature-style figure generation
│   │   └── supplementary_experiments.py
│   ├── dataset/                       # MoleculeNet datasets (auto-downloaded)
│   └── results/                       # Experimental results (JSON) + figures
├── paper/
│   └── V1.0/
│       ├── manuscript.tex             # LaTeX manuscript (JCIM format, achemso)
│       ├── manuscript.md              # Markdown version
│       ├── manuscript.pdf             # Compiled PDF (21 pages)
│       ├── references.bib             # 31 verified references
│       └── figures/                   # Publication-quality figures (PNG + PDF)
├── changelog.md                       # Versioned experiment log
└── literature/                        # Literature review matrix
```

## Quick Start

```bash
# Environment
conda create -n neusym-mol python=3.10
conda activate neusym-mol
pip install torch torch-geometric rdkit scikit-learn matplotlib

# Run baselines
python exp/src/main.py --version v1.1.0-exp1

# Run RuleGuidedGIN (Scheme II)
python exp/src/main.py --version v1.2.0-exp2 --mode rule_guided

# Supplementary experiments (GAT + penalty sweep)
python exp/src/supplementary_experiments.py

# Generate figures
python exp/src/generate_figures.py
```

## Chemical Rules

| # | Rule | Description |
|---|------|-------------|
| 1 | lipinski_mw | Molecular weight ≤ 500 Da |
| 2 | lipinski_logp | LogP ≤ 5 |
| 3 | lipinski_hbd | Hydrogen bond donors ≤ 5 |
| 4 | lipinski_hba | Hydrogen bond acceptors ≤ 10 |
| 5 | lipinski_pass | ≤1 violation of Rules 1-4 |
| 6 | pains | No PAINS substructure |
| 7 | valence | All atoms have valid formal charges |
| 8 | brenk | No Brenk toxic substructure |

## License

MIT
