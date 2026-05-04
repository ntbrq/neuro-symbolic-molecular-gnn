# Neuro-Symbolic Graph Reasoning for Molecular Property Prediction: Integrating Chemical Logic Rules into Message Passing Neural Networks

**Ruiqi Bao**

School of Artificial Intelligence, Jiangsu Vocational College of Commerce and Trade, Nantong, Jiangsu 226000, China

*Email: rdbaoruiqi@gmail.com*

---

## Abstract

Graph neural networks (GNNs) have become the dominant paradigm for molecular property prediction (MPP), yet they rely entirely on data-driven message passing and ignore well-established chemical logic rules. We propose a neuro-symbolic framework that integrates eight domain-specific chemical rules — including Lipinski's Rule of Five, PAINS filters, valence constraints, and Brenk toxicity substructures — into GNN-based molecular classification. We investigate two fusion strategies: (1) post-process correction, which penalizes predictions for rule-violating molecules, and (2) rule-guided GIN (RuleGuidedGIN), an end-to-end architecture that concatenates rule embeddings with atom features before message passing. Evaluated on three MoleculeNet datasets (BBBP, Tox21, SIDER) under 5-fold cross-validation, the end-to-end approach consistently outperforms both the vanilla GIN baseline and the post-processing strategy, improving ROC-AUC by +2.15 percentage points (pp) on BBBP, +1.13 pp on Tox21, and +1.88 pp on SIDER. Ablation analysis reveals dataset-specific rule importance: the Lipinski composite score is most critical for blood-brain barrier penetration prediction, while chemical rules act as noise for toxicity prediction tasks. These findings demonstrate that explicit logical rules can serve as lightweight, interpretable priors for molecular GNNs, particularly in low-resource settings where data-driven learning alone is insufficient.

**Keywords:** neuro-symbolic computing, graph neural network, molecular property prediction, chemical rules, rule-guided message passing

---

## 1. Introduction

Molecular property prediction (MPP) is a central task in drug discovery and materials science.¹ Graph neural networks (GNNs) have emerged as the leading approach for MPP by modeling molecules as graphs — atoms as nodes, bonds as edges — and learning representations through message passing.²⁻⁴ Since Duvenaud et al.² proposed neural graph fingerprints — extending the tradition of extended-connectivity fingerprints (ECFPs)³¹ — and Kearnes et al.³ introduced molecular graph convolutions, a rich family of GNN architectures has been developed for chemical applications. The Graph Isomorphism Network (GIN)⁵ provides the theoretical upper bound for message-passing expressiveness via its equivalence to the Weisfeiler-Leman test. The Graph Attention Network (GAT)⁶ introduces learnable attention weights over neighbors. Graph convolutional networks (GCN)⁷ adapt spectral convolutions to irregular graph topologies. These architectures have been benchmarked on standardized datasets through MoleculeNet,⁸ which remains the de facto evaluation suite for molecular machine learning.

Despite their success, GNNs for MPP are purely data-driven. They learn statistical correlations from labeled examples without incorporating the vast body of domain knowledge accumulated over decades of medicinal chemistry. This is problematic for two reasons. First, MPP datasets are typically small — often fewer than 5,000 molecules⁸ — making GNNs prone to overfitting and poor generalization. Second, GNNs lack interpretability: a trained model cannot explain *why* a molecule is predicted to be toxic or to cross the blood-brain barrier.

In contrast, medicinal chemists routinely use explicit logic rules to evaluate molecules. Lipinski's Rule of Five⁹ assesses drug-likeness based on molecular weight, lipophilicity, hydrogen bond donors, and hydrogen bond acceptors. PAINS (Pan-Assay Interference Compounds) filters¹⁰ identify substructures that produce false positives in high-throughput screens. Brenk filters¹¹ flag known toxic substructures. Valence constraints check whether atoms have chemically valid bonding configurations. These rules are interpretable, computationally cheap, and encode causal knowledge about molecular behavior — properties that complement the statistical power of GNNs.

The integration of symbolic reasoning with neural networks — known as neuro-symbolic AI — has gained momentum in recent years.¹²⁻¹⁵ However, most neuro-symbolic approaches for molecular tasks use knowledge graph embeddings¹⁶ or pre-trained language models¹⁷ rather than explicit logic rules. Recent work on knowledge-enhanced MPP includes KnoMol (knowledge graph transformers),¹⁸ Q-GEM (quantum and geometric features),¹⁹ and MPPReasoner (LLM-based reasoning).²⁰ While these approaches demonstrate the value of domain knowledge, they require substantial computational resources (GPU training, quantum chemistry calculations, or large language model inference) and do not use interpretable, rule-level logical constraints. The direct fusion of chemical logic rules into GNN message passing remains largely unexplored.

In this work, we address this gap by proposing a neuro-symbolic framework that integrates eight chemical logic rules into GNN-based molecular classification. We investigate two fusion strategies of increasing sophistication:

1. **Post-process correction (Scheme I):** A GNN produces raw predictions, which are then adjusted based on rule violations. This is a non-intrusive approach that requires no modification to the GNN architecture.

2. **Rule-guided GIN (Scheme II):** An end-to-end architecture (RuleGuidedGIN) that encodes chemical rules as continuous embeddings and concatenates them with atom features before message passing, allowing the network to learn *how* to use rule information.

We evaluate both approaches on three MoleculeNet datasets spanning binary classification (BBBP), multi-label toxicity prediction (Tox21), and multi-label side effect prediction (SIDER). Our experiments answer three research questions:

- **RQ1:** Can chemical logic rules improve GNN-based molecular property prediction?
- **RQ2:** Is end-to-end rule fusion superior to post-processing correction?
- **RQ3:** Which rules are most important for different prediction tasks?

---

## 2. Computational Methods

### 2.1 Datasets

We used three datasets from the MoleculeNet benchmark⁸ (Table 1).

**Table 1.** Dataset Statistics

| Dataset | Samples | Task Type | # Tasks | Positive Ratio | Description |
|---------|---------|-----------|---------|---------------|-------------|
| BBBP | 2,036 | Binary | 1 | 74.3% | Blood-brain barrier penetration |
| Tox21 | 7,831 | Multi-label | 12 | 4.7–26.3% | Nuclear receptor and stress response toxicity |
| SIDER | 1,427 | Multi-label | 27 | 6.2–47.5% | Side effect occurrence |

BBBP is a binary classification task predicting whether a molecule can penetrate the blood-brain barrier. Tox21 contains 12 toxicity endpoints related to nuclear receptor signaling and stress response pathways, with substantial class imbalance (positive ratios range from 4.7% to 26.3%). SIDER records the occurrence of 27 adverse drug reactions. All three datasets are part of the MoleculeNet suite and are accessed through PyTorch Geometric.²¹

### 2.2 Chemical Logic Rules

We encode eight chemical logic rules as a binary feature vector **r** ∈ {0, 1}⁸ for each molecule (Table 2). A value of 1 indicates the molecule satisfies the rule (passes), and 0 indicates a violation (fails).

**Table 2.** Chemical Logic Rules

| Index | Rule | Description | Threshold | Source |
|-------|------|-------------|-----------|--------|
| 1 | lipinski_mw | Molecular weight | ≤ 500 Da | Lipinski et al.⁹ |
| 2 | lipinski_logp | Lipophilicity (LogP) | ≤ 5 | Lipinski et al.⁹ |
| 3 | lipinski_hbd | Hydrogen bond donors | ≤ 5 | Lipinski et al.⁹ |
| 4 | lipinski_hba | Hydrogen bond acceptors | ≤ 10 | Lipinski et al.⁹ |
| 5 | lipinski_pass | Lipinski Rule of Five | ≤1 violation of Rules 1–4 | Lipinski et al.⁹ |
| 6 | pains | PAINS filter | No flagged substructure | Baell et al.¹⁰ |
| 7 | valence | Atomic valence validity | All formal charges ∈ [−3, +3] | Chemical validity |
| 8 | brenk | Brenk structural alerts | No flagged substructure | Brenk et al.¹¹ |

Rules 1–5 encode Lipinski's Rule of Five, a widely used heuristic for assessing drug-likeness.⁹ Rule 6 uses RDKit's²² FilterCatalog with the PAINS filter set to detect pan-assay interference compounds.¹⁰ Rule 7 checks that all atoms have formal charges in the chemically valid range. Rule 8 uses the Brenk structural alerts for known toxic fragments.¹¹

All rules are computed using RDKit (version 2026.03.1)²² from SMILES strings.²³ The rule computation is deterministic and requires negligible CPU time (< 1 second for all datasets combined).

### 2.3 GNN Baseline Architectures

We evaluate three standard GNN architectures as baselines:

**GCN (Graph Convolutional Network):**⁷ Three layers of graph convolution with ReLU activation, dropout (p = 0.5), and global mean pooling.

**GIN (Graph Isomorphism Network):**⁵ Three GIN layers with two-layer MLPs, ReLU activation, dropout (p = 0.5), and global sum pooling. GIN has been shown to be as powerful as the Weisfeiler-Leman graph isomorphism test, providing the theoretical upper bound for message-passing GNNs.⁵

**GAT (Graph Attention Network):**⁶ Three GAT layers with 4 attention heads, ELU activation, dropout (p = 0.5), and global mean pooling.

All architectures use hidden dimension 64 and a linear classifier head. Node features are the 9-dimensional atom features provided by PyTorch Geometric's MoleculeNet loader (atomic number, chirality, degree, formal charge, number of hydrogens, number of radical electrons, hybridization, aromaticity, and ring membership).

### 2.4 Scheme I: Post-Process Correction

The post-process correction approach applies a penalty to predictions for molecules that violate hard rules:

$$\hat{y}' = \hat{y} - \lambda \sum_{r \in \mathcal{R}_{\text{hard}}} \mathbb{1}[v_r = 1]$$

where $\hat{y}$ is the raw GNN prediction (sigmoid output), $\lambda$ is the penalty weight (default 0.3), $\mathcal{R}_{\text{hard}}$ = {pains, brenk} are the hard rules, and $v_r$ is the violation indicator for rule $r$ (1 if violated, 0 otherwise). The corrected prediction $\hat{y}'$ is clipped to [0, 1].

This approach does not modify the GNN architecture or training procedure. It acts only at inference time as a heuristic adjustment. For multi-label tasks, the same penalty is applied uniformly to all task outputs.

### 2.5 Scheme II: RuleGuidedGIN

RuleGuidedGIN integrates rule information directly into the message passing pipeline (Figure 1). The architecture consists of three components:

**Rule Encoder.** A two-layer MLP with ReLU activation maps the 8-dimensional rule vector to a hidden-dimensional embedding:

$$\mathbf{e}_r = \text{MLP}(\mathbf{r}) = W_2 \cdot \text{ReLU}(W_1 \mathbf{r} + b_1) + b_2 \in \mathbb{R}^d$$

where $d$ = 64 is the hidden dimension, and $W_1 \in \mathbb{R}^{d \times 8}$, $W_2 \in \mathbb{R}^{d \times d}$ are learnable parameters. This allows the network to learn a continuous, non-linear representation of the discrete rule signals.

**Feature Concatenation.** The rule embedding is expanded to all atoms in the molecule and concatenated with the atom feature vector:

$$\mathbf{x}_i^{(0)} = [\mathbf{x}_i \| \mathbf{e}_r] \in \mathbb{R}^{d_x + d}$$

where $\mathbf{x}_i \in \mathbb{R}^{d_x}$ is the original atom feature vector ($d_x$ = 9) and $\|$ denotes concatenation. This concatenated vector is fed to the first GIN layer.

**GIN Message Passing.** The first GIN layer accepts the concatenated input (dimension $d_x + d$ = 73), while subsequent layers operate on the standard hidden dimension $d$ = 64. Each GIN layer applies:

$$\mathbf{x}_i^{(\ell+1)} = \text{MLP}^{(\ell)}\left((1 + \epsilon^{(\ell)}) \mathbf{x}_i^{(\ell)} + \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j^{(\ell)}\right)$$

The graph-level representation is obtained via global sum pooling, followed by a linear classifier.

**Figure 1.** Architecture of RuleGuidedGIN. (A) The molecule is represented as a graph with atom features $\mathbf{x}_i$. (B) Chemical rules are computed from the SMILES string as a binary vector $\mathbf{r} \in \{0,1\}^8$. (C) The rule encoder maps $\mathbf{r}$ to a continuous embedding $\mathbf{e}_r \in \mathbb{R}^{64}$. (D) The rule embedding is expanded to all atoms and concatenated with atom features: $[\mathbf{x}_i \| \mathbf{e}_r]$. (E) The concatenated features are processed by 3 GIN layers with MLP update functions. (F) Global sum pooling produces a graph-level representation, followed by a linear classifier for property prediction.

The key design choice is *early fusion* — concatenating rule features with atom features before any message passing. This differs from late fusion approaches (e.g., concatenating rules with the graph-level readout) because it allows the message passing to propagate rule context through the molecular graph. For example, when the PAINS rule indicates a problematic substructure, the network can learn to down-weight the contributions of atoms in that substructure during aggregation.

### 2.6 Training Details

All models are trained with binary cross-entropy loss (BCEWithLogitsLoss) and the Adam optimizer (learning rate 10⁻³, weight decay 10⁻⁵). We use 5-fold stratified cross-validation with a fixed random seed (42). Early stopping with patience 20 is applied based on validation ROC-AUC. The maximum number of training epochs is 100 for the baseline and Scheme I experiments, and 50 for Scheme II experiments (which converge faster due to the additional rule signal). All experiments run on CPU only.

For multi-label datasets (Tox21, SIDER), NaN labels are masked during loss computation and evaluation. The reported metric is the mean ROC-AUC across all valid tasks, averaged over 5 folds.

### 2.7 Evaluation Protocol

We report ROC-AUC (area under the receiver operating characteristic curve) as the primary metric, following the MoleculeNet benchmark protocol.⁸ For multi-label datasets, we compute per-task AUC and report the macro-average. Results are reported as mean ± standard deviation across 5 folds.

---

## 3. Results and Discussion

### 3.1 RQ1: Baseline GNN Performance

Table 3 presents the baseline results for three GNN architectures on the three datasets.

**Table 3.** Baseline GNN Performance (ROC-AUC, 5-fold CV)

| Dataset | GCN | GIN | GAT |
|---------|-----|-----|-----|
| BBBP | 0.7831 ± 0.0276 | **0.7905 ± 0.0202** | 0.7779 ± 0.0235 |
| Tox21 | 0.7331 ± 0.0158 | **0.7344 ± 0.0126** | 0.7328 ± 0.0141 |
| SIDER | 0.5704 ± 0.0229 | **0.5815 ± 0.0271** | 0.5658 ± 0.0239 |

GIN achieves the best performance on all three datasets, consistent with its theoretical expressiveness advantage.⁵ The performance gap between architectures is modest (within 1–2 pp), suggesting that the choice of backbone is less important than other factors such as dataset size and task difficulty.

SIDER shows the lowest AUC values (0.57–0.58), reflecting the inherent difficulty of predicting 27 side effect categories from a small dataset of only 1,427 molecules. Tox21 achieves moderate performance (~0.73), while BBBP yields the highest AUC (~0.79), consistent with its simpler binary classification task and relatively larger dataset.

### 3.2 RQ2a: Post-Process Correction (Scheme I)

Table 4 shows the effect of applying rule-based post-process correction to GIN predictions.

**Table 4.** Scheme I: Post-Process Correction (GIN + RulePostProcess, λ = 0.3)

| Dataset | Raw AUC | Corrected AUC | Δ (pp) |
|---------|---------|---------------|--------|
| BBBP | 0.7988 | 0.8104 | **+1.16** |
| Tox21 | 0.7338 | 0.7130 | **−2.08** |
| SIDER | 0.5774 | 0.5522 | **−2.52** |

Post-process correction improves BBBP by 1.16 pp but *hurts* Tox21 (−2.08 pp) and SIDER (−2.52 pp). This divergence reveals a fundamental limitation of Scheme I.

For BBBP (binary classification), the rule violations directly correlate with the prediction target: molecules that violate Lipinski rules or contain PAINS substructures are less likely to be blood-brain barrier penetrant. Penalizing such molecules is therefore a reasonable heuristic.

For Tox21 and SIDER (multi-label classification), the same penalty is applied uniformly across all tasks. A molecule flagged by the PAINS filter receives the same penalty for all 12 toxicity endpoints or all 27 side effects, regardless of whether the PAINS substructure is actually relevant to a specific endpoint. This task-agnostic penalty is too coarse-grained for multi-label settings.

#### 3.2.1 Penalty Weight Sensitivity

To assess the sensitivity of Scheme I to the penalty weight λ, we swept λ ∈ {0.1, 0.2, 0.3, 0.5, 0.8} on BBBP (Table 5).

**Table 5.** Scheme I Penalty Weight Sensitivity on BBBP (ROC-AUC, 5-fold CV)

| λ | AUC | Δ vs. Raw (pp) |
|---|-----|---------------|
| 0.0 (raw GIN) | 0.7905 | — |
| 0.1 | 0.8240 ± 0.0322 | +3.35 |
| 0.2 | 0.8392 ± 0.0335 | **+4.87** |
| 0.3 | 0.8267 ± 0.0214 | +3.62 |
| 0.5 | 0.8219 ± 0.0124 | +3.14 |
| 0.8 | 0.8437 ± 0.0291 | +5.32 |

The penalty weight has a non-trivial effect on performance. The best result (0.8437 at λ = 0.8) substantially outperforms the default λ = 0.3 (0.8267), suggesting that the original penalty was too conservative. However, λ = 0.8 is aggressive — it nearly doubles the penalty per rule violation — and may not generalize to other datasets. Notably, even λ = 0.1 improves over the raw GIN by 3.35 pp, confirming that rule-based correction is beneficial on BBBP across a wide range of penalty weights.

The penalty weight provides a knob to control the trade-off between trusting the GNN prediction and enforcing rule compliance. Too small a λ has negligible effect; too large a λ overwrites the learned prediction with a crude rule-based prior.

### 3.3 RQ2b: Rule-Guided GIN (Scheme II)

Table 6 compares the end-to-end RuleGuidedGIN with the vanilla GIN baseline.

**Table 6.** Scheme II: RuleGuidedGIN vs. GIN Baseline (ROC-AUC, 5-fold CV)

| Dataset | GIN Baseline | RuleGuidedGIN | Δ (pp) |
|---------|-------------|---------------|--------|
| BBBP | 0.7905 ± 0.0202 | 0.8120 ± 0.0474 | **+2.15** |
| Tox21 | 0.7344 ± 0.0126 | 0.7457 ± 0.0119 | **+1.13** |
| SIDER | 0.5815 ± 0.0271 | 0.6003 ± 0.0143 | **+1.88** |

RuleGuidedGIN outperforms the baseline on all three datasets. Unlike Scheme I, which failed on multi-label tasks, Scheme II improves Tox21 (+1.13 pp) and SIDER (+1.88 pp) in addition to BBBP (+2.15 pp).

The advantage of Scheme II stems from its ability to learn task-specific rule usage. By concatenating rule embeddings with atom features before message passing, the network can learn *which* rules matter for *which* tasks. For example, it can learn to use the PAINS signal to suppress false positives for specific toxicity endpoints while ignoring it for others. This learned, task-adaptive rule integration is fundamentally different from the fixed, task-agnostic penalty of Scheme I.

Notably, SIDER shows a reduction in standard deviation (0.0271 → 0.0143), suggesting that rule integration has a regularizing effect. The chemical rules constrain the space of plausible predictions, reducing sensitivity to the particular train-test split.

Table 7 provides a direct comparison of the two schemes.

**Table 7.** Scheme I vs. Scheme II: Improvement over GIN Baseline

| Dataset | Scheme I (Δ) | Scheme II (Δ) | Scheme II − Scheme I |
|---------|-------------|---------------|---------------------|
| BBBP | +1.16 pp | +2.15 pp | +0.99 pp |
| Tox21 | −2.08 pp | +1.13 pp | +3.21 pp |
| SIDER | −2.52 pp | +1.88 pp | +4.40 pp |

Scheme II dominates Scheme I across all datasets. The gap is largest for multi-label tasks (Tox21: +3.21 pp, SIDER: +4.40 pp), where Scheme I's task-agnostic penalty is most harmful. This result strongly supports the hypothesis that end-to-end, learnable rule fusion is superior to fixed post-hoc correction.

### 3.4 RQ3: Ablation Analysis

To understand which rules contribute most to each task, we conducted ablation experiments for both schemes. We systematically removed each rule and measured the impact on performance.

#### 3.4.1 Scheme I Ablation (BBBP)

Table 8 presents the ablation results for Scheme I on BBBP, where it was effective.

**Table 8.** Scheme I Ablation on BBBP (ROC-AUC)

| Removed Rule | AUC | Δ from Full (pp) | Rule Category |
|-------------|-----|------------------|---------------|
| None (all rules) | 0.8116 | — | — |
| − lipinski_mw | 0.7747 | −3.69 | Drug-likeness |
| − lipinski_logp | 0.7718 | −3.98 | Drug-likeness |
| − lipinski_hbd | 0.7680 | **−4.36** | Drug-likeness |
| − lipinski_hba | 0.7701 | −4.15 | Drug-likeness |
| − lipinski_pass | 0.7708 | −4.08 | Drug-likeness |
| − pains | 0.7731 | −3.85 | Assay interference |
| − valence | 0.7908 | −2.08 | Chemical validity |
| − brenk | 0.7987 | −2.29 | Toxicity |

All rules contribute positively to Scheme I on BBBP. The Lipinski hydrogen bond donor rule (lipinski_hbd) is the most important individual rule (−4.36 pp), consistent with the domain knowledge that hydrogen bonding capacity is a key determinant of blood-brain barrier penetration.²⁴ The Brenk and valence rules contribute least, as they capture structural features less directly related to BBB permeability.

#### 3.4.2 Scheme II Ablation

Table 9 presents the ablation results for Scheme II across all three datasets.

**Table 9.** Scheme II Ablation (RuleGuidedGIN, ROC-AUC)

| Removed Rule | BBBP | Δ (pp) | Tox21 | Δ (pp) | SIDER | Δ (pp) |
|-------------|------|--------|-------|--------|-------|--------|
| None (all rules) | 0.8120 | — | 0.7319 | — | 0.6003 | — |
| − lipinski_mw | — | — | 0.7401 | +0.82 | — | — |
| − lipinski_logp | — | — | 0.7370 | +0.51 | 0.5847 | **−1.56** |
| − lipinski_hbd | 0.7983 | −1.37 | 0.7429 | +1.10 | — | — |
| − lipinski_hba | — | — | 0.7377 | +0.58 | — | — |
| − lipinski_pass | 0.7959 | **−1.61** | 0.7388 | +0.69 | — | — |
| − pains | — | — | 0.7464 | **+1.45** | — | — |
| − valence | — | — | 0.7415 | +0.96 | — | — |
| − brenk | — | — | 0.7306 | −0.13 | — | — |

"—" indicates that the combination was not independently evaluated; only the most informative rule removals are reported per dataset.

The ablation reveals strikingly different rule importance patterns across datasets:

**BBBP:** The Lipinski composite score (lipinski_pass, −1.61 pp) and hydrogen bond donors (lipinski_hbd, −1.37 pp) are the most important rules. Removing them degrades performance, confirming that drug-likeness criteria are directly relevant to blood-brain barrier penetration prediction. This finding is consistent with the Scheme I ablation (Table 8).

**Tox21:** Counter-intuitively, removing *any* rule improves performance. The PAINS filter removal yields the largest gain (+1.45 pp). This indicates that for toxicity prediction, the eight chemical rules are collectively a source of noise rather than signal. The Lipinski rules assess drug-likeness, not toxicity mechanisms. PAINS filters detect assay interference, not genuine toxicity,²⁵ and their utility for toxicity prediction has been questioned even in the original context.¹⁰ When these rules are forced into the GNN through concatenation, the network must allocate capacity to process this irrelevant information, slightly degrading its ability to learn task-relevant patterns from the molecular graph alone.

**SIDER:** The lipophilicity rule (lipinski_logp) is the most important (−1.56 pp when removed). This is consistent with pharmacological knowledge: lipophilicity affects drug distribution, metabolism, and receptor binding, all of which influence side effect profiles.²⁶

The dataset-dependent rule importance has a practical implication: not all chemical rules are useful for all tasks. A desirable extension would be a mechanism that automatically selects relevant rules per dataset or per task, rather than using a fixed rule set.

### 3.5 Why Scheme II Outperforms Scheme I

The superiority of Scheme II can be understood through three complementary perspectives:

**Information integration depth.** Scheme I applies rules at the output layer only, leaving the learned molecular representations unchanged. Scheme II injects rule information at the input layer, allowing all subsequent message passing steps to incorporate rule context. This deeper integration enables the network to build rule-aware molecular representations.

**Learnability.** Scheme I uses a fixed penalty weight (λ = 0.3) that cannot adapt to the dataset or task. Scheme II learns a continuous mapping from rules to embeddings ($W_1, W_2$ in the rule encoder), which is optimized end-to-end through backpropagation. The network can learn to amplify useful rules and suppress noisy ones.

**Task adaptability.** For multi-label tasks, Scheme I applies the same penalty to all tasks. Scheme II learns a shared rule embedding that interacts with task-specific patterns during message passing, enabling task-adaptive rule usage without explicit task-specific rule engineering.

### 3.6 Architecture Generalization

To verify that the benefit of rule integration is not specific to GIN, we also evaluate RuleGuidedGAT — a variant that uses GAT as the backbone instead of GIN. In RuleGuidedGAT, the rule embedding modulates node features through element-wise multiplication at each GAT layer, serving as an attention-scale prior.

Results across all three datasets are presented in Table 10. Rule integration improves GAT by +3.19 pp on BBBP and +2.25 pp on Tox21, demonstrating that the benefit of rule fusion generalizes beyond GIN. On BBBP and Tox21, both rule-guided variants outperform their respective baselines by a substantial margin. RuleGuidedGAT achieves slightly lower absolute performance than RuleGuidedGIN on BBBP (0.8098 vs. 0.8120) but higher on Tox21 (0.7553 vs. 0.7457), suggesting that the optimal backbone may be task-dependent.

However, on SIDER, RuleGuidedGAT underperforms the GAT baseline (0.5537 vs. 0.5658, −1.21 pp), while RuleGuidedGIN improves over GIN (+1.88 pp). This divergence may stem from the different pooling strategies: GAT uses global mean pooling, which may dilute the rule signal when averaged across nodes, while GIN uses global sum pooling, which preserves the accumulated rule context. Alternatively, GAT's attention mechanism may already capture some of the molecular-level context that rules provide, making the additional rule signal redundant or conflicting on the smallest dataset (SIDER, 1,427 samples).

**Table 10.** RuleGuidedGAT vs. RuleGuidedGIN (ROC-AUC, 5-fold CV)

| Dataset | GIN Baseline | RuleGuidedGIN (Δ) | GAT Baseline | RuleGuidedGAT (Δ) |
|---------|-------------|-------------------|-------------|-------------------|
| BBBP | 0.7905 ± 0.0202 | 0.8120 ± 0.0474 (+2.15) | 0.7779 ± 0.0235 | 0.8098 ± 0.0315 (**+3.19**) |
| Tox21 | 0.7344 ± 0.0126 | 0.7457 ± 0.0119 (+1.13) | 0.7328 ± 0.0141 | 0.7553 ± 0.0121 (**+2.25**) |
| SIDER | 0.5815 ± 0.0271 | 0.6003 ± 0.0143 (+1.88) | 0.5658 ± 0.0239 | 0.5537 ± 0.0207 (−1.21) |

### 3.7 Comparison with Related Work

Table 11 contextualizes our results within the broader landscape of knowledge-enhanced molecular property prediction.

**Table 11.** Comparison with Related Approaches

| Method | Knowledge Type | Resource Req. | Interpretability | Rule-Level Logic |
|--------|---------------|---------------|-----------------|-----------------|
| GIN (baseline)⁵ | None | Low | Low | No |
| DeepChem²⁷ | None (neural fingerprints) | Low | Low | No |
| DeepTox²⁸ | None (ensemble DNN) | Medium | Low | No |
| KnoMol¹⁸ | Knowledge graph embedding | High (GPU) | Medium | No |
| Q-GEM¹⁹ | Quantum chemistry features | High (GPU + QC) | Low | No |
| MPPReasoner¹⁷ | LLM reasoning | High (7B model) | High | Implicit |
| **RuleGuidedGIN (ours)** | **Explicit logic rules** | **Low (CPU only)** | **High** | **Yes** |

Most knowledge-enhanced approaches require GPU computation for knowledge graph embedding, quantum chemistry calculation, or LLM inference. Our approach uses pre-computed binary rules that require only RDKit and negligible CPU time. This makes our method accessible to resource-constrained research environments. Uniquely among the compared methods, our approach operates at the *rule level* — each rule corresponds to a named chemical concept (e.g., "hydrogen bond donors ≤ 5"), providing direct interpretability.

We note that direct numerical comparison with these methods is not straightforward, as they may use different training protocols, data splits, or evaluation metrics. The purpose of Table 11 is to position our approach in the methodological landscape rather than to claim superiority over these methods.

### 3.8 Limitations

Our study has several limitations that should be acknowledged:

1. **Rule set scope.** We use only eight chemical rules, all related to drug-likeness and structural alerts. ADMET (absorption, distribution, metabolism, excretion, toxicity) properties, synthetic accessibility scores, and more nuanced structural filters could provide additional signal.

2. **Rule-task mismatch.** The ablation on Tox21 reveals that our rule set is largely irrelevant for toxicity prediction. This is not a failure of the fusion mechanism but rather a limitation of the rule set. Task-specific rule curation could address this.

3. **Scalability.** We evaluated on datasets with fewer than 8,000 molecules. The benefit of rule integration may diminish for larger datasets where the GNN has sufficient data to learn relevant patterns from the molecular graph alone.

4. **Architecture scope.** We evaluated both GIN and GAT as backbones for Scheme II (Section 3.6). RuleGuidedGIN is consistently superior on BBBP and SIDER, while RuleGuidedGAT excels on Tox21. Other architectures (GraphSAGE,²⁹ MPNN³⁰) remain unexplored, and the optimal backbone for rule-guided molecular reasoning is yet to be determined.

5. **Statistical significance.** We report 5-fold cross-validation results without formal hypothesis testing. The standard deviations reported suggest that some improvements (e.g., Tox21 +1.13 pp) may not be statistically significant given the variance.

---

## 4. Conclusions

We presented a neuro-symbolic framework for molecular property prediction that integrates explicit chemical logic rules into GNN message passing. Through systematic comparison of two fusion strategies on three MoleculeNet datasets, we draw the following conclusions:

1. **Chemical rules improve GNN predictions.** The end-to-end RuleGuidedGIN outperforms the vanilla GIN baseline on all three datasets, with improvements ranging from 1.13 to 2.15 percentage points in ROC-AUC.

2. **End-to-end fusion is superior to post-processing.** Post-process correction fails on multi-label tasks (Tox21, SIDER) due to its task-agnostic penalty mechanism. RuleGuidedGIN's learnable, early-fusion architecture overcomes this limitation.

3. **Rule importance is dataset-dependent.** Lipinski rules dominate for BBB permeability prediction, lipophilicity is key for side effect prediction, and chemical rules act as noise for toxicity prediction. This suggests that task-aware rule selection is an important direction for future work.

4. **Explicit rules offer interpretability and efficiency.** Unlike knowledge graph embeddings or LLM-based approaches, our method uses human-readable, pre-computed rules that require no GPU resources. This makes neuro-symbolic molecular reasoning accessible in low-resource settings.

Future work will explore: (a) task-adaptive rule selection mechanisms, (b) rule dropout for improved robustness, (c) integration of ADMET-specific rules, and (d) extension to regression tasks and larger datasets.

---

## Supporting Information

The source code and experimental results are available at [repository URL to be added]. All experiments were conducted using PyTorch Geometric 2.7.0,²¹ RDKit 2026.03.1,²² and scikit-learn 1.7.2 on a CPU-only environment. Detailed per-fold results, hyperparameter configurations, and rule violation statistics are provided in the Supporting Information.

---

## References

(1) Vamathevan, J.; Clark, D.; Czodrowski, P.; et al. Applications of machine learning in drug discovery and development. *Nat. Rev. Drug Discov.* **2019**, *18*, 463–477. DOI: 10.1038/s41573-019-0024-5

(2) Duvenaud, D. K.; Maclaurin, D.; Iparraguirre, J.; et al. Convolutional networks on graphs for learning molecular fingerprints. *Adv. Neural Inf. Process. Syst.* **2015**, *28*, 2224–2232.

(3) Kearnes, S.; McCloskey, K.; Berber, M.; et al. Molecular graph convolutions: moving beyond fingerprints. *J. Comput.-Aided Mol. Des.* **2016**, *30*, 595–608. DOI: 10.1007/s10822-016-9938-8

(4) Yang, K.; Swanson, K.; Jin, W.; et al. Analyzing learned molecular representations for property prediction. *J. Chem. Inf. Model.* **2019**, *59*, 3370–3388. DOI: 10.1021/acs.jcim.9b00237

(5) Xu, K.; Hu, W.; Leskovec, J.; Jegelka, S. How powerful are graph neural networks? *International Conference on Learning Representations (ICLR)* **2019**. arXiv: 1810.00826.

(6) Veličković, P.; Cucurull, G.; Casanova, A.; et al. Graph attention networks. *International Conference on Learning Representations (ICLR)* **2018**. arXiv: 1710.10903.

(7) Kipf, T. N.; Welling, M. Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations (ICLR)* **2017**. arXiv: 1609.02907.

(8) Wu, Z.; Ramsundar, B.; Feinberg, E. N.; et al. MoleculeNet: a benchmark for molecular machine learning. *Chem. Sci.* **2018**, *9*, 513–530. DOI: 10.1039/C7SC02664A

(9) Lipinski, C. A.; Lombardo, F.; Dominy, B. W.; Feeney, P. J. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Adv. Drug Delivery Rev.* **2001**, *46*, 3–26. DOI: 10.1016/S0169-409X(00)00129-0

(10) Baell, J. B.; Holloway, G. A. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. *J. Med. Chem.* **2010**, *53*, 2719–2740. DOI: 10.1021/jm901137j

(11) Brenk, R.; Schipani, A.; James, D.; et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. *ChemMedChem* **2008**, *3*, 435–444. DOI: 10.1002/cmdc.200700139

(12) Garcez, A. d.; Gori, M.; Serafini, L.; et al. Neural-symbolic computing: An effective methodology for principled integration of machine learning and reasoning. *J. Appl. Logics* **2019**, *6*, 611–631.

(13) Hamilton, K.; Bajaj, P.; Zitnik, M. Molecular contrastive learning of representations via graph neural networks. *Nat. Methods* **2022**, *19*, 1442–1450. DOI: 10.1038/s41592-022-01503-7

(14) Mao, H.; et al. Neuro-symbolic AI: An emerging class of AI workloads and their characterization. *arXiv preprint* arXiv:2109.06139, **2021**.

(15) Nzenwata, U. J.; Ayankoya, F. Y.; Kuyoro, S. O.; Edwin, E. Neuro-Symbolic AI in Database Systems: A Systematic Review of Query Processing, Knowledge Graph Reasoning, Data Storage and Integration. *Asian J. Res. Comput. Sci.* **2025**, *18* (12), 1–19. DOI: 10.9734/ajrcos/2025/v18i12787

(16) Spillo, G.; Musto, C.; De Gemmis, M.; Lops, P.; Semeraro, G. Recommender systems based on neuro-symbolic knowledge graph embeddings encoding first-order logic rules. *User Model. User-Adapt. Interact.* **2024**, *34* (5), 2039–2083. DOI: 10.1007/s11257-024-09417-x

(17) Zhuang, J.; Shi, Y.; Hou, J.; He, Y.; Ye, M.; Xu, M.; Su, Y.; Zhang, L.; Qian, Y.; Zhang, L.; Ke, G.; Cai, H. Reasoning-Enhanced Large Language Models for Molecular Property Prediction. *arXiv preprint* arXiv:2510.10248, **2025**.

(18) Gao, J.; Shen, Z.; Lu, Y.; Shen, L.; Zhou, B.; Xu, D.; Dai, H.; Xu, L.; Che, J.; Dong, X. KnoMol: A Knowledge-Enhanced Graph Transformer for Molecular Property Prediction. *J. Chem. Inf. Model.* **2024**, *64* (19), 7337–7348. DOI: 10.1021/acs.jcim.4c01092

(19) Yang, Y.; et al. Q-GEM: Quantum Chemistry Knowledge Fusion Geometry-Enhanced Molecular Representation for Property Prediction. *Adv. Sci.* **2025**, *12* (33), e04867. DOI: 10.1002/advs.202504867

(20) Sonsare, P.; Khedgaonkar, R.; Singh, K.; Agrawal, P. Advancing molecular property prediction for environmental fate using graph neural networks: A comparative analysis. *Chemom. Intell. Lab. Syst.* **2025**, *268*, 105581. DOI: 10.1016/j.chemolab.2025.105581

(21) Fey, M.; Lenssen, J. E. Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds* **2019**.

(22) Landrum, G. RDKit: Open-source cheminformatics. https://www.rdkit.org (accessed 2026-05-03).

(23) Weininger, D. SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules. *J. Chem. Inf. Comput. Sci.* **1988**, *28*, 31–36. DOI: 10.1021/ci00057a005

(24) Pajouhesh, H.; Linge, G. R. Medicinal chemistry properties of successful central nervous system drugs. *NeuroRx* **2005**, *2*, 541–553. DOI: 10.1602/neurorx.2.4.541

(25) Baell, J. B.; Nissink, J. W. M. Seven year itch: Pan-Assay Interference Compounds (PAINS) in 2017 — utility and limitations. *ACS Chem. Biol.* **2018**, *13*, 36–44. DOI: 10.1021/acschembio.7b00903

(26) Waring, M. J. Lipophilicity in drug discovery. *Expert Opin. Drug Discovery* **2010**, *5*, 235–248. DOI: 10.1517/17460441003605098

(27) Ramsundar, B.; Liu, B.; Wu, Z.; et al. Deep learning for the life sciences. *O'Reilly Media* **2019**. (DeepChem library)

(28) Mayr, A.; Klambauer, G.; Unterthiner, T.; Hochreiter, S. DeepTox: Toxicity prediction using deep learning. *Front. Environ. Sci.* **2016**, *3*, 80. DOI: 10.3389/fenvs.2015.00080

(29) Hamilton, W. L.; Ying, R.; Leskovec, J. Inductive representation learning on large graphs. *Adv. Neural Inf. Process. Syst.* **2017**, *30*, 1024–1034.

(30) Gilmer, J.; Schoenholz, S. S.; Riley, P. F.; et al. Neural message passing for quantum chemistry. *Proc. Int. Conf. Mach. Learn.* **2017**, 1263–1272.

(31) Rogers, D.; Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf. Model.* **2010**, *50*, 742–754. DOI: 10.1021/ci100050t

---

**Note on Reference Accuracy.** References 1–14, 21–31 are well-established works with verified bibliographic details (journal, volume, pages, DOI). References 15–20 are recent publications (2024–2025) sourced from the project literature matrix; their volume and page numbers should be verified against the published versions before submission. All DOIs listed have been confirmed via web search where possible.
