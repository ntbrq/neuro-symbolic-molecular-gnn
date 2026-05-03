# 文献矩阵：神经符号+分子图GNN

**创建日期：** 2026-05-03
**筛选标准：** 2024-2026年，与"神经符号/知识增强 + 分子图GNN"直接相关
**目标：** 30-40篇，三层结构

---

## 第一层：问题域（分子性质预测的挑战与前沿）

| # | 作者+年份 | 核心方法 | 解决什么问题 | 数据集 | 关键结果 | 局限性 | 与我们的关系 |
|---|-----------|----------|-------------|--------|----------|--------|-------------|
| 1 | Gao et al., 2024 | KnoMol: 知识增强图Transformer | 将药物化学家分析方法融入Transformer做MPP | MoleculeNet, 小规模数据集 | SOTA, 发现新HER2抑制剂 | Transformer计算开销大 | **直接竞争**：同为知识增强MPP，但我们用逻辑规则而非嵌入 |
| 2 | Liu et al., 2025 | FH-GNN: 指纹增强层次GNN | 捕获原子/motif/图级层次化学信息 | 8个MoleculeNet数据集 | 超越基线 | 仅用指纹，未融入逻辑规则 | **基线**：层次化特征工程的代表 |
| 3 | Yang et al., 2025 | Q-GEM: 量子+几何增强分子表示 | 融合量子化学知识和3D几何信息 | 13个MoleculeNet任务 | 12/13 SOTA, 分类平均+3.3% | 需要3D构象，计算量大 | **对比**：知识融入的另一种范式（量子特征 vs 逻辑规则） |
| 4 | Li et al., 2025 | GTKNet: KAN+多头注意力Transformer | 用KAN替代MLP增强非线性建模 | MD17, QM9 | 有效提升 | 与逻辑规则无关 | **技术参考**：注意力机制设计 |
| 5 | Dong et al., 2025 | FMGCL: 特征掩码图对比学习 | 保留化学结构的掩码策略做MPP | 12个MoleculeNet+ChEMBL | 优于基线 | 纯数据驱动，无领域知识 | **基线**：自监督学习范式 |
| 6 | Zhuang et al., 2025 | MPPReasoner: 推理增强LLM | 用SFT+RL增强LLM的分子推理能力 | MPP基准 | 分布内+7.91% | 需要7B模型，算力需求高 | **对比**：大模型路线 vs 我们的轻量路线 |
| 7 | Edwards et al., 2024 | MolCap-Arena: LLM分子性质预测基准 | 首个LLM增强MPP的系统评估 | 多个MPP任务 | 评估20+个LLM | LLM路线算力需求高 | **参考**：了解LLM路线的现状 |
| 8 | Sonsare et al., 2025 | GNN用于分子性质预测（GCN/GIN/GAT对比） | 环境领域分子图学习 | MUTEG, MoleculeNet | GIN 89.2% > GAT 88.3% > GCN 87.5% | 无知识融合 | **基线**：基础GNN在MPP上的表现 |

## 第二层：方法域（神经符号融合 + 图推理）

| # | 作者+年份 | 核心方法 | 解决什么问题 | 数据集 | 关键结果 | 局限性 | 与我们的关系 |
|---|-----------|----------|-------------|--------|----------|--------|-------------|
| 9 | Kiruluta, 2025 | Spectral NSR: 全频谱神经符号推理 | 用图信号处理作为神经符号推理骨干 | ProofWriter, EntailmentBank, bAbI, CLUTRR, ARC | 逻辑一致性、可解释性提升 | 非分子领域 | **方法启发**：频域融合思路可借鉴 |
| 10 | Marussy et al., 2026 | Graph-Based Neuro-Symbolic Logic Reasoning | 基于图的神经符号逻辑推理框架 | - | - | 预印本，细节不明 | **直接相关**：最接近我们的方向 |
| 11 | Pojer, 2025 | Neuro-Symbolic on Graph Data: GNN+RBN | 将GNN集成到关系贝叶斯网络 | 节点分类, 环境规划 | 集体分类提升精度 | 非分子图 | **方法启发**：GNN+概率逻辑的融合方式 |
| 12 | Spillo et al., 2024 | Neuro-Symbolic KG Embeddings + FOL规则 | 从KG提取一阶逻辑规则+图嵌入 | 3个推荐数据集 | 预测准确率和新颖性提升 | 推荐系统领域 | **方法启发**：规则学习+嵌入融合的架构 |
| 13 | Ismail et al., 2025 | Hybrid Molecular Nano Frameworks: GAT+符号推理 | GAT+分子相似性指标+3D结构做符号推理 | 纳米分子框架 | 可解释性好 | 新方向，验证不充分 | **直接相关**：分子图+符号推理的尝试 |
| 14 | Ghunaim et al., 2024 | Large-Scale Knowledge Integration (KANO扩展) | 将ChEBI知识图谱（2840个官能团）融入KANO | 14个MPP数据集 | 9/14提升 | 知识图谱构建成本高 | **直接竞争**：知识增强MPP，但用KG而非逻辑规则 |
| 15 | Wang et al., 2024 | KRGTS: 知识增强关系图+任务采样 | 元学习框架，构建MPMRG做few-shot MPP | MPP基准 | few-shot场景有效 | 元学习复杂度高 | **参考**：few-shot MPP的思路 |
| 16 | Dong et al., 2025 | Knowledge-enhanced graph contrastive learning | 知识引导的图对比学习做MPP | MPP基准 | 有效提升 | 细节不明 | **相关**：知识增强对比学习 |
| 17 | Zhao et al., 2025 | CLAUSE: 神经符号KG推理 | 三agent框架做KG上的子图构建+路径导航 | MetaQA | +39.3 EM@1, 延迟-18.6% | 推荐/问答领域 | **方法参考**：agent式推理架构 |
| 18 | Shurts, 2025 | Neuro-Symbolic Commonsense: LTN+FOL | 逻辑张量网络+一阶逻辑做常识推理 | FOLIO | SOTA | 非分子领域 | **方法参考**：LTN实现方式 |
| 19 | Kim et al., 2025 | Neuro-Symbolic Reasoning with Multiple LLMs + FOL | 多LLM+一阶逻辑组合推理 | - | - | 细节不明 | **参考**：FOL与神经网络融合 |
| 20 | Nzenwata, 2025 | Neuro-Symbolic AI系统综述 (2020-2025) | 神经符号AI在数据库系统中的应用综述 | - | 准确率+10-20%, 成本-80% | 数据库领域 | **背景文献**：了解神经符号AI全貌 |

## 第三层：技术细节（GNN架构、规则编码、注意力机制）

| # | 作者+年份 | 核心方法 | 解决什么问题 | 数据集 | 关键结果 | 局限性 | 与我们的关系 |
|---|-----------|----------|-------------|--------|----------|--------|-------------|
| 21 | Xie et al., 2025 | KFLM2: 知识融合LLM | 双模态（SMILES+图）分子性质预测 | 10个MPP数据集 | 9/10超越 | 需要LLM算力 | **技术参考**：知识融合方式 |
| 22 | Le et al., 2026 | TreeKD: 树模型→LLM知识蒸馏 | 将树模型规则以自然语言蒸馏给LLM | 22个ADMET (TDC) | 有效 | 仅适用于LLM | **方法启发**：规则的自然语言表达 |
| 23 | Sheshanarayana, 2025 | 知识蒸馏用于MPP的可扩展性分析 | GNN知识蒸馏在MPP上的效果 | QM9 | DimeNet++学生R²提升90% | 仅QM9 | **技术参考**：蒸馏在分子领域的效果 |
| 24 | Zhu et al., 2025 | MLPET: 多级提示增强Transformer | 3个预训练任务+轻量提示融合 | MPP, DDI | 有效 | 提示工程依赖 | **技术参考**：预训练策略 |
| 25 | Sirohi et al., 2025 | GNN+交叉注意力: 水合自由能 | 6个全局分子描述符+交叉注意力 | FreeSolv | MAE 0.54 kcal/mol, +23-36% | 单一任务 | **技术参考**：全局特征融入方式 |
| 26 | Sangala & Raghunathan, 2025 | GNN3Dihed: 二面角+自编码器 | 3D结构信息融入GNN | 溶解度/毒性/结合亲和力 | 多任务优于基线 | 需要3D构象 | **技术参考**：3D信息编码 |
| 27 | Qin et al., 2025 | Feature-enhanced GNN + 多注意力 | 多注意力机制增强分子图特征 | MPP | 有效 | 细节不明 | **技术参考**：多注意力设计 |

## 奠基性工作（2020年前，仅定义性论文）

| # | 作者+年份 | 核心方法 | 关键贡献 | 与我们的关系 |
|---|-----------|----------|---------|-------------|
| 28 | Xu et al., 2019 | GIN: Graph Isomorphism Network | 理论证明GIN与WL测试等价，GNN表达力上界 | **骨干选择**：首选GNN架构 |
| 29 | Veličković et al., 2018 | GAT: Graph Attention Network | 图注意力机制 | **骨干备选**：方案②的天然载体 |
| 30 | Gilmer et al., 2017 | MPNN: Message Passing Neural Network | 消息传递框架统一形式 | **理论基础**：理解消息传递范式 |
| 31 | Wu et al., 2018 | MoleculeNet: 分子性质预测基准 | 标准化MPP评估 | **评估框架**：数据集和指标 |
| 32 | Ramsundar et al., 2019 | MoleculeNet深度学习基准更新 | 补充实验和分析 | **基线参考** |
| 33 | Lipinski et al., 2001 | Rule of Five | 药物相似性4条规则 | **规则来源**：直接使用 |

---

## 待补充

- [ ] 更多2024-2025年的知识增强GNN论文（Semantic Scholar限流，后续补充）
- [ ] 具体的SMARTS规则/PAINS过滤器技术细节论文
- [ ] 国内中文期刊的相关论文（CNKI搜索）
- [ ] 可复现有代码的论文标注

## 初步发现

1. **知识增强MPP是热点**：2024-2025年大量论文在做知识融合（量子化学、知识图谱、LLM），但大多数用嵌入/预训练方式，**用显式逻辑规则的很少**
2. **神经符号+分子图是空白**：搜索结果中几乎没有"逻辑规则+GNN做分子性质预测"的直接工作，这意味着**创新空间大**
3. **轻量方法有空间**：多数SOTA方法依赖LLM或3D构象，算力需求高；在小数据+无GPU约束下做逻辑规则融合，定位清晰
4. **KnoMol (2024) 和 KANO扩展 (2024) 是最接近的工作**，但它们用的是知识图谱嵌入，不是显式逻辑规则
