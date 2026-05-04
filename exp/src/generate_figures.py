"""生成论文图表：架构图 + 实验数据可视化"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# Nature风格配色
COLORS = {
    'light_blue': '#8FB4DC',
    'light_yellow': '#FFDD8E',
    'cyan_green': '#70CDBE',
    'light_purple': '#AC99D2',
    'sky_blue': '#7AC3DF',
    'orange': '#F5AA61',
    'coral': '#EB7E60',
}

PALETTE = ['#8FB4DC', '#FFDD8E', '#70CDBE', '#AC99D2', '#7AC3DF', '#F5AA61', '#EB7E60']

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
})

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)


def fig1_architecture():
    """Figure 1: RuleGuidedGIN架构图"""
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis('off')

    # === Molecule Graph ===
    box = FancyBboxPatch((0.2, 1.8), 1.6, 2.2, boxstyle="round,pad=0.1",
                         facecolor=PALETTE[0], edgecolor='#4A7FB5', linewidth=1.2)
    ax.add_patch(box)
    # Draw simple graph nodes
    node_positions = [(0.6, 3.5), (1.0, 3.0), (1.4, 3.5), (0.8, 2.5), (1.3, 2.5)]
    for nx, ny in node_positions:
        ax.plot(nx, ny, 'o', color='white', markersize=6, markeredgecolor='#4A7FB5', markeredgewidth=0.8)
    # edges
    edges = [(0,1),(1,2),(1,3),(3,4),(0,3)]
    for i, j in edges:
        ax.plot([node_positions[i][0], node_positions[j][0]],
                [node_positions[i][1], node_positions[j][1]], '-', color='#4A7FB5', linewidth=0.8)
    ax.text(1.0, 2.0, 'Molecule\nGraph', ha='center', va='top', fontsize=7, fontweight='bold', color='#2C5F8A')
    ax.text(1.0, 4.15, r'$\mathbf{x}_i \in \mathbb{R}^9$', ha='center', va='bottom', fontsize=7, color='#2C5F8A')

    # Arrow 1
    ax.annotate('', xy=(2.1, 2.9), xytext=(1.85, 2.9),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))

    # === SMILES -> Rules ===
    box2 = FancyBboxPatch((2.2, 1.8), 1.4, 2.2, boxstyle="round,pad=0.1",
                          facecolor=PALETTE[1], edgecolor='#C8A040', linewidth=1.2)
    ax.add_patch(box2)
    ax.text(2.9, 3.55, 'SMILES', ha='center', va='top', fontsize=6.5, style='italic', color='#8B7030')
    rule_labels = ['MW', 'LogP', 'HBD', 'HBA', 'Pass', 'PAINS', 'Val.', 'Brenk']
    for i, label in enumerate(rule_labels):
        y = 3.3 - i * 0.18
        ax.text(2.9, y, label, ha='center', va='center', fontsize=5, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#C8A040', linewidth=0.4))
    ax.text(2.9, 2.0, 'Rules', ha='center', va='top', fontsize=7, fontweight='bold', color='#8B7030')
    ax.text(2.9, 4.15, r'$\mathbf{r} \in \{0,1\}^8$', ha='center', va='bottom', fontsize=7, color='#8B7030')

    # Arrow 2
    ax.annotate('', xy=(3.9, 2.9), xytext=(3.65, 2.9),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))

    # === Rule Encoder ===
    box3 = FancyBboxPatch((4.0, 1.8), 1.3, 2.2, boxstyle="round,pad=0.1",
                          facecolor=PALETTE[2], edgecolor='#3D9E8E', linewidth=1.2)
    ax.add_patch(box3)
    # MLP layers
    for i, (label, y) in enumerate([('Linear', 3.3), ('ReLU', 3.0), ('Linear', 2.7), ('ReLU', 2.4)]):
        ax.text(4.65, y, label, ha='center', va='center', fontsize=5.5, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='#3D9E8E', linewidth=0.4))
    ax.text(4.65, 2.0, 'Rule\nEncoder', ha='center', va='top', fontsize=7, fontweight='bold', color='#2D7E6E')
    ax.text(4.65, 4.15, r'$\mathbf{e}_r \in \mathbb{R}^{64}$', ha='center', va='bottom', fontsize=7, color='#2D7E6E')

    # Arrow 3 - Concatenation
    ax.annotate('', xy=(5.6, 2.9), xytext=(5.35, 2.9),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))

    # === Concat ===
    box4 = FancyBboxPatch((5.7, 2.2), 0.9, 1.4, boxstyle="round,pad=0.1",
                          facecolor=PALETTE[3], edgecolor='#7E6DB5', linewidth=1.2)
    ax.add_patch(box4)
    ax.text(6.15, 3.15, 'Concat', ha='center', va='center', fontsize=7, fontweight='bold', color='#5E4D95')
    ax.text(6.15, 2.65, r'$[\mathbf{x}_i \| \mathbf{e}_r]$', ha='center', va='center', fontsize=7, color='#5E4D95')

    # Arrow 4
    ax.annotate('', xy=(6.9, 2.9), xytext=(6.65, 2.9),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))

    # === GIN Layers ===
    box5 = FancyBboxPatch((7.0, 1.5), 1.6, 2.8, boxstyle="round,pad=0.1",
                          facecolor=PALETTE[4], edgecolor='#4A9EC5', linewidth=1.2)
    ax.add_patch(box5)
    gin_labels = ['GIN Layer 1', 'GIN Layer 2', 'GIN Layer 3']
    for i, label in enumerate(gin_labels):
        y = 3.5 - i * 0.7
        ax.text(7.8, y, label, ha='center', va='center', fontsize=6, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#4A9EC5', linewidth=0.5))
    ax.text(7.8, 1.7, 'Message\nPassing', ha='center', va='top', fontsize=7, fontweight='bold', color='#2C7EA5')

    # Arrow 5
    ax.annotate('', xy=(8.9, 2.9), xytext=(8.65, 2.9),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))

    # === Readout + Classifier ===
    box6 = FancyBboxPatch((9.0, 2.0), 0.8, 1.8, boxstyle="round,pad=0.1",
                          facecolor=PALETTE[5], edgecolor='#D08030', linewidth=1.2)
    ax.add_patch(box6)
    ax.text(9.4, 3.3, 'Sum\nPool', ha='center', va='center', fontsize=6, fontweight='bold', color='#A06020')
    ax.text(9.4, 2.5, 'Linear', ha='center', va='center', fontsize=6, fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='#D08030', linewidth=0.4))
    ax.text(9.4, 4.0, r'$\hat{y}$', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#A06020')

    # Panel labels
    panels = [('A', 0.2, 4.25), ('B', 2.2, 4.25), ('C', 4.0, 4.25),
              ('D', 5.7, 4.25), ('E', 7.0, 4.25), ('F', 9.0, 4.25)]
    for label, x, y in panels:
        ax.text(x + 0.05, y, label, fontsize=9, fontweight='bold', color='#333',
                bbox=dict(boxstyle='circle,pad=0.15', facecolor='white', edgecolor='#999', linewidth=0.6))

    plt.savefig(f'{OUT_DIR}/fig1_architecture.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig1_architecture.pdf', bbox_inches='tight', facecolor='white')
    plt.close()
    print("  -> fig1_architecture.png/pdf")


def fig2_baseline_comparison():
    """Figure 2: 基线GNN对比"""
    fig, ax = plt.subplots(figsize=(4.5, 3))

    datasets = ['BBBP', 'Tox21', 'SIDER']
    gcn = [0.7831, 0.7331, 0.5704]
    gin = [0.7905, 0.7344, 0.5815]
    gat = [0.7779, 0.7328, 0.5658]
    gcn_std = [0.0276, 0.0158, 0.0229]
    gin_std = [0.0202, 0.0126, 0.0271]
    gat_std = [0.0235, 0.0141, 0.0239]

    x = np.arange(len(datasets))
    w = 0.22

    bars1 = ax.bar(x - w, gcn, w, label='GCN', color=PALETTE[0], edgecolor='white', linewidth=0.5,
                   yerr=gcn_std, capsize=3, error_kw={'linewidth': 0.8, 'color': '#666'})
    bars2 = ax.bar(x, gin, w, label='GIN', color=PALETTE[2], edgecolor='white', linewidth=0.5,
                   yerr=gin_std, capsize=3, error_kw={'linewidth': 0.8, 'color': '#666'})
    bars3 = ax.bar(x + w, gat, w, label='GAT', color=PALETTE[3], edgecolor='white', linewidth=0.5,
                   yerr=gat_std, capsize=3, error_kw={'linewidth': 0.8, 'color': '#666'})

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel('ROC-AUC')
    ax.set_ylim(0.5, 0.85)
    ax.legend(loc='upper right', frameon=False)
    ax.set_title('Baseline GNN Performance', fontweight='bold', pad=8)

    # Add value labels
    for bars, vals in [(bars1, gcn), (bars2, gin), (bars3, gat)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=6, color='#444')

    plt.savefig(f'{OUT_DIR}/fig2_baseline.png', dpi=300, facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig2_baseline.pdf', facecolor='white')
    plt.close()
    print("  -> fig2_baseline.png/pdf")


def fig3_scheme_comparison():
    """Figure 3: 方案I vs 方案II对比"""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

    # Panel A: Absolute performance
    ax = axes[0]
    datasets = ['BBBP', 'Tox21', 'SIDER']
    gin_base = [0.7905, 0.7344, 0.5815]
    scheme1 = [0.8104, 0.7130, 0.5522]
    scheme2 = [0.8120, 0.7457, 0.6003]

    x = np.arange(len(datasets))
    w = 0.22
    ax.bar(x - w, gin_base, w, label='GIN Baseline', color=PALETTE[0], edgecolor='white', linewidth=0.5)
    ax.bar(x, scheme1, w, label='Scheme I', color=PALETTE[5], edgecolor='white', linewidth=0.5)
    ax.bar(x + w, scheme2, w, label='Scheme II', color=PALETTE[2], edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel('ROC-AUC')
    ax.set_ylim(0.5, 0.87)
    ax.legend(loc='upper right', frameon=False, fontsize=7)
    ax.set_title('(a) Absolute Performance', fontweight='bold', fontsize=9, pad=6)

    # Panel B: Improvement over baseline
    ax2 = axes[1]
    delta_s1 = [1.16, -2.08, -2.52]
    delta_s2 = [2.15, 1.13, 1.88]
    colors_s1 = [PALETTE[2] if v > 0 else PALETTE[6] for v in delta_s1]
    colors_s2 = [PALETTE[2] if v > 0 else PALETTE[6] for v in delta_s2]

    x = np.arange(len(datasets))
    w = 0.3
    bars1 = ax2.bar(x - w/2, delta_s1, w, label='Scheme I', color=PALETTE[5], edgecolor='white', linewidth=0.5)
    bars2 = ax2.bar(x + w/2, delta_s2, w, label='Scheme II', color=PALETTE[2], edgecolor='white', linewidth=0.5)

    ax2.axhline(y=0, color='#333', linewidth=0.8, linestyle='-')
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylabel('$\Delta$ ROC-AUC (pp)')
    ax2.set_ylim(-3.5, 3.5)
    ax2.legend(loc='upper left', frameon=False, fontsize=7)
    ax2.set_title('(b) Improvement over GIN Baseline', fontweight='bold', fontsize=9, pad=6)

    # Value labels
    for bar, val in zip(bars1, delta_s1):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.15 if val > 0 else -0.35),
                 f'{val:+.2f}', ha='center', va='bottom' if val > 0 else 'top', fontsize=6.5, color='#444')
    for bar, val in zip(bars2, delta_s2):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                 f'{val:+.2f}', ha='center', va='bottom', fontsize=6.5, color='#444')

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig3_scheme_comparison.png', dpi=300, facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig3_scheme_comparison.pdf', facecolor='white')
    plt.close()
    print("  -> fig3_scheme_comparison.png/pdf")


def fig4_ablation_heatmap():
    """Figure 4: 消融热力图"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))

    # Panel A: Scheme I ablation (BBBP)
    ax = axes[0]
    rules_s1 = ['MW', 'LogP', 'HBD', 'HBA', 'Pass', 'PAINS', 'Valence', 'Brenk']
    delta_s1 = [-3.69, -3.98, -4.36, -4.15, -4.08, -3.85, -2.08, -2.29]

    colors = [PALETTE[6] if v < -3 else PALETTE[5] if v < -2.5 else PALETTE[1] for v in delta_s1]
    bars = ax.barh(range(len(rules_s1)), delta_s1, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(rules_s1)))
    ax.set_yticklabels(rules_s1, fontsize=7)
    ax.set_xlabel('$\Delta$ AUC (pp)')
    ax.axvline(x=0, color='#333', linewidth=0.6)
    ax.set_title('(a) Scheme I Ablation (BBBP)', fontweight='bold', fontsize=9, pad=6)
    ax.invert_yaxis()

    for bar, val in zip(bars, delta_s1):
        ax.text(val - 0.15, bar.get_y() + bar.get_height()/2, f'{val:.2f}',
                ha='right', va='center', fontsize=6.5, color='#444')

    # Panel B: Scheme II ablation heatmap
    ax2 = axes[1]
    rules_s2 = ['HBD', 'Pass']
    datasets_s2 = ['BBBP', 'Tox21', 'SIDER']
    data_s2 = np.array([
        [-1.37, +1.10, np.nan],  # HBD
        [-1.61, +0.69, np.nan],  # Pass
    ])
    # Add Tox21 additional rules
    rules_s2_full = ['lipinski_mw', 'lipinski_logp', 'lipinski_hbd', 'lipinski_hba',
                     'lipinski_pass', 'pains', 'valence', 'brenk']
    data_tox21 = np.array([
        [np.nan, +0.82, np.nan],
        [np.nan, +0.51, -1.56],
        [-1.37, +1.10, np.nan],
        [np.nan, +0.58, np.nan],
        [-1.61, +0.69, np.nan],
        [np.nan, +1.45, np.nan],
        [np.nan, +0.96, np.nan],
        [np.nan, -0.13, np.nan],
    ])

    # Use a simpler visualization
    ax2.barh(range(len(rules_s2_full)), data_tox21[:, 1], color=PALETTE[2], edgecolor='white',
             linewidth=0.5, label='Tox21')
    # Add BBBP markers
    for i, val in enumerate(data_tox21[:, 0]):
        if not np.isnan(val):
            ax2.plot(val, i, 'D', color=PALETTE[6], markersize=6, label='BBBP' if i == 0 else '')
    for i, val in enumerate(data_tox21[:, 2]):
        if not np.isnan(val):
            ax2.plot(val, i, 's', color=PALETTE[3], markersize=6, label='SIDER' if i == 0 else '')

    ax2.set_yticks(range(len(rules_s2_full)))
    ax2.set_yticklabels(rules_s2_full, fontsize=6.5)
    ax2.set_xlabel('$\Delta$ AUC (pp) when rule removed')
    ax2.axvline(x=0, color='#333', linewidth=0.6)
    ax2.set_title('(b) Scheme II Ablation (per rule)', fontweight='bold', fontsize=9, pad=6)
    ax2.invert_yaxis()
    ax2.legend(loc='lower right', frameon=False, fontsize=6.5)

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig4_ablation.png', dpi=300, facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig4_ablation.pdf', facecolor='white')
    plt.close()
    print("  -> fig4_ablation.png/pdf")


def fig5_arch_comparison():
    """Figure 5: GIN vs GAT 规则融合对比"""
    fig, ax = plt.subplots(figsize=(4.5, 3))

    datasets = ['BBBP', 'Tox21', 'SIDER']
    gin_delta = [2.15, 1.13, 1.88]
    gat_delta = [3.19, 2.25, -1.21]

    x = np.arange(len(datasets))
    w = 0.3

    bars1 = ax.bar(x - w/2, gin_delta, w, label='RuleGuidedGIN', color=PALETTE[2],
                   edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + w/2, gat_delta, w, label='RuleGuidedGAT', color=PALETTE[4],
                   edgecolor='white', linewidth=0.5)

    ax.axhline(y=0, color='#333', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel('$\Delta$ ROC-AUC vs Baseline (pp)')
    ax.set_ylim(-2, 4.5)
    ax.legend(loc='upper left', frameon=False)
    ax.set_title('Rule-Guided Architecture Comparison', fontweight='bold', pad=8)

    for bar, val in zip(bars1, gin_delta):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.12,
                f'{val:+.2f}', ha='center', va='bottom', fontsize=7, color='#444')
    for bar, val in zip(bars2, gat_delta):
        ypos = bar.get_height() + 0.12 if val > 0 else bar.get_height() - 0.25
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f'{val:+.2f}', ha='center', va='bottom' if val > 0 else 'top', fontsize=7, color='#444')

    plt.savefig(f'{OUT_DIR}/fig5_arch_comparison.png', dpi=300, facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig5_arch_comparison.pdf', facecolor='white')
    plt.close()
    print("  -> fig5_arch_comparison.png/pdf")


def fig6_penalty_sweep():
    """Figure 6: Penalty weight敏感性"""
    fig, ax = plt.subplots(figsize=(4, 3))

    lambdas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]
    aucs = [0.7905, 0.8240, 0.8392, 0.8267, 0.8219, 0.8437]
    stds = [0.0202, 0.0322, 0.0335, 0.0214, 0.0124, 0.0291]

    ax.errorbar(lambdas, aucs, yerr=stds, fmt='o-', color=PALETTE[4], markersize=6,
                markerfacecolor=PALETTE[2], markeredgecolor=PALETTE[4], markeredgewidth=1.2,
                linewidth=1.5, capsize=4, capthick=1, elinewidth=1)
    ax.axhline(y=0.7905, color='#999', linewidth=0.8, linestyle='--', label='GIN Baseline')
    ax.set_xlabel('Penalty Weight ($\\lambda$)')
    ax.set_ylabel('ROC-AUC')
    ax.set_ylim(0.77, 0.88)
    ax.legend(loc='lower right', frameon=False, fontsize=7)
    ax.set_title('Scheme I: Penalty Weight Sensitivity (BBBP)', fontweight='bold', fontsize=9, pad=8)

    # Highlight best
    best_idx = np.argmax(aucs)
    ax.plot(lambdas[best_idx], aucs[best_idx], '*', color=PALETTE[6], markersize=12,
            markeredgecolor='#C05030', markeredgewidth=0.8, zorder=5)
    ax.annotate(f'Best: {aucs[best_idx]:.4f}', xy=(lambdas[best_idx], aucs[best_idx]),
                xytext=(lambdas[best_idx] - 0.15, aucs[best_idx] + 0.012),
                fontsize=7, color=PALETTE[6], fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=PALETTE[6], lw=0.8))

    plt.savefig(f'{OUT_DIR}/fig6_penalty_sweep.png', dpi=300, facecolor='white')
    plt.savefig(f'{OUT_DIR}/fig6_penalty_sweep.pdf', facecolor='white')
    plt.close()
    print("  -> fig6_penalty_sweep.png/pdf")


if __name__ == '__main__':
    print("Generating figures...")
    fig1_architecture()
    fig2_baseline_comparison()
    fig3_scheme_comparison()
    fig4_ablation_heatmap()
    fig5_arch_comparison()
    fig6_penalty_sweep()
    print("All figures saved to", OUT_DIR)
