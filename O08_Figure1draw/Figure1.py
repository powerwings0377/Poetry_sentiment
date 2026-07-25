import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体（使用系统默认，不修改全局）
plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(10, 14))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')

# 颜色定义
c_input = '#E8F4F8'
c_preprocess = '#FFF4E6'
c_phase1 = '#E6F3E6'
c_phase2 = '#F0E6F3'
c_aggregate = '#E6E6FA'
c_output = '#FFE6E6'

# 辅助函数：画带阴影的模块
def draw_box(ax, x, y, w, h, text, color, fontsize=9, text_color='black', bold=False):
    weight = 'bold' if bold else 'normal'
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.15",
                         facecolor=color, edgecolor='black', linewidth=1.2, zorder=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, weight=weight, zorder=3)

# 辅助函数：画箭头
def draw_arrow(ax, x1, y1, x2, y2, color='black', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw),
                zorder=1)

# 辅助函数：画带标签的数据流
def draw_labeled_arrow(ax, x1, y1, x2, y2, label, color='black', lw=1.0, fontsize=7):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw),
                zorder=1)
    mx, my = (x1+x2)/2, (y1+y2)/2
    ax.text(mx, my, label, ha='center', va='center', fontsize=fontsize,
            color='darkgreen', style='italic', zorder=4,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.9))

# ==================== 绘制模块 ====================

# 1. 输入层
draw_box(ax, 3.0, 12.8, 4.0, 0.8,
         'Complete Tang Poetry Corpus\n42,452 poems', c_input, fontsize=10, bold=True)

# 2. 预处理
draw_box(ax, 3.0, 11.5, 4.0, 0.9,
         'Preprocessing\nCleaning | Standardization | Couplet Segmentation (联级)',
         c_preprocess, fontsize=9)

# 3. Phase I: Imagery Mining (分左右两子模块)
# 3a. BPE
draw_box(ax, 1.5, 9.8, 3.0, 1.0,
         'Couplet-Level BPE\nCandidate Generation\nfreq ≥ 100 → 1,021 bigrams',
         c_phase1, fontsize=9)

# 3b. ISI Filter
draw_box(ax, 5.5, 9.8, 3.0, 1.0,
         'ISI Semantic Filtering\nΘ ≥ 0.00 (Precision=Recall)\n→ 756 Core Imageries',
         c_phase1, fontsize=9)

# 4. Phase II: Two-Layer Sentiment Analysis (大框)
# 画一个背景框
phase2_bg = FancyBboxPatch((0.8, 5.5), 8.4, 3.8,
                           boxstyle="round,pad=0.05,rounding_size=0.2",
                           facecolor='#FAFAFA', edgecolor='gray',
                           linewidth=1.5, linestyle='--', zorder=0)
ax.add_patch(phase2_bg)
ax.text(5.0, 9.0, 'Two-Layer Sentiment Analysis', ha='center', va='center',
        fontsize=11, weight='bold', color='darkslategray')

# 4a. 种子字符
draw_box(ax, 0.5, 7.8, 2.0, 0.8,
         'Seed Character Sets\n50 Positive | 50 Negative\nValence = ±1.0',
         c_phase2, fontsize=8)

# 4b. 字符级 EAI
draw_box(ax, 3.0, 7.8, 3.0, 0.8,
         'Layer 1: Character-Level\nEAI Calculation\nNPMI(char, seed) → [-1, 1]',
         c_phase2, fontsize=9)

# 4c. 双字词级 EAI + 组合
draw_box(ax, 6.5, 7.8, 3.0, 0.8,
         'Layer 2: Bigram-Level\nEAI + Composition\nbase + v₁ + v₂',
         c_phase2, fontsize=9)

# 5. 聚合层
draw_box(ax, 3.0, 6.0, 4.0, 0.9,
         'Poem-Level Aggregation\nΣ(bigram emotions) + Σ(character emotions)\nNormalized by couplet count',
         c_aggregate, fontsize=9, bold=True)

# 6. 输出/应用
draw_box(ax, 1.0, 4.0, 2.5, 1.2,
         'Application 1\nPoet Style\nComparison\n(Li Bai / Du Fu / Bai Juyi)',
         c_output, fontsize=8)

draw_box(ax, 3.75, 4.0, 2.5, 1.2,
         'Application 2\nTemporal Analysis\nEarly → High → Mid → Late Tang',
         c_output, fontsize=8)

draw_box(ax, 6.5, 4.0, 2.5, 1.2,
         'Application 3\nImagery Tracking\nEmotional Trajectories\n(e.g., 断肠, 明月)',
         c_output, fontsize=8)

# ==================== 绘制箭头（数据流） ====================

# 输入 → 预处理
draw_arrow(ax, 5.0, 12.8, 5.0, 12.4)

# 预处理 → BPE
draw_labeled_arrow(ax, 4.0, 11.5, 3.0, 10.8, 'character\nstream', fontsize=7)

# 预处理 → ISI (间接，先经过BPE)
draw_arrow(ax, 6.0, 11.5, 7.0, 10.8)

# BPE → ISI
draw_labeled_arrow(ax, 4.5, 10.3, 5.5, 10.3, '1,021 candidates', fontsize=8)

# ISI → 双字词级情感分析 (核心意象库)
draw_labeled_arrow(ax, 7.0, 9.8, 8.0, 8.6, 'Imagery\nVocabulary', fontsize=8)

# 种子 → 字符级
draw_arrow(ax, 1.5, 7.8, 3.0, 7.8)

# 字符级 → 双字词级 (v1, v2 输入)
draw_labeled_arrow(ax, 6.0, 8.2, 6.5, 8.2, 'v₁, v₂', fontsize=8)

# 字符级 → 聚合
draw_arrow(ax, 4.5, 7.4, 4.5, 6.9)

# 双字词级 → 聚合
draw_arrow(ax, 8.0, 7.4, 6.5, 6.9)

# 聚合 → 三个应用
draw_arrow(ax, 4.0, 6.0, 2.25, 5.2)
draw_arrow(ax, 5.0, 6.0, 5.0, 5.2)
draw_arrow(ax, 6.0, 6.0, 7.75, 5.2)

# ==================== 标注关键约束与反馈流 ====================

# 画一个"Meter-Aware"约束标注
ax.text(0.5, 10.3, 'Meter-aware\nconstraint:\n5/7-char\nboundary',
        fontsize=7, ha='center', va='center', color='darkblue',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#E6F2FF', edgecolor='darkblue', lw=0.8))
ax.annotate('', xy=(1.5, 10.3), xytext=(1.0, 10.3),
            arrowprops=dict(arrowstyle='->', color='darkblue', lw=0.8))

# 画一个反馈/依赖：字符级情感值也直接参与聚合
ax.annotate('', xy=(3.0, 6.9), xytext=(2.0, 7.4),
            arrowprops=dict(arrowstyle='->', color='gray', lw=0.8, linestyle='dashed'))
ax.text(2.0, 7.1, 'direct\ninput', fontsize=6, color='gray', ha='center')

# 画一个虚线框说明：Couplet-level window
couplet_box = FancyBboxPatch((0.3, 9.5), 9.4, 2.0,
                             boxstyle="round,pad=0.02,rounding_size=0.1",
                             facecolor='none', edgecolor='darkgreen',
                             linewidth=1.0, linestyle=':', zorder=0)
ax.add_patch(couplet_box)
ax.text(5.0, 11.7, 'Couplet-Level Processing Window', ha='center', va='center',
        fontsize=9, color='darkgreen', weight='bold')

# ==================== 标题与图注 ====================

ax.text(5.0, 13.5, 'Figure 1. Framework for Emotional Knowledge Extraction from Tang Poetry',
        ha='center', va='center', fontsize=12, weight='bold')

ax.text(5.0, 0.8,
        'Note: BPE = Byte Pair Encoding; ISI = Imagery-Solidity Index; EAI = Emotion-Association Index. '
        'All co-occurrence statistics operate within the couplet-level window to respect Tang poetic meter.',
        ha='center', va='center', fontsize=8, style='italic', wrap=True)

# 保存为矢量图（PDF/EPS，LaTeX直接可用）
plt.tight_layout()
plt.savefig('Figure1_Framework.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('Figure1_Framework.eps', format='eps', bbox_inches='tight', dpi=300)
plt.show()

print("已保存 Figure1_Framework.pdf 和 Figure1_Framework.eps")