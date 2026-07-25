#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure Generation Script for Tang Poetry Emotion Analysis Paper
方案A：6个图（优化版）- FIXED & 图3位置调整版
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from collections import defaultdict
import matplotlib as mpl

# 设置全局样式 - 更现代、更专业
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'SimHei', 'DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.size'] = 11
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['axes.titlesize'] = 14
mpl.rcParams['xtick.labelsize'] = 10
mpl.rcParams['ytick.labelsize'] = 10
mpl.rcParams['legend.fontsize'] = 10
mpl.rcParams['figure.titlesize'] = 16
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['savefig.bbox'] = 'tight'
mpl.rcParams['savefig.pad_inches'] = 0.1


# ==================== Data Loading Functions ====================

def load_bigram_emotions(filename='双字词情感值.txt'):
    """Load bigram emotion values from file"""
    bigram_emotions = {}
    with open(filename, 'r', encoding='utf-8') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                try:
                    bigram = parts[0]
                    val = float(parts[1])
                    bigram_emotions[bigram] = val
                except:
                    continue
    print(f"Loaded {len(bigram_emotions)} bigram emotions")
    return bigram_emotions


def load_poet_emotions(filename='诗人对比结果.txt'):
    """Load detailed poem emotions for each poet"""
    poet_emotions = {}

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    in_detail = False
    current_poet = None

    for line in lines:
        line = line.strip()
        if line.startswith('==='):
            in_detail = True
            continue

        if in_detail:
            if line.startswith('【'):
                current_poet = line.strip('【】')
                poet_emotions[current_poet] = []
            elif current_poet and '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    try:
                        emotion = float(parts[1])
                        poet_emotions[current_poet].append(emotion)
                    except:
                        continue

    for poet, emotions in poet_emotions.items():
        print(f"Loaded {len(emotions)} poems for {poet}")
    return poet_emotions


def load_period_data(filename='时序分析结果.txt'):
    """Load period-level statistics"""
    periods = []
    period_order = {'初唐': 0, '盛唐': 1, '中唐': 2, '晚唐': 3}

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith('时期') or line.startswith('==='):
            continue

        parts = line.split('\t')
        if len(parts) >= 8 and parts[0] in period_order:
            try:
                periods.append({
                    'name': parts[0],
                    'name_en': ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang'][period_order[parts[0]]],
                    'order': period_order[parts[0]],
                    'count': int(parts[1]),
                    'mean': float(parts[2]),
                    'std': float(parts[3]),
                    'max': float(parts[4]),
                    'min': float(parts[5]),
                    'pos_pct': float(parts[6]),
                    'neg_pct': float(parts[7])
                })
            except:
                continue

    periods.sort(key=lambda x: x['order'])
    for p in periods:
        print(f"Period {p['name_en']}: mean={p['mean']:.4f}, pos%={p['pos_pct']:.1f}%")
    return periods


def load_imagery_tracking(filename='意象追踪结果.txt'):
    """Load imagery tracking results"""
    imagery_data = defaultdict(lambda: {})
    period_order = {'初唐': 0, '盛唐': 1, '中唐': 2, '晚唐': 3}

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith('意象') or line.startswith('==='):
            continue

        parts = line.split('\t')
        if len(parts) >= 5:
            imagery = parts[0]
            period = parts[1]
            try:
                count = int(parts[2])
                mean_val = float(parts[3])
                std_val = float(parts[4])

                if period in period_order:
                    imagery_data[imagery][period] = {
                        'count': count,
                        'mean': mean_val,
                        'std': std_val,
                        'order': period_order[period]
                    }
            except:
                continue

    print(f"Loaded tracking data for {len(imagery_data)} imageries")
    return imagery_data


def create_imagery_df(imagery_data):
    """Convert imagery_data to DataFrame for easier plotting"""
    imagery_mapping = {
        '明月': 'Bright Moon',
        '春风': 'Spring Wind',
        '秋风': 'Autumn Wind',
        '孤舟': 'Lonely Boat',
        '断肠': 'Wrung Bowels',
        '落花': 'Falling Flowers'
    }

    periods_en = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']
    periods_zh = ['初唐', '盛唐', '中唐', '晚唐']

    data = []
    for imagery_zh, imagery_en in imagery_mapping.items():
        if imagery_zh in imagery_data:
            for j, period_zh in enumerate(periods_zh):
                if period_zh in imagery_data[imagery_zh]:
                    data.append({
                        'imagery': imagery_en,
                        'period': periods_en[j],
                        'period_order': j,
                        'mean': imagery_data[imagery_zh][period_zh]['mean'],
                        'count': imagery_data[imagery_zh][period_zh]['count'],
                        'std': imagery_data[imagery_zh][period_zh]['std']
                    })

    df = pd.DataFrame(data)
    return df


# ==================== Figure 1: Temporal Trend Line Chart ====================

def figure1_temporal_trend(periods, output_path='Figure1_Temporal_Trend.png'):
    """
    Figure 1: Temporal trend of emotional valence
    优化：简洁现代，带误差带，颜色柔和
    """
    period_names = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']
    x = np.arange(len(period_names))

    means = [p['mean'] for p in periods]
    stds = [p['std'] for p in periods]

    fig, ax = plt.subplots(figsize=(9, 6))

    # 主线条 - 使用柔和但醒目的颜色
    ax.plot(x, means, 'o-', color='#E64B35', linewidth=2.5, markersize=8,
            markerfacecolor='white', markeredgewidth=1.5, markeredgecolor='#E64B35',
            label='Mean emotion value')

    # 误差带 - 半透明
    ax.fill_between(x,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15, color='#E64B35', label='±1 SD')

    # 零线 - 灰色虚线
    ax.axhline(y=0, color='#4D4D4D', linestyle='--', alpha=0.5, linewidth=1)

    # 设置坐标轴
    ax.set_xticks(x)
    ax.set_xticklabels(period_names, fontsize=11)
    ax.set_xlabel('Period', fontsize=12)
    ax.set_ylabel('Mean Emotion Value', fontsize=12)
    ax.set_title('Temporal Trend of Emotional Valence in Tang Poetry',
                 fontsize=14, fontweight='bold', pad=15)

    # 添加数值标签 - 避免重叠
    for i, (m, s) in enumerate(zip(means, stds)):
        y_offset = 0.15 if m >= 0 else -0.25
        ax.annotate(f'{m:.2f}', xy=(i, m), xytext=(i, m + y_offset),
                    ha='center', va='bottom' if m >= 0 else 'top',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

    # 网格线 - 只保留水平线，更干净
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 去掉上边框和右边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 图例 - FIXED: alpha不能直接传给legend
    legend = ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='none', facecolor='white')
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 1 saved to {output_path}")


# ==================== Figure 2: Positive/Negative Proportions ====================

def figure2_pos_neg_proportions(periods, output_path='Figure2_PosNeg_Proportions.png'):
    """
    Figure 2: Proportions of positive and negative poems
    优化：堆叠面积图，颜色柔和，比例清晰
    """
    period_names = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']
    x = np.arange(len(period_names))

    positive = [p['pos_pct'] for p in periods]
    negative = [p['neg_pct'] for p in periods]

    fig, ax = plt.subplots(figsize=(9, 6))

    # 堆叠面积图
    ax.stackplot(x, positive, negative,
                 labels=['Positive poems', 'Negative poems'],
                 colors=['#F39C7F', '#7FB3D5'], alpha=0.7, edgecolor='none')

    # 添加线条增强可读性
    ax.plot(x, positive, 'o-', color='#C44D3A', linewidth=1.5, markersize=6,
            markerfacecolor='white', markeredgewidth=1)
    ax.plot(x, negative, 'o-', color='#2C6A9E', linewidth=1.5, markersize=6,
            markerfacecolor='white', markeredgewidth=1)

    # 设置坐标轴
    ax.set_xticks(x)
    ax.set_xticklabels(period_names, fontsize=11)
    ax.set_xlabel('Period', fontsize=12)
    ax.set_ylabel('Proportion (%)', fontsize=12)
    ax.set_title('Proportions of Positive and Negative Poems Across Periods',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, 100)

    # 添加百分比标签
    for i, (p, n) in enumerate(zip(positive, negative)):
        ax.annotate(f'{p:.1f}%', xy=(i, p), xytext=(i, p + 3),
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                    color='#C44D3A')
        ax.annotate(f'{n:.1f}%', xy=(i, n), xytext=(i, n - 3),
                    ha='center', va='top', fontsize=9, fontweight='bold',
                    color='#2C6A9E')

    # 网格线
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 去掉上边框和右边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 图例 - FIXED
    legend = ax.legend(loc='center right', frameon=True, fancybox=False, edgecolor='none', facecolor='white')
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 2 saved to {output_path}")


# ==================== Figure 3: Poet Boxplot (Modern Style) - 已修改 ====================

def figure3_poet_boxplot(poet_emotions, output_path='Figure3_Poet_Boxplot.png'):
    """
    Figure 3: Poet style comparison
    修改内容：
    1. 消除上方空白（删除 y_ = 80 + ... 的硬编码）
    2. 调整三对比较的位置：
       - Li Bai vs. Du Fu 往上调（更靠近图表）
       - Du Fu vs. Bai Juyi 往上调（更靠近图表）
       - Li Bai vs. Bai Juyi 往下调（更远离图表）
    3. 水平位置错开，避免重叠
    """
    # Map Chinese to English
    name_mapping = {'李白': 'Li Bai', '杜甫': 'Du Fu', '白居易': 'Bai Juyi'}

    # Prepare data in correct order
    poets_order = ['李白', '杜甫', '白居易']
    poets_en = [name_mapping[p] for p in poets_order]
    data = [poet_emotions.get(p, []) for p in poets_order]

    # 增加图的宽度，为更多字符提供空间
    fig, ax = plt.subplots(figsize=(10, 7))  # 宽度从8增加到10

    # 现代风格箱线图
    colors = ['#F39C7F', '#7FB3D5', '#A3D6A0']

    # 创建箱线图
    bp = ax.boxplot(data, labels=poets_en, patch_artist=True,
                    showmeans=True, meanline=True,
                    medianprops={'color': 'black', 'linewidth': 1.5},
                    meanprops={'color': '#E64B35', 'linewidth': 1.5, 'linestyle': '-'},
                    whiskerprops={'color': 'black', 'linewidth': 1},
                    capprops={'color': 'black', 'linewidth': 1},
                    flierprops={'marker': 'o', 'markerfacecolor': 'gray', 'markersize': 3, 'alpha': 0.5})

    # 填充颜色
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('black')
        patch.set_linewidth(1)

    # 零线
    ax.axhline(y=0, color='#4D4D4D', linestyle='--', alpha=0.5, linewidth=1)

    # 添加均值标签
    means = [np.mean(d) for d in data]
    for i, mean in enumerate(means):
        ax.annotate(f'Mean: {mean:.2f}', xy=(i + 1, mean), xytext=(i + 1, mean + 0.8),
                    ha='center', va='bottom', fontsize=10,
                    arrowprops=dict(arrowstyle='->', color='#E64B35', lw=1),
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF2E0', alpha=0.9, edgecolor='none'))

    # 坐标轴标签
    ax.set_ylabel('Emotion Value', fontsize=12)
    ax.set_title('Poet Style Comparison: Distribution of Poem-Level Emotions',
                 fontsize=14, fontweight='bold', pad=15)

    # 网格线
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 去掉上边框和右边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 添加统计显著性 - 所有组间比较
    from scipy import stats

    # 计算所有配对t检验 - 使用完整的描述性标签
    pairs = [(0, 1, 'Li Bai vs. Du Fu'),
             (0, 2, 'Li Bai vs. Bai Juyi'),
             (1, 2, 'Du Fu vs. Bai Juyi')]

    # 获取y轴范围
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    # ===== 修改点1：重新设置三个文本框的垂直位置 =====
    # 用户要求：
    # - 李白 vs 杜甫：往上调（更靠近图表主体，y值更大）
    # - 杜甫 vs 白居易：往上调（更靠近图表主体，y值更大）
    # - 李白 vs 白居易：往下调（更远离图表主体，y值更小）
    # 注意：在matplotlib中，y值越大越"上"，所以"往上"=y值更大，"往下"=y值更小
    y_positions = [
        y_min - y_range * 0.06 +4,   # [0] 李白 vs 杜甫 - 往上（最靠近图表）
        y_min - y_range * 0.28 +4,   # [1] 李白 vs 白居易 - 往下（最远离图表）
        y_min - y_range * 0.06 +4 ,   # [2] 杜甫 vs 白居易 - 往上（最靠近图表）
    ]

    # 为了避免重叠，水平位置也错开
    x_positions = [1.5, 2.0, 2.5]

    for i, (idx1, idx2, label) in enumerate(pairs):
        t_stat, p_value = stats.ttest_ind(data[idx1], data[idx2])

        # 根据p值决定显示样式
        if p_value < 0.001:
            sig_text = '*** (p < 0.001)'
        elif p_value < 0.01:
            sig_text = '** (p < 0.01)'
        elif p_value < 0.05:
            sig_text = '* (p < 0.05)'
        else:
            sig_text = 'not significant'

        # 构建完整的统计信息文本
        stat_text = f'{label}\n'
        stat_text += f't = {t_stat:.3f}, p = {p_value:.4e}\n'
        stat_text += f'{sig_text}'

        # 使用稍大的字体，增加内边距
        ax.text(x_positions[i], y_positions[i], stat_text,
                fontsize=9, ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.5',
                          facecolor='#F0F0F0', alpha=0.95,
                          edgecolor='gray', linewidth=0.8))

    # ===== 修改点2：删除原来有问题的代码 =====
    # 原代码：y_ = 80 + y_positions[-1] - y_range * 0.02  （已删除！）
    # 原代码：底部显著性说明文字  （已删除，说明已放入每个文本框中）

    # ===== 修改点3：调整y轴范围，消除上方空白 =====
    # 原代码只扩展了下限，但上限不变，且由于 y_positions[1] 被错误地设为 y_min + 0.7*y_range，
    # 导致上方出现大量空白。现在三个文本框都在图表下方，上限保持 y_max 不变即可消除上方空白。
    bottom_margin = y_range * 0.08  # 给最下面的文本框留一点边距
    ax.set_ylim(y_positions[1] - bottom_margin, y_max)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 3 saved to {output_path}")


# ==================== Figure 4: Imagery Tracking Multi-line Chart ====================

def figure4_imagery_tracking(imagery_df, output_path='Figure4_Imagery_Tracking.png'):
    """
    Figure 4: Imagery trajectories
    优化：6条线，颜色区分明显，线条清晰，全部用英文
    """
    periods = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']
    x = np.arange(len(periods))

    # 颜色方案 - 区分明显
    colors = {
        'Bright Moon': '#E64B35',  # 红橙色
        'Spring Wind': '#4DBBD5',  # 蓝色
        'Autumn Wind': '#00A087',  # 绿色
        'Lonely Boat': '#3C5488',  # 深蓝
        'Wrung Bowels': '#F39C7F',  # 粉色
        'Falling Flowers': '#8491B4'  # 紫色
    }

    fig, ax = plt.subplots(figsize=(11, 7))  # 稍微加宽

    # 获取所有意象
    imageries = imagery_df['imagery'].unique()

    # 绘制每条线
    for imagery in imageries:
        subset = imagery_df[imagery_df['imagery'] == imagery].sort_values('period_order')
        values = [subset[subset['period'] == p]['mean'].values[0] if len(subset[subset['period'] == p]) > 0 else 0
                  for p in periods]

        ax.plot(x, values, 'o-', label=imagery,
                color=colors.get(imagery, 'gray'),
                linewidth=2.5, markersize=7,
                markerfacecolor='white', markeredgewidth=1.5)

    # 零线
    ax.axhline(y=0, color='#4D4D4D', linestyle='--', alpha=0.3, linewidth=1)

    # 坐标轴
    ax.set_xticks(x)
    ax.set_xticklabels(periods, fontsize=11)
    ax.set_xlabel('Period', fontsize=12)
    ax.set_ylabel('Emotion Value', fontsize=12)
    ax.set_title('Emotional Trajectories of Six Core Imageries Across Periods',
                 fontsize=14, fontweight='bold', pad=15)

    # 网格线
    ax.grid(alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 去掉上边框和右边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 图例 - 放在图外避免遮挡
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=10)

    # 标注关键发现 - 全部用英文，调整位置避免冲突
    # 明月峰值 (坐标: 盛唐=1, 值=3.07)
    # ax.annotate('"Bright Moon" peaks\nin High Tang (+3.07)',
    #             xy=(1, 3.07), xytext=(1.5, 3.3),
    #             ha='left', va='center', fontsize=9,
    #             arrowprops=dict(arrowstyle='->', color='#E64B35', lw=1.5),
    #             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='#E64B35'))
    #
    # # 断肠最低 (坐标: 晚唐=3, 值=-3.33)
    # ax.annotate('"Heartbreak" lowest\nin Late Tang (-3.33)',
    #             xy=(3, -3.33), xytext=(3.4, -2.8),
    #             ha='center', va='center', fontsize=9,
    #             arrowprops=dict(arrowstyle='->', color='#F39C7F', lw=1.5),
    #             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='#F39C7F'))
    #
    # # 春风的异常模式 (坐标: 盛唐=1, 值=1.25; 中唐=2, 值=-0.07)
    # ax.annotate('"Spring Wind" turns\nnear-neutral after\nHigh Tang',
    #             xy=(1.5, 0.6), xytext=(1.5, 1.5),
    #             ha='center', va='center', fontsize=9,
    #             arrowprops=dict(arrowstyle='->', color='#4DBBD5', lw=1.5),
    #             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='#4DBBD5'))
    #
    # # 孤舟持续负值
    # ax.annotate('"Lonely Boat"\nconsistently negative',
    #             xy=(1.5, -2.0), xytext=(1.0, -2.8),
    #             ha='left', va='center', fontsize=9,
    #             arrowprops=dict(arrowstyle='->', color='#3C5488', lw=1.5),
    #             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='#3C5488'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 4 saved to {output_path}")


# ==================== Figure 5: Imagery Heatmap ====================

def figure5_imagery_heatmap(imagery_df, output_path='Figure5_Imagery_Heatmap.png'):
    """
    Figure 5: Imagery heatmap
    优化：红蓝配色，数值清晰，颜色过渡自然
    """
    periods = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']

    # 意象顺序
    imagery_order = ['Bright Moon', 'Spring Wind', 'Autumn Wind',
                     'Lonely Boat', 'Wrung Bowels', 'Falling Flowers']

    # 创建矩阵
    values = np.zeros((len(imagery_order), len(periods)))

    for i, imagery in enumerate(imagery_order):
        for j, period in enumerate(periods):
            subset = imagery_df[(imagery_df['imagery'] == imagery) & (imagery_df['period'] == period)]
            if len(subset) > 0:
                values[i, j] = subset['mean'].iloc[0]

    fig, ax = plt.subplots(figsize=(9, 6))

    # 热力图 - RdBu_r (红正蓝负)
    im = ax.imshow(values, cmap='RdBu_r', aspect='auto',
                   vmin=-3.5, vmax=3.5, interpolation='nearest')

    # 颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Emotion Value', fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # 坐标轴
    ax.set_xticks(np.arange(len(periods)))
    ax.set_xticklabels(periods, fontsize=10)
    ax.set_yticks(np.arange(len(imagery_order)))
    ax.set_yticklabels(imagery_order, fontsize=10)

    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center')

    # 添加数值标签
    for i in range(len(imagery_order)):
        for j in range(len(periods)):
            if values[i, j] != 0:
                text_color = 'white' if abs(values[i, j]) > 1.8 else 'black'
                ax.text(j, i, f'{values[i, j]:.2f}',
                        ha='center', va='center', fontsize=9,
                        color=text_color, fontweight='bold')

    ax.set_title('Heatmap of Imagery Emotional Valences Across Periods',
                 fontsize=14, fontweight='bold', pad=15)

    # 添加分隔线
    ax.set_xticks(np.arange(-0.5, len(periods), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(imagery_order), 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.tick_params(which='minor', bottom=False, left=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 5 saved to {output_path}")


# ==================== Figure 6: Bigram Distribution Histogram (Appendix) ====================

def figure6_bigram_distribution(bigram_emotions, output_path='Figure6_Bigram_Distribution.png'):
    """
    Figure 6: Distribution of bigram emotion values (Appendix)
    优化：直方图 + 密度曲线，展示整体分布
    """
    values = list(bigram_emotions.values())

    fig, ax = plt.subplots(figsize=(9, 6))

    # 直方图
    n, bins, patches = ax.hist(values, bins=30, alpha=0.6,
                               color='#7FB3D5', edgecolor='white', linewidth=0.5,
                               density=True, label='Observed distribution')

    # 添加核密度估计
    from scipy import stats
    kde = stats.gaussian_kde(values)
    x_range = np.linspace(min(values), max(values), 200)
    ax.plot(x_range, kde(x_range), color='#E64B35', linewidth=2, label='Kernel density estimate')

    # 添加均值、中位数线
    mean_val = np.mean(values)
    median_val = np.median(values)
    ax.axvline(x=mean_val, color='#E64B35', linestyle='--', linewidth=1.5, alpha=0.8, label=f'Mean: {mean_val:.2f}')
    ax.axvline(x=median_val, color='#4D4D4D', linestyle=':', linewidth=1.5, alpha=0.8,
               label=f'Median: {median_val:.2f}')

    # 零线
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # 坐标轴
    ax.set_xlabel('Emotion Value', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Distribution of Bigram Emotion Values (Appendix)',
                 fontsize=14, fontweight='bold', pad=15)

    # 添加统计信息
    stats_text = f'Total bigrams: {len(values)}\n'
    stats_text += f'Range: [{min(values):.2f}, {max(values):.2f}]\n'
    stats_text += f'Std Dev: {np.std(values):.2f}\n'
    stats_text += f'Skewness: {stats.skew(values):.2f}'

    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='none'))

    # 网格线
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 去掉上边框和右边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 图例 - FIXED
    legend = ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='none', facecolor='white')
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 6 saved to {output_path}")


# ==================== Main ====================

def main():
    """Generate all 6 figures"""

    print("=" * 60)
    print("Generating figures for Tang Poetry Emotion Analysis Paper")
    print("方案A：6个图（优化版）- FIXED & 图3位置调整版")
    print("=" * 60)

    # Create output directory
    output_dir = 'paper_figures_v2'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load data
    print("\nLoading data from your result files...")

    bigram_emotions = load_bigram_emotions('双字词情感值.txt')
    poet_emotions = load_poet_emotions('诗人对比结果.txt')
    periods = load_period_data('时序分析结果.txt')
    imagery_data = load_imagery_tracking('意象追踪结果.txt')
    imagery_df = create_imagery_df(imagery_data)

    print("\n" + "=" * 60)
    print("Generating figures...")
    print("=" * 60)

    # Figure 1: Temporal trend
    if periods:
        print("\n[1/6] Figure 1: Temporal Trend")
        figure1_temporal_trend(periods, os.path.join(output_dir, 'Figure1_Temporal_Trend.png'))

    # Figure 2: Positive/Negative proportions
    if periods:
        print("\n[2/6] Figure 2: Positive/Negative Proportions")
        figure2_pos_neg_proportions(periods, os.path.join(output_dir, 'Figure2_PosNeg_Proportions.png'))

    # Figure 3: Poet boxplot
    if poet_emotions:
        print("\n[3/6] Figure 3: Poet Boxplot")
        figure3_poet_boxplot(poet_emotions, os.path.join(output_dir, 'Figure3_Poet_Boxplot.png'))

    # Figure 4: Imagery tracking
    if not imagery_df.empty:
        print("\n[4/6] Figure 4: Imagery Tracking")
        figure4_imagery_tracking(imagery_df, os.path.join(output_dir, 'Figure4_Imagery_Tracking.png'))

    # Figure 5: Imagery heatmap
    if not imagery_df.empty:
        print("\n[5/6] Figure 5: Imagery Heatmap")
        figure5_imagery_heatmap(imagery_df, os.path.join(output_dir, 'Figure5_Imagery_Heatmap.png'))

    # Figure 6: Bigram distribution (Appendix)
    if bigram_emotions:
        print("\n[6/6] Figure 6: Bigram Distribution (Appendix)")
        figure6_bigram_distribution(bigram_emotions, os.path.join(output_dir, 'Figure6_Bigram_Distribution.png'))

    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print(f"Output directory: {output_dir}")
    print("\nFiles generated:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith('.png'):
            print(f"  - {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
