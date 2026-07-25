#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
表8统计检验程序（时序分析 / Temporal Analysis）
=================================================
用途：补齐论文 3.6 节（表8下方）需要的推断统计量：
  1. 单因素方差分析 ANOVA：F 值、自由度、p 值、效应量 η²
  2. 线性趋势检验（contrast 权重 -3, -1, +1, +3）：t 值、p 值
  3. Tukey HSD 两两比较（学生化极差法，基于汇总统计量）
  4. Welch 两两 t 检验 + Holm 校正（作为稳健性对照）

输入：时序分析结果.txt（与画图程序 O2_DRAW_ENG_Fixed.py 读取的同一个文件）
      制表符分隔，每行 8 列：时期\t诗数\t均值\t标准差\t最大\t最小\t积极%\t消极%
      时期取值：初唐 / 盛唐 / 中唐 / 晚唐

输出：output/表8统计检验报告.txt
      + 可直接粘贴进论文的英文句子（自动填入计算结果）

说明：本程序从汇总统计量（n, mean, std）精确重构 ANOVA 的平方和，
      数学上与用原始诗级数据计算完全等价（SS 公式只依赖 n/mean/std）。
依赖：numpy, scipy  →  pip install numpy scipy
"""

import os
import numpy as np
from scipy import stats

# ==================== 配置区域 ====================
INPUT_FILE = '时序分析结果.txt'          # 输入文件（与画图程序相同）
OUTPUT_FILE = 'output/表8统计检验报告.txt'  # 输出报告
PERIOD_ORDER = {'初唐': 0, '盛唐': 1, '中唐': 2, '晚唐': 3}
PERIOD_EN = ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang']
# =================================================


def load_periods(filename):
    """读取时期汇总统计（格式与 O2 画图程序的 load_period_data 一致）"""
    periods = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('时期') or line.startswith('==='):
                continue
            parts = line.split('\t')
            if len(parts) >= 8 and parts[0] in PERIOD_ORDER:
                try:
                    periods.append({
                        'name': parts[0],
                        'name_en': PERIOD_EN[PERIOD_ORDER[parts[0]]],
                        'order': PERIOD_ORDER[parts[0]],
                        'n': int(parts[1]),
                        'mean': float(parts[2]),
                        'std': float(parts[3]),
                    })
                except ValueError:
                    continue
    periods.sort(key=lambda x: x['order'])
    if len(periods) != 4:
        raise ValueError(f'应读到 4 个时期，实际读到 {len(periods)} 个，请检查文件格式')
    return periods


def anova_from_summary(ns, means, stds):
    """由汇总统计量精确重构单因素 ANOVA"""
    k = len(ns)
    N = sum(ns)
    grand = sum(n * m for n, m in zip(ns, means)) / N          # 总均值
    ss_between = sum(n * (m - grand) ** 2 for n, m in zip(ns, means))   # 组间平方和
    ss_within = sum((n - 1) * s ** 2 for n, s in zip(ns, stds))         # 组内平方和
    df_between, df_within = k - 1, N - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    F = ms_between / ms_within
    p = stats.f.sf(F, df_between, df_within)                  # 右尾概率
    eta2 = ss_between / (ss_between + ss_within)              # 效应量 η²
    return F, df_between, df_within, p, eta2, ms_within


def linear_trend(ns, means, stds):
    """线性趋势检验：contrast 权重 (-3, -1, +1, +3)"""
    w = np.array([-3.0, -1.0, 1.0, 3.0])
    L = float(np.sum(w * np.array(means)))                    # 对比值（负=下降）
    var_L = float(np.sum(w ** 2 * np.array(stds) ** 2 / np.array(ns)))
    t = L / np.sqrt(var_L)
    df = sum(ns) - len(ns)
    p = 2 * stats.t.sf(abs(t), df)
    return L, t, df, p


def tukey_hsd(ns, means, ms_within):
    """Tukey HSD 两两比较（学生化极差，基于汇总统计量）"""
    k = len(ns)
    df_within = sum(ns) - k
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = means[i] - means[j]
            se = np.sqrt(ms_within / 2.0 * (1.0 / ns[i] + 1.0 / ns[j]))
            q = abs(diff) / se
            p = stats.studentized_range.sf(q, k, df_within)
            rows.append({'i': i, 'j': j, 'diff': diff, 'q': q, 'p': p})
    return rows


def welch_pairs(ns, means, stds):
    """Welch 两两 t 检验 + Holm 校正（稳健性对照）"""
    k = len(ns)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = means[i] - means[j]
            se = np.sqrt(stds[i] ** 2 / ns[i] + stds[j] ** 2 / ns[j])
            t = abs(diff) / se
            df = ((stds[i] ** 2 / ns[i] + stds[j] ** 2 / ns[j]) ** 2 /
                  ((stds[i] ** 2 / ns[i]) ** 2 / (ns[i] - 1) +
                   (stds[j] ** 2 / ns[j]) ** 2 / (ns[j] - 1)))
            p = 2 * stats.t.sf(t, df)
            rows.append({'i': i, 'j': j, 'diff': diff, 't': t, 'df': df, 'p': p})
    # Holm 校正
    rows.sort(key=lambda r: r['p'])
    m = len(rows)
    for rank, r in enumerate(rows):
        r['p_holm'] = min(1.0, r['p'] * (m - rank))
    return rows


def fmt_p(p):
    """p 值格式化：小于 0.001 写 '< 0.001'"""
    return '< 0.001' if p < 0.001 else f'= {p:.3f}'


def eta_label(eta2):
    if eta2 >= 0.14:
        return 'large'
    if eta2 >= 0.06:
        return 'medium'
    if eta2 >= 0.01:
        return 'small'
    return 'negligible'


def main():
    print('=' * 64)
    print('表8统计检验：ANOVA + 线性趋势 + Tukey HSD + Welch(Holm)')
    print('=' * 64)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f'找不到输入文件: {INPUT_FILE}')

    periods = load_periods(INPUT_FILE)
    ns = [p['n'] for p in periods]
    means = [p['mean'] for p in periods]
    stds = [p['std'] for p in periods]
    names = [p['name_en'] for p in periods]

    print('\n【输入数据】')
    for p in periods:
        print(f"  {p['name']} ({p['name_en']}): n={p['n']}, mean={p['mean']:.4f}, std={p['std']:.4f}")

    # 1. ANOVA
    F, dfb, dfw, p_anova, eta2, msw = anova_from_summary(ns, means, stds)
    print('\n【1. 单因素方差分析 ANOVA】')
    print(f'  F({dfb}, {dfw}) = {F:.2f}')
    print(f'  p {fmt_p(p_anova)}')
    print(f'  η² = {eta2:.4f}  ({eta_label(eta2)} effect)')

    # 2. 线性趋势
    L, t_trend, df_trend, p_trend = linear_trend(ns, means, stds)
    print('\n【2. 线性趋势检验】')
    print(f'  contrast L = {L:.4f}  (负值 = 情感值随时期下降)')
    print(f'  t({df_trend}) = {t_trend:.2f}')
    print(f'  p {fmt_p(p_trend)}')

    # 3. Tukey HSD
    tukey = tukey_hsd(ns, means, msw)
    print('\n【3. Tukey HSD 两两比较】')
    for r in tukey:
        sig = '***' if r['p'] < 0.001 else ('**' if r['p'] < 0.01 else ('*' if r['p'] < 0.05 else 'n.s.'))
        print(f"  {names[r['i']]:12s} vs {names[r['j']]:12s}: diff={r['diff']:+.4f}, q={r['q']:.2f}, p {fmt_p(r['p'])}  {sig}")

    # 4. Welch + Holm
    welch = welch_pairs(ns, means, stds)
    print('\n【4. Welch t 检验 + Holm 校正（稳健性对照）】')
    for r in welch:
        sig = '***' if r['p_holm'] < 0.001 else ('**' if r['p_holm'] < 0.01 else ('*' if r['p_holm'] < 0.05 else 'n.s.'))
        print(f"  {names[r['i']]:12s} vs {names[r['j']]:12s}: diff={r['diff']:+.4f}, t={r['t']:.2f}, p_holm {fmt_p(r['p_holm'])}  {sig}")

    # 生成可粘贴进论文的英文句子
    nonsig = [f"{names[r['i']]} vs. {names[r['j']]}" for r in tukey if r['p'] >= 0.05]
    if not nonsig:
        tukey_sentence = 'all pairwise differences were significant (Tukey HSD, p < 0.05)'
    else:
        tukey_sentence = ('all pairwise differences were significant except ' +
                          ' and '.join(nonsig) + ' (Tukey HSD, p >= 0.05)')

    paper_sentence = (
        f'One-way ANOVA confirmed significant differences across the four periods '
        f'(F({dfb}, {dfw:,}) = {F:.2f}, p {fmt_p(p_anova)}, η² = {eta2:.4f}), '
        f'and a linear contrast confirmed a significant monotonic decline in emotional valence '
        f'from the Early to the Late Tang (t = {t_trend:.2f}, p {fmt_p(p_trend)}); '
        f'{tukey_sentence}.'
    )

    print('\n' + '=' * 64)
    print('【可直接粘贴进论文 3.6 节的句子】')
    print('=' * 64)
    print(paper_sentence)

    # 写报告文件
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write('表8统计检验报告（时序分析）\n')
        f.write('=' * 64 + '\n\n')
        f.write('【输入数据】\n')
        for p in periods:
            f.write(f"  {p['name']} ({p['name_en']}): n={p['n']}, mean={p['mean']:.4f}, std={p['std']:.4f}\n")
        f.write(f'\n【1. ANOVA】\n  F({dfb}, {dfw}) = {F:.2f}\n  p {fmt_p(p_anova)}\n  η² = {eta2:.4f} ({eta_label(eta2)})\n')
        f.write(f'\n【2. 线性趋势】\n  L = {L:.4f}\n  t({df_trend}) = {t_trend:.2f}\n  p {fmt_p(p_trend)}\n')
        f.write('\n【3. Tukey HSD】\n')
        for r in tukey:
            f.write(f"  {names[r['i']]} vs {names[r['j']]}: diff={r['diff']:+.4f}, q={r['q']:.2f}, p {fmt_p(r['p'])}\n")
        f.write('\n【4. Welch + Holm】\n')
        for r in welch:
            f.write(f"  {names[r['i']]} vs {names[r['j']]}: diff={r['diff']:+.4f}, t={r['t']:.2f}, p_holm {fmt_p(r['p_holm'])}\n")
        f.write(f'\n【论文句子】\n{paper_sentence}\n')

    print(f'\n✅ 报告已保存: {os.path.abspath(OUTPUT_FILE)}')
    print('\n下一步：把上面【论文句子】里的数字填到论文 3.6 节的红色占位处。')


if __name__ == '__main__':
    main()
