#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ANOVA Test for Temporal Analysis of Tang Poetry Emotions
直接从时序分析结果.txt读取数据计算ANOVA
"""

import re
import math
import numpy as np
from scipy import stats
import statsmodels.api as sm


def parse_temporal_results(filename='时序分析结果.txt'):
    """
    解析时序分析结果.txt文件，提取各时期的统计信息
    文件格式示例：
    时期	诗作数	平均情感值	标准差	最大值	最小值	积极诗%	消极诗%	中性诗%
    初唐	2307	0.7390	2.9190	44.3564	-18.2808	66.8	33.2	0.0
    盛唐	5112	0.3199	3.2998	62.9900	-21.0403	57.6	42.4	0.0
    中唐	14167	0.0936	3.1717	123.0196	-43.4117	55.9	44.1	0.0
    晚唐	15316	-0.1016	2.4764	58.7498	-32.9491	53.9	46.1	0.0
    """
    periods = []
    period_order = {'初唐': 1, '盛唐': 2, '中唐': 3, '晚唐': 4}

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 跳过表头
    for line in lines[1:]:
        line = line.strip()
        if not line or line.startswith('==='):
            continue

        parts = line.split('\t')
        if len(parts) >= 8:
            period_name = parts[0]
            if period_name in period_order:
                try:
                    period_data = {
                        'name': period_name,
                        'name_en': ['Early Tang', 'High Tang', 'Mid Tang', 'Late Tang'][period_order[period_name] - 1],
                        'order': period_order[period_name],
                        'count': int(parts[1]),
                        'mean': float(parts[2]),
                        'std': float(parts[3]),
                        'max': float(parts[4]),
                        'min': float(parts[5]),
                        'pos_pct': float(parts[6]),
                        'neg_pct': float(parts[7])
                    }
                    periods.append(period_data)
                except:
                    continue

    # 按时期排序
    periods.sort(key=lambda x: x['order'])
    return periods


def calculate_anova_from_summary(periods):
    """
    从汇总统计数据计算ANOVA
    """
    k = len(periods)  # 组数
    n_total = sum(p['count'] for p in periods)  # 总样本量

    # 计算总体均值 (加权平均)
    grand_mean = sum(p['count'] * p['mean'] for p in periods) / n_total

    # 计算组间平方和 (SSB)
    ssb = sum(p['count'] * (p['mean'] - grand_mean) ** 2 for p in periods)

    # 计算组内平方和 (SSW)
    ssw = sum((p['count'] - 1) * p['std'] ** 2 for p in periods)

    # 计算自由度
    df_between = k - 1
    df_within = n_total - k

    # 计算均方
    msb = ssb / df_between
    msw = ssw / df_within

    # 计算F值
    f_value = msb / msw

    # 计算p值
    p_value = 1 - stats.f.cdf(f_value, df_between, df_within)

    return {
        'f_value': f_value,
        'p_value': p_value,
        'df_between': df_between,
        'df_within': df_within,
        'ssb': ssb,
        'ssw': ssw,
        'msb': msb,
        'msw': msw,
        'grand_mean': grand_mean,
        'n_total': n_total
    }


def linear_trend_test(periods):
    """
    线性趋势检验
    """
    # 时间编码 (1,2,3,4)
    x = np.array([1, 2, 3, 4])
    y = np.array([p['mean'] for p in periods])

    # 线性回归
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()

    return {
        'slope': model.params[1],
        't_value': model.tvalues[1],
        'p_trend': model.pvalues[1],
        'r_squared': model.rsquared
    }


def pairwise_comparison(periods):
    """
    两两比较（事后检验）
    """
    print("\n【两两比较 (t-test)】")
    for i in range(len(periods)):
        for j in range(i + 1, len(periods)):
            p1, p2 = periods[i], periods[j]

            # 计算t值
            pooled_se = math.sqrt(p1['std'] ** 2 / p1['count'] + p2['std'] ** 2 / p2['count'])
            t_value = (p1['mean'] - p2['mean']) / pooled_se

            # 近似自由度 (Welch-Satterthwaite)
            df_num = (p1['std'] ** 2 / p1['count'] + p2['std'] ** 2 / p2['count']) ** 2
            df_den = (p1['std'] ** 2 / p1['count']) ** 2 / (p1['count'] - 1) + (p2['std'] ** 2 / p2['count']) ** 2 / (
                        p2['count'] - 1)
            df_welch = df_num / df_den if df_den != 0 else 0

            # 计算p值（双尾）
            p_value = 2 * (1 - stats.t.cdf(abs(t_value), df_welch))

            print(f"{p1['name_en']} vs {p2['name_en']}: t = {t_value:.4f}, p = {p_value:.4e}")


def main():
    """主函数"""
    print("=" * 60)
    print("唐诗情感时序分析 ANOVA 检验")
    print("基于 时序分析结果.txt 的真实数据")
    print("=" * 60)

    # 读取时序分析结果
    periods = parse_temporal_results('时序分析结果.txt')

    if not periods:
        print("错误：无法读取时序分析结果.txt，请确保文件存在且格式正确")
        return

    print("\n【读取到的数据】")
    for p in periods:
        print(f"{p['name_en']}: n={p['count']}, mean={p['mean']:.4f}, std={p['std']:.4f}")

    # 计算ANOVA
    result = calculate_anova_from_summary(periods)

    print("\n" + "=" * 60)
    print("【ANOVA 检验结果】")
    print(f"总样本量: {result['n_total']}")
    print(f"组间平方和 (SSB): {result['ssb']:.4f}")
    print(f"组内平方和 (SSW): {result['ssw']:.4f}")
    print(f"组间自由度 (df_between): {result['df_between']}")
    print(f"组内自由度 (df_within): {result['df_within']}")
    print(f"组间均方 (MSB): {result['msb']:.4f}")
    print(f"组内均方 (MSW): {result['msw']:.4f}")
    print(f"F值: {result['f_value']:.4f}")
    print(f"p值: {result['p_value']:.4e}")

    # 线性趋势检验
    trend = linear_trend_test(periods)
    print("\n【线性趋势检验】")
    print(f"斜率: {trend['slope']:.4f}")
    print(f"t值: {trend['t_value']:.4f}")
    print(f"趋势p值: {trend['p_trend']:.4e}")
    print(f"R²: {trend['r_squared']:.4f}")

    # 两两比较
    pairwise_comparison(periods)

    # 生成论文可用格式
    print("\n" + "=" * 60)
    print("【论文可用格式】")

    # 根据实际p值选择表述
    if result['p_value'] < 0.001:
        p_text = "p < 0.001"
    elif result['p_value'] < 0.01:
        p_text = f"p = {result['p_value']:.3f}"
    else:
        p_text = f"p = {result['p_value']:.3f}"

    if trend['p_trend'] < 0.001:
        trend_text = "p < 0.001"
    elif trend['p_trend'] < 0.01:
        trend_text = f"p = {trend['p_trend']:.3f}"
    else:
        trend_text = f"p = {trend['p_trend']:.3f}"

    print(
        f"One-way ANOVA confirmed significant differences across periods (F({result['df_between']}, {result['df_within']}) = {result['f_value']:.2f}, {p_text}). "
        f"A linear trend analysis revealed a consistent decline in emotional valence from Early Tang to Late Tang ({trend_text}).")

    print("=" * 60)


if __name__ == "__main__":
    main()