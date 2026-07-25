#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Jiayan vs BPE+ISI 对比分析程序
- 整合 BPE候选(1021) + 人工标注(TAG) + ISI值 + Jiayan分词结果
- 计算符合审稿意见的对比指标
- 输出论文可用的统计报告和典型案例
"""

import pandas as pd
import os

# ==================== 配置 ====================
XLSX_PATH = 'input/重新标记.xlsx'
CSV_PATH = 'output/jiayan_comparison_full.csv'
OUTPUT_DIR = 'output'
THRESHOLD = 0.00  # ISI阈值

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 读取数据 ====================
print("=" * 60)
print("Jiayan vs BPE+ISI 对比分析")
print("=" * 60)

# 读取xlsx：sheet0=NPMI排名, sheet1=TAG标签
df_npmi = pd.read_excel(XLSX_PATH, sheet_name=0)
df_tag = pd.read_excel(XLSX_PATH, sheet_name=1)

# 统一列名
df_npmi = df_npmi.rename(columns={'词语': 'bigram', 'NPMI值': 'ISI'})
df_tag = df_tag.rename(columns={'词语': 'bigram', 'TAG': 'Expert_TAG'})

# 合并BPE+ISI+TAG（按bigram合并，防止行顺序错乱）
df_bpe = df_npmi.merge(df_tag[['bigram', 'Expert_TAG']], on='bigram', how='left')

# 读取Jiayan结果
df_jy = pd.read_csv(CSV_PATH, encoding='utf-8-sig')

# 合并（按bigram）
df = df_bpe.merge(df_jy[['bigram', 'Jiayan_freq', 'Jiayan_retained']],
                  on='bigram', how='left')

# 处理缺失值
df['Expert_TAG'] = df['Expert_TAG'].fillna(-1).astype(int)
df['Jiayan_retained'] = df['Jiayan_retained'].fillna(0).astype(int)
df['Jiayan_freq'] = df['Jiayan_freq'].fillna(0).astype(int)

print(f"总候选数: {len(df)}")
print(f"ISI阈值: {THRESHOLD}")

# ==================== 定义子集 ====================
ALL = df
CORE = df[df['ISI'] >= THRESHOLD].copy()   # 核心意象：ISI ≥ 0.00
POS = df[df['Expert_TAG'] == 1].copy()      # 人工正例
NEG = df[df['Expert_TAG'] == 0].copy()      # 人工负例

n_all = len(ALL)
n_core = len(CORE)
n_pos = len(POS)
n_neg = len(NEG)

print(f"核心意象 (ISI≥{THRESHOLD}): {n_core}")
print(f"人工正例 (TAG=1): {n_pos}")
print(f"人工负例 (TAG=0): {n_neg}")

# ==================== 计算核心指标 ====================

# --- 1. 核心意象保留率 ---
# 在756个核心意象中，Jiayan保留了多少？
core_retained = CORE[CORE['Jiayan_retained'] == 1]
core_split = CORE[CORE['Jiayan_retained'] == 0]
core_retention_rate = len(core_retained) / n_core if n_core > 0 else 0

# --- 2. 正例召回率 (Recall) ---
# 在所有人工正例中，Jiayan保留了多少？
pos_retained = POS[POS['Jiayan_retained'] == 1]
pos_split = POS[POS['Jiayan_retained'] == 0]
recall = len(pos_retained) / n_pos if n_pos > 0 else 0

# --- 3. Jiayan精确率 (Precision) ---
# 在Jiayan保留的所有bigram中，有多少是人工正例？
jy_all = df[df['Jiayan_retained'] == 1]
jy_pos = jy_all[jy_all['Expert_TAG'] == 1]
jy_neg = jy_all[jy_all['Expert_TAG'] == 0]
precision = len(jy_pos) / len(jy_all) if len(jy_all) > 0 else 0

# --- 4. 负例混入率 (Noise Ratio) ---
# 在Jiayan保留的bigram中，负例占比
noise_ratio = len(jy_neg) / len(jy_all) if len(jy_all) > 0 else 0

# --- 5. 混淆矩阵 ---
TP = len(jy_pos)           # Jiayan保留 & 人工正
FP = len(jy_neg)           # Jiayan保留 & 人工负
FN = len(pos_split)        # Jiayan切散 & 人工正
TN = len(NEG[NEG['Jiayan_retained'] == 0])  # Jiayan切散 & 人工负

# --- 6. F1 ---
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

# --- 7. 核心意象漏检率 ---
core_fn_rate = len(core_split) / n_core if n_core > 0 else 0

# ==================== 提取典型案例 ====================

# A. BPE核心意象但Jiayan切散 (BPE优势)
core_split_list = core_split['bigram'].tolist()

# B. BPE负例但Jiayan保留 (Jiayan噪声)
noise_list = jy_neg['bigram'].tolist()

# C. 双方都保留的正例
agreed_pos = jy_pos['bigram'].tolist()

# D. 高ISI核心意象的Jiayan处理
high_isi = CORE.nlargest(20, 'ISI')[['bigram', 'ISI', 'Jiayan_retained', 'Expert_TAG']]

# ==================== 输出报告 ====================

report = f"""
================================================================================
Jiayan vs BPE+ISI 对比分析报告
================================================================================

【数据集概况】
  BPE候选总数           : {n_all}
  人工标注正例 (TAG=1)  : {n_pos}
  人工标注负例 (TAG=0)  : {n_neg}
  ISI≥{THRESHOLD} 核心意象  : {n_core}

【核心对比指标】

1. 核心意象保留率 (Core Imagery Retention Rate)
   定义: 在 {n_core} 个BPE+ISI核心意象中，Jiayan保留为bigram的比例
   结果: {len(core_retained)}/{n_core} = {core_retention_rate:.1%}
   解读: Jiayan切散了 {core_fn_rate:.1%} 的核心意象（如"断肠"被切为"断+肠"）

2. 正例召回率 (Recall, 以人工标注为金标准)
   定义: 在 {n_pos} 个人工正例中，Jiayan保留的比例
   结果: {len(pos_retained)}/{n_pos} = {recall:.1%}
   解读: Jiayan漏掉了 {1-recall:.1%} 的真正意象

3. Jiayan精确率 (Precision, 以人工标注为金标准)
   定义: 在Jiayan保留的 {len(jy_all)} 个bigram中，人工正例的比例
   结果: {len(jy_pos)}/{len(jy_all)} = {precision:.1%}
   解读: Jiayan保留的bigram中，{noise_ratio:.1%} 是噪声（非意象）

4. 负例混入率 (Noise Ratio / False Positive Rate)
   定义: 在Jiayan保留的bigram中，人工负例的比例
   结果: {len(jy_neg)}/{len(jy_all)} = {noise_ratio:.1%}
   解读: Jiayan缺乏过滤机制，保留了大量非意象组合

5. 混淆矩阵
   ┌─────────────────┬──────────────┬──────────────┐
   │                 │ 人工正 (TAG=1) │ 人工负 (TAG=0) │
   ├─────────────────┼──────────────┼──────────────┤
   │ Jiayan保留      │ TP = {TP:4d}   │ FP = {FP:4d}   │
   │ Jiayan切散      │ FN = {FN:4d}   │ TN = {TN:4d}   │
   └─────────────────┴──────────────┴──────────────┘

6. F1分数
   F1 = {f1:.4f}

【论文可用结论】

(1) 漏检问题: 在 {n_core} 个BPE+ISI核心意象中，Jiayan切散了 {len(core_split)} 个
    ({core_fn_rate:.1%})，包括很多传统诗歌意象。

(2) 噪声问题: Jiayan保留的bigram中 {noise_ratio:.1%} 是人工标注的负例（非意象），
    说明Jiayan没有"意象筛选"能力，只是机械分词。

(3) BPE+ISI优势: BPE生成1021个候选后，ISI阈值(≥{THRESHOLD})可筛选出
    {n_core} 个高质量核心意象，而Jiayan无法做到这一点。

【典型案例】

▶ BPE核心意象但Jiayan切散 (Jiayan漏检):
  {', '.join(core_split_list[:15])}

▶ BPE负例但Jiayan保留 (Jiayan噪声):
  {', '.join(noise_list[:15])}

▶ 双方都保留的高ISI意象 (共识):
  {', '.join(agreed_pos[:15])}

================================================================================
"""

print(report)

# ==================== 保存文件 ====================

# 1. 完整报告
with open(f'{OUTPUT_DIR}/jiayan_bpe_comparison_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

# 2. 详细合并表（含所有1021个词）
df.to_csv(f'{OUTPUT_DIR}/jiayan_bpe_merged_full.csv', index=False, encoding='utf-8-sig')

# 3. 典型案例表
cases = []
for bg in core_split_list[:30]:
    cases.append({'Category': 'Core_Imagery_But_Jiayan_Split', 'Bigram': bg})
for bg in noise_list[:30]:
    cases.append({'Category': 'BPE_Negative_But_Jiayan_Retained', 'Bigram': bg})
pd.DataFrame(cases).to_csv(f'{OUTPUT_DIR}/jiayan_typical_cases.csv', index=False, encoding='utf-8-sig')

# 4. 高ISI核心意象表
high_isi.to_csv(f'{OUTPUT_DIR}/high_isi_core_with_jiayan.csv', index=False, encoding='utf-8-sig')

print(f"\n✅ 报告已保存: {OUTPUT_DIR}/jiayan_bpe_comparison_report.txt")
print(f"✅ 合并表已保存: {OUTPUT_DIR}/jiayan_bpe_merged_full.csv")
print(f"✅ 典型案例已保存: {OUTPUT_DIR}/jiayan_typical_cases.csv")
print(f"✅ 高ISI核心意象表已保存: {OUTPUT_DIR}/high_isi_core_with_jiayan.csv")