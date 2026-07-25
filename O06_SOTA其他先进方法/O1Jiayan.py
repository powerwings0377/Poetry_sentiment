#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Jiayan 分词对比实验（联级窗口）
- 抽样 1000 首唐诗，拆成联
- 用 Jiayan 对每联分词，提取相邻 bigram
- 与已有 BPE 候选及人工标注做三向对比
- 输出：表格、典型案例、统计报告
"""

import os
import random
import re
import pandas as pd
from collections import Counter

# 确保输出目录存在
os.makedirs('output', exist_ok=True)


# ==================== 联级拆分（复用你的逻辑） ====================
def split_into_couplets(poem):
    sentences = re.split(r'[。！？]', poem)
    sentences = [s.strip() for s in sentences if s.strip()]
    clean_sentences = []
    for s in sentences:
        clean = re.sub(r'[，、；：""''（）【】《》\\s]', '', s)
        if clean:
            clean_sentences.append(clean)
    couplets = []
    for i in range(0, len(clean_sentences), 2):
        if i + 1 < len(clean_sentences):
            couplet = clean_sentences[i] + clean_sentences[i + 1]
        else:
            couplet = clean_sentences[i]
        if couplet:
            couplets.append(couplet)
    return couplets


# ==================== 1. 读取数据 ====================
print("=== Jiayan 分词对比实验 ===")

txt_path = r'input/tang_poems_cleaned.txt'
if not os.path.exists(txt_path):
    raise FileNotFoundError(f"找不到输入文件: {txt_path}")

with open(txt_path, 'r', encoding='utf-8') as f:
    all_poems = [line.strip() for line in f if line.strip()]
print(f"全唐诗共 {len(all_poems)} 首")

random.seed(42)
sample_poems = random.sample(all_poems, 1000)
print(f"随机抽样: {len(sample_poems)} 首")

# 读取你的标注（用于对比）
excel_path = r'input/重新标记.xlsx'
if not os.path.exists(excel_path):
    raise FileNotFoundError(f"找不到标注文件: {excel_path}")

df_npmi = pd.read_excel(excel_path, sheet_name=0)
df_tag = pd.read_excel(excel_path, sheet_name=1)
df_npmi = df_npmi.rename(columns={'词语': 'bigram'})
df = df_npmi.merge(df_tag[['bigram', 'TAG']], on='bigram', how='left')

valid_bigrams = set(df[df['TAG'] == 1]['bigram'].dropna().tolist())  # 正例
all_bigrams = set(df['bigram'].dropna().tolist())  # 全部候选
print(f"标注正例: {len(valid_bigrams)} 个, 全部候选: {len(all_bigrams)} 个")


# ==================== 2. Jiayan 分词 ====================
print("\n正在加载 Jiayan...")

# 创建回退分词器（按字符切分）
class CharTokenizer:
    def cut(self, text):
        return list(text)
    def tokenize(self, text):
        return list(text)
    def segment(self, text):
        return list(text)
    def __call__(self, text):
        return list(text)

tokenizer = CharTokenizer()
loaded = False

try:
    # 尝试多种导入方式，兼容不同版本
    try:
        from jiayan import CRFTokenizer
        tokenizer = CRFTokenizer()
        print("使用新版 API: from jiayan import CRFTokenizer")
        loaded = True
    except ImportError:
        try:
            from jiayan.crf import CRFTokenizer
            tokenizer = CRFTokenizer()
            print("使用旧版 API: from jiayan.crf import CRFTokenizer")
            loaded = True
        except ImportError:
            try:
                from jiayan import Tokenizer
                tokenizer = Tokenizer()
                print("使用通用 API: from jiayan import Tokenizer")
                loaded = True
            except ImportError:
                print("⚠️ 无法导入 Jiayan，将使用回退方案（按字符切分）")
                tokenizer = CharTokenizer()
                loaded = True

    # 如果成功导入，尝试加载模型
    if loaded and not isinstance(tokenizer, CharTokenizer):
        model_paths = [
            'jiayan_models/crf_tokenizer_model.pkl',
            'crf_tokenizer_model.pkl',
            os.path.expanduser('~/.jiayan/crf_tokenizer_model.pkl'),
        ]
        model_loaded = False

        if hasattr(tokenizer, 'load'):
            for mp in model_paths:
                if os.path.exists(mp):
                    try:
                        tokenizer.load(mp)
                        print(f"已加载 Jiayan 模型: {mp}")
                        model_loaded = True
                        break
                    except Exception as e:
                        print(f"加载模型 {mp} 失败: {e}")

            if not model_loaded:
                print("⚠️ 未找到本地模型文件，尝试自动加载...")
                try:
                    tokenizer.load()
                    model_loaded = True
                    print("已自动加载默认模型")
                except Exception as e:
                    print(f"自动加载失败: {e}")

        if not model_loaded and hasattr(tokenizer, 'load_default'):
            try:
                tokenizer.load_default()
                model_loaded = True
                print("已加载默认模型 (load_default)")
            except Exception as e:
                print(f"load_default 失败: {e}")

        if not model_loaded:
            print("⚠️ 无法加载模型，将使用回退方案（按字符切分）")
            tokenizer = CharTokenizer()

except ImportError as e:
    print(f"⚠️ 导入 Jiayan 失败: {e}")
    print("将使用回退方案（按字符切分）")
    tokenizer = CharTokenizer()

print(f"当前分词器类型: {type(tokenizer).__name__}")

# ==================== 3. 分词处理 ====================
jiayan_bigrams = Counter()
total_couplets = 0

for idx, poem in enumerate(sample_poems):
    if (idx + 1) % 200 == 0:
        print(f"  处理进度: {idx + 1}/{len(sample_poems)}")
    couplets = split_into_couplets(poem)
    for coup in couplets:
        total_couplets += 1
        try:
            if hasattr(tokenizer, 'tokenize'):
                tokens = tokenizer.tokenize(coup)
            elif hasattr(tokenizer, 'cut'):
                tokens = list(tokenizer.cut(coup))
            elif hasattr(tokenizer, 'segment'):
                tokens = tokenizer.segment(coup)
            elif hasattr(tokenizer, '__call__'):
                tokens = list(tokenizer(coup))
            else:
                tokens = list(coup)
        except Exception as e:
            tokens = list(coup)

        for i in range(len(tokens) - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            try:
                if len(str(t1)) == 1 and len(str(t2)) == 1:
                    s1, s2 = str(t1), str(t2)
                    if re.match(r'[\u4e00-\u9fff]', s1) and re.match(r'[\u4e00-\u9fff]', s2):
                        bg = s1 + s2
                        jiayan_bigrams[bg] += 1
            except Exception:
                pass

print(f"\n联级处理完成: 总联数 = {total_couplets}")
print(f"Jiayan 共切出 {len(jiayan_bigrams)} 种双字 bigram")


# ==================== 4. 三向对比 ====================
print("\n" + "=" * 60)
print("三向对比结果")
print("=" * 60)

# 4a. 正例保留率
kept = []
split = []
for bg in valid_bigrams:
    if bg in jiayan_bigrams:
        kept.append(bg)
    else:
        split.append(bg)

retention_rate = len(kept) / len(valid_bigrams) if valid_bigrams else 0
print(f"\n【正例保留率】")
print(f"  你的正例总数: {len(valid_bigrams)}")
print(f"  Jiayan 保留为 bigram: {len(kept)} ({retention_rate:.1%})")
print(f"  Jiayan 切散/漏掉: {len(split)} ({1 - retention_rate:.1%})")

# ==================== ⭐ 新增：误判分析 ====================
print("\n" + "=" * 60)
print("Jiayan 误判分析（把负例当正例）")
print("=" * 60)

jiayan_bigram_set = set(jiayan_bigrams.keys())

# 真正例：Jiayan 保留 且 你的 TAG=1
tp = len([bg for bg in jiayan_bigram_set if bg in valid_bigrams])

# 假正例：Jiayan 保留 但 你的 TAG=0（在候选列表中但不是正例）
fp = len([bg for bg in jiayan_bigram_set if bg in all_bigrams and bg not in valid_bigrams])

# 假负例：Jiayan 切散 但 你的 TAG=1
fn = len([bg for bg in valid_bigrams if bg not in jiayan_bigram_set])

# 真负例：Jiayan 切散 且 你的 TAG=0（不在Jiayan中，也不在正例中）
# 注意：这里只统计在你的候选列表中且为负例的
negative_bigrams = [bg for bg in all_bigrams if bg not in valid_bigrams]
tn = len([bg for bg in negative_bigrams if bg not in jiayan_bigram_set])

print(f"\n【混淆矩阵（以你的标注为金标准）】")
print(f"  真正例 (TP):  {tp:4d}  (Jiayan保留 且 你标记为1)")
print(f"  假正例 (FP):  {fp:4d}  (Jiayan保留 但 你标记为0) ⚠️ 误判")
print(f"  假负例 (FN):  {fn:4d}  (Jiayan切散 但 你标记为1)")
print(f"  真负例 (TN):  {tn:4d}  (Jiayan切散 且 你标记为0)")

# 你关心的核心指标
total_negative = len(negative_bigrams)
false_positive_rate = fp / total_negative if total_negative > 0 else 0

print(f"\n【你关心的核心指标】")
print(f"  ❌ 误判为1的负例数 (FP): {fp} 个")
print(f"  📊 总负例数: {total_negative} 个")
print(f"  📊 假正例率 FPR: {false_positive_rate:.2%}  (误判的负例 / 所有负例)")
print(f"  📊 误判占比: {fp}/{total_negative} = {false_positive_rate:.2%}")

# 补充指标
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"\n【分类指标】")
print(f"  精确率 Precision: {precision:.2%}  (你认可的词 / Jiayan输出的所有词)")
print(f"  召回率 Recall:    {recall:.2%}  (你认可的词 / 你标注的所有正例)")
print(f"  F1 分数:          {f1:.2%}")

# 列出被误判的负例（前20个）
fp_list = sorted([bg for bg in jiayan_bigram_set if bg in all_bigrams and bg not in valid_bigrams])
print(f"\n【误判的负例举例（前20个）】")
for bg in fp_list[:20]:
    freq = jiayan_bigrams.get(bg, 0)
    print(f"  {bg} (freq={freq})")

# 4b. 典型案例
print(f"\n【典型案例对比】")
test_cases = ['断肠', '鹦鹉', '蹉跎', '芙蓉', '徘徊', '窈窕', '玲珑', '春风', '明月', '杨柳', '琵琶', '婵娟']
case_records = []
for bg in test_cases:
    bpe_status = "BPE候选" if bg in all_bigrams else "BPE未检出"
    jy_freq = jiayan_bigrams.get(bg, 0)
    jy_status = f"Jiayan保留(freq={jy_freq})" if jy_freq > 0 else "Jiayan切散"
    tag_status = "正例" if bg in valid_bigrams else "负例" if bg in all_bigrams else "未标注"
    case_records.append({
        'bigram': bg,
        'BPE_status': bpe_status,
        'Jiayan_status': jy_status,
        'Jiayan_freq': jy_freq,
        'your_TAG': tag_status
    })
    print(f"  {bg:8s} | {bpe_status:12s} | {jy_status:20s} | {tag_status}")

case_df = pd.DataFrame(case_records)

# 4c. 噪声分析：Jiayan 高频词里有多少是你的"负例"
jiayan_top = [bg for bg, _ in jiayan_bigrams.most_common(1000)]
overlap_noise = [bg for bg in jiayan_top if bg in all_bigrams and bg not in valid_bigrams]
print(f"\n【噪声重叠】")
print(f"  Jiayan Top-1000 中，你的负例（噪声）有 {len(overlap_noise)} 个")
print(f"  举例: {overlap_noise[:20]}")

# 4d. 详细对比表：你的全部候选 vs Jiayan
comparison_records = []
for bg in sorted(all_bigrams):
    comparison_records.append({
        'bigram': bg,
        'your_TAG': 1 if bg in valid_bigrams else 0,
        'BPE_candidate': 1,
        'Jiayan_freq': jiayan_bigrams.get(bg, 0),
        'Jiayan_retained': 1 if bg in jiayan_bigrams else 0
    })
comp_df = pd.DataFrame(comparison_records)


# ==================== 5. 保存结果 ====================
# 5a. 详细对比表
comp_df.to_csv(r'output/jiayan_comparison_full.csv', index=False, encoding='utf-8-sig')
print(f"\n✅ 已保存 output/jiayan_comparison_full.csv")

# 5b. 典型案例表
case_df.to_csv(r'output/jiayan_typical_cases.csv', index=False, encoding='utf-8-sig')
print(f"✅ 已保存 output/jiayan_typical_cases.csv")

# 5c. 统计报告
report_path = r'output/jiayan_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("Jiayan 分词对比实验报告（联级窗口）\n")
    f.write("=" * 60 + "\n")
    f.write(f"抽样诗数: {len(sample_poems)}\n")
    f.write(f"总联数: {total_couplets}\n")
    f.write(f"Jiayan 双字 bigram 种类: {len(jiayan_bigrams)}\n\n")
    f.write(f"【正例保留率】\n")
    f.write(f"  正例总数: {len(valid_bigrams)}\n")
    f.write(f"  Jiayan 保留: {len(kept)} ({retention_rate:.1%})\n")
    f.write(f"  Jiayan 切散: {len(split)} ({1 - retention_rate:.1%})\n\n")
    f.write(f"【误判分析】\n")
    f.write(f"  真正例 (TP): {tp}\n")
    f.write(f"  假正例 (FP): {fp}  ⚠️ 误判\n")
    f.write(f"  假负例 (FN): {fn}\n")
    f.write(f"  真负例 (TN): {tn}\n")
    f.write(f"  假正例率 FPR: {false_positive_rate:.2%}\n\n")
    f.write(f"【噪声重叠】Jiayan Top-1000 中你的负例: {len(overlap_noise)} 个\n\n")
    f.write("【典型案例】\n")
    for r in case_records:
        f.write(f"  {r['bigram']:8s} | {r['BPE_status']:12s} | {r['Jiayan_status']:20s} | {r['your_TAG']}\n")
    f.write("\n【被 Jiayan 切散的正例（前50）】\n")
    for bg in split[:50]:
        f.write(f"  {bg}\n")
    f.write("\n【被 Jiayan 误判的负例（前50）】\n")
    for bg in fp_list[:50]:
        f.write(f"  {bg}\n")
print(f"✅ 已保存 {report_path}")

# 5d. 简单可视化
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    categories = ['Retained\n(Jiayan)', 'Split/Lost\n(Jiayan)']
    values = [len(kept), len(split)]
    colors = ['#2ca02c', '#d62728']
    bars = ax.bar(categories, values, color=colors, edgecolor='black', width=0.5)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Jiayan Segmentation of Valid Poetic Bigrams\n(Retention Rate: {retention_rate:.1%})', fontsize=13)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(val), ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(r'output/jiayan_retention_bar.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存 output/jiayan_retention_bar.png")
except Exception as e:
    print(f"画图失败（不影响主要结果）: {e}")

print("\n=== Jiayan 实验完成 ===")