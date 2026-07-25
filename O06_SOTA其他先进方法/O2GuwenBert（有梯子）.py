#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GuwenBERT 聚类验证实验（在线加载版，需能访问 HuggingFace）
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import torch
from transformers import AutoTokenizer, AutoModel

os.makedirs('output', exist_ok=True)

print("=== GuwenBERT 聚类验证实验（在线加载版）===")

# ==================== 1. 读取数据 ====================
excel_path = r'input/重新标记.xlsx'
df_npmi = pd.read_excel(excel_path, sheet_name=0)
df_tag = pd.read_excel(excel_path, sheet_name=1)
df_npmi = df_npmi.rename(columns={'词语': 'bigram', 'NPMI值': 'npmi'})
df = df_npmi.merge(df_tag[['bigram', 'TAG']], on='bigram', how='left')
df = df.dropna(subset=['TAG', 'npmi'])
df['TAG'] = df['TAG'].astype(int)
df['npmi'] = df['npmi'].astype(float)

sample_df = df.head(500).copy()
words = sample_df['bigram'].tolist()
tags = sample_df['TAG'].values
print(f"候选词: {len(words)} 个 (正例 {(tags==1).sum()}, 负例 {(tags==0).sum()})")

# ==================== 2. 在线加载 GuwenBERT ====================
print("\n正在从 HuggingFace 下载/加载 GuwenBERT...")
print("（需要能访问 https://huggingface.co，首次下载约 400MB）")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# 关键：在线加载，自动下载完整配置
tokenizer = AutoTokenizer.from_pretrained('ethanyt/guwenbert-base', trust_remote_code=True)
model = AutoModel.from_pretrained('ethanyt/guwenbert-base', trust_remote_code=True)
model.to(device)
model.eval()

# 验证 tokenizer
print("\nTokenizer 验证:")
for w in ['春风', '断肠', '鹦鹉', '一人']:
    tokens = tokenizer.tokenize(w)
    print(f"  {w}: {tokens}")

def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    attention_mask = inputs['attention_mask']
    token_embeddings = outputs.last_hidden_state
    mask_expanded = attention_mask.unsqueeze(-1).float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (sum_embeddings / sum_mask).cpu().numpy()[0]

# ==================== 3. 计算向量 ====================
print("\n计算词向量...")
embeddings = []
for i, w in enumerate(words):
    if (i + 1) % 100 == 0:
        print(f"  进度: {i+1}/{len(words)}")
    embeddings.append(get_embedding(w))
embeddings = np.array(embeddings)
print(f"向量维度: {embeddings.shape}")

# 快速验证
from sklearn.metrics.pairwise import cosine_similarity
sim = cosine_similarity(embeddings[0:1], embeddings[1:2])[0][0]
print(f"'春风' vs '断肠' cosine sim: {sim:.4f}")

# ==================== 4. TSNE + Silhouette ====================
print("\nTSNE 降维...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
coords = tsne.fit_transform(embeddings)

sil_score = silhouette_score(embeddings, tags)
print(f"\nSilhouette Score: {sil_score:.4f}")

# ==================== 5. 可视化 ====================
fig, ax = plt.subplots(figsize=(9, 7))
pos_mask = tags == 1
neg_mask = tags == 0

ax.scatter(coords[neg_mask, 0], coords[neg_mask, 1],
           c='#d62728', alpha=0.6, s=60, edgecolors='black', linewidth=0.5,
           label=f'Invalid (TAG=0, n={neg_mask.sum()})')
ax.scatter(coords[pos_mask, 0], coords[pos_mask, 1],
           c='#2ca02c', alpha=0.7, s=60, edgecolors='black', linewidth=0.5,
           label=f'Valid imagery (TAG=1, n={pos_mask.sum()})')

ax.set_title(f'GuwenBERT Embedding Space (TSNE)\nSilhouette Score = {sil_score:.3f}', fontsize=13)
ax.set_xlabel('TSNE-1', fontsize=12)
ax.set_ylabel('TSNE-2', fontsize=12)
ax.legend(loc='best', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(r'output/guwenbert_clustering.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 已保存 output/guwenbert_clustering.png")

# ==================== 6. 报告 ====================
report_path = r'output/guwenbert_clustering_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"Silhouette Score: {sil_score:.4f}\n")
print(f"✅ 已保存 {report_path}")

print("\n" + "=" * 60)
if sil_score > 0.25:
    print(f"GuwenBERT achieves a silhouette score of {sil_score:.3f}...")
else:
    print(f"GuwenBERT yields a silhouette score of only {sil_score:.3f}...")
print("=" * 60)