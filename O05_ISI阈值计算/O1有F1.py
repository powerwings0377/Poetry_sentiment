import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# 确保输出目录存在
os.makedirs('output', exist_ok=True)

# ==================== 1. 读取你的 Excel（两个 Sheet） ====================
file_path = r'input/重新标记.xlsx'

# Sheet1: 排名, 词语, NPMI值
df_npmi = pd.read_excel(file_path, sheet_name=0)

# Sheet2: 排名, bigram, TAG
df_tag = pd.read_excel(file_path, sheet_name=1)

print("Sheet1 列名:", df_npmi.columns.tolist())
print("Sheet2 列名:", df_tag.columns.tolist())

# ==================== 2. 按词语名合并 ====================
df_npmi = df_npmi.rename(columns={'词语': 'bigram'})
df = df_npmi.merge(df_tag[['bigram', 'TAG']], on='bigram', how='left')

unmatched = df[df['TAG'].isna()]
if len(unmatched) > 0:
    print(f"\n⚠️ 警告：有 {len(unmatched)} 个词在 Sheet2 中无标注，将被删除：")
    print(unmatched['bigram'].tolist())

df = df.dropna(subset=['TAG', 'NPMI值'])
df['TAG'] = df['TAG'].astype(int)
df['NPMI值'] = df['NPMI值'].astype(float)

print(f"\n合并后有效数据：{len(df)} 条")
print("标注分布：")
print(df['TAG'].value_counts().sort_index())

# ==================== 3. 固定步长扫描阈值（截断到 max_score） ====================
y_true = df['TAG'].values
y_scores = df['NPMI值'].values
max_score = y_scores.max()

step = 0.01
theta_min = np.floor(y_scores.min() / step) * step - 0.05
# 关键修改：只扫描到实际最大 NPMI 值，超过后无意义
theta_max = max_score
thetas = np.arange(theta_min, theta_max + step, step)

records = []
for theta in thetas:
    pred = (y_scores > theta).astype(int)

    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))

    # 关键修改：当无预测正例时，precision 设为 nan 而不是 0，避免画图拉直线
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    records.append({
        'theta': theta,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
    })

result_df = pd.DataFrame(records)

# ==================== 4. 找 Precision = Recall 交点 ====================
# 去掉 precision 为 nan 的行，计算 |P-R| 最小的点
valid_pr = result_df.dropna(subset=['precision']).copy()
valid_pr['pr_diff'] = np.abs(valid_pr['precision'] - valid_pr['recall'])
balance = valid_pr.loc[valid_pr['pr_diff'].idxmin()]

print("\n" + "=" * 60)
print("Precision = Recall 交点（推荐阈值）")
print("=" * 60)
print(f"Θ = {balance['theta']:.2f}")
print(f"Precision = {balance['precision']:.4f}")
print(f"Recall    = {balance['recall']:.4f}")
print(f"F1        = {balance['f1']:.4f}")
print("-" * 60)
print(f"混淆矩阵：TP={balance['tp']}, FP={balance['fp']}, FN={balance['fn']}, TN={balance['tn']}")
print("=" * 60)

# F1 最大点仅作参考
best_f1_idx = result_df['f1'].idxmax()
best_f1 = result_df.loc[best_f1_idx]
print(f"\n【参考】F1 最大点：Θ = {best_f1['theta']:.2f}, F1 = {best_f1['f1']:.4f}")

# ==================== 5. 保存完整评估表 ====================
result_df.to_csv(r'output/threshold_evaluation.csv', index=False, float_format='%.4f')
print("\n✅ 已保存 output/threshold_evaluation.csv")

# ==================== 6. 绘制 Figure 3（截断尾部 + 标注交点） ====================
fig, ax = plt.subplots(figsize=(8, 5.5))

# 用 dropna 后的数据画图，彻底避免尾部掉 0
plot_df = result_df.dropna(subset=['precision'])

ax.plot(plot_df['theta'], plot_df['precision'], 'b-', linewidth=2, label='Precision')
ax.plot(plot_df['theta'], plot_df['recall'], 'g-', linewidth=2, label='Recall')
ax.plot(plot_df['theta'], plot_df['f1'], 'r-', linewidth=2.5, label='F1 score')

# 标注 P=R 交点
ax.scatter([balance['theta']], [balance['precision']], color='purple', s=120, zorder=5, edgecolor='black',
           linewidth=1.5)
ax.annotate(f'P=R\nΘ={balance["theta"]:.2f}',
            xy=(balance['theta'], balance['precision']),
            xytext=(15, 15), textcoords='offset points',
            fontsize=10, color='purple', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lavender', edgecolor='purple'))

ax.set_xlabel('Threshold Θ', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Curves showing precision, recall, and F1 score\nas functions of the threshold Θ', fontsize=13)
ax.set_ylim(-0.05, 1.05)
ax.legend(loc='lower left', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(r'output/figure3_threshold_curve.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ 已保存 output/figure3_threshold_curve.png")