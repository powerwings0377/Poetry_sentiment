import pandas as pd
import os
from datetime import datetime

# ==================== 配置区域 ====================
INPUT_FILE = 'input/重新标记.xlsx'      # 输入文件路径
OUTPUT_FILE = 'output/分层抽样结果.xlsx'  # 输出文件路径
SHEET_NAME = 'use'                       # 第三个sheet的名称

# 抽样参数
N_POSITIVE = 150   # 正例(TAG=1)抽样数量
N_NEGATIVE = 50    # 负例(TAG=0)抽样数量
RANDOM_SEED = 2024 # 固定随机种子，保证实验可重复（审稿人要求）
# =================================================

def main():
    print("=" * 50)
    print("唐诗意象分层随机抽样程序")
    print("=" * 50)

    # 1. 检查输入文件是否存在
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"找不到输入文件: {INPUT_FILE}\n请确保文件放在项目根目录的 input/ 文件夹下")

    # 2. 读取第三个sheet（use）
    print(f"\n📖 正在读取: {INPUT_FILE} [{SHEET_NAME}]")
    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)

    # 3. 检查列名（容错处理：去除空格）
    df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]
    required_cols = ['排名', 'bigram', 'TAG']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"列名 '{col}' 不存在！实际列名: {list(df.columns)}")

    # 4. 数据概况统计
    total = len(df)
    pos_count = len(df[df['TAG'] == 1])
    neg_count = len(df[df['TAG'] == 0])

    print(f"\n📊 数据概况:")
    print(f"   总行数: {total}")
    print(f"   TAG=1 (正例/意象): {pos_count}")
    print(f"   TAG=0 (负例/非意象): {neg_count}")
    print(f"   正:负 比例 ≈ {pos_count}:{neg_count} = {pos_count/neg_count:.1f}:1")

    # 5. 检查样本量是否足够
    if pos_count < N_POSITIVE:
        raise ValueError(f"正例数量不足！需要 {N_POSITIVE}，实际只有 {pos_count}")
    if neg_count < N_NEGATIVE:
        raise ValueError(f"负例数量不足！需要 {N_NEGATIVE}，实际只有 {neg_count}")

    # 6. 分层随机抽样（固定随机种子，保证可复现）
    print(f"\n🔀 开始分层抽样 (随机种子={RANDOM_SEED})...")
    df_pos = df[df['TAG'] == 1].sample(n=N_POSITIVE, random_state=RANDOM_SEED)
    df_neg = df[df['TAG'] == 0].sample(n=N_NEGATIVE, random_state=RANDOM_SEED)

    # 7. 合并并整理
    df_sample = pd.concat([df_pos, df_neg], ignore_index=True)
    # 按原排名排序，方便对照
    df_sample = df_sample.sort_values(by='排名').reset_index(drop=True)
    # 插入抽样序号
    df_sample.insert(0, '抽样序号', range(1, len(df_sample) + 1))

    # 8. 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    # 9. 写入Excel（多sheet）
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        # Sheet 1: 完整抽样结果
        df_sample.to_excel(writer, sheet_name='抽样结果', index=False)

        # Sheet 2: 知网检索清单（仅保留关键列，方便复制粘贴）
        df_search = df_sample[['抽样序号', 'bigram', 'TAG']].copy()
        df_search.to_excel(writer, sheet_name='知网检索清单', index=False)

        # Sheet 3: 检索记录模板（用于记录知网检索结果，后续计算Kappa用）
        df_record = df_sample[['抽样序号', 'bigram', 'TAG']].copy()
        df_record['专家标签'] = df_record['TAG']  # 复制一列，方便对照
        df_record['知网检索结果数'] = ''          # 手动填写：该词在知网返回的文献数
        df_record['明确讨论意象文献数'] = ''      # 手动填写：明确作为意象/象征/情感载体讨论的文献数
        df_record['金标准标签'] = ''              # 手动填写：≥2篇填1，≤1篇填0
        df_record['与专家是否一致'] = ''          # 自动/手动填写：1=一致，0=分歧
        df_record['备注'] = ''                    # 手动填写：特殊情况说明
        df_record.to_excel(writer, sheet_name='检索记录模板', index=False)

        # Sheet 4: 统计摘要
        summary_data = {
            '项目': [
                '原始数据总行数',
                '原始正例数(TAG=1)',
                '原始负例数(TAG=0)',
                '抽样正例数',
                '抽样负例数',
                '抽样总数',
                '正例占比',
                '负例占比',
                '随机种子(Random Seed)',
                '抽样时间',
                '说明'
            ],
            '数值': [
                total,
                pos_count,
                neg_count,
                N_POSITIVE,
                N_NEGATIVE,
                N_POSITIVE + N_NEGATIVE,
                f"{N_POSITIVE/(N_POSITIVE+N_NEGATIVE)*100:.1f}%",
                f"{N_NEGATIVE/(N_POSITIVE+N_NEGATIVE)*100:.1f}%",
                RANDOM_SEED,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                '本抽样结果用于CNKI文献验证与Cohen\'s Kappa计算'
            ]
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='统计摘要', index=False)

    # 10. 完成提示
    print(f"\n✅ 抽样完成！文件已保存: {os.path.abspath(OUTPUT_FILE)}")
    print(f"\n📁 输出文件包含 4 个Sheet:")
    print(f"   1. 抽样结果      - 完整的200条抽样数据")
    print(f"   2. 知网检索清单  - 仅含bigram，方便批量复制到知网检索")
    print(f"   3. 检索记录模板  - 带空白列，用于记录知网检索结果（请在此填写）")
    print(f"   4. 统计摘要      - 抽样参数记录，供论文Methods章节引用")
    print(f"\n💡 下一步操作:")
    print(f"   1. 打开【知网检索清单】sheet，逐个在CNKI检索")
    print(f"   2. 在【检索记录模板】中填写：检索结果数、明确讨论意象的文献数、金标准标签(1/0)")
    print(f"   3. 填完后发给我，我帮您计算 Cohen's Kappa 和一致性指标")

    # 11. 预览前5条
    print(f"\n🔍 抽样结果预览（前5条）:")
    preview = df_sample[['抽样序号', '排名', 'bigram', 'TAG']].head()
    print(preview.to_string(index=False))

if __name__ == '__main__':
    main()