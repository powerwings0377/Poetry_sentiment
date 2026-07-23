# -*- coding: utf-8 -*-
"""
统计每行一首诗的文件中，每个汉字的文档频率（Document Frequency, DF）
DF = 该汉字出现在多少首诗中（同一首诗内重复出现只计一次）
输出 DF >= 50 的汉字列表，按 DF 降序排列
"""

import re
from collections import defaultdict


def is_chinese(char: str) -> bool:
    """判断一个字符是否为汉字（基本Unicode范围：4E00-9FFF）"""
    return '\u4e00' <= char <= '\u9fff'


def extract_high_df_chars(input_file: str, output_file: str, min_df: int = 50):
    # 用于存储每个汉字的DF值
    char_df = defaultdict(int)

    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            # 提取本行中的所有汉字（去重，因为同一首诗内重复只算一次）
            chars_in_line = set()
            for ch in line:
                if is_chinese(ch):
                    chars_in_line.add(ch)

            # 更新全局DF计数
            for ch in chars_in_line:
                char_df[ch] += 1

            # 可选：每处理1000行打印一次进度
            if line_num % 5000 == 0:
                print(f"已处理 {line_num} 行...")

    # 筛选 DF >= min_df 的字符
    filtered = [(ch, df) for ch, df in char_df.items() if df >= min_df]
    # 按 DF 降序排序
    filtered.sort(key=lambda x: x[1], reverse=True)

    # 输出到文件
    with open(output_file, 'w', encoding='utf-8') as out:
        out.write(f"字符\tDF\n")
        for ch, df in filtered:
            out.write(f"{ch}\t{df}\n")

    print(f"总字符数（DF≥1）: {len(char_df)}")
    print(f"DF ≥ {min_df} 的字符数: {len(filtered)}")
    print(f"结果已保存至: {output_file}")


if __name__ == "__main__":
    # 请修改为你的实际文件路径
    input_txt = "input/tang_poems_cleaned.txt"  # 输入：每行一首诗的txt文件
    output_txt = "output/characters_df_ge50.txt"  # 输出：DF≥50的字符列表
    extract_high_df_chars(input_txt, output_txt, min_df=50)