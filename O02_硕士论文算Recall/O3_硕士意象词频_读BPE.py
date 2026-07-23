# -*- coding: utf-8 -*-
import sys
from collections import defaultdict

def load_words_with_paper_info(file_path):
    """
    从制表符分隔的文件中读取所有行（跳过标题），
    返回列表，每个元素为 (word, paper_count, papers_str)
    """
    word_info = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # 跳过第一行标题
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 4:
                    word = parts[1].strip()
                    paper_count = int(parts[2].strip()) if parts[2].strip().isdigit() else 0
                    papers = parts[3].strip()
                    if word:
                        word_info.append((word, paper_count, papers))
    except FileNotFoundError:
        print(f"错误：词表文件 '{file_path}' 未找到。")
        sys.exit(1)
    except Exception as e:
        print(f"读取词表文件时出错：{e}")
        sys.exit(1)
    return word_info

def load_freq_from_file(file_path):
    """
    从词频文件中读取每个词的频次。
    支持两列：词和频次，分隔符可以是空格或制表符。
    返回字典 {word: freq}
    """
    freq_dict = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 尝试用制表符分割，若失败则用空格
                parts = line.split('\t')
                if len(parts) < 2:
                    parts = line.split()
                if len(parts) >= 2:
                    word = parts[0].strip()
                    try:
                        freq = int(parts[1].strip())
                    except ValueError:
                        freq = 0
                    if word:
                        freq_dict[word] = freq
    except FileNotFoundError:
        print(f"错误：词频文件 '{file_path}' 未找到。")
        sys.exit(1)
    except Exception as e:
        print(f"读取词频文件时出错：{e}")
        sys.exit(1)
    return freq_dict

def save_merged_results(word_info, freq_dict, output_file):
    """
    合并论文信息和频次，按论文数降序、频次降序排列，输出综合表
    """
    merged = []
    for word, pcnt, papers in word_info:
        freq = freq_dict.get(word, 0)   # 若词频表中无此词，频次记为0
        merged.append((word, pcnt, papers, freq))

    # 排序：先按来源论文数降序，相同则按语料频次降序
    merged.sort(key=lambda x: (-x[1], -x[3]))

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("No.\t双字意象词\t来源论文数\t来源论文\t语料出现次数\n")
        for idx, (word, pcnt, papers, freq) in enumerate(merged, 1):
            f.write(f"{idx}\t{word}\t{pcnt}\t{papers}\t{freq}\n")
    print(f"合并结果已保存至 {output_file}")

if __name__ == "__main__":
    # ===== 请根据实际情况修改以下四个路径 =====
    word_info_path = "resO2意象词统计结果.txt"   # 包含论文信息的文件
    freq_file_path = "input/BPE_couplet_top6000.txt"            # 您提供的词频文件（格式：词 频次）
    result_path    = "RESO3硕士词频_从词频表读取.txt"  # 最终输出
    # ===========================================

    # 1. 加载词及论文信息
    word_info = load_words_with_paper_info(word_info_path)
    print(f"成功加载 {len(word_info)} 个双字意象词及其论文信息。")

    # 2. 从词频文件读取频次
    freq_dict = load_freq_from_file(freq_file_path)
    print(f"成功从词频文件中读取 {len(freq_dict)} 个词的频次。")

    # 3. 合并并保存
    save_merged_results(word_info, freq_dict, result_path)