#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
总联数统计程序（独立工具）
==========================
用途：统计全唐诗语料拆分成"联"之后的总联数，供论文 Methods 2.4 节
      和语料统计表（Table 3）使用。

特点：
- 独立运行，不依赖、不影响 O0_BPE_NEW.py / O1compute_npmi.py 等其他程序
- 拆联逻辑与上述两个程序完全一致（同一套 split_into_couplets），
  保证统计口径与主流程相同
- 只读输入文件，不写任何中间文件，几秒钟跑完

输入：input/tang_poems_cleaned.txt（每行一首诗，含标点）
输出：output/总联数统计.txt（报告文件）
"""

import os
import re

# ==================== 配置区域 ====================
INPUT_FILE = r"input/tang_poems_cleaned.txt"   # 与 O0/O1 相同的输入文件
OUTPUT_FILE = r"output/总联数统计.txt"          # 报告输出位置
# =================================================


def split_into_couplets(poem):
    """
    将一首诗切分成联（couplet）。
    与 O0_BPE_NEW.py / O1compute_npmi.py 中的逻辑完全一致：
    - 按句末标点（。！？）切分成句
    - 去除句内标点，只保留汉字
    - 相邻两句合并为一联；落单的一句单独成联
    """
    sentences = re.split(r'[。！？]', poem)
    sentences = [s.strip() for s in sentences if s.strip()]

    clean_sentences = []
    for s in sentences:
        s_clean = re.sub(r'[，、；：""''（）【】《》\\s]', '', s)
        if s_clean:
            clean_sentences.append(s_clean)

    couplets = []
    for i in range(0, len(clean_sentences), 2):
        if i + 1 < len(clean_sentences):
            couplet = clean_sentences[i] + clean_sentences[i + 1]
        else:
            couplet = clean_sentences[i]
        if couplet:
            couplets.append(couplet)
    return couplets


def main():
    print('=' * 56)
    print('总联数统计程序')
    print('=' * 56)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f'找不到输入文件: {INPUT_FILE}')

    # 1. 加载诗歌（与 O0/O1 相同方式）
    print(f'\n[1/3] 加载诗歌文件: {INPUT_FILE}')
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        poems = [line.strip() for line in f if line.strip()]
    n_poems = len(poems)
    print(f'      共 {n_poems:,} 首诗')

    # 2. 逐首拆联并统计
    print('\n[2/3] 拆分成联并统计 ...')
    n_couplets = 0          # 总联数（程序单元=相邻两句合并）
    n_sentences = 0         # 总句数（按 。！？ 切分，五言诗一句=一联10字）
    n_pair_couplets = 0     # 由两句组成的单元
    n_single_couplets = 0   # 落单句独立成单元
    n_chars = 0             # 单元内总字符数
    len10 = len14 = len_other = 0   # 10字句(五言联)/14字句(七言联)/其他

    for idx, poem in enumerate(poems):
        if (idx + 1) % 10000 == 0:
            print(f'      已处理 {idx + 1:,}/{n_poems:,} 首')
        # 重新拆句以统计句数（与 split_into_couplets 内部口径一致）
        sentences = re.split(r'[。！？]', poem)
        sentences = [s.strip() for s in sentences if s.strip()]
        clean_sentences = []
        for s in sentences:
            s_clean = re.sub(r'[，、；：""''（）【】《》\\s]', '', s)
            if s_clean:
                clean_sentences.append(s_clean)
        n_sentences += len(clean_sentences)
        for s in clean_sentences:
            if len(s) == 10:
                len10 += 1
            elif len(s) == 14:
                len14 += 1
            else:
                len_other += 1

        couplets = split_into_couplets(poem)
        n_couplets += len(couplets)
        for c in couplets:
            n_chars += len(c)
        # 判断该联是双句还是单句：双句联字数 = 相邻两句之和；
        # 用"联数*2 与句数的关系"整体推算更简单，这里直接逐首判断
        if len(clean_sentences) % 2 == 0:
            n_pair_couplets += len(clean_sentences) // 2
        else:
            n_pair_couplets += len(clean_sentences) // 2
            n_single_couplets += 1

    # 3. 汇总输出
    avg_couplets_per_poem = n_couplets / n_poems if n_poems else 0
    avg_chars_per_couplet = n_chars / n_couplets if n_couplets else 0

    lines = []
    lines.append('=' * 56)
    lines.append('全唐诗 联级统计报告')
    lines.append('=' * 56)
    lines.append(f'输入文件           : {INPUT_FILE}')
    lines.append(f'诗歌总数           : {n_poems:,} 首')
    lines.append(f'总句数（。！？切分）: {n_sentences:,} 句（五言诗一句=一联10字）')
    lines.append(f'  其中 10字句(五言联): {len10:,} 句 ({len10/n_sentences*100:.1f}%)')
    lines.append(f'  其中 14字句(七言联): {len14:,} 句 ({len14/n_sentences*100:.1f}%)')
    lines.append(f'  其中 其他长度句  : {len_other:,} 句 ({len_other/n_sentences*100:.1f}%)')
    lines.append(f'总单元数(相邻两句合并): {n_couplets:,} 个   ← 论文需要的"总联数"')
    lines.append(f'  双句单元         : {n_pair_couplets:,} 个')
    lines.append(f'  单句单元         : {n_single_couplets:,} 个')
    lines.append(f'平均每首单元数     : {avg_couplets_per_poem:.2f} 个/首')
    lines.append(f'平均每单元字数     : {avg_chars_per_couplet:.2f} 字/个')
    lines.append(f'单元内总字符数     : {n_chars:,} 字')
    lines.append('')
    lines.append('【论文可用表述】')
    lines.append(f'Each poem was segmented into {n_sentences:,} sentence-units delimited by')
    lines.append(f'terminal punctuation; every two adjacent sentence-units were grouped into')
    lines.append(f'one statistical window, yielding {n_couplets:,} windows in total (typically')
    lines.append(f'20 characters for pentasyllabic and 28 for heptasyllabic verse). BPE merging')
    lines.append(f'and co-occurrence counting were confined within each window.')

    report = '\n'.join(lines)
    print('\n' + report)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    print(f'\n✅ 报告已保存: {os.path.abspath(OUTPUT_FILE)}')
    print(f'\n>>> 论文 Methods 2.4 和语料统计表需要填的"总单元数(联级窗口)"就是: {n_couplets:,}')


if __name__ == '__main__':
    main()
