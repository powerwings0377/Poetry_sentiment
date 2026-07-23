#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联级窗口有序共现 NPMI 计算程序
- 窗口：联（相邻两句合并，去除标点）
- 统计：每个字符出现在多少联中；每个有序对 (c1,c2) 出现在多少联中（c1 先于 c2，不要求相邻）
- 输出：所有 BPE 双字词的 NPMI 值（降序），以及前 1000 个词语列表
"""

import re
import math
from collections import Counter


class CoupletOrderedNPMI:
    def __init__(self, bpe_file, poems_file):
        self.bpe_file = bpe_file
        self.poems_file = poems_file
        self.candidate_words = []          # 所有双字词列表
        self.poems_raw = []                # 原始诗歌行
        self.couplets = []                 # 所有联（纯汉字字符串）
        self.total_couplets = 0
        self.char_couplet_cnt = Counter()   # 字符 -> 出现联数（每联只计一次）
        self.ordered_pair_cnt = Counter()   # (c1,c2) -> 出现联数（c1 在 c2 之前，不要求相邻）
        self.results = []                  # (word, npmi)

    def load_bpe_words(self):
        print("加载 BPE 双字词...")
        with open(self.bpe_file, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip().split()[0]   # 只取词部分
                if len(word) == 2:
                    self.candidate_words.append(word)
        print(f"共 {len(self.candidate_words)} 个双字词")

    def load_poems(self):
        print("加载诗歌文件...")
        with open(self.poems_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.poems_raw.append(line)
        print(f"共 {len(self.poems_raw)} 首诗")

    def split_into_couplets(self, poem):
        """将一首诗切分成联（相邻两句合并），并去除标点，返回纯汉字字符串列表"""
        # 按句末标点切分
        sentences = re.split(r'[。！？]', poem)
        sentences = [s.strip() for s in sentences if s.strip()]
        # 去除内部标点，只保留汉字
        clean_sentences = []
        for s in sentences:
            s_clean = re.sub(r'[，、；：""''（）【】《》\\s]', '', s)
            if s_clean:
                clean_sentences.append(s_clean)
        # 相邻两句合并
        couplets = []
        for i in range(0, len(clean_sentences), 2):
            if i + 1 < len(clean_sentences):
                coup = clean_sentences[i] + clean_sentences[i+1]
            else:
                coup = clean_sentences[i]
            if coup:
                couplets.append(coup)
        return couplets

    def build_couplets(self):
        """将所有诗切分成联，并存储"""
        print("构建联级窗口...")
        all_couplets = []
        for poem in self.poems_raw:
            all_couplets.extend(self.split_into_couplets(poem))
        self.couplets = all_couplets
        self.total_couplets = len(self.couplets)
        print(f"共 {self.total_couplets} 个联")

    def compute_ordered_cooccurrence(self):
        """统计每个字符的联频，以及每个有序对 (c1,c2) 的联频（i<j）"""
        print("统计有序共现（保留顺序，不要求相邻）...")
        self.char_couplet_cnt.clear()
        self.ordered_pair_cnt.clear()
        for coup in self.couplets:
            chars = list(coup)   # 保留所有字符（重复也保留，因为有序对依赖于位置）
            # 字符联频：一个字符只要出现在联中就计数一次（去重）
            unique_chars = set(chars)
            for ch in unique_chars:
                self.char_couplet_cnt[ch] += 1
            # 有序对：生成所有 i<j
            L = len(chars)
            for i in range(L):
                for j in range(i+1, L):
                    pair = (chars[i], chars[j])
                    self.ordered_pair_cnt[pair] += 1
        print(f"字符数: {len(self.char_couplet_cnt)}, 有序对数: {len(self.ordered_pair_cnt)}")

    def calculate_npmi(self, word):
        """计算双字词的 NPMI 值"""
        if len(word) != 2:
            return -1.0
        c1, c2 = word[0], word[1]
        pair = (c1, c2)
        cnt_pair = self.ordered_pair_cnt.get(pair, 0)
        if cnt_pair == 0:
            return -1.0
        cnt_c1 = self.char_couplet_cnt.get(c1, 0)
        cnt_c2 = self.char_couplet_cnt.get(c2, 0)
        if cnt_c1 == 0 or cnt_c2 == 0:
            return -1.0
        p_c1 = cnt_c1 / self.total_couplets
        p_c2 = cnt_c2 / self.total_couplets
        p_pair = cnt_pair / self.total_couplets
        try:
            pmi = math.log(p_pair / (p_c1 * p_c2))
            npmi = pmi / (-math.log(p_pair))
            return max(-1.0, min(1.0, npmi))   # 截断到 [-1,1]
        except (ValueError, ZeroDivisionError):
            return -1.0

    def compute_all_npmi(self):
        print("计算所有双字词的 NPMI...")
        results = []
        for w in self.candidate_words:
            npmi = self.calculate_npmi(w)
            results.append((w, npmi))
        # 按 NPMI 降序排序
        results.sort(key=lambda x: x[1], reverse=True)
        self.results = results
        print(f"计算完成，共 {len(results)} 个结果")

    def save_results(self, out_all, out_top1000):
        """保存全部结果和前 1000 个词语列表"""
        with open(out_all, 'w', encoding='utf-8') as f:
            f.write("排名\t词语\tNPMI值\n")
            for i, (w, v) in enumerate(self.results, 1):
                f.write(f"{i}\t{w}\t{v:.6f}\n")
        with open(out_top1000, 'w', encoding='utf-8') as f:
            for w, _ in self.results[:1260]:
                f.write(f"{w}\n")
        print(f"全部结果保存至: {out_all}")
        print(f"前 1000 词语保存至: {out_top1000}")

    def run(self):
        self.load_poems()
        self.load_bpe_words()
        self.build_couplets()
        self.compute_ordered_cooccurrence()
        self.compute_all_npmi()
        return self.results


def main():
    # 请根据实际路径修改
    bpe_file = "output/BPE_couplet_top1000_new.txt"  # BPE 双字词列表，每行一个词（可带频率）
    poems_file = "input/tang_poems_cleaned.txt"      # 诗歌文件，每行一首，可保留标点
    out_all = "output/npmi_results_all.txt"
    out_top1000 = "output/npmi_top1000_words.txt"

    calc = CoupletOrderedNPMI(bpe_file, poems_file)
    results = calc.run()
    if results:
        calc.save_results(out_all, out_top1000)
        print("\n前 20 个结果（按 NPMI 降序）:")
        for i, (w, v) in enumerate(results[:20], 1):
            print(f"{i}\t{w}\t{v:.6f}")
    else:
        print("未获得任何结果，请检查输入文件")


if __name__ == "__main__":
    main()