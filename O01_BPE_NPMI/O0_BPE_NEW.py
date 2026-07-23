#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tang Poetry BPE - Couplet-level Byte Pair Encoding
====================================================
针对唐诗语料（每行一首诗，含标点），采用联级（couplet-level）窗口运行 BPE，
防止跨句合并破坏五言/七言格律。

处理流程：
1. 每首诗按句末标点（。！？）切分成句
2. 去除句内标点，相邻两句合并为一联
3. 每联作为独立处理单元，BPE 合并只在联内部发生
4. 输出前 1000 个高频双字词（供后续 NPMI/ISI 过滤使用）

输入：res\tang_poems_cleaned.txt（每行一首诗，约 40,000 行，有标点）
输出：res\BPE_couplet_top1000.txt（每行：双字词\t频率，按频率降序）

该输出格式可直接作为 O1compute_npmi.py 的候选词输入。
"""

import re
import time
from collections import Counter, defaultdict


class TangPoetryBPE:
    def __init__(self, vocab_size=24000):
        self.vocab_size = vocab_size
        self.couplets = []          # 所有联，每联是字符/子词列表
        self.vocab = set()          # 当前词汇表
        self.pair_freq = Counter()  # 相邻字符对频率
        self.pair_to_couplets = defaultdict(set)  # pair -> 包含该pair的couplet索引集合

    def load_poems(self, filepath):
        """加载语料，每行一首诗"""
        print(f"[1/4] 加载诗歌文件: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            poems = [line.strip() for line in f if line.strip()]
        print(f"      共加载 {len(poems)} 首诗")
        return poems

    def split_into_couplets(self, poem):
        """
        将一首诗切分成联（couplet）。
        - 按句末标点（。！？）切分
        - 去除句内标点（，、；：""''（）【】《》等）
        - 相邻两句合并为一联（如 5+5=10 字或 7+7=14 字）
        - 单句不成联时，单独成联
        """
        sentences = re.split(r'[。！？]', poem)
        sentences = [s.strip() for s in sentences if s.strip()]

        # 去除句内标点，只保留汉字
        clean_sentences = []
        for s in sentences:
            s_clean = re.sub(r'[，、；：""''（）【】《》\\s]', '', s)
            if s_clean:
                clean_sentences.append(s_clean)

        # 相邻两句合并为一联（保持唐诗对句结构）
        couplets = []
        for i in range(0, len(clean_sentences), 2):
            if i + 1 < len(clean_sentences):
                couplet = clean_sentences[i] + clean_sentences[i + 1]
            else:
                couplet = clean_sentences[i]
            if couplet:
                couplets.append(couplet)
        return couplets

    def build_couplets(self, poems):
        """构建全部联级窗口，并初始化为字符列表"""
        print("[2/4] 构建联级窗口（相邻两句合并，去除内部标点）...")
        total = len(poems)
        for idx, poem in enumerate(poems):
            if (idx + 1) % 10000 == 0:
                print(f"      已处理 {idx + 1}/{total} 首诗 ({(idx+1)/total*100:.1f}%)")
            self.couplets.extend(self.split_into_couplets(poem))

        # 将每联转为字符列表，作为 BPE 初始状态
        self.couplets = [list(coup) for coup in self.couplets if coup]
        print(f"      共生成 {len(self.couplets)} 个联")

        # 初始化词汇表：所有单字
        for coup in self.couplets:
            for ch in coup:
                self.vocab.add(ch)
        print(f"      初始单字词汇量: {len(self.vocab)}")

    def build_pair_freq(self):
        """构建初始pair频率表和倒排索引"""
        self.pair_freq.clear()
        self.pair_to_couplets.clear()
        for idx, coup in enumerate(self.couplets):
            for i in range(len(coup) - 1):
                pair = (coup[i], coup[i + 1])
                self.pair_freq[pair] += 1
                self.pair_to_couplets[pair].add(idx)

    def merge_pair(self, pair):
        """
        合并指定pair，并增量更新pair_freq和倒排索引。
        只处理包含该pair的couplets，避免全量扫描。
        """
        a, b = pair
        merged = a + b
        affected_indices = list(self.pair_to_couplets.get(pair, set()))

        # 1. 从所有受影响的couplets中移除旧pair贡献
        for idx in affected_indices:
            coup = self.couplets[idx]
            for i in range(len(coup) - 1):
                p = (coup[i], coup[i + 1])
                self.pair_freq[p] -= 1
                if self.pair_freq[p] <= 0:
                    del self.pair_freq[p]
                self.pair_to_couplets[p].discard(idx)

        # 2. 执行合并
        for idx in affected_indices:
            coup = self.couplets[idx]
            new_coup = []
            i = 0
            while i < len(coup):
                if i < len(coup) - 1 and coup[i] == a and coup[i + 1] == b:
                    new_coup.append(merged)
                    i += 2
                else:
                    new_coup.append(coup[i])
                    i += 1
            self.couplets[idx] = new_coup

        # 3. 添加新pair贡献
        for idx in affected_indices:
            new_coup = self.couplets[idx]
            for i in range(len(new_coup) - 1):
                p = (new_coup[i], new_coup[i + 1])
                self.pair_freq[p] += 1
                self.pair_to_couplets[p].add(idx)

        self.vocab.add(merged)

    def train(self):
        """执行 BPE 训练，直到达到目标词汇量"""
        print(f"[3/4] 开始 BPE 训练，目标词汇量: {self.vocab_size}")
        start_time = time.time()
        self.build_pair_freq()

        num_merges = self.vocab_size - len(self.vocab)
        if num_merges <= 0:
            print("      初始词汇量已满足目标，无需合并")
            return

        print(f"      预计合并次数: {num_merges}")
        print(f"      开始合并...")

        for i in range(num_merges):
            if not self.pair_freq:
                print(f"      无更多可合并的pair，提前停止于第 {i} 次")
                break

            best_pair, best_freq = self.pair_freq.most_common(1)[0]
            if best_freq < 2:
                print(f"      最高频pair频率仅{best_freq}，提前停止于第 {i} 次")
                break

            self.merge_pair(best_pair)

            # 进度显示
            if (i + 1) % 1000 == 0 or (i + 1) == num_merges:
                elapsed = time.time() - start_time
                progress = (i + 1) / num_merges * 100
                remaining = elapsed / (i + 1) * (num_merges - i - 1)
                print(f"      进度: {i + 1}/{num_merges} ({progress:.1f}%) | "
                      f"已用{elapsed:.0f}s | 预计还需{remaining:.0f}s | "
                      f"词汇量: {len(self.vocab)}")

        elapsed = time.time() - start_time
        print(f"      BPE 训练完成，最终词汇量: {len(self.vocab)}, "
              f"共合并: {len(self.vocab) - len(self.vocab) + num_merges} 次, "
              f"总耗时: {elapsed:.1f}s")

    def extract_bigrams(self):
        """从 BPE 结果中提取所有长度为 2 的 token（双字词），按频率排序"""
        print("[4/4] 提取双字词...")
        bigram_counter = Counter()
        for coup in self.couplets:
            for token in coup:
                if len(token) == 2:
                    bigram_counter[token] += 1
        print(f"      共提取 {len(bigram_counter)} 个不同双字词")
        return bigram_counter

    def save_results(self, output_file, top_n=1000):
        """
        保存前 N 个高频双字词。
        格式: 双字词\t频率
        该格式可直接被 O1compute_npmi.py 读取（取每行第一个字段）。
        """
        bigrams = self.extract_bigrams()
        top_bigrams = bigrams.most_common(top_n)

        with open(output_file, 'w', encoding='utf-8') as f:
            for word, freq in top_bigrams:
                f.write(f"{word}\t{freq}\n")

        print(f"\n前 {top_n} 个双字词已保存至: {output_file}")
        print("前 20 个双字词示例:")
        for i, (word, freq) in enumerate(top_bigrams[:20], 1):
            print(f"  {i}\t{word}\t{freq}")

        return top_bigrams


def main():
    # ========== 请修改为你的实际路径 ==========
    input_file = r"input\tang_poems_cleaned.txt"   # 每行一首诗，有标点
    output_file = r"output\BPE_couplet_top1000.txt"  # 输出前 1000 个双字词

    bpe = TangPoetryBPE(vocab_size=24000)
    poems = bpe.load_poems(input_file)
    bpe.build_couplets(poems)
    bpe.train()
    bpe.save_results(output_file, top_n=1000)
    print("\n全部完成。输出文件可直接作为 NPMI 计算的候选词输入。")


if __name__ == "__main__":
    main()