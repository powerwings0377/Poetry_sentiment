#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
唐诗情感分析系统 - 原始种子集 + 线性映射到[-1,1]版
- 实验5修改：每个时期独立训练，计算过程与大语料完全一致
"""

import os
import re
import math
from collections import defaultdict, Counter


class TangShiEmotionAnalyzer:
    def __init__(self, min_char_freq=50, min_bigram_freq=10):
        self.positive_seeds = {
            '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄',
            '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
            '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃',
            '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
            '圆', '满', '聚', '合', '逢', '遇', '成', '功',
            '春', '花', '新', '佳'
        }
        self.negative_seeds = {
            '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '戚',
            '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '怅',
            '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
            '黯', '淡', '昏', '暗', '断', '绝', '离', '别', '散', '逝',
            '亡', '惊', '恐', '惧', '忧', '痛', '怨',
            '寒', '凄', '惶', '惘'
        }

        self.min_char_freq = min_char_freq
        self.min_bigram_freq = min_bigram_freq

        # 统计数据
        self.total_couplets = 0
        self.char_couplet_cnt = Counter()
        self.bigram_couplet_cnt = Counter()
        self.cooccur_cnt = defaultdict(int)

        # 计算结果
        self.char_emotion = {}
        self.bigram_emotion = {}

        # 双字词表
        self.bigram_vocab = set()

    def load_bigram_vocab(self, filepath):
        print(f"加载双字词表: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word and len(word) == 2:
                    self.bigram_vocab.add(word)
        print(f"共加载 {len(self.bigram_vocab)} 个双字词")

    def load_poems(self, filepath):
        print(f"加载训练语料: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            poems = [line.strip() for line in f if line.strip()]
        print(f"共加载 {len(poems)} 首诗")
        return poems

    def load_poems_from_folder(self, folder_path):
        """从文件夹加载所有诗作"""
        print(f"从文件夹加载语料: {folder_path}")
        poems = []
        for fname in sorted(os.listdir(folder_path)):
            filepath = os.path.join(folder_path, fname)
            if os.path.isfile(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    poem = f.read().strip()
                    if poem:
                        poems.append(poem)
        print(f"共加载 {len(poems)} 首诗")
        return poems

    def split_into_couplets(self, poem):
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

    def reset_stats(self):
        """重置统计数据，用于新语料训练"""
        self.total_couplets = 0
        self.char_couplet_cnt.clear()
        self.bigram_couplet_cnt.clear()
        self.cooccur_cnt.clear()
        self.char_emotion.clear()
        self.bigram_emotion.clear()

    def train(self, poems):
        print("\n开始训练（统计联级窗口）...")
        self.reset_stats()
        valid_bigrams = self.bigram_vocab
        all_seeds = self.positive_seeds.union(self.negative_seeds)

        for idx, poem in enumerate(poems):
            if (idx + 1) % 5000 == 0:
                print(f"  处理进度: {idx + 1}/{len(poems)}")
            couplets = self.split_into_couplets(poem)
            for coup in couplets:
                self.total_couplets += 1
                chars_in_coup = set(coup)

                # 字符频次（按联内去重计数）
                for ch in chars_in_coup:
                    self.char_couplet_cnt[ch] += 1
                # 双字词频次（所有出现）
                for bg in valid_bigrams:
                    start = 0
                    while True:
                        idx2 = coup.find(bg, start)
                        if idx2 == -1:
                            break
                        self.bigram_couplet_cnt[bg] += 1
                        start = idx2 + 1

                # 字符与种子共现（按联内去重）
                for seed in chars_in_coup:
                    if seed in all_seeds:
                        for other_ch in chars_in_coup:
                            self.cooccur_cnt[(other_ch, seed)] += 1

                # 双字词与种子共现
                for bg in valid_bigrams:
                    if bg in coup:
                        for seed in chars_in_coup:
                            if seed in all_seeds:
                                self.cooccur_cnt[(bg, seed)] += 1

        print(f"总联数: {self.total_couplets}")
        print(f"出现字符数: {len(self.char_couplet_cnt)}")
        print(f"出现双字词数: {len(self.bigram_couplet_cnt)}")

        # 第一步：计算原始单字情感值（未映射）
        self.calculate_raw_char_emotions()
        # 第二步：根据原始值映射到[-1,1]
        self.map_char_emotions_to_minus1_1()
        # 第三步：计算双字词情感值（原始->映射->加单字）
        self.calculate_bigram_emotions()
        print("训练完成")

    def npmi(self, word, seed):
        if isinstance(word, str) and len(word) == 1:
            cnt_word = self.char_couplet_cnt.get(word, 0)
        else:
            cnt_word = self.bigram_couplet_cnt.get(word, 0)
        cnt_seed = self.char_couplet_cnt.get(seed, 0)
        cnt_both = self.cooccur_cnt.get((word, seed), 0)
        if cnt_word == 0 or cnt_seed == 0 or cnt_both == 0:
            return 0.0
        p_word = cnt_word / self.total_couplets
        p_seed = cnt_seed / self.total_couplets
        p_both = cnt_both / self.total_couplets
        try:
            pmi = math.log(p_both / (p_word * p_seed))
            npmi_val = pmi / (-math.log(p_both))
            return max(-1.0, min(1.0, npmi_val))
        except (ValueError, ZeroDivisionError):
            return 0.0

    def calculate_raw_char_emotions(self):
        """原始单字情感值 = (avg_NPMI(正种子) - avg_NPMI(负种子))/2，低频字为0"""
        print("计算原始单字情感值...")
        all_chars = set(self.char_couplet_cnt.keys())
        raw_emotion = {}
        low_freq_chars = 0
        for ch in all_chars:
            freq = self.char_couplet_cnt[ch]
            if freq < self.min_char_freq:
                raw_emotion[ch] = 0.0
                low_freq_chars += 1
                continue

            pos_sum = 0
            pos_cnt = 0
            for seed in self.positive_seeds:
                val = self.npmi(ch, seed)
                if val != 0:
                    pos_sum += val
                    pos_cnt += 1
            pos_avg = pos_sum / pos_cnt if pos_cnt > 0 else 0

            neg_sum = 0
            neg_cnt = 0
            for seed in self.negative_seeds:
                val = self.npmi(ch, seed)
                if val != 0:
                    neg_sum += val
                    neg_cnt += 1
            neg_avg = neg_sum / neg_cnt if neg_cnt > 0 else 0

            raw_emotion[ch] = (pos_avg - neg_avg) / 2.0

        self.raw_emotion = raw_emotion
        print(f"原始值计算完成，低频字（<{self.min_char_freq}）赋0: {low_freq_chars}")

    def map_char_emotions_to_minus1_1(self):
        """线性映射非低频字的原始值到[-1,1]，低频字保持0"""
        print("映射单字情感值到[-1,1]...")
        valid_chars = [ch for ch, freq in self.char_couplet_cnt.items() if freq >= self.min_char_freq]
        raw_values = [self.raw_emotion[ch] for ch in valid_chars]
        if not raw_values:
            print("警告：没有符合条件的非低频字，全部设为0")
            for ch in self.char_couplet_cnt:
                self.char_emotion[ch] = 0.0
            return

        raw_min = min(raw_values)
        raw_max = max(raw_values)
        print(f"原始值范围（非低频字）: [{raw_min:.6f}, {raw_max:.6f}]")

        mapped = {}
        for ch, raw in self.raw_emotion.items():
            freq = self.char_couplet_cnt[ch]
            if freq < self.min_char_freq:
                mapped[ch] = 0.0
            else:
                if raw_max == raw_min:
                    mapped[ch] = 0.0
                else:
                    mapped[ch] = -1.0 + 2.0 * (raw - raw_min) / (raw_max - raw_min)

        self.char_emotion = mapped
        print("单字情感值映射完成")

    def calculate_bigram_emotions(self):
        """计算双字词情感值：
           1. 原始值 = npmi_part（基于种子集）
           2. 对非低频原始值线性映射到[-1,1]
           3. 最终值 = 映射后npmi + (char1+char2)
        """
        print("计算双字词情感值...")

        # 第一步：计算原始 npmi_part
        raw_npmi = {}
        valid_bigrams = []

        for bg in self.bigram_vocab:
            freq = self.bigram_couplet_cnt.get(bg, 0)
            if freq < self.min_bigram_freq:
                raw_npmi[bg] = 0.0
                continue

            pos_sum = 0
            pos_cnt = 0
            for seed in self.positive_seeds:
                val = self.npmi(bg, seed)
                if val != 0:
                    pos_sum += val
                    pos_cnt += 1
            pos_avg = pos_sum / pos_cnt if pos_cnt > 0 else 0

            neg_sum = 0
            neg_cnt = 0
            for seed in self.negative_seeds:
                val = self.npmi(bg, seed)
                if val != 0:
                    neg_sum += val
                    neg_cnt += 1
            neg_avg = neg_sum / neg_cnt if neg_cnt > 0 else 0

            raw_npmi[bg] = (pos_avg - neg_avg) / 2.0
            valid_bigrams.append(bg)

        # 第二步：线性映射原始值到[-1,1]
        mapped_npmi = {}
        if valid_bigrams:
            raw_values = [raw_npmi[bg] for bg in valid_bigrams]
            raw_min = min(raw_values)
            raw_max = max(raw_values)
            print(f"双字词原始NPMI范围（频次>={self.min_bigram_freq}）: [{raw_min:.6f}, {raw_max:.6f}]")

            if raw_max == raw_min:
                for bg in valid_bigrams:
                    mapped_npmi[bg] = 0.0
            else:
                for bg in valid_bigrams:
                    raw = raw_npmi[bg]
                    mapped = -1.0 + 2.0 * (raw - raw_min) / (raw_max - raw_min)
                    mapped_npmi[bg] = mapped
        else:
            print("警告：无双字词达到频次阈值，所有双字词映射值将为0")

        for bg in self.bigram_vocab:
            if bg not in mapped_npmi:
                mapped_npmi[bg] = 0.0

        # 第三步：结合单字值计算最终情感
        self.bigram_emotion.clear()
        for bg in self.bigram_vocab:
            c1, c2 = bg[0], bg[1]
            v1 = self.char_emotion.get(c1, 0.0)
            v2 = self.char_emotion.get(c2, 0.0)
            base = mapped_npmi[bg]
            self.bigram_emotion[bg] = base + (v1 + v2)

        print(f"双字词计算完成，共 {len(self.bigram_emotion)} 个")

    def analyze_poem(self, poem_text):
        couplets = self.split_into_couplets(poem_text)
        if not couplets:
            return 0.0
        total_emotion = 0.0
        for coup in couplets:
            covered = set()
            for bg, val in self.bigram_emotion.items():
                start = 0
                while True:
                    idx = coup.find(bg, start)
                    if idx == -1:
                        break
                    total_emotion += val
                    covered.add(idx)
                    covered.add(idx + 1)
                    start = idx + 1
            for i, ch in enumerate(coup):
                if i not in covered:
                    v = self.char_emotion.get(ch, 0.0)
                    if v != 0.0:
                        total_emotion += v
        return total_emotion / len(couplets)

    def get_bigram_emotion(self, bg):
        """获取指定双字词的情感值"""
        return self.bigram_emotion.get(bg, 0.0)

    def get_char_emotion(self, ch):
        """获取指定单字的情感值"""
        return self.char_emotion.get(ch, 0.0)


# ==================== 实验5：意象追踪（按时期独立训练） ====================
def experiment_5_bigram_tracking(period_root_folder, target_bigrams, bigram_vocab_path,
                                  output_file='意象追踪结果.txt',
                                  min_char_freq=50, min_bigram_freq=10):
    """
    实验5：意象追踪（每个时期独立训练，计算过程与大语料完全一致）
    输出格式与原代码一致
    """
    print("\n=== 实验5：意象追踪（按时期独立训练） ===")
    period_order = {'初唐': 1, '盛唐': 2, '中唐': 3, '晚唐': 4}

    # 收集所有时期
    periods = []
    for period_name in os.listdir(period_root_folder):
        period_folder = os.path.join(period_root_folder, period_name)
        if os.path.isdir(period_folder) and period_name in period_order:
            periods.append((period_name, period_folder))
    periods.sort(key=lambda x: period_order[x[0]])

    # 为每个时期独立训练分析器，获取目标意象的情感值
    # 结构: {意象: {时期: [情感值列表]}}
    results = {bg: {p[0]: [] for p in periods} for bg in target_bigrams}

    # 遍历每个时期，独立训练
    for period_name, folder in periods:
        print(f"\n{'='*50}")
        print(f"处理时期: {period_name}")
        print(f"{'='*50}")

        # 创建该时期的独立分析器
        period_analyzer = TangShiEmotionAnalyzer(min_char_freq=min_char_freq,
                                                  min_bigram_freq=min_bigram_freq)
        period_analyzer.load_bigram_vocab(bigram_vocab_path)

        # 加载该时期语料
        period_poems = period_analyzer.load_poems_from_folder(folder)

        if not period_poems:
            print(f"  警告: {period_name} 文件夹中没有有效诗作")
            continue

        # 独立训练（完整流程：统计→NPMI→映射→双字词计算）
        period_analyzer.train(period_poems)

        # 获取该时期目标意象的情感值
        for bg in target_bigrams:
            emotion_val = period_analyzer.get_bigram_emotion(bg)
            # 如果该时期该意象有情感值（非0），记录
            # 注意：即使为0也记录，因为可能是真实计算结果
            results[bg][period_name] = [emotion_val]  # 用列表保持与原结构一致

            freq = period_analyzer.bigram_couplet_cnt.get(bg, 0)
            print(f"  {bg}: 联内频次={freq}, 情感值={emotion_val:.4f}")

    # 保存结果（格式与原代码一致）
    with open(output_file, 'w', encoding='utf-8') as f:
        # 表头：5列
        f.write("意象\t时期\t出现次数\t平均情感值\t标准差\n")

        for bg in target_bigrams:
            for period_name, _ in periods:
                values = results[bg][period_name]
                count = len(values)
                if count > 0 and values[0] != 0.0:
                    mean_val = values[0]  # 只有一个值
                    std_val = 0.0  # 单值标准差为0
                else:
                    mean_val = 0.0
                    std_val = 0.0
                f.write(f"{bg}\t{period_name}\t{count}\t{mean_val:.4f}\t{std_val:.4f}\n")
            f.write("\n")  # 意象间空行分隔

        # 写入详细数据（每个时期独立训练后的意象值）
        f.write("\n\n=== 详细数据（每个时期独立训练结果） ===\n")
        for bg in target_bigrams:
            f.write(f"\n【{bg}】\n")
            for period_name, _ in periods:
                values = results[bg][period_name]
                if values:
                    val = values[0]
                    f.write(f"  {period_name}: 情感值={val:.4f}\n")
                else:
                    f.write(f"  {period_name}: 未出现/无值\n")

    print(f"\n意象追踪结果已保存到 {output_file}")
    return results


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("唐诗情感分析系统 - 意象追踪（按时期独立训练版）")
    print("每个时期独立进行完整的NPMI计算流程")
    print("=" * 60)

    # 实验5：按时期独立训练
    target_bigrams = ['明月', '春风', '秋风', '孤舟', '断肠', '落花']
    period_root = r'I:\U-个人\个人\0-我的成果\我的论文\论文-22-古诗文情感AHCI\语料\按时期'
    bigram_vocab_path = r'res\LIST.txt'

    experiment_5_bigram_tracking(
        period_root_folder=period_root,
        target_bigrams=target_bigrams,
        bigram_vocab_path=bigram_vocab_path,
        output_file='意象追踪结果.txt',
        min_char_freq=50,
        min_bigram_freq=10
    )

    print("\n所有任务完成！")


if __name__ == "__main__":
    main()