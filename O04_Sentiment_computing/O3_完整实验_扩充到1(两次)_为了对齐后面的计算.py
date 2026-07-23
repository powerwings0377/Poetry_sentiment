#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
唐诗情感分析系统 - 原始种子集 + 线性映射到[-1,1]版
- 原始单字情感值：使用正负种子集计算 (pos_avg - neg_avg)/2，低频字(联频<50)=0
- 输出原始文件，找到max/min，线性映射到[-1,1]，低频字仍为0
- 双字词情感值计算分三步：
    1. 计算原始 NPMI 部分 = (avg_NPMI(正种子)-avg_NPMI(负种子))/2，低频词(联频<10)=0
    2. 将原始 NPMI 线性映射到[-1,1]
    3. 最终值 = 映射后 NPMI + (char1+char2 如果两字同号 else 0)
- 诗级情感归一化：分母 = 联数（相邻两句合并为一联）
- 允许重叠匹配
"""

#没有用这个，最终选择了O1无F1的。因为我的F1不高。

import os
import re
import math
from collections import defaultdict, Counter


class TangShiEmotionAnalyzer:
    def __init__(self, min_char_freq=50, min_bigram_freq=10):
        # 积极种子字
        # self.positive_seeds = {
        #     '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄', '英',
        #     '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
        #     '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃', '冲',
        #     '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
        #     '圆', '满', '聚', '合', '逢', '遇', '得', '成', '功', '就'
        # }
        # （删除了 英、冲、就、得，增加了 春、花、新、佳）
        self.positive_seeds = {
            '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄',
            '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
            '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃',
            '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
            '圆', '满', '聚', '合', '逢', '遇', '成', '功',
            '春', '花', '新', '佳'
        }
        # 消极种子字
        # self.negative_seeds = {
        #     '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '戚',
        #     '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '怅',
        #     '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
        #     '黯', '淡', '昏', '暗', '寥', '茫', '渺', '幽',
        #     '断', '绝', '离', '别', '散', '逝', '亡', '惊', '恐', '惧',
        #     '忧', '痛', '怨'
        # }
        # （删除了 幽、寥、茫、渺，增加了 寒、凄、惶、惘）
        self.negative_seeds = {
            '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '戚',
            '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '怅',
            '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
            '黯', '淡', '昏', '暗', '断', '绝', '离', '别', '散', '逝',
            '亡', '惊', '恐', '惧', '忧', '痛', '怨',
            '寒', '凄', '惶', '惘'
        }

        # self.positive_seeds = {
        #     '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄', '英',
        #     '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
        #     '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃', '冲',
        #     '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
        #     '圆', '满', '聚', '合', '逢', '遇', '得', '成', '功', '就'  # 好
        # }
        #
        # self.negative_seeds = {
        #     '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '戚',
        #     '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '怅',
        #     '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
        #     '黯', '淡', '昏', '暗', '寥', '茫', '渺', '幽',
        #     '断', '绝', '离', '别', '散', '逝', '亡', '惊', '恐', '惧',
        #     '忧', '痛', '怨'
        # }

        # self.positive_seeds = {
        #     '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄', '英',
        #     '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
        #     '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃', '冲',
        #     '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
        #     '圆', '满', '聚', '合', '逢', '遇', '得', '成', '功', '就' #好
        # }
        #
        #
        # self.negative_seeds = {
        #     '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '怅',
        #     '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '困',
        #     '寒', '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
        #     '黯', '昏', '暗', '寥', '茫', '渺', '幽', '晦', '冥', '残',
        #     '断', '绝', '离', '逝', '亡', '灭', '破', '碎', '怯', '呜'
        # }

        self.min_char_freq = min_char_freq
        self.min_bigram_freq = min_bigram_freq  # 新增：双字词低频阈值

        # 统计数据
        self.total_couplets = 0
        self.char_couplet_cnt = Counter()
        self.bigram_couplet_cnt = Counter()
        self.cooccur_cnt = defaultdict(int)

        # 计算结果
        self.char_emotion = {}  # 最终使用的扩展后单字情感值
        self.bigram_emotion = {}  # 最终使用的双字词情感值（映射后+同号加成）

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

    def train(self, poems):
        print("\n开始训练（统计联级窗口）...")
        self.char_couplet_cnt.clear()
        self.bigram_couplet_cnt.clear()
        self.cooccur_cnt.clear()
        self.total_couplets = 0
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
        # 第三步：计算双字词情感值（原始->映射->加同号单字）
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

        # 保存原始值文件（只输出非低频字，即联频>=min_char_freq）
        with open('单字情感值_原始.txt', 'w', encoding='utf-8') as f:
            f.write("单字\t原始情感值\t联频\n")
            for ch, val in sorted(raw_emotion.items(), key=lambda x: x[1], reverse=True):
                freq = self.char_couplet_cnt[ch]
                if freq >= self.min_char_freq:
                    f.write(f"{ch}\t{val:.6f}\t{freq}\n")
        print(f"已保存 单字情感值_原始.txt")
        self.raw_emotion = raw_emotion
        print(f"原始值计算完成，低频字（<{self.min_char_freq}）赋0: {low_freq_chars}")

    def map_char_emotions_to_minus1_1(self):
        """线性映射非低频字的原始值到[-1,1]，低频字保持0"""
        print("映射单字情感值到[-1,1]...")
        # 收集所有非低频字的原始值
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

        # 保存扩展后文件
        with open('单字情感值_扩展后.txt', 'w', encoding='utf-8') as f:
            f.write("单字\t扩展后情感值\t原始值\t联频\n")
            for ch, val in sorted(mapped.items(), key=lambda x: x[1], reverse=True):
                freq = self.char_couplet_cnt[ch]
                raw = self.raw_emotion.get(ch, 0.0)
                f.write(f"{ch}\t{val:.6f}\t{raw:.6f}\t{freq}\n")
        print("已保存 单字情感值_扩展后.txt")

        self.char_emotion = mapped
        print("单字情感值映射完成")

    def calculate_bigram_emotions(self):
        """计算双字词情感值：
           1. 原始值 = npmi_part（基于种子集）
           2. 对非低频原始值线性映射到[-1,1]
           3. 最终值 = 映射后npmi + (char1+char2 如果同号 else 0)
        """
        print("计算双字词情感值...")

        # ---------- 第一步：计算原始 npmi_part ----------
        raw_npmi = {}  # 存储原始值（未映射）
        valid_bigrams = []  # 频次达标的双字词

        for bg in self.bigram_vocab:
            freq = self.bigram_couplet_cnt.get(bg, 0)
            if freq < self.min_bigram_freq:
                raw_npmi[bg] = 0.0
                continue

            # 计算 pos_avg
            pos_sum = 0
            pos_cnt = 0
            for seed in self.positive_seeds:
                val = self.npmi(bg, seed)
                if val != 0:
                    pos_sum += val
                    pos_cnt += 1
            pos_avg = pos_sum / pos_cnt if pos_cnt > 0 else 0

            # 计算 neg_avg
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

        # 保存原始值文件
        with open('双字词情感值_原始.txt', 'w', encoding='utf-8') as f:
            f.write("双字词\t原始NPMI值\t联内出现频次\n")
            for bg, val in sorted(raw_npmi.items(), key=lambda x: x[1], reverse=True):
                freq = self.bigram_couplet_cnt.get(bg, 0)
                f.write(f"{bg}\t{val:.6f}\t{freq}\n")
        print("已保存 双字词情感值_原始.txt")

        # ---------- 第二步：线性映射原始值到[-1,1] ----------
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

        # 低频词映射后仍为0
        for bg in self.bigram_vocab:
            if bg not in mapped_npmi:
                mapped_npmi[bg] = 0.0

        # ---------- 第三步：结合单字值计算最终情感 ----------
        self.bigram_emotion.clear()
        for bg in self.bigram_vocab:
            c1, c2 = bg[0], bg[1]
            v1 = self.char_emotion.get(c1, 0.0)
            v2 = self.char_emotion.get(c2, 0.0)
            base = mapped_npmi[bg]
            if v1 * v2 > 0:
                self.bigram_emotion[bg] = base + (v1 + v2)
            else:
                self.bigram_emotion[bg] = base + (v1 + v2)

        print(f"双字词计算完成，共 {len(self.bigram_emotion)} 个")

    def analyze_poem(self, poem_text):
        couplets = self.split_into_couplets(poem_text)
        if not couplets:
            return 0.0
        total_emotion = 0.0
        for coup in couplets:
            covered = set()
            # 先匹配双字词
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
            # 再匹配未覆盖的单字
            for i, ch in enumerate(coup):
                if i not in covered:
                    v = self.char_emotion.get(ch, 0.0)
                    if v != 0.0:
                        total_emotion += v
        return total_emotion / len(couplets)

    def save_emotion_dicts(self):
        # 保存最终扩展后的双字词情感值（改名为 O2 期望的文件名）
        with open('双字词情感值_扩展_加单个.txt', 'w', encoding='utf-8') as f:
            f.write("双字词\t情感值\n")
            for bg, val in sorted(self.bigram_emotion.items(), key=lambda x: x[1], reverse=True):
                f.write(f"{bg}\t{val:.6f}\n")
        print("已保存 双字词情感值_扩展_加单个.txt")

        # 保存计算说明（更新说明文字）
        with open('计算说明.txt', 'w', encoding='utf-8') as f:
            f.write("流程：\n")
            f.write("1. 基于正负种子集计算单字原始值 = (avg_NPMI(正)-avg_NPMI(负))/2\n")
            f.write("2. 低频字(联频<50)原始值=0\n")
            f.write("3. 非低频字原始值线性映射到[-1,1]\n")
            f.write("4. 双字词原始值 = (avg_NPMI(正)-avg_NPMI(负))/2，低频词(联内出现<10)原始值=0\n")
            f.write("5. 双字词原始值线性映射到[-1,1]\n")
            f.write("6. 双字词最终值 = 映射后npmi + (char1+char2 如果同号 else 0)\n")
            f.write("7. 诗级情感 = 总情感 / 联数\n")
        print("已保存 计算说明.txt")


# ==================== 实验函数 ====================
def experiment_3_poet_comparison(analyzer, poet_root_folder, output_file='诗人对比结果.txt'):
    """
    实验3：诗人风格对比
    修改：增加详情区，格式与 O1 一致，计算方法不变
    """
    print("\n=== 实验3：诗人风格对比 ===")
    results = []
    all_poem_details = {}  # 存储每个诗人的详情

    for poet_name in os.listdir(poet_root_folder):
        poet_folder = os.path.join(poet_root_folder, poet_name)
        if not os.path.isdir(poet_folder):
            continue

        print(f"分析诗人: {poet_name}")
        poems = []
        filenames = []  # 记录文件名
        for fname in os.listdir(poet_folder):
            filepath = os.path.join(poet_folder, fname)
            if os.path.isfile(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    poem = f.read().strip()
                    if poem:
                        poems.append(poem)
                        filenames.append(fname)

        if not poems:
            print(f"  警告: {poet_name} 文件夹中没有有效诗作，已跳过")
            continue

        emotions = [analyzer.analyze_poem(p) for p in poems]
        mean_val = sum(emotions) / len(emotions)
        std_val = math.sqrt(sum((x - mean_val) ** 2 for x in emotions) / len(emotions))
        pos_ratio = sum(1 for e in emotions if e > 0) / len(emotions) * 100
        neg_ratio = sum(1 for e in emotions if e < 0) / len(emotions) * 100
        results.append((poet_name, len(poems), mean_val, std_val, max(emotions), min(emotions), pos_ratio, neg_ratio))
        all_poem_details[poet_name] = list(zip(filenames, emotions))
        print(f"  诗作数:{len(poems)} 平均情感:{mean_val:.4f}")

    if not results:
        print("未找到任何诗人的有效诗作，诗人对比终止。")
        return

    with open(output_file, 'w', encoding='utf-8') as f:
        # 主表
        f.write("诗人\t诗作数\t平均情感值\t标准差\t最大值\t最小值\t积极诗%\t消极诗%\n")
        for r in results:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]:.4f}\t{r[3]:.4f}\t{r[4]:.4f}\t{r[5]:.4f}\t{r[6]:.1f}\t{r[7]:.1f}\n")

        # 详情区（O2 需要这个！）
        f.write("\n\n=== 详细诗作情感值 ===\n")
        for poet_name, details in all_poem_details.items():
            f.write(f"\n【{poet_name}】\n")
            # 按情感值降序排列
            for filename, emotion in sorted(details, key=lambda x: x[1], reverse=True):
                f.write(f"{filename}\t{emotion:.4f}\n")

    print(f"诗人对比结果已保存到 {output_file}")


def experiment_4_temporal_analysis(analyzer, period_root_folder, output_file='时序分析结果.txt'):
    """
    实验4：时序分析
    修改：增加详情区，格式与 O1 一致，计算方法不变
    """
    print("\n=== 实验4：时序分析 ===")
    period_order = {'初唐': 1, '盛唐': 2, '中唐': 3, '晚唐': 4}
    results = []
    all_poem_details = {}  # 存储每个时期的详情

    for period_name in os.listdir(period_root_folder):
        period_folder = os.path.join(period_root_folder, period_name)
        if not os.path.isdir(period_folder) or period_name not in period_order:
            continue

        print(f"分析时期: {period_name}")
        poems = []
        filenames = []  # 记录文件名
        for fname in os.listdir(period_folder):
            filepath = os.path.join(period_folder, fname)
            if os.path.isfile(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    poem = f.read().strip()
                    if poem:
                        poems.append(poem)
                        filenames.append(fname)

        if not poems:
            print(f"  警告: {period_name} 文件夹中没有有效诗作，已跳过")
            continue

        emotions = [analyzer.analyze_poem(p) for p in poems]
        mean_val = sum(emotions) / len(emotions)
        std_val = math.sqrt(sum((x - mean_val) ** 2 for x in emotions) / len(emotions))
        pos_ratio = sum(1 for e in emotions if e > 0) / len(emotions) * 100
        neg_ratio = sum(1 for e in emotions if e < 0) / len(emotions) * 100
        results.append(
            (period_name, period_order[period_name], len(poems), mean_val, std_val, max(emotions), min(emotions),
             pos_ratio, neg_ratio))
        all_poem_details[period_name] = list(zip(filenames, emotions))
        print(f"  诗作数:{len(poems)} 平均情感:{mean_val:.4f}")

    if not results:
        print("未找到任何时期的有效诗作，时序分析终止。")
        return

    results.sort(key=lambda x: x[1])

    with open(output_file, 'w', encoding='utf-8') as f:
        # 主表
        f.write("时期\t诗作数\t平均情感值\t标准差\t最大值\t最小值\t积极诗%\t消极诗%\n")
        for r in results:
            f.write(f"{r[0]}\t{r[2]}\t{r[3]:.4f}\t{r[4]:.4f}\t{r[5]:.4f}\t{r[6]:.4f}\t{r[7]:.1f}\t{r[8]:.1f}\n")

        # 详情区（O2 需要这个！）
        f.write("\n\n=== 详细诗作情感值 ===\n")
        for period_name, details in all_poem_details.items():
            f.write(f"\n【{period_name}】\n")
            # 按情感值降序排列
            for filename, emotion in sorted(details, key=lambda x: x[1], reverse=True):
                f.write(f"{filename}\t{emotion:.4f}\n")

    print(f"时序分析结果已保存到 {output_file}")


# ==================== 实验5：意象追踪（已修改，加入标准差） ====================
def experiment_5_bigram_tracking(analyzer, period_root_folder, target_bigrams, output_file='意象追踪结果.txt'):
    """
    实验5：意象追踪（指定双字词在各时期的情感变化）
    修改：增加标准差计算，输出5列（意象、时期、出现次数、平均情感值、标准差）
          格式与 O1 一致（意象间用空行分隔）
    """
    print("\n=== 实验5：意象追踪 ===")
    period_order = {'初唐': 1, '盛唐': 2, '中唐': 3, '晚唐': 4}

    # 收集所有时期
    periods = []
    for period_name in os.listdir(period_root_folder):
        period_folder = os.path.join(period_root_folder, period_name)
        if os.path.isdir(period_folder) and period_name in period_order:
            periods.append((period_name, period_folder))
    periods.sort(key=lambda x: period_order[x[0]])

    # 初始化结果结构：每个意象在每个时期存储一个列表（所有情感值）
    results = {bg: {p[0]: [] for p in periods} for bg in target_bigrams}

    # 遍历每个时期
    for period_name, folder in periods:
        print(f"处理时期: {period_name}")

        # 加载该时期所有诗
        poems = []
        for fname in os.listdir(folder):
            filepath = os.path.join(folder, fname)
            if os.path.isfile(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    poem = f.read().strip()
                    if poem:
                        poems.append(poem)

        if not poems:
            print(f"  警告: {period_name} 文件夹中没有有效诗作")
            continue

        # 对每个目标意象，收集包含该意象的诗的情感值
        for bg in target_bigrams:
            emotion_values = []
            for poem in poems:
                if bg in poem:  # 诗中包含该意象
                    emotion_values.append(analyzer.analyze_poem(poem))

            results[bg][period_name] = emotion_values
            if emotion_values:
                mean_val = sum(emotion_values) / len(emotion_values)
                print(f"  {bg}: 出现{len(emotion_values)}次, 平均{mean_val:.4f}")
            else:
                print(f"  {bg}: 未出现")

    # 保存结果（包含标准差）
    with open(output_file, 'w', encoding='utf-8') as f:
        # 表头：5列
        f.write("意象\t时期\t出现次数\t平均情感值\t标准差\n")

        for bg in target_bigrams:
            for period_name, _ in periods:
                values = results[bg][period_name]
                count = len(values)
                if count > 0:
                    mean_val = sum(values) / count
                    # 计算标准差（总体标准差，分母为n）
                    std_val = math.sqrt(sum((x - mean_val) ** 2 for x in values) / count)
                else:
                    mean_val = 0.0
                    std_val = 0.0
                f.write(f"{bg}\t{period_name}\t{count}\t{mean_val:.4f}\t{std_val:.4f}\n")
            f.write("\n")  # 意象间空行分隔

        # 写入详细诗作（可选，但 O2 不需要读取这部分）
        f.write("\n\n=== 详细诗作 ===\n")
        for bg in target_bigrams:
            f.write(f"\n【{bg}】\n")
            for period_name, _ in periods:
                values = results[bg][period_name]
                if values:
                    mean_val = sum(values) / len(values)
                    std_val = math.sqrt(sum((x - mean_val) ** 2 for x in values) / len(values))
                    f.write(f"  {period_name}: 出现{len(values)}次, 平均{mean_val:.4f}, 标准差{std_val:.4f}\n")
                    # 可选：列出每个值
                    for i, v in enumerate(values):
                        f.write(f"    {i + 1}. {v:.4f}\n")

    print(f"意象追踪结果已保存到 {output_file}")
    return results


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("唐诗情感分析系统 - 原始种子集 + 线性映射到[-1,1]版")
    print("单字原始值 = (avg_NPMI(正种子) - avg_NPMI(负种子))/2")
    print("生僻字（联频<50）原始值=0")
    print("然后线性映射所有非低频字到[-1,1]")
    print("双字词原始NPMI值先映射到[-1,1]，再根据单字同号条件加上单字值之和")
    print("归一化：总分 / 联数")
    print("=" * 60)

    # 可以调整 min_bigram_freq 参数，此处设为10
    analyzer = TangShiEmotionAnalyzer(min_char_freq=50, min_bigram_freq=10)

    # 请修改为实际路径
    analyzer.load_bigram_vocab(r'res\LIST.txt')
    train_poems = analyzer.load_poems(r'res\tang_poems_cleaned.txt')
    analyzer.train(train_poems)
    analyzer.save_emotion_dicts()

    # 实验3
    experiment_3_poet_comparison(analyzer, r'I:\U-个人\个人\0-我的成果\我的论文\论文-22-古诗文情感AHCI\语料\按诗人',
                                 '诗人对比结果.txt')
    # 实验4
    experiment_4_temporal_analysis(analyzer, r'I:\U-个人\个人\0-我的成果\我的论文\论文-22-古诗文情感AHCI\语料\按时期',
                                   '时序分析结果.txt')
    # # 实验5
    # target_bigrams = ['明月', '春风', '秋风', '孤舟', '断肠', '杨柳']
    # experiment_5_bigram_tracking(analyzer, r'I:\U-个人\个人\0-我的成果\我的论文\论文-22-古诗文情感AHCI\语料\按时期',
    #                              target_bigrams, '意象追踪结果.txt')

    print("\n所有任务完成！")


if __name__ == "__main__":
    main()