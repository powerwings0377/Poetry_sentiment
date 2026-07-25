# 读取文件
file_path = "单字情感值.txt"

positive_seeds = {
    '欢', '乐', '喜', '笑', '欣', '愉', '悦', '畅', '骄',
    '怡', '悠', '旷', '兴', '安', '和', '暖', '晴', '芳', '馨',
    '壮', '豪', '雄', '奔', '腾', '飞', '扬', '驰', '跃',
    '清', '明', '朗', '秀', '丽', '艳', '华', '荣', '茂', '盛',
    '圆', '满', '聚', '合', '逢', '遇', '成', '功',
    '春', '花', '新', '佳'
}

negative_seeds = {
    '愁', '悲', '哀', '泣', '泪', '苦', '恨', '伤', '惨', '戚',
    '寂', '寞', '孤', '独', '憔', '悴', '倦', '疲', '惆', '怅',
    '冷', '凉', '萧', '瑟', '凋', '零', '落', '枯', '死',
    '黯', '淡', '昏', '暗', '断', '绝', '离', '别', '散', '逝',
    '亡', '惊', '恐', '惧', '忧', '痛', '怨',
    '寒', '凄', '惶', '惘'
}

try:
    # 读取文件
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 解析文件内容
    words = []
    for line in lines[1:]:  # 跳过标题行
        line = line.strip()
        if line:
            parts = line.split('\t')
            word, value = parts[0], parts[1]
            words.append((word, float(value)))

    # 找出不在种子词列表中的词
    other_words = [w for w in words if w[0] not in positive_seeds and w[0] not in negative_seeds]

    # 分别按情感值排序
    positive_others = sorted([w for w in other_words if w[1] > 0], key=lambda x: x[1], reverse=True)
    negative_others = sorted([w for w in other_words if w[1] < 0], key=lambda x: x[1])

    print("不在种子词列表中的词（前10个积极）：")
    for i, (word, value) in enumerate(positive_others[:10], 1):
        print(f"{i}. {word}: {value:.4f}")

    print(f"\n共找到 {len(positive_others)} 个积极词（不在种子列表中）")

    print("\n不在种子词列表中的词（前10个消极）：")
    if negative_others:
        for i, (word, value) in enumerate(negative_others[:60], 1):
            print(f"{i}. {word}: {value:.4f}")
        print(f"\n共找到 {len(negative_others)} 个消极词（不在种子列表中）")
    else:
        print("没有找到消极词")

except FileNotFoundError:
    print(f"找不到文件: {file_path}")
    print("请确保文件在当前目录下，或提供完整的文件路径")
except Exception as e:
    print(f"读取文件时出错: {e}")