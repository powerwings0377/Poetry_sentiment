# -*- coding: utf-8 -*-
import re
from collections import defaultdict

def extract_words(text):
    """
    从文本中提取所有双字纯中文词（去重）
    """
    # 按常见分隔符切分
    tokens = re.split(r'[，、, \t\n\r；;]+', text)
    words = []
    for t in tokens:
        t = t.strip()
        # 去除首尾的标点（书名号、引号、括号等）
        t = t.strip('\"\'“”‘’《》〈〉（）()[]【】')
        # 保留长度为2且均为汉字的词
        if len(t) == 2 and all('\u4e00' <= c <= '\u9fff' for c in t):
            words.append(t)
    return list(set(words))  # 论文内部去重

def parse_papers(filepath):
    """
    解析文件，返回列表：[(作者, 论文标题, 词列表), ...]
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    papers = []
    current_author = None
    current_title = None
    current_text = []

    for line in lines:
        line = line.rstrip('\n')
        # 匹配新论文开始行，如 "1、《唐诗三百首》..._葛四嘉"
        match = re.match(r'^(\d+)、', line)
        if match:
            # 保存前一篇论文
            if current_title is not None:
                words = extract_words(''.join(current_text))
                papers.append((current_author, current_title, words))
            # 解析新论文
            rest = line[match.end():]  # 去掉 "数字、"
            if '_' in rest:
                # 按最后一个 '_' 分割，以防标题中有下划线
                parts = rest.rsplit('_', 1)
                title = parts[0].strip()
                author = parts[1].strip()
            else:
                title = rest.strip()
                author = "未知"
            current_author = author
            current_title = title
            current_text = []
        else:
            if current_title is not None:
                current_text.append(line)

    # 处理最后一篇论文
    if current_title is not None:
        words = extract_words(''.join(current_text))
        papers.append((current_author, current_title, words))

    return papers

def main():
    input_file = "input/硕士意象词初步统计.txt"   # 请根据实际路径修改
    output_file = "resO2意象词统计结果.txt"

    papers = parse_papers(input_file)

    # 构建 词 -> 论文标识列表 的映射
    word_to_papers = defaultdict(list)
    for author, title, words in papers:
        # 构造论文标识：作者《论文名》（若原标题已有书名号则保留原样）
        if title.startswith('《') and title.endswith('》'):
            paper_id = f"{author}{title}"
        else:
            paper_id = f"{author}《{title}》"
        for w in words:
            # 同一篇论文只计一次
            if paper_id not in word_to_papers[w]:
                word_to_papers[w].append(paper_id)

    # 生成结果列表，按来源论文数降序，再按词排序
    items = []
    for word, plist in word_to_papers.items():
        items.append((word, len(plist), '；'.join(plist)))
    items.sort(key=lambda x: (-x[1], x[0]))

    # 写入输出文件（制表符分隔，便于导入Excel）
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("No.\t双字意象词\t来源论文数\t来源论文\n")
        for idx, (word, cnt, pstr) in enumerate(items, 1):
            f.write(f"{idx}\t{word}\t{cnt}\t{pstr}\n")

    print(f"统计完成，结果已保存至 {output_file}")

if __name__ == "__main__":
    main()