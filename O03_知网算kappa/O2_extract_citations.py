#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从Word表格中提取指定词的文献引用信息

用法:
    python extract_citations.py <汇总.docx路径>

如果没有提供路径，程序会提示输入。
结果会输出到控制台，并保存为同目录下的 "文献引用结果.csv"。
"""

import sys
import csv
import os
from docx import Document


# ==================== 查询词列表（150个） ====================
SEARCH_WORDS = [
    "鹦鹉", "芙蓉", "鸳鸯", "濛濛", "迢递", "兄弟", "巫峡", "蛾眉", "逍遥",
    "杳杳", "消息", "感激", "烽火", "纵横", "携手", "洞庭", "笙歌", "尘埃",
    "读书", "桃源", "衣裳", "辛苦", "波涛", "依依", "忘机", "池塘", "千里",
    "光辉", "南北", "苍苔", "别离", "霄汉", "岐路", "路岐", "昨夜", "车马",
    "少年", "酒杯", "登临", "太平", "杯酒", "北阙", "异乡", "忆昔", "悠然",
    "昨日", "绿苔", "依旧", "功成", "生死", "江湖", "生涯", "双双", "平生",
    "白发", "可惜", "童子", "细雨", "朱门", "宾客", "相思", "三尺", "今朝",
    "路傍", "河汉", "古木", "今宵", "双飞", "九重", "鸟飞", "人间", "丹青",
    "浮云", "昔年", "望乡", "一杯", "物外", "三千", "时节", "道士", "高楼",
    "华发", "门外", "君恩", "孤城", "溪水", "经年", "苍生", "楚客", "春色",
    "草色", "中原", "回头", "青松", "相见", "关山", "头白", "无力", "庭前",
    "东海", "九天", "秋风", "云雨", "永日", "明朝", "深处", "重阳", "风波",
    "东风", "万重", "东方", "日夕", "相寻", "五月", "满地", "家家", "远客",
    "独自", "万年", "路长", "仙人", "城南", "清风", "风霜", "行人", "城下",
    "白玉", "微风", "一朝", "山下", "月中", "黄云", "此生", "一言", "长生",
    "青天", "日落", "愁人", "明年", "行客", "人家", "朝来", "水中", "明日",
    "千山", "水上", "风清", "一日", "一时", "风云"
]
# ============================================================


def extract_citations(doc_path, word_list):
    """
    遍历Word文档所有表格，提取指定词的文献引用信息。
    返回: {词: [{evidence, citation, table_index, row_index}, ...]}
    """
    doc = Document(doc_path)
    result = {word: [] for word in word_list}
    total_rows = 0

    for table_idx, table in enumerate(doc.tables):
        # 跳过第一行表头
        for row_idx, row in enumerate(table.rows[1:], start=2):
            cells = row.cells
            if len(cells) < 4:
                continue

            total_rows += 1
            word = cells[0].text.strip()
            is_found = cells[1].text.strip()
            evidence = cells[2].text.strip()
            citation = cells[3].text.strip()

            # 只保留：在查询列表中 + 已搜到（第二列为"是"） + 有文献内容
            if word in result and is_found == "是" and citation:
                result[word].append({
                    "evidence": evidence,
                    "citation": citation,
                    "table_index": table_idx,
                    "row_index": row_idx
                })

    print(f"扫描完成：共 {len(doc.tables)} 个表格，{total_rows} 行数据。\n")
    return result


def print_to_console(results):
    """将结果打印到控制台"""
    found_words = 0
    not_found = []
    total_records = 0

    for word in SEARCH_WORDS:
        records = results[word]
        print(f"【{word}】")

        if not records:
            print("  状态: 未找到")
            not_found.append(word)
        else:
            found_words += 1
            total_records += len(records)
            print(f"  状态: 找到 {len(records)} 条记录")
            for i, rec in enumerate(records, 1):
                print(f"\n  记录 {i} (表格{rec['table_index']}, 第{rec['row_index']}行)")
                print(f"    证据: {rec['evidence']}")
                print(f"    文献: {rec['citation']}")
        print()

    print("=" * 60)
    print(f"统计: 查询 {len(SEARCH_WORDS)} 个词 | 命中 {found_words} 个 | 共 {total_records} 条记录")
    if not_found:
        print(f"未找到 ({len(not_found)} 个): {', '.join(not_found)}")
    print("=" * 60)


def save_to_csv(results, csv_path):
    """将结果保存为CSV文件，方便Excel打开"""
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['查询词', '记录序号', '所在表格', '所在行', '证据简录', '文献引用信息'])

        for word in SEARCH_WORDS:
            records = results[word]
            if not records:
                writer.writerow([word, '-', '-', '-', '未找到', '-'])
            else:
                for i, rec in enumerate(records, 1):
                    writer.writerow([
                        word,
                        i,
                        rec['table_index'],
                        rec['row_index'],
                        rec['evidence'],
                        rec['citation']
                    ])

    print(f"\nCSV 已保存: {os.path.abspath(csv_path)}")


def main():
    # 获取文档路径

    doc_path = r'input/汇总.docx'
    print(f"正在读取: {doc_path}")
    print(f"查询词数: {len(SEARCH_WORDS)}\n")

    # 提取数据
    results = extract_citations(doc_path, SEARCH_WORDS)

    # 输出到控制台
    print_to_console(results)

    # 保存到CSV（与文档同目录）
    csv_path = r"output/文献引用结果.csv"
    save_to_csv(results, csv_path)
    print("完成。")


if __name__ == "__main__":
    main()