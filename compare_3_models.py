#!/usr/bin/env python3
"""Compare OCR outputs from DeepSeek, Hunyuan, and Qwen models."""

import os
from difflib import SequenceMatcher
from collections import defaultdict
import json

def read_file(filepath):
    """Read file content, return empty string if file doesn't exist."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

def similarity(str1, str2):
    """Calculate similarity ratio between two strings."""
    return SequenceMatcher(None, str1, str2).ratio()

def get_file_stats(deepseek_text, hunyuan_text, qwen_text):
    """Get statistics for a single file comparison."""
    ds_hy_sim = similarity(deepseek_text, hunyuan_text)
    ds_qw_sim = similarity(deepseek_text, qwen_text)
    hy_qw_sim = similarity(hunyuan_text, qwen_text)

    return {
        'ds_length': len(deepseek_text),
        'hy_length': len(hunyuan_text),
        'qw_length': len(qwen_text),
        'ds_hy_similarity': round(ds_hy_sim * 100, 1),
        'ds_qw_similarity': round(ds_qw_sim * 100, 1),
        'hy_qw_similarity': round(hy_qw_sim * 100, 1),
        'avg_similarity': round((ds_hy_sim + ds_qw_sim + hy_qw_sim) / 3 * 100, 1)
    }

# Common files across all 3 models
common_files = [
    'insta_6005', 'multiB_3336', 'multiB_7198', 'multiB_8820', 'multiB_8871',
    'multiB_942', 'scan00080005', 'weixin_17693', 'weixin_19411', 'weixin_530', 'weixin_7952'
]

results = {}
total_stats = {
    'ds_hy_total_sim': 0,
    'ds_qw_total_sim': 0,
    'hy_qw_total_sim': 0,
    'ds_longer': 0,
    'hy_longer': 0,
    'qw_longer': 0
}

for filename in common_files:
    ds_text = read_file(f'output/deepseek/whole_image/{filename}.txt')
    hy_text = read_file(f'output/hunyuan/handwriting/whole_image/{filename}.txt')
    qw_text = read_file(f'output/qwen/{filename}.txt')

    stats = get_file_stats(ds_text, hy_text, qw_text)
    results[filename] = {
        'deepseek': ds_text,
        'hunyuan': hy_text,
        'qwen': qw_text,
        'stats': stats
    }

    total_stats['ds_hy_total_sim'] += stats['ds_hy_similarity']
    total_stats['ds_qw_total_sim'] += stats['ds_qw_similarity']
    total_stats['hy_qw_total_sim'] += stats['hy_qw_similarity']

    if stats['ds_length'] > stats['hy_length'] and stats['ds_length'] > stats['qw_length']:
        total_stats['ds_longer'] += 1
    elif stats['hy_length'] > stats['ds_length'] and stats['hy_length'] > stats['qw_length']:
        total_stats['hy_longer'] += 1
    elif stats['qw_length'] > stats['ds_length'] and stats['qw_length'] > stats['hy_length']:
        total_stats['qw_longer'] += 1

num_files = len(common_files)
total_stats['ds_hy_avg'] = round(total_stats['ds_hy_total_sim'] / num_files, 1)
total_stats['ds_qw_avg'] = round(total_stats['ds_qw_total_sim'] / num_files, 1)
total_stats['hy_qw_avg'] = round(total_stats['hy_qw_total_sim'] / num_files, 1)

# Save results
with open('/tmp/three_model_comparison.json', 'w', encoding='utf-8') as f:
    json.dump({
        'total_stats': total_stats,
        'results': results
    }, f, ensure_ascii=False, indent=2)

# Generate report
print("=" * 80)
print("三模型OCR对比报告 (DeepSeek vs Hunyuan vs Qwen)")
print("=" * 80)
print()

print("## 📊 总体统计\n")
print(f"| 指标 | 数值 |")
print(f"|------|------|")
print(f"| **总文件数** | {num_files} |")
print(f"| **DeepSeek-Hunyuan平均相似度** | {total_stats['ds_hy_avg']}% |")
print(f"| **DeepSeek-Qwen平均相似度** | {total_stats['ds_qw_avg']}% |")
print(f"| **Hunyuan-Qwen平均相似度** | {total_stats['hy_qw_avg']}% |")
print(f"| **DeepSeek输出最长** | {total_stats['ds_longer']} 个文件 |")
print(f"| **Hunyuan输出最长** | {total_stats['hy_longer']} 个文件 |")
print(f"| **Qwen输出最长** | {total_stats['qw_longer']} 个文件 |")
print()

# Sort by average similarity (highest to lowest)
sorted_results = sorted(results.items(), key=lambda x: x[1]['stats']['avg_similarity'], reverse=True)

print("## 📋 文件相似度排名\n")
for filename, data in sorted_results:
    stats = data['stats']
    print(f"{filename}.txt - 平均相似度: {stats['avg_similarity']}% (DS-HY: {stats['ds_hy_similarity']}%, DS-QW: {stats['ds_qw_similarity']}%, HY-QW: {stats['hy_qw_similarity']}%)")

print("\n" + "=" * 80)
print("详细对比案例")
print("=" * 80)

# Find cases with significant differences
print("\n### 🔍 模型差异最大的案例\n")

for filename, data in sorted_results[:3]:
    if data['stats']['avg_similarity'] < 70:
        print(f"\n#### {filename}.txt (平均相似度: {data['stats']['avg_similarity']}%)")
        print(f"```")
        print(f"DeepSeek: {data['deepseek'][:100]}...")
        print(f"Hunyuan:  {data['hunyuan'][:100]}...")
        print(f"Qwen:     {data['qwen'][:100]}...")
        print(f"```")

print("\n" + "=" * 80)
print(f"详细数据已保存至: /tmp/three_model_comparison.json")
print("=" * 80)
