#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量测试脚本：
  使用已构建的前4000索引，对测试集(4001+)的症状逐条检索，并保存TopK结果。
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.enhanced_search_engine import EnhancedMedicalSearchEngine

TEST_SET_DIR = "/home/duojiechen/Projects/Central_Data/RAG_System/test_set"
INDEX_DIR = "./enhanced_faiss_indexes"
OUTPUT_FILE = "batch_test_search_results.jsonl"
TOP_K = 3

def iter_test_symptoms(start_id: int = 4001) -> List[Dict[str, Any]]:
    """遍历测试集(>=start_id)症状，产出 {file, symptom} 项"""
    items = []
    for name in sorted(os.listdir(TEST_SET_DIR)):
        if not name.endswith('.json'):
            continue
        try:
            num = int(os.path.splitext(name)[0].split('_')[-1])
        except Exception:
            continue
        if num < start_id:
            continue
        path = os.path.join(TEST_SET_DIR, name)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            continue
        records = data if isinstance(data, list) else [data]
        for rec in records:
            s = rec.get('s_symptom', '')
            if s:
                items.append({
                    'file': name,
                    'symptom': s
                })
    return items

def main():
    if not os.path.exists(INDEX_DIR):
        print(f"❌ 索引目录不存在: {INDEX_DIR}. 先运行 enhanced_index_builder.py 构建训练索引(1-4000)。")
        return

    print("初始化增强搜索引擎...")
    engine = EnhancedMedicalSearchEngine(INDEX_DIR)

    items = iter_test_symptoms(4001)
    print(f"待检索测试症状数: {len(items)}")

    out_f = open(OUTPUT_FILE, 'w', encoding='utf-8')
    try:
        for i, item in enumerate(items, 1):
            query = item['symptom']
            results = engine.comprehensive_search(query, TOP_K)
            out = {
                'idx': i,
                'file': item['file'],
                'query': query,
                'top_k': TOP_K,
                'results': results
            }
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"已处理 {i}/{len(items)}")
    finally:
        out_f.close()
    print(f"✅ 批量检索完成，结果保存: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()


