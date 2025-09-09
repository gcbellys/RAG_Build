#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试脚本：打印 RAG 检索返回的每个 Top-K 项包含的所有可用字段，
帮助确定还能在缓存 s 中追加哪些信息。

用法：
  conda activate RAG_Build
  python scripts/debug_rag_keys.py \
    --cache /home/duojiechen/Projects/Rag_system/Rag_Evaluate/rag_search_output/report_4000_ragoutcome:20250825_164346.jsonl \
    --index_dir /home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes \
    --top_k 3 --max_queries 3
"""

import os
import sys
import json
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.enhanced_search_engine import EnhancedMedicalSearchEngine  # noqa: E402


def iter_queries_from_cache(cache_path: str):
    with open(cache_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            query = (obj.get('query') or '').strip()
            if query:
                yield query


def main():
    parser = argparse.ArgumentParser(description="打印 RAG Top-K 返回字段")
    parser.add_argument('--cache', required=True, help='JSONL 缓存文件路径 (report_<id>_ragoutcome:*.jsonl)')
    parser.add_argument('--index_dir', default='/home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes')
    parser.add_argument('--top_k', type=int, default=3)
    parser.add_argument('--max_queries', type=int, default=5, help='最多调试多少条 query（避免输出过多）')
    args = parser.parse_args()

    engine = EnhancedMedicalSearchEngine(args.index_dir)

    print("\n=== RAG 字段调试 ===")
    count = 0
    for q in iter_queries_from_cache(args.cache):
        count += 1
        print(f"\n[#] Query: {q}")
        results = engine.comprehensive_search(q, top_k=args.top_k, rerank=False, force_query_type='symptom')
        items = results.get('primary_results', [])[:args.top_k]
        if not items:
            print("  (no primary_results)")
            continue
        for idx, it in enumerate(items, 1):
            print(f"  - Top{idx} keys: {sorted(list(it.keys()))}")
            data = it.get('data') or {}
            if isinstance(data, dict):
                print(f"    data keys: {sorted(list(data.keys()))}")
                # 打印若干关键字段示例
                print(f"    sample: s_id={data.get('s_id')} u_id={data.get('u_id')} d_diagnosis={data.get('d_diagnosis')!r}")
                og = data.get('o_organ') or {}
                if isinstance(og, dict):
                    print(f"            organName={og.get('organName')!r} anatomicalLocations={og.get('anatomicalLocations')}")
            print(f"    text fields: symptom_text={it.get('symptom_text')!r} diagnosis_text={it.get('diagnosis_text')!r} basis_text={it.get('basis_text')!r}")
            print(f"    meta: similarity_score={it.get('similarity_score')} rerank_score={it.get('rerank_score')} index_position={it.get('index_position')}")
        if count >= args.max_queries:
            break

    print("\n=== 完成 ===")


if __name__ == '__main__':
    main()


