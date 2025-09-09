#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量症状检索脚本：
  - 输入一个诊断文件（如 diagnostic_4000.json）
  - 对其中每条记录的 s_symptom 执行检索
  - 保存每条症状的 Top-K 结果到输出文件（JSONL）
"""

import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.enhanced_search_engine import EnhancedMedicalSearchEngine


def load_symptoms_from_file(file_path: str) -> List[Dict[str, Any]]:
    """从诊断文件中提取所有症状及其元数据（organ, a_location）

    Returns: List[{ 'symptom': str, 'organs': List[str], 'a_locations': List[str] }]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    records = data if isinstance(data, list) else [data]
    items: List[Dict[str, Any]] = []
    for rec in records:
        s = rec.get('s_symptom', '')
        if not s:
            continue
        organs_set = set()
        locs_set = set()
        for unit_wrapper in rec.get('U_unit_set', []) or []:
            u = unit_wrapper.get('u_unit', {}) if isinstance(unit_wrapper, dict) else {}
            organ_info = u.get('o_organ', {}) if isinstance(u, dict) else {}
            if isinstance(organ_info, dict):
                org_name = organ_info.get('organName')
                if org_name:
                    organs_set.add(org_name)
                for loc in organ_info.get('anatomicalLocations', []) or []:
                    if isinstance(loc, str) and loc:
                        locs_set.add(loc)
        items.append({
            'symptom': s,
            'organs': sorted(list(organs_set)),
            'a_locations': sorted(list(locs_set))
        })
    return items


def main():
    parser = argparse.ArgumentParser(description="对单个诊断文件内的所有症状执行检索")
    parser.add_argument(
        "--file",
        default="/home/duojiechen/Projects/Central_Data/RAG_System/test_set/diagnostic_4000.json",
        help="诊断JSON文件路径"
    )
    parser.add_argument(
        "--index_dir",
        default="/home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes",
        help="增强索引目录"
    )
    parser.add_argument("--top_k", type=int, default=3, help="每个症状返回Top-K")
    parser.add_argument(
        "--query_type",
        choices=["symptom", "diagnosis", "basis"],
        default="symptom",
        help="强制查询类型（建议症状文件用 symptom）"
    )
    parser.add_argument("--rerank", action="store_true", help="启用CrossEncoder重排")
    parser.add_argument(
        "--rerank_model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="重排序模型"
    )
    parser.add_argument("--rerank_top_m", type=int, default=50, help="先召回的候选数")
    parser.add_argument("--out_dir", type=str, default="/home/duojiechen/Projects/Rag_system/Rag_Build/rag_output", help="输出目录（默认 Rag_Build/rag_output）")
    parser.add_argument("--output", type=str, help="输出文件名（可选）。若未提供，则使用输入文件名 + 后缀，保存在 --out_dir 下")
    parser.add_argument("--flat_json", action="store_true", help="额外输出扁平JSONL（便于解析）")
    parser.add_argument("--csv", action="store_true", help="额外输出CSV（便于表格分析）")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        raise FileNotFoundError(f"输入文件不存在: {args.file}")
    if not os.path.isdir(args.index_dir):
        raise FileNotFoundError(f"索引目录不存在: {args.index_dir}")

    # 生成输出路径（目录优先使用 --out_dir）
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.file))[0]
    # 提取报告ID中的数字部分（如 diagnostic_4000 -> 4000）
    import re, time
    m = re.search(r"(\d+)$", base)
    report_id = m.group(1) if m else base
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_path = os.path.join(args.out_dir, args.output)
    else:
        # 命名：report_<id>_ragoutcome:<timestamp>.jsonl
        output_path = os.path.join(args.out_dir, f"report_{report_id}_ragoutcome:{timestamp}.jsonl")

    print(f"加载症状自: {args.file}")
    symptoms_info = load_symptoms_from_file(args.file)
    print(f"共 {len(symptoms_info)} 条症状")

    print("初始化搜索引擎...")
    engine = EnhancedMedicalSearchEngine(args.index_dir)

    all_records: List[Dict[str, Any]] = []
    # 写入 JSONL：每行一个症状的结构化结果；同时收集为 pretty JSON 用
    with open(output_path, 'w', encoding='utf-8') as out_f:
        for info in symptoms_info:
            symptom = info['symptom']
            res = engine.comprehensive_search(
                query=symptom,
                top_k=args.top_k,
                rerank=args.rerank,
                rerank_model=args.rerank_model,
                rerank_top_m=args.rerank_top_m,
                force_query_type=args.query_type
            )
            # 提取 Top-K，转换为结构化的 s -> rag_s_N_id 映射（仅保留格子 units）
            s_map: Dict[str, Dict[str, Any]] = {}
            for rank_idx, item in enumerate(res.get('primary_results', [])[:args.top_k], 1):
                data = item.get('data', {}) if isinstance(item, dict) else {}
                # 基于 s_id 关联格子
                units_grid: List[Dict[str, Any]] = []
                sid = data.get('s_id') if isinstance(data, dict) else None
                if sid and isinstance(engine.enhanced_units, list):
                    for unit in engine.enhanced_units:
                        if unit.get('parent_s_id') == sid:
                            # 统一提取 organ 结构（多种可能字段）
                            o_struct = {'organName': '', 'anatomicalLocations': []}
                            name = None
                            locs = None
                            og = unit.get('o_organ')
                            if isinstance(og, dict):
                                name = og.get('organName') or og.get('name')
                                locs = og.get('anatomicalLocations') or og.get('locations')
                            if name is None:
                                og2 = unit.get('organ')
                                if isinstance(og2, dict):
                                    name = og2.get('organName') or og2.get('name')
                                    locs = og2.get('anatomicalLocations') or og2.get('locations')
                                elif isinstance(og2, str):
                                    name = og2
                            if locs is None:
                                # 其他可能命名
                                locs = unit.get('anatomicalLocations') or unit.get('locations') or unit.get('anatomical_locations')
                            if isinstance(locs, list):
                                o_struct['anatomicalLocations'] = [str(x) for x in locs if isinstance(x, str)]
                            if isinstance(name, str):
                                o_struct['organName'] = name
                            units_grid.append({
                                'u_id': unit.get('u_id'),
                                'u_unit': {
                                    'd_diagnosis': unit.get('d_diagnosis') or unit.get('diagnosis_text') or '',
                                    'o_organ': o_struct,
                                    'b_textual_basis': {
                                        'medicalInference': unit.get('basis_text') or ''
                                    }
                                }
                            })
                # 输出症状文本 + 格子
                entry = {
                    's_text': item.get('symptom_text') or item.get('diagnosis_text') or item.get('basis_text', ''),
                    'units': units_grid
                }
                s_map[f'rag_s_{rank_idx}_id'] = entry

            record = {
                'query': symptom,
                'expected_organs': info['organs'],
                'expected_a_locations': info['a_locations'],
                's': s_map
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            all_records.append(record)

    # 额外输出可阅读的 JSON（数组形式，带缩进）
    pretty_path = os.path.splitext(output_path)[0] + "_pretty.json"
    with open(pretty_path, 'w', encoding='utf-8') as pf:
        json.dump(all_records, pf, ensure_ascii=False, indent=2)

    print(f"✅ 完成。输出: {output_path}")

    # 可选：扁平JSONL与CSV
    if args.flat_json or args.csv:
        import csv
        base = os.path.splitext(output_path)[0]
        flat_path = base + "_flat.jsonl"
        csv_path = base + "_flat.csv"

        def iter_flat_rows():
            # 读取刚写出的原始JSONL并扁平化
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    query = obj.get('query', '')
                    organs = obj.get('organ', []) or []
                    a_locs = obj.get('a_location', []) or []
                    organs_joined = ' | '.join(organs)
                    a_locs_joined = ' | '.join(a_locs)
                    for rank_idx, item in enumerate(obj.get('results', []), 1):
                        data = item.get('data', {})
                        # 判定类型与文本
                        if 'symptom_text' in item:
                            result_type = 'symptom'
                            text = item.get('symptom_text', '')
                            sid = data.get('s_id') if isinstance(data, dict) else None
                            uid = None
                        elif 'diagnosis_text' in item:
                            result_type = 'diagnosis'
                            text = item.get('diagnosis_text', '')
                            sid = data.get('parent_s_id') if isinstance(data, dict) else None
                            uid = data.get('u_id') if isinstance(data, dict) else None
                        else:
                            result_type = 'basis'
                            text = item.get('basis_text', '')
                            sid = data.get('parent_s_id') if isinstance(data, dict) else None
                            uid = data.get('u_id') if isinstance(data, dict) else None

                        yield {
                            'query': query,
                            'expected_organs': organs_joined,
                            'expected_a_locations': a_locs_joined,
                            'rank': rank_idx,
                            'similarity': item.get('similarity_score'),
                            'rerank_score': item.get('rerank_score'),
                            'type': result_type,
                            'text': text,
                            's_id': sid,
                            'u_id': uid,
                            'index_position': item.get('index_position')
                        }

        if args.flat_json:
            with open(flat_path, 'w', encoding='utf-8') as fj:
                for r in iter_flat_rows():
                    fj.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"🧾 扁平JSONL: {flat_path}")

        if args.csv:
            with open(csv_path, 'w', encoding='utf-8', newline='') as cf:
                writer = csv.DictWriter(cf, fieldnames=['query','expected_organs','expected_a_locations','rank','similarity','rerank_score','type','text','s_id','u_id','index_position'])
                writer.writeheader()
                for r in iter_flat_rows():
                    writer.writerow(r)
            print(f"📊 CSV: {csv_path}")


if __name__ == "__main__":
    main()


