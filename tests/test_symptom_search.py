#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
症状检索功能测试
"""

import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.symptom_search import SymptomSearcher

def main():
    """测试症状检索功能"""
    
    # 测试数据路径
    test_set_path = "/home/duojiechen/Projects/Central_Data/RAG_System/test_set"
    
    try:
        print("🚀 初始化症状检索器...")
        searcher = SymptomSearcher(test_set_path)
        
        # 测试查询
        test_queries = [
            "80 millimeter aortic valve gradient",
            "chest pain",
            "shortness of breath"
        ]
        
        for query in test_queries:
            print(f"\n" + "="*80)
            results = searcher.search(query, top_k=3)
            searcher.print_results(results, query)
            
        print(f"\n🎉 测试完成！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
