#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速症状检索脚本
"""

import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.symptom_search import SymptomSearcher

def quick_search(query: str, top_k: int = 3):
    """快速检索症状"""
    
    # 固定路径
    test_set_path = "/home/duojiechen/Projects/Central_Data/RAG_System/test_set"
    
    try:
        # 初始化检索器
        searcher = SymptomSearcher(test_set_path)
        
        # 执行检索
        results = searcher.search(query, top_k)
        
        # 显示结果
        searcher.print_results(results, query)
        
        return results
        
    except Exception as e:
        print(f"❌ 检索失败: {e}")
        return []

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # 从命令行参数获取查询
        query = " ".join(sys.argv[1:])
        quick_search(query)
    else:
        # 交互式使用
        while True:
            try:
                query = input("🔍 输入症状 (或 'quit' 退出): ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if query:
                    quick_search(query)
            except KeyboardInterrupt:
                break
        print("👋 再见！")
