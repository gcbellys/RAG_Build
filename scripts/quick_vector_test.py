#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速向量检索测试脚本
演示基本的搜索功能
"""

import os
import sys
import json

# 添加项目根目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.enhanced_search_engine import EnhancedMedicalSearchEngine

def quick_test():
    """快速测试向量检索功能"""
    
    # 索引目录 - 使用新的17000文件索引
    index_dir = "/home/duojiechen/Projects/Central_Data/RAG_System/enhanced_faiss_indexes_17000"
    
    # 检查索引是否存在
    if not os.path.exists(index_dir):
        print(f"❌ 索引目录不存在: {index_dir}")
        print("请先运行以下命令构建索引:")
        print("python scripts/enhanced_index_builder.py --start_id 1 --end_id 4000")
        return
    
    print("🔧 正在初始化搜索引擎...")
    try:
        # 初始化搜索引擎
        engine = EnhancedMedicalSearchEngine(index_dir)
        print("✅ 搜索引擎初始化成功！")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return
    
    # 测试查询列表 - 使用英文医疗术语
    test_queries = [
        "chest pain",
        "aortic valve stenosis", 
        "shortness of breath",
        "80 millimeter aortic valve gradient",
        "why diagnose heart disease",
        "abdominal pain",
        "headache",
        "fever",
        "cough",
        "dyspnea on exertion"
    ]
    
    print(f"\n{'='*80}")
    print("🔍 开始测试向量检索")
    print(f"{'='*80}")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[{i}/{len(test_queries)}] 测试查询: '{query}'")
        print("-" * 60)
        
        try:
            # 执行搜索
            results = engine.comprehensive_search(query, top_k=3)
            
            # 显示结果
            engine.print_results(results)
            
        except Exception as e:
            print(f"❌ 搜索失败: {e}")
    
    print(f"\n✅ 测试完成！")
    
    # 保存测试结果
    try:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"quick_test_results_{timestamp}.json"
        
        # 这里可以保存最后一个查询的结果作为示例
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({"test_completed": True, "timestamp": timestamp}, f, ensure_ascii=False, indent=2)
        
        print(f"💾 测试记录已保存到: {filename}")
        
    except Exception as e:
        print(f"⚠️  保存测试记录失败: {e}")

def interactive_search():
    """交互式搜索"""
    index_dir = "/home/duojiechen/Projects/Central_Data/RAG_System/enhanced_faiss_indexes_17000"
    
    if not os.path.exists(index_dir):
        print(f"❌ 索引目录不存在: {index_dir}")
        return
    
    print("🔧 正在初始化搜索引擎...")
    try:
        engine = EnhancedMedicalSearchEngine(index_dir)
        print("✅ 搜索引擎初始化成功！")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return
    
    print(f"\n{'='*80}")
    print("💬 交互式搜索模式")
    print("输入查询文本进行搜索，输入 'quit' 退出")
    print(f"{'='*80}")
    
    while True:
        try:
            query = input("\n🔍 请输入查询: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q', '退出']:
                break
            
            if not query:
                continue
            
            print(f"\n🔍 搜索: '{query}'")
            print("-" * 40)
            
            # 执行搜索
            results = engine.comprehensive_search(query, top_k=3)
            engine.print_results(results)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ 搜索失败: {e}")
    
    print("\n👋 退出交互式搜索")

if __name__ == "__main__":
    import time
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_search()
    else:
        quick_test()
