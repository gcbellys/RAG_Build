#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量检索库测试脚本
演示如何使用增强版医疗搜索引擎进行各种类型的搜索
"""

import os
import sys
import json
import time
from typing import List, Dict, Any
import argparse

# 添加项目根目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.enhanced_search_engine import EnhancedMedicalSearchEngine

class VectorSearchTester:
    """向量检索测试器"""
    
    def __init__(self, index_dir: str):
        """
        初始化测试器
        
        Args:
            index_dir: 增强索引目录路径
        """
        self.index_dir = index_dir
        self.search_engine = None
        self.test_queries = self._load_test_queries()
        
    def _load_test_queries(self) -> Dict[str, List[str]]:
        """加载测试查询"""
        return {
            "symptom": [
                "chest pain",
                "shortness of breath", 
                "abdominal pain",
                "headache",
                "fever",
                "cough",
                "dyspnea on exertion",
                "nausea",
                "vomiting",
                "fatigue"
            ],
            "diagnosis": [
                "aortic valve stenosis",
                "cirrhosis", 
                "pneumonia",
                "heart disease",
                "hypertension",
                "diabetes mellitus",
                "myocardial infarction",
                "congestive heart failure",
                "atrial fibrillation",
                "coronary artery disease"
            ],
            "basis": [
                "why diagnose heart disease",
                "what is the diagnostic basis",
                "how to diagnose aortic stenosis",
                "what tests confirm diagnosis",
                "laboratory findings show",
                "imaging results indicate",
                "pathology examination reveals",
                "clinical presentation suggests"
            ],
            "mixed": [
                "patient with chest pain and elevated troponin",
                "abdominal pain with elevated liver enzymes",
                "shortness of breath with pulmonary edema",
                "fever with elevated white blood cell count"
            ]
        }
    
    def initialize_engine(self):
        """初始化搜索引擎"""
        try:
            print("🔧 正在初始化增强版医疗搜索引擎...")
            self.search_engine = EnhancedMedicalSearchEngine(self.index_dir)
            print("✅ 搜索引擎初始化成功！")
            return True
        except Exception as e:
            print(f"❌ 搜索引擎初始化失败: {e}")
            return False
    
    def test_single_query(self, query: str, query_type: str = None, top_k: int = 3, rerank: bool = False):
        """
        测试单个查询
        
        Args:
            query: 查询文本
            query_type: 强制指定查询类型
            top_k: 返回结果数量
            rerank: 是否启用重排序
        """
        print(f"\n{'='*80}")
        print(f"🔍 测试查询: '{query}'")
        print(f"📋 查询类型: {query_type or '自动路由'}")
        print(f"🎯 返回数量: {top_k}")
        print(f"🔄 重排序: {'是' if rerank else '否'}")
        print(f"{'='*80}")
        
        try:
            start_time = time.time()
            
            # 执行搜索
            results = self.search_engine.comprehensive_search(
                query=query,
                top_k=top_k,
                rerank=rerank,
                rerank_top_m=50,
                force_query_type=query_type
            )
            
            end_time = time.time()
            search_time = end_time - start_time
            
            # 显示结果
            self.search_engine.print_results(results)
            
            # 显示性能信息
            print(f"\n⏱️  搜索耗时: {search_time:.3f}秒")
            print(f"📊 找到结果: {len(results.get('results', []))}个")
            
            return results
            
        except Exception as e:
            print(f"❌ 搜索失败: {e}")
            return None
    
    def test_query_routing(self):
        """测试查询路由功能"""
        print(f"\n{'='*80}")
        print("🧭 测试查询路由功能")
        print(f"{'='*80}")
        
        for query_type, queries in self.test_queries.items():
            if query_type == "mixed":
                continue
                
            print(f"\n📂 {query_type.upper()} 类型查询:")
            for query in queries[:3]:  # 只测试前3个
                routed_type = self.search_engine.router.route_query(query)
                status = "✅" if routed_type == query_type else "❌"
                print(f"  {status} '{query}' -> {routed_type}")
    
    def test_performance(self, num_queries: int = 10):
        """测试性能"""
        print(f"\n{'='*80}")
        print(f"⚡ 性能测试 ({num_queries}个查询)")
        print(f"{'='*80}")
        
        all_queries = []
        for queries in self.test_queries.values():
            all_queries.extend(queries)
        
        # 随机选择查询
        import random
        test_queries = random.sample(all_queries, min(num_queries, len(all_queries)))
        
        total_time = 0
        successful_searches = 0
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 [{i}/{len(test_queries)}] 测试: '{query}'")
            
            try:
                start_time = time.time()
                results = self.search_engine.comprehensive_search(query, top_k=3)
                end_time = time.time()
                
                search_time = end_time - start_time
                total_time += search_time
                successful_searches += 1
                
                print(f"  ⏱️  耗时: {search_time:.3f}秒")
                print(f"  📊 结果数: {len(results.get('results', []))}")
                
            except Exception as e:
                print(f"  ❌ 失败: {e}")
        
        # 性能统计
        avg_time = total_time / successful_searches if successful_searches > 0 else 0
        print(f"\n📈 性能统计:")
        print(f"  总查询数: {len(test_queries)}")
        print(f"  成功查询: {successful_searches}")
        print(f"  成功率: {successful_searches/len(test_queries)*100:.1f}%")
        print(f"  平均耗时: {avg_time:.3f}秒")
        print(f"  总耗时: {total_time:.3f}秒")
    
    def test_reranking(self):
        """测试重排序功能"""
        print(f"\n{'='*80}")
        print("🔄 测试重排序功能")
        print(f"{'='*80}")
        
        test_query = "chest pain"
        
        print(f"🔍 测试查询: '{test_query}'")
        
        # 不使用重排序
        print(f"\n📋 不使用重排序:")
        results_no_rerank = self.test_single_query(test_query, top_k=5, rerank=False)
        
        # 使用重排序
        print(f"\n📋 使用重排序:")
        results_with_rerank = self.test_single_query(test_query, top_k=5, rerank=True)
        
        # 比较结果
        if results_no_rerank and results_with_rerank:
            print(f"\n📊 重排序效果对比:")
            print(f"  不使用重排序: {len(results_no_rerank.get('results', []))}个结果")
            print(f"  使用重排序: {len(results_with_rerank.get('results', []))}个结果")
    
    def interactive_search(self):
        """交互式搜索"""
        print(f"\n{'='*80}")
        print("💬 交互式搜索模式")
        print(f"{'='*80}")
        print("输入查询文本进行搜索，输入 'quit' 退出")
        
        while True:
            try:
                query = input("\n🔍 请输入查询: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q', '退出']:
                    break
                
                if not query:
                    continue
                
                # 询问搜索选项
                print("\n📋 搜索选项:")
                print("1. 自动路由搜索")
                print("2. 症状搜索")
                print("3. 诊断搜索") 
                print("4. 依据搜索")
                print("5. 重排序搜索")
                
                choice = input("请选择 (1-5, 默认1): ").strip()
                
                if choice == "2":
                    self.test_single_query(query, query_type="symptom")
                elif choice == "3":
                    self.test_single_query(query, query_type="diagnosis")
                elif choice == "4":
                    self.test_single_query(query, query_type="basis")
                elif choice == "5":
                    self.test_single_query(query, rerank=True)
                else:
                    self.test_single_query(query)
                    
            except KeyboardInterrupt:
                break
        
        print("\n👋 退出交互式搜索")
    
    def run_comprehensive_test(self):
        """运行综合测试"""
        print("🚀 开始综合测试...")
        
        # 1. 测试查询路由
        self.test_query_routing()
        
        # 2. 测试各种查询类型
        print(f"\n{'='*80}")
        print("🔍 测试各种查询类型")
        print(f"{'='*80}")
        
        for query_type, queries in self.test_queries.items():
            print(f"\n📂 测试 {query_type.upper()} 类型:")
            for query in queries[:2]:  # 每种类型测试2个
                self.test_single_query(query, query_type=query_type if query_type != "mixed" else None)
        
        # 3. 测试重排序
        self.test_reranking()
        
        # 4. 性能测试
        self.test_performance(num_queries=5)
        
        print(f"\n✅ 综合测试完成！")
    
    def save_test_results(self, results: Dict, filename: str = None):
        """保存测试结果"""
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"vector_search_test_results_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"💾 测试结果已保存到: {filename}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="向量检索库测试脚本")
    parser.add_argument("--index_dir", 
                       default="/home/duojiechen/Projects/Central_Data/RAG_System/enhanced_faiss_indexes_17000",
                       help="增强索引目录")
    parser.add_argument("--mode", 
                       choices=["single", "comprehensive", "interactive", "performance", "routing"],
                       default="comprehensive",
                       help="测试模式")
    parser.add_argument("--query", "-q", 
                       help="单个查询测试的查询文本")
    parser.add_argument("--query_type", 
                       choices=["symptom", "diagnosis", "basis"],
                       help="强制指定查询类型")
    parser.add_argument("--top_k", "-k", 
                       type=int, default=3,
                       help="返回结果数量")
    parser.add_argument("--rerank", 
                       action="store_true",
                       help="启用重排序")
    parser.add_argument("--num_queries", 
                       type=int, default=10,
                       help="性能测试的查询数量")
    
    args = parser.parse_args()
    
    # 检查索引目录
    if not os.path.exists(args.index_dir):
        print(f"❌ 索引目录不存在: {args.index_dir}")
        print("请先运行 enhanced_index_builder.py 构建索引")
        return
    
    # 初始化测试器
    tester = VectorSearchTester(args.index_dir)
    
    if not tester.initialize_engine():
        return
    
    # 根据模式运行测试
    if args.mode == "single":
        if not args.query:
            print("❌ 单查询模式需要提供 --query 参数")
            return
        tester.test_single_query(args.query, args.query_type, args.top_k, args.rerank)
        
    elif args.mode == "comprehensive":
        tester.run_comprehensive_test()
        
    elif args.mode == "interactive":
        tester.interactive_search()
        
    elif args.mode == "performance":
        tester.test_performance(args.num_queries)
        
    elif args.mode == "routing":
        tester.test_query_routing()


if __name__ == "__main__":
    main()
