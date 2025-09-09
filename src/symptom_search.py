#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
症状检索脚本 - 基于向量相似度
从test_set文件夹中检索症状相似度最高的结果
"""

import os
import json
import faiss
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import argparse

class SymptomSearcher:
    """症状检索器 - 基于向量相似度"""
    
    def __init__(self, test_set_path: str, enhanced_index_path: str = None):
        """
        初始化症状检索器
        
        Args:
            test_set_path: test_set数据路径
            enhanced_index_path: 增强索引路径（可选）
        """
        self.test_set_path = Path(test_set_path)
        self.enhanced_index_path = enhanced_index_path
        
        # 症状数据
        self.symptoms_data = []
        self.symptoms_texts = []
        
        # 向量模型和索引
        self.model = None
        self.index = None
        
        # 加载数据和模型
        self._load_symptoms_data()
        self._load_model()
        self._build_index()
    
    def _load_symptoms_data(self):
        """加载症状数据"""
        print(f"正在加载症状数据: {self.test_set_path}")
        
        if not self.test_set_path.exists():
            raise FileNotFoundError(f"测试数据路径不存在: {self.test_set_path}")
        
        # 遍历所有JSON文件
        json_files = list(self.test_set_path.glob("*.json"))
        print(f"找到 {len(json_files)} 个JSON文件")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 处理数据
                if isinstance(data, list):
                    for record in data:
                        self._extract_symptom(record, json_file.name)
                else:
                    self._extract_symptom(data, json_file.name)
                    
            except Exception as e:
                print(f"加载文件 {json_file.name} 失败: {e}")
                continue
        
        print(f"成功加载 {len(self.symptoms_data)} 个症状")
    
    def _extract_symptom(self, record: Dict, filename: str):
        """提取症状信息"""
        symptom_text = record.get("s_symptom", "")
        if not symptom_text:
            return
        
        # 提取基本信息
        u_units = record.get("U_unit_set", [])
        
        # 提取器官和诊断信息
        organs = []
        diagnoses = []
        
        for unit_wrapper in u_units:
            u_unit = unit_wrapper.get("u_unit", {})
            
            # 诊断信息
            diagnosis = u_unit.get("d_diagnosis", "")
            if diagnosis:
                diagnoses.append(diagnosis)
            
            # 器官信息
            organ_info = u_unit.get("o_organ", {})
            if isinstance(organ_info, dict):
                organ_name = organ_info.get("organName", "")
                if organ_name:
                    organs.append(organ_name)
        
        # 构建症状记录
        symptom_record = {
            "symptom_text": symptom_text,
            "source_file": filename,
            "organs": list(set(organs)),
            "diagnoses": diagnoses[:2],  # 只保留前2个诊断
            "u_units_count": len(u_units)
        }
        
        self.symptoms_data.append(symptom_record)
        self.symptoms_texts.append(symptom_text)
    
    def _load_model(self):
        """加载向量模型"""
        model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
        print(f"正在加载模型: {model_name}")
        
        try:
            self.model = SentenceTransformer(model_name, device='cuda')
            print("✅ 模型加载成功")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            # 尝试CPU模式
            try:
                self.model = SentenceTransformer(model_name, device='cpu')
                print("✅ 模型加载成功 (CPU模式)")
            except Exception as e2:
                raise Exception(f"模型加载完全失败: {e2}")
    
    def _build_index(self):
        """构建FAISS索引"""
        if not self.symptoms_texts:
            raise ValueError("没有症状数据用于构建索引")
        
        print("正在构建FAISS索引...")
        
        # 生成向量
        embeddings = self.model.encode(
            self.symptoms_texts, 
            convert_to_numpy=True,
            show_progress_bar=True
        )
        
        # 创建FAISS索引
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(embeddings.astype('float32'))
        
        print(f"✅ 索引构建完成: {len(self.symptoms_texts)} 个症状向量")
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        搜索相似症状
        
        Args:
            query: 查询症状
            top_k: 返回结果数量
            
        Returns:
            相似症状列表
        """
        if not self.model or not self.index:
            raise ValueError("模型或索引未初始化")
        
        # 对查询进行向量化
        query_vector = self.model.encode([query], convert_to_numpy=True)
        
        # 在索引中搜索
        distances, indices = self.index.search(
            query_vector.astype('float32'), 
            top_k
        )
        
        # 构建结果
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.symptoms_data):
                similarity = 1.0 / (1.0 + distance)  # 距离转相似度
                
                result = {
                    "rank": i + 1,
                    "similarity": float(similarity),
                    "distance": float(distance),
                    "symptom_text": self.symptoms_data[idx]["symptom_text"],
                    "source_file": self.symptoms_data[idx]["source_file"],
                    "organs": self.symptoms_data[idx]["organs"],
                    "diagnoses": self.symptoms_data[idx]["diagnoses"],
                    "u_units_count": self.symptoms_data[idx]["u_units_count"]
                }
                results.append(result)
        
        return results
    
    def print_results(self, results: List[Dict], query: str):
        """打印搜索结果"""
        if not results:
            print(f"❌ 未找到与 '{query}' 相似的症状")
            return
        
        print(f"\n🔍 查询症状: '{query}'")
        print(f"📋 找到 {len(results)} 个最相似的症状:")
        print("=" * 80)
        
        for result in results:
            print(f"\n🏆 排名 {result['rank']} (相似度: {result['similarity']:.4f})")
            print(f"   症状: {result['symptom_text']}")
            print(f"   来源: {result['source_file']}")
            
            if result['organs']:
                print(f"   器官: {', '.join(result['organs'])}")
            
            if result['diagnoses']:
                diagnosis_preview = result['diagnoses'][0][:100]
                print(f"   诊断: {diagnosis_preview}...")
                if len(result['diagnoses']) > 1:
                    print(f"         (+{len(result['diagnoses'])-1} 个相关诊断)")
            
            print(f"   单元数: {result['u_units_count']}")
            print("-" * 60)
    
    def save_results(self, results: List[Dict], query: str, output_file: str = None):
        """保存搜索结果"""
        if not output_file:
            output_file = f"search_results_{query.replace(' ', '_')[:20]}.json"
        
        output_data = {
            "query": query,
            "total_results": len(results),
            "results": results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 结果已保存到: {output_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="症状相似度检索")
    parser.add_argument("--query", "-q", type=str, help="查询症状")
    parser.add_argument("--top_k", "-k", type=int, default=3, help="返回结果数量")
    parser.add_argument("--test_set", "-t", type=str, 
                       default="/home/duojiechen/Projects/Central_Data/RAG_System/test_set", 
                       help="test_set路径")
    parser.add_argument("--save", "-s", action="store_true", help="保存结果")
    
    args = parser.parse_args()
    
    try:
        # 创建检索器
        print("🚀 初始化症状检索器...")
        searcher = SymptomSearcher(args.test_set)
        
        if args.query:
            # 命令行搜索
            print(f"\n🔍 搜索症状: '{args.query}'")
            results = searcher.search(args.query, args.top_k)
            searcher.print_results(results, args.query)
            
            if args.save:
                searcher.save_results(results, args.query)
        
        else:
            # 交互式搜索
            print("\n🎯 症状相似度检索系统")
            print("=" * 50)
            print("输入症状描述进行检索，输入 'quit' 退出")
            
            while True:
                try:
                    query = input("\n🔍 请输入症状: ").strip()
                    
                    if query.lower() in ['quit', 'exit', 'q']:
                        print("👋 再见！")
                        break
                    
                    if not query:
                        continue
                    
                    # 执行检索
                    results = searcher.search(query, args.top_k)
                    searcher.print_results(results, query)
                    
                    # 询问是否保存
                    save_choice = input("\n💾 保存结果? (y/n): ").strip().lower()
                    if save_choice in ['y', 'yes']:
                        searcher.save_results(results, query)
                
                except KeyboardInterrupt:
                    print("\n👋 再见！")
                    break
                except Exception as e:
                    print(f"❌ 检索出错: {e}")
    
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
