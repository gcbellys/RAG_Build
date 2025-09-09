#!/usr/bin/env python3
"""
增强版医疗搜索引擎
实现完整的多向量结构化检索系统
"""

import faiss
import numpy as np
import json
import os
import logging
from typing import List, Dict, Tuple, Any
from sentence_transformers import SentenceTransformer
import re

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class QueryRouter:
    """查询路由器 - 判断查询意图"""
    
    def __init__(self):
        """初始化路由器"""
        # 简单的关键词匹配规则（实际应用中可以用LLM）
        self.routing_patterns = {
            'symptom': [
                r'症状', r'表现', r'感觉', r'不适', r'疼痛', r'发烧', r'咳嗽',
                r'symptom', r'pain', r'fever', r'cough', r'discomfort'
            ],
            'diagnosis': [
                r'诊断', r'疾病', r'病', r'症', r'肝硬化', r'心脏病', r'肺炎',
                r'diagnosis', r'disease', r'cirrhosis', r'heart', r'pneumonia'
            ],
            'basis': [
                r'依据', r'原因', r'为什么', r'怎么判断', r'检查', r'化验',
                r'basis', r'reason', r'why', r'test', r'examination'
            ]
        }
    
    def route_query(self, query: str) -> str:
        """
        路由查询到相应的索引类型
        
        Args:
            query: 用户查询
            
        Returns:
            查询类型: 'symptom', 'diagnosis', 'basis'
        """
        query_lower = query.lower()
        
        # 计算每种类型的匹配分数
        scores = {}
        for query_type, patterns in self.routing_patterns.items():
            score = 0
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    score += 1
            scores[query_type] = score
        
        # 选择得分最高的类型
        if max(scores.values()) == 0:
            # 如果没有匹配，默认为诊断查询
            return 'diagnosis'
        
        return max(scores, key=scores.get)


class EnhancedMedicalSearchEngine:
    """增强版医疗搜索引擎"""
    
    def __init__(self, index_dir: str, model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"):
        """
        初始化搜索引擎
        
        Args:
            index_dir: 增强版索引目录
            model_name: 模型名称
        """
        self.index_dir = index_dir
        self.model_name = model_name
        self.model = None
        self.router = QueryRouter()
        
        # 索引和数据结构
        self.symptoms_index = None
        self.units_diagnosis_index = None
        self.units_basis_index = None
        self.enhanced_symptoms = None
        self.enhanced_units = None
        self.config = None
        
        # 加载索引和数据
        self._load_indices()
        self._load_model()
    
    def _load_indices(self):
        """加载FAISS索引和增强数据"""
        try:
            logger.info("正在加载增强版索引...")
            
            # 加载FAISS索引
            symptoms_index_path = os.path.join(self.index_dir, "symptoms.index")
            if os.path.exists(symptoms_index_path):
                self.symptoms_index = faiss.read_index(symptoms_index_path)
                logger.info(f"症状索引加载成功: {self.symptoms_index.ntotal} 个向量")
            
            diagnosis_index_path = os.path.join(self.index_dir, "units_diagnosis.index")
            if os.path.exists(diagnosis_index_path):
                self.units_diagnosis_index = faiss.read_index(diagnosis_index_path)
                logger.info(f"诊断索引加载成功: {self.units_diagnosis_index.ntotal} 个向量")
            
            basis_index_path = os.path.join(self.index_dir, "units_basis.index")
            if os.path.exists(basis_index_path):
                self.units_basis_index = faiss.read_index(basis_index_path)
                logger.info(f"依据索引加载成功: {self.units_basis_index.ntotal} 个向量")
            
            # 加载增强数据
            enhanced_symptoms_path = os.path.join(self.index_dir, "enhanced_symptoms.json")
            if os.path.exists(enhanced_symptoms_path):
                with open(enhanced_symptoms_path, 'r', encoding='utf-8') as f:
                    self.enhanced_symptoms = json.load(f)
                logger.info(f"增强症状数据加载成功: {len(self.enhanced_symptoms)} 个症状")
            
            enhanced_units_path = os.path.join(self.index_dir, "enhanced_units.json")
            if os.path.exists(enhanced_units_path):
                with open(enhanced_units_path, 'r', encoding='utf-8') as f:
                    self.enhanced_units = json.load(f)
                logger.info(f"增强单元数据加载成功: {len(self.enhanced_units)} 个单元")
            
            # 加载配置
            config_path = os.path.join(self.index_dir, "enhanced_config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    self.config = json.load(f)
                logger.info("增强配置加载成功")
                
        except Exception as e:
            logger.error(f"加载索引失败: {e}")
            raise
    
    def _load_model(self):
        """加载本地离线SentenceTransformer模型"""
        # 设置离线模式
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        try:
            # 首先尝试使用快照目录（这是正确的本地路径）
            snapshot_path = "/home/duojiechen/.cache/huggingface/hub/models--cambridgeltl--SapBERT-from-PubMedBERT-fulltext/snapshots/090663c3ae57bf35ffe4d0d468a2a88d03051a4d"
            logger.info(f"正在加载本地快照模型: {snapshot_path}")
            self.model = SentenceTransformer(snapshot_path, device='cuda')
            logger.info(f"本地快照模型加载成功，向量维度: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            logger.error(f"快照模型加载失败: {e}")
            # 回退到根目录
            try:
                root_path = "/home/duojiechen/.cache/huggingface/hub/models--cambridgeltl--SapBERT-from-PubMedBERT-fulltext"
                logger.info(f"尝试加载根目录模型: {root_path}")
                self.model = SentenceTransformer(root_path, device='cuda')
                logger.info(f"根目录模型加载成功，向量维度: {self.model.get_sentence_embedding_dimension()}")
            except Exception as e2:
                logger.error(f"根目录模型也加载失败: {e2}")
                # 最后尝试使用原始模型名称（可能会触发下载）
                try:
                    logger.warning("尝试使用原始模型名称加载（可能需要网络）")
                    self.model = SentenceTransformer(self.model_name, device='cuda')
                    logger.info(f"原始模型加载成功，向量维度: {self.model.get_sentence_embedding_dimension()}")
                except Exception as e3:
                    logger.error(f"所有模型加载方式都失败: {e3}")
                    raise RuntimeError(f"无法加载任何模型: 快照失败: {e}, 根目录失败: {e2}, 原始名称失败: {e3}")
    
    def comprehensive_search(self, query: str, top_k: int = 3, rerank: bool = False, rerank_model: str = None, rerank_top_m: int = 50, force_query_type: str = None) -> Dict:
        """
        综合搜索：实现完整的多向量结构化检索
        
        Args:
            query: 用户查询
            top_k: 返回结果数量
            
        Returns:
            综合搜索结果
        """
        logger.info(f"开始综合搜索: {query}")
        
        # 步骤1: 查询路由
        query_type = force_query_type if force_query_type in {"symptom","diagnosis","basis"} else self.router.route_query(query)
        logger.info(f"查询路由结果: {query_type}")
        
        # 步骤2: 定向向量搜索
        # 先召回较多候选，后续可重排
        recall_k = max(top_k, rerank_top_m if rerank else top_k)
        primary_results = self._search_primary_index(query, query_type, recall_k)
        
        # 步骤3: 上下文组装
        context_results = self._assemble_context(primary_results, query_type)
        
        # 步骤4: 构建最终结果
        # 可选重排
        if rerank:
            try:
                from sentence_transformers import CrossEncoder
                model_name = rerank_model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
                ce = CrossEncoder(model_name)
                # 构造重排对儿：query 与候选文本
                pairs = []
                for item in primary_results:
                    text = item.get('symptom_text') or item.get('diagnosis_text') or ""
                    pairs.append([query, text])
                scores = ce.predict(pairs)
                # 将分数写回，并按分数降序
                for item, s in zip(primary_results, scores):
                    item['rerank_score'] = float(s)
                primary_results.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)
                primary_results = primary_results[:top_k]
            except Exception as e:
                logger.warning(f"重排序失败，回退召回结果: {e}")
                primary_results = primary_results[:top_k]
        else:
            primary_results = primary_results[:top_k]

        results = {
            'query': query,
            'query_type': query_type,
            'search_type': 'enhanced_multi_vector_search',
            'primary_results': primary_results,
            'context_results': context_results,
            'cross_index_links': self._get_cross_index_summary(context_results)
        }
        
        return results
    
    def _search_primary_index(self, query: str, query_type: str, top_k: int) -> List[Dict]:
        """
        在主要索引中进行向量搜索
        
        Args:
            query: 查询文本
            query_type: 查询类型
            top_k: 结果数量
            
        Returns:
            搜索结果列表
        """
        # 编码查询（归一化以配合内积索引=余弦相似度）
        query_vector = self.model.encode([query], convert_to_numpy=True)[0]
        faiss.normalize_L2(query_vector.reshape(1, -1))
        
        # 根据查询类型选择索引
        if query_type == 'symptom':
            index = self.symptoms_index
            data_source = self.enhanced_symptoms
            search_field = 'text'
        elif query_type == 'diagnosis':
            index = self.units_diagnosis_index
            data_source = self.enhanced_units
            search_field = 'diagnosis_text'
        else:  # basis
            index = self.units_basis_index
            data_source = self.enhanced_units
            search_field = 'basis_text'
        
        # 执行搜索
        # 内积越大越相似，Faiss会返回距离(此处是IP)，我们把它直接当作相似度
        distances, indices = index.search(query_vector.reshape(1, -1).astype('float32'), top_k)
        
        # 构建结果
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(data_source):
                item = data_source[idx]
                similarity_score = float(distance)  # 使用内积作为相似度（已归一化≈余弦）
                
                result = {
                    'rank': i + 1,
                    'similarity_score': similarity_score,
                    'distance': float(distance),
                    'index_position': int(idx),
                    'data': item
                }
                
                # 添加查询相关的文本
                if query_type == 'symptom':
                    result['symptom_text'] = item.get(search_field, '')
                else:
                    result['diagnosis_text'] = item.get(search_field, '')
                    result['basis_text'] = item.get('basis_text', '')
                
                results.append(result)
        
        return results
    
    def _assemble_context(self, primary_results: List[Dict], query_type: str) -> Dict:
        """
        组装上下文信息
        
        Args:
            primary_results: 主要搜索结果
            query_type: 查询类型
            
        Returns:
            上下文组装结果
        """
        context = {
            'related_symptoms': [],
            'related_diagnoses': [],
            'related_basis': [],
            'cross_references': []
        }
        
        for result in primary_results:
            item = result['data']
            
            if query_type == 'symptom':
                # 症状查询：查找相关的诊断单元
                related_units = self._find_related_units_by_symptom(item['s_id'])
                context['related_diagnoses'].extend(related_units)
                
            elif query_type == 'diagnosis':
                # 诊断查询：查找相关症状和依据
                symptom_id = item['parent_s_id']
                related_symptom = self._find_symptom_by_id(symptom_id)
                if related_symptom:
                    context['related_symptoms'].append(related_symptom)
                
                # 查找相似诊断
                similar_diagnoses = self._find_similar_diagnoses(item['diagnosis_text'])
                context['related_diagnoses'].extend(similar_diagnoses)
                
            else:  # basis
                # 依据查询：查找相关诊断和症状
                symptom_id = item['parent_s_id']
                related_symptom = self._find_symptom_by_id(symptom_id)
                if related_symptom:
                    context['related_symptoms'].append(related_symptom)
                
                # 查找相似依据
                similar_basis = self._find_similar_basis(item['basis_text'])
                context['related_basis'].extend(similar_basis)
        
        return context
    
    def _find_related_units_by_symptom(self, symptom_id: str) -> List[Dict]:
        """根据症状ID查找相关诊断单元"""
        related_units = []
        for unit in self.enhanced_units:
            if unit['parent_s_id'] == symptom_id:
                related_units.append({
                    'u_id': unit['u_id'],
                    'diagnosis_text': unit['diagnosis_text'],
                    'basis_text': unit['basis_text'],
                    'organ': unit['organ']
                })
        return related_units[:5]  # 限制数量
    
    def _find_symptom_by_id(self, symptom_id: str) -> Dict:
        """根据ID查找症状"""
        for symptom in self.enhanced_symptoms:
            if symptom['s_id'] == symptom_id:
                return {
                    's_id': symptom['s_id'],
                    'text': symptom['text']
                }
        return None
    
    def _find_similar_diagnoses(self, diagnosis_text: str, limit: int = 3) -> List[Dict]:
        """查找相似诊断"""
        # 这里可以实现更复杂的相似度搜索
        # 暂时返回空列表
        return []
    
    def _find_similar_basis(self, basis_text: str, limit: int = 3) -> List[Dict]:
        """查找相似依据"""
        # 这里可以实现更复杂的相似度搜索
        # 暂时返回空列表
        return []
    
    def _get_cross_index_summary(self, context_results: Dict) -> Dict:
        """获取跨索引关联摘要"""
        summary = {
            'total_related_symptoms': len(context_results['related_symptoms']),
            'total_related_diagnoses': len(context_results['related_diagnoses']),
            'total_related_basis': len(context_results['related_basis']),
            'has_cross_references': len(context_results['cross_references']) > 0
        }
        return summary
    
    def print_results(self, results: Dict):
        """打印搜索结果"""
        print(f"\n{'='*80}")
        print(f"查询: {results['query']}")
        print(f"查询类型: {results['query_type']}")
        print(f"搜索类型: {results['search_type']}")
        print(f"{'='*80}")
        
        # 打印主要搜索结果
        print(f"\n🔍 主要搜索结果 (Top {len(results['primary_results'])}):")
        print("-" * 60)
        for result in results['primary_results']:
            print(f"排名 {result['rank']}: 相似度 {result['similarity_score']:.4f}")
            print(f"  距离: {result['distance']:.4f}")
            
            if 'symptom_text' in result:
                print(f"  症状: {result['symptom_text']}")
            if 'diagnosis_text' in result:
                print(f"  诊断: {result['diagnosis_text']}")
            if 'basis_text' in result:
                print(f"  依据: {result['basis_text'][:100]}...")
            print()
        
        # 打印上下文信息
        context = results['context_results']
        if context['related_symptoms']:
            print(f"\n🏥 相关症状 ({len(context['related_symptoms'])}):")
            print("-" * 40)
            for symptom in context['related_symptoms']:
                print(f"  {symptom['s_id']}: {symptom['text']}")
        
        if context['related_diagnoses']:
            print(f"\n📋 相关诊断 ({len(context['related_diagnoses'])}):")
            print("-" * 40)
            for diagnosis in context['related_diagnoses'][:3]:  # 限制显示数量
                print(f"  {diagnosis['u_id']}: {diagnosis['diagnosis_text'][:80]}...")
        
        # 打印跨索引摘要
        cross_summary = results['cross_index_links']
        print(f"\n🔗 跨索引关联摘要:")
        print("-" * 40)
        print(f"  相关症状: {cross_summary['total_related_symptoms']}")
        print(f"  相关诊断: {cross_summary['total_related_diagnoses']}")
        print(f"  相关依据: {cross_summary['total_related_basis']}")
        print(f"  跨引用: {'是' if cross_summary['has_cross_references'] else '否'}")


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="增强搜索引擎：基于已构建索引进行查询")
    parser.add_argument("--index_dir", default="/home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes", help="增强索引目录")
    parser.add_argument("--query", "-q", type=str, help="查询文本（症状/诊断/依据均可）")
    parser.add_argument("--top_k", "-k", type=int, default=3, help="返回结果数量")
    parser.add_argument("--query_type", choices=["symptom","diagnosis","basis"], help="可强制指定查询类型")
    parser.add_argument("--rerank", action="store_true", help="启用CrossEncoder重排序")
    parser.add_argument("--rerank_model", type=str, help="重排序模型名，默认 cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--rerank_top_m", type=int, default=50, help="先召回的候选数量")
    args = parser.parse_args()

    INDEX_DIR = args.index_dir
    QUERY_TEXT = args.query
    TOP_K = args.top_k

    try:
        if not os.path.exists(INDEX_DIR):
            print(f"❌ 增强版索引目录不存在: {INDEX_DIR}")
            print("请先运行 enhanced_index_builder.py 构建增强版索引")
            return

        logger.info("初始化增强版医疗搜索引擎...")
        search_engine = EnhancedMedicalSearchEngine(INDEX_DIR)

        if not QUERY_TEXT:
            print("❌ 请通过 --query 提供查询文本。例如: --query '80 millimeter aortic valve gradient'")
            return

        logger.info("执行增强版搜索...")
        results = search_engine.comprehensive_search(
            QUERY_TEXT,
            TOP_K,
            rerank=args.rerank,
            rerank_model=args.rerank_model,
            rerank_top_m=args.rerank_top_m,
            force_query_type=args.query_type
        )
        search_engine.print_results(results)

        # 保存
        safe_q = QUERY_TEXT.replace(' ', '_')[:40]
        output_file = f"enhanced_search_{safe_q}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"搜索结果已保存到: {output_file}")

        print(f"\n✅ 增强版搜索完成！")
        print(f"📁 结果已保存到: {output_file}")

    except Exception as e:
        logger.error(f"搜索失败: {e}")
        raise


if __name__ == "__main__":
    main()
