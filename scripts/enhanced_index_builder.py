#!/usr/bin/env python3
"""
增强版FAISS索引构建器
实现完整的多向量结构化检索系统
"""

import faiss
import numpy as np
import json
import os
import gc
import torch
import logging
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Any
from datetime import datetime
import pickle

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedIndexBuilder:
    """增强版索引构建器"""
    
    def __init__(self, data_dir: str, output_dir: str):
        """
        初始化索引构建器
        
        Args:
            data_dir: 训练数据目录
            output_dir: 输出目录
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.model = None
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
    def load_model(self, model_name: str):
        """加载SentenceTransformer模型"""
        try:
            logger.info(f"正在加载模型: {model_name}")
            # 强制使用本地缓存，避免网络问题
            self.model = SentenceTransformer(model_name, device='cuda', local_files_only=True)
            logger.info(f"模型加载成功，向量维度: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            # 如果本地加载失败，尝试网络下载
            try:
                logger.info("本地加载失败，尝试网络下载...")
                self.model = SentenceTransformer(model_name, device='cuda')
                logger.info(f"网络下载成功，向量维度: {self.model.get_sentence_embedding_dimension()}")
            except Exception as e2:
                logger.error(f"网络下载也失败: {e2}")
                raise
    
    def load_training_data(self) -> List[Dict]:
        """加载训练数据"""
        logger.info("正在加载训练数据...")
        all_data = []
        
        # 遍历所有JSON文件
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.json'):
                file_path = os.path.join(self.data_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        all_data.append(data)
                except Exception as e:
                    logger.warning(f"加载文件 {filename} 失败: {e}")
                    continue
        
        logger.info(f"成功加载 {len(all_data)} 个数据文件")
        return all_data

    def load_training_data_from_files(self, file_paths: List[str]) -> List[Dict]:
        """从指定文件列表加载训练数据"""
        logger.info(f"正在从指定文件加载训练数据，共 {len(file_paths)} 个...")
        all_data = []
        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    all_data.append(data)
            except Exception as e:
                logger.warning(f"加载文件 {os.path.basename(file_path)} 失败: {e}")
                continue
        logger.info(f"成功加载 {len(all_data)} 个数据文件")
        return all_data

    @staticmethod
    def select_files_by_id_range(source_dir: str, start_id: int, end_id: int) -> List[str]:
        """根据 diagnostic_XXXX.json 的编号选择文件路径列表"""
        selected = []
        for name in os.listdir(source_dir):
            if not name.endswith('.json'):
                continue
            # 解析ID
            # 允许两种命名：diagnostic_1234.json 或其他包含数字的形式
            try:
                base = os.path.splitext(name)[0]
                parts = base.split('_')
                num = int(parts[-1])
            except Exception:
                continue
            if start_id is not None and num < start_id:
                continue
            if end_id is not None and num > end_id:
                continue
            selected.append(os.path.join(source_dir, name))
        selected.sort()
        return selected
    
    def preprocess_data(self, raw_data: List[Dict]) -> Tuple[Dict, List[Dict]]:
        """
        数据预处理：提取症状和诊断单元
        
        Args:
            raw_data: 原始数据列表
            
        Returns:
            symptoms_map: 症状映射 {s_id: symptom_text}
            units_list: 诊断单元列表
        """
        logger.info("正在预处理数据...")
        
        symptoms_map = {}
        units_list = []
        s_id_counter = 0
        u_id_counter = 0
        
        # 处理每个数据文件
        for file_data in raw_data:
            # 每个文件包含一个列表，列表中的每个元素是一个记录
            if isinstance(file_data, list):
                for record in file_data:
                    # 提取症状
                    s_id = f"s_{s_id_counter}"
                    symptoms_map[s_id] = record.get("s_symptom", "")
                    
                    # 提取诊断单元
                    u_unit_set = record.get("U_unit_set", [])
                    for unit_wrapper in u_unit_set:
                        u_unit = unit_wrapper.get("u_unit", {})
                        
                        # 构建诊断文本
                        diagnosis_text = u_unit.get("d_diagnosis", "")
                        
                        # 构建依据文本
                        basis_data = u_unit.get("b_textual_basis", {})
                        basis_text = ""
                        if isinstance(basis_data, dict):
                            basis_text = basis_data.get("doctorsDiagnosisAndJudgment", "")
                        elif isinstance(basis_data, str):
                            basis_text = basis_data
                        
                        # 提取器官信息
                        organ_info = u_unit.get("o_organ", {})
                        organ_name = organ_info.get("organName", "") if isinstance(organ_info, dict) else ""
                        
                        # 提取解剖位置
                        anatomical_locations = []
                        if isinstance(organ_info, dict) and "anatomicalLocations" in organ_info:
                            anatomical_locations = organ_info["anatomicalLocations"]
                        
                        # 构建完整的诊断单元
                        unit_data = {
                            "u_id": f"u_{u_id_counter}",
                            "parent_s_id": s_id,
                            "diagnosis_text": diagnosis_text,
                            "basis_text": basis_text,
                            "organ": organ_name,
                            "anatomical_locations": anatomical_locations,
                            "original_data": u_unit  # 保存原始数据
                        }
                        
                        units_list.append(unit_data)
                        u_id_counter += 1
                    
                    s_id_counter += 1
            else:
                # 如果文件数据不是列表，直接处理
                record = file_data
                s_id = f"s_{s_id_counter}"
                symptoms_map[s_id] = record.get("s_symptom", "")
                
                # 提取诊断单元
                u_unit_set = record.get("U_unit_set", [])
                for unit_wrapper in u_unit_set:
                    u_unit = unit_wrapper.get("u_unit", {})
                    
                    # 构建诊断文本
                    diagnosis_text = u_unit.get("d_diagnosis", "")
                    
                    # 构建依据文本
                    basis_data = u_unit.get("b_textual_basis", {})
                    basis_text = ""
                    if isinstance(basis_data, dict):
                        basis_text = basis_data.get("doctorsDiagnosisAndJudgment", "")
                    elif isinstance(basis_data, str):
                        basis_text = basis_data
                    
                    # 提取器官信息
                    organ_info = u_unit.get("o_organ", {})
                    organ_name = organ_info.get("organName", "") if isinstance(organ_info, dict) else ""
                    
                    # 提取解剖位置
                    anatomical_locations = []
                    if isinstance(organ_info, dict) and "anatomicalLocations" in organ_info:
                        anatomical_locations = organ_info["anatomicalLocations"]
                    
                    # 构建完整的诊断单元
                    unit_data = {
                        "u_id": f"u_{u_id_counter}",
                        "parent_s_id": s_id,
                        "diagnosis_text": diagnosis_text,
                        "basis_text": basis_text,
                        "organ": organ_name,
                        "anatomical_locations": anatomical_locations,
                        "original_data": u_unit  # 保存原始数据
                    }
                    
                    units_list.append(unit_data)
                    u_id_counter += 1
                
                s_id_counter += 1
        
        logger.info(f"数据预处理完成: {len(symptoms_map)}个症状, {len(units_list)}个诊断单元")
        return symptoms_map, units_list
    
    def build_enhanced_indexes(self, symptoms_map: Dict, units_list: List[Dict]):
        """
        构建增强版索引
        
        Args:
            symptoms_map: 症状映射
            units_list: 诊断单元列表
        """
        logger.info("开始构建增强版索引...")
        
        # 1. 构建症状索引
        self._build_symptoms_index(symptoms_map)
        
        # 2. 构建诊断单元索引
        self._build_units_index(units_list)
        
        # 3. 保存元数据和配置
        self._save_metadata(symptoms_map, units_list)
        
        logger.info("增强版索引构建完成！")
    
    def _build_symptoms_index(self, symptoms_map: Dict):
        """构建症状索引"""
        logger.info("构建症状索引...")
        
        symptom_ids = list(symptoms_map.keys())
        symptom_texts = list(symptoms_map.values())
        
        # 生成向量
        symptom_embeddings = self.model.encode(
            symptom_texts, 
            convert_to_numpy=True, 
            show_progress_bar=True
        )
        
        # 余弦相似度：先归一化，再用内积索引
        embedding_dim = symptom_embeddings.shape[1]
        faiss.normalize_L2(symptom_embeddings)
        symptoms_index = faiss.IndexFlatIP(embedding_dim)
        symptoms_index.add(symptom_embeddings.astype('float32'))
        
        # 保存索引
        faiss.write_index(symptoms_index, os.path.join(self.output_dir, "symptoms.index"))
        
        # 保存增强的症状数据
        enhanced_symptoms = []
        for i, (s_id, text) in enumerate(symptoms_map.items()):
            enhanced_symptoms.append({
                "s_id": s_id,
                "text": text,
                "vector": symptom_embeddings[i].tolist(),  # 保存完整向量
                "index_position": i
            })
        
        with open(os.path.join(self.output_dir, "enhanced_symptoms.json"), 'w', encoding='utf-8') as f:
            json.dump(enhanced_symptoms, f, ensure_ascii=False, indent=2)
        
        # 保存ID映射
        with open(os.path.join(self.output_dir, "symptom_ids.json"), 'w', encoding='utf-8') as f:
            json.dump(symptom_ids, f, ensure_ascii=False, indent=2)
        
        logger.info(f"症状索引构建完成: {len(symptom_ids)}个症状")
    
    def _build_units_index(self, units_list: List[Dict]):
        """构建诊断单元索引"""
        logger.info("构建诊断单元索引...")
        
        # 提取诊断文本和依据文本
        diagnosis_texts = [unit['diagnosis_text'] for unit in units_list]
        basis_texts = [unit['basis_text'] for unit in units_list]
        
        # 生成向量
        diagnosis_embeddings = self.model.encode(
            diagnosis_texts, 
            convert_to_numpy=True, 
            show_progress_bar=True
        )
        
        basis_embeddings = self.model.encode(
            basis_texts, 
            convert_to_numpy=True, 
            show_progress_bar=True
        )
        
        # 创建FAISS索引
        embedding_dim = diagnosis_embeddings.shape[1]
        
        # 诊断索引（归一化 + 内积）
        faiss.normalize_L2(diagnosis_embeddings)
        diagnosis_index = faiss.IndexFlatIP(embedding_dim)
        diagnosis_index.add(diagnosis_embeddings.astype('float32'))
        faiss.write_index(diagnosis_index, os.path.join(self.output_dir, "units_diagnosis.index"))
        
        # 依据索引（归一化 + 内积）
        faiss.normalize_L2(basis_embeddings)
        basis_index = faiss.IndexFlatIP(embedding_dim)
        basis_index.add(basis_embeddings.astype('float32'))
        faiss.write_index(basis_index, os.path.join(self.output_dir, "units_basis.index"))
        
        # 保存增强的诊断单元数据
        enhanced_units = []
        for i, unit in enumerate(units_list):
            enhanced_unit = {
                "u_id": unit['u_id'],
                "parent_s_id": unit['parent_s_id'],
                "diagnosis_text": unit['diagnosis_text'],
                "diagnosis_vector": diagnosis_embeddings[i].tolist(),  # 保存诊断向量
                "basis_text": unit['basis_text'],
                "basis_vector": basis_embeddings[i].tolist(),  # 保存依据向量
                "organ": unit['organ'],
                "anatomical_locations": unit['anatomical_locations'],
                "original_data": unit['original_data'],
                "index_position": i
            }
            enhanced_units.append(enhanced_unit)
        
        with open(os.path.join(self.output_dir, "enhanced_units.json"), 'w', encoding='utf-8') as f:
            json.dump(enhanced_units, f, ensure_ascii=False, indent=2)
        
        # 保存原始格式的单元数据（兼容性）
        with open(os.path.join(self.output_dir, "units_data.json"), 'w', encoding='utf-8') as f:
            json.dump(units_list, f, ensure_ascii=False, indent=2)
        
        logger.info(f"诊断单元索引构建完成: {len(units_list)}个单元")
    
    def _save_metadata(self, symptoms_map: Dict, units_list: List[Dict]):
        """保存元数据和配置"""
        config = {
            "model_name": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
            "model_nickname": "enhanced_sapbert",
            "embedding_dimension": self.model.get_sentence_embedding_dimension(),
            "total_symptoms": len(symptoms_map),
            "total_units": len(units_list),
            "index_type": "IndexFlatL2",
            "index_structure": "enhanced_multi_vector",
            "features": [
                "symptoms_index_with_vectors",
                "diagnosis_index_with_vectors", 
                "basis_index_with_vectors",
                "enhanced_metadata",
                "cross_index_linking"
            ],
            "created_at": datetime.now().isoformat()
        }
        
        with open(os.path.join(self.output_dir, "enhanced_config.json"), 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        logger.info("元数据和配置保存完成")
    
    def cleanup(self):
        """清理内存"""
        if self.model:
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="增强版索引构建器 - 支持按ID范围构建")
    parser.add_argument("--source_dir", default="/home/duojiechen/Projects/Central_Data/RAG_System/train_set", help="原始数据目录")
    parser.add_argument("--output_dir", default="/home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes", help="输出索引目录")
    parser.add_argument("--model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext", help="嵌入模型名称")
    parser.add_argument("--start_id", type=int, default=1, help="起始ID（含）")
    parser.add_argument("--end_id", type=int, default=4000, help="结束ID（含）")
    args = parser.parse_args()

    DATA_DIR = args.source_dir
    OUTPUT_DIR = args.output_dir
    MODEL_NAME = args.model

    try:
        builder = EnhancedIndexBuilder(DATA_DIR, OUTPUT_DIR)
        builder.load_model(MODEL_NAME)

        # 选择ID范围文件并加载
        file_paths = EnhancedIndexBuilder.select_files_by_id_range(DATA_DIR, args.start_id, args.end_id)
        if not file_paths:
            raise RuntimeError(f"未在 {DATA_DIR} 找到符合 ID 范围 {args.start_id}-{args.end_id} 的文件")
        raw_data = builder.load_training_data_from_files(file_paths)

        # 预处理并构建索引
        symptoms_map, units_list = builder.preprocess_data(raw_data)
        builder.build_enhanced_indexes(symptoms_map, units_list)

        builder.cleanup()

        print(f"\n✅ 增强版索引构建完成！")
        print(f"📁 输出目录: {OUTPUT_DIR}")
        print(f"🗂️ 训练文件数: {len(file_paths)} (ID范围: {args.start_id}-{args.end_id})")
        print(f"🔍 新特性: 完整向量存储、跨索引关联、增强元数据")

    except Exception as e:
        logger.error(f"索引构建失败: {e}")
        raise


if __name__ == "__main__":
    main()
