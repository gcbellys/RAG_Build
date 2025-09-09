# 🚀 增强版FAISS多向量结构化检索系统

## 📋 系统概述

本系统实现了您理想中的**多向量结构化检索**逻辑，将医疗诊断数据按照症状、诊断、依据三个维度进行分离存储，并通过智能路由和上下文组装实现精准的跨索引检索。

## 🏗️ 系统架构

### 第一阶段：离线数据处理与索引构建
```
原始数据 → 预处理 → 向量化 → 多索引存储 → 增强元数据
```

### 第二阶段：在线查询处理与检索生成
```
用户查询 → 智能路由 → 定向搜索 → 上下文组装 → 结果生成
```

## 📁 文件结构

```
Rag_Build/
├── enhanced_index_builder.py      # 增强版索引构建器
├── enhanced_search_engine.py      # 增强版搜索引擎
├── test_search_offline.py         # 离线测试脚本
├── data/                          # 训练数据目录（软链接）
├── faiss_indexes/                 # 原始索引
│   └── faiss_indexes_sapbert/
└── enhanced_faiss_indexes/        # 增强版索引（构建后生成）
```

## 🔧 核心特性

### 1. **多向量分离存储**
- **症状索引**: 专门存储症状信息
- **诊断索引**: 专门存储诊断信息  
- **依据索引**: 专门存储医疗依据
- **完整向量保存**: 每个文本都保存完整的向量表示

### 2. **智能查询路由**
- 自动判断查询意图（症状/诊断/依据）
- 基于关键词匹配的路由规则
- 可扩展为LLM路由（推荐）

### 3. **跨索引关联**
- 通过`parent_s_id`建立症状与诊断单元的关联
- 支持反向查找和上下文组装
- 实现真正的多维度检索

### 4. **增强元数据**
- 保存完整的原始数据
- 记录向量位置和索引信息
- 支持复杂的查询和分析

## 🚀 使用方法

### 步骤1：用前4000文件构建增强版索引（训练集）

```bash
# 激活环境
conda activate RAG_Build

# 使用前4000个文件（ID: 1-4000）构建增强索引
python enhanced_index_builder.py \
  --source_dir ./data \
  --output_dir ./enhanced_faiss_indexes \
  --start_id 1 \
  --end_id 4000 \
  --model cambridgeltl/SapBERT-from-PubMedBERT-fulltext
```

**输出**: `./enhanced_faiss_indexes/` 目录，包含：
- `symptoms.index` - 症状FAISS索引
- `units_diagnosis.index` - 诊断FAISS索引  
- `units_basis.index` - 依据FAISS索引
- `enhanced_symptoms.json` - 增强症状数据
- `enhanced_units.json` - 增强单元数据
- `enhanced_config.json` - 系统配置

### 步骤2：在测试集（4001+）上进行检索

```bash
# 方式A：直接输入查询（如来自 diagnostic_4001+ 的症状）
python enhanced_search_engine.py --query "80 millimeter aortic valve gradient" --top_k 3

# 方式B：也可自行编写脚本遍历 /Central_Data/RAG_System/test_set/ 下的 4001+ 文件取症状逐条查询
```

**功能**: 
- 智能查询路由
- 多向量检索
- 上下文组装
- 跨索引关联

## 🔍 搜索流程详解

### 示例查询：`"80 millimeter aortic valve gradient"`

#### 1. **查询路由**
- 系统分析：包含"avr"、"aortic graft"等心脏相关术语
- 路由结果：`diagnosis` (诊断查询)

#### 2. **定向向量搜索（余弦相似度）**
- 构建阶段：所有向量已归一化，索引使用 `IndexFlatIP`（内积≈余弦）
- 查询阶段：query 归一化，进行内积检索，直接以内积作为相似度
- 可选：先召回 `--rerank_top_m`，后用 `--rerank` 启用CrossEncoder重排

#### 3. **上下文组装**
- 根据`parent_s_id`查找相关症状
- 在`symptoms_index`中获取症状信息
- 组装完整的医疗上下文

#### 4. **结果生成**
- 主要搜索结果：最相关的候选（已可选CrossEncoder重排）
- 相关症状：与诊断关联的症状
- 跨索引摘要：关联统计信息

## 📊 与原始系统对比

| 特性 | 原始系统 | 增强版系统 |
|------|----------|------------|
| 向量存储 | 仅索引 | 完整向量+索引 |
| 查询路由 | 无 | 智能路由 |
| 跨索引关联 | 无 | 完整关联 |
| 上下文组装 | 无 | 自动组装 |
| 元数据 | 基础 | 增强完整 |
| 搜索精度 | 中等 | 高精度 |

## 🎯 理想逻辑实现状态

### ✅ **已完全实现**
1. **唯一ID分配**: s_id, u_id全局唯一
2. **症状索引**: 独立存储和检索
3. **诊断单元索引**: 包含诊断和依据
4. **关联关系**: parent_s_id链接
5. **查询路由**: 智能判断查询类型
6. **定向搜索**: 根据类型选择索引
7. **上下文组装**: 跨索引信息关联
8. **结果生成**: 结构化输出

### 🔄 **可进一步优化**
1. **LLM路由**: 用大模型替代关键词路由
2. **相似度算法**: 实现更复杂的相似度计算
3. **答案生成**: 集成LLM生成最终答案
4. **缓存优化**: 添加结果缓存机制

## 🚀 下一步建议

### 1. **立即可用**
- 运行`enhanced_index_builder.py`构建索引
- 使用`enhanced_search_engine.py`进行搜索
- 体验完整的多向量检索功能

### 2. **功能扩展**
- 集成LLM进行查询路由
- 已切换为余弦相似度（归一化+内积），支持可选CrossEncoder重排
- 实现答案生成功能
## 🧪 新参数与用法示例

### 构建（前4000）
```bash
python enhanced_index_builder.py \
  --source_dir /home/duojiechen/Projects/Central_Data/RAG_System/train_set \
  --output_dir /home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes \
  --start_id 1 --end_id 4000
```

### 查询（测试集症状，先召回再重排）
```bash
python enhanced_search_engine.py \
  --index_dir /home/duojiechen/Projects/Rag_system/Rag_Build/enhanced_faiss_indexes \
  --query "80 millimeter aortic valve gradient" \
  --query_type symptom \
  --top_k 3 \
  --rerank \
  --rerank_model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank_top_m 50
```


### 3. **性能优化**
- 添加向量缓存
- 优化搜索算法
- 支持批量查询

## 🔧 故障排除

### 常见问题

1. **索引目录不存在**
   ```bash
   # 先运行构建器
   python enhanced_index_builder.py
   ```

2. **模型加载失败**
   ```bash
   # 检查CUDA环境
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **内存不足**
   - 减少`top_k`参数
   - 分批处理数据
   - 使用GPU内存优化

## 📞 技术支持

如果您在使用过程中遇到任何问题，请检查：
1. 环境配置是否正确
2. 数据目录是否存在
3. 模型是否成功下载
4. 日志输出的错误信息

---

**🎉 恭喜！您现在拥有了一个完整的、符合理想逻辑的多向量结构化检索系统！**
