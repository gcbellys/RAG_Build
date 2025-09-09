# 🔍 向量检索库使用指南

## 概述

本指南演示如何在新的向量检索库中进行搜索。系统支持多种搜索模式，包括症状搜索、诊断搜索、依据搜索和智能路由搜索。

## 🚀 快速开始

### 1. 基本搜索

```python
from src.enhanced_search_engine import EnhancedMedicalSearchEngine

# 初始化搜索引擎
engine = EnhancedMedicalSearchEngine("./enhanced_faiss_indexes")

# 执行搜索
results = engine.comprehensive_search("chest pain", top_k=3)

# 显示结果
engine.print_results(results)
```

### 2. 命令行搜索

```bash
# 基本搜索
python scripts/quick_vector_test.py

# 交互式搜索
python scripts/quick_vector_test.py interactive

# 综合测试
python scripts/test_vector_search.py --mode comprehensive
```

## 📋 搜索类型

### 1. 症状搜索
搜索与输入症状相似的症状描述。

```python
# 症状搜索
results = engine.comprehensive_search("胸痛", query_type="symptom")
```

**示例查询**:
- "chest pain"
- "呼吸困难"
- "abdominal pain"
- "头痛"

### 2. 诊断搜索
搜索与输入诊断相似的诊断结果。

```python
# 诊断搜索
results = engine.comprehensive_search("主动脉瓣狭窄", query_type="diagnosis")
```

**示例查询**:
- "aortic valve stenosis"
- "肝硬化"
- "pneumonia"
- "heart disease"

### 3. 依据搜索
搜索诊断依据和医疗判断。

```python
# 依据搜索
results = engine.comprehensive_search("为什么诊断为心脏病", query_type="basis")
```

**示例查询**:
- "诊断依据是什么"
- "how to diagnose heart disease"
- "检查结果显示什么"
- "化验结果如何"

### 4. 智能路由搜索
系统自动判断查询类型并选择相应的索引。

```python
# 自动路由搜索
results = engine.comprehensive_search("患者胸痛，心电图显示ST段抬高")
```

## 🔧 高级功能

### 1. 重排序
使用CrossEncoder模型对搜索结果进行重新排序，提高准确性。

```python
# 启用重排序
results = engine.comprehensive_search(
    "chest pain", 
    top_k=3, 
    rerank=True, 
    rerank_top_m=50
)
```

### 2. 批量搜索

```python
queries = ["chest pain", "abdominal pain", "headache"]
all_results = []

for query in queries:
    results = engine.comprehensive_search(query, top_k=3)
    all_results.append(results)
```

### 3. 性能优化

```python
# 调整返回结果数量
results = engine.comprehensive_search("chest pain", top_k=5)

# 调整重排序候选数量
results = engine.comprehensive_search(
    "chest pain", 
    rerank=True, 
    rerank_top_m=100
)
```

## 📊 输出格式

搜索结果包含以下信息：

```json
{
  "query": "chest pain",
  "query_type": "symptom",
  "results": [
    {
      "d_diagnosis": "Chest pain",
      "o_organ": {
        "organName": "Heart",
        "anatomicalLocations": ["chest"]
      },
      "similarity": 0.85,
      "rerank_score": 7.2,
      "text": "Patient presents with chest pain...",
      "s_id": "s_123",
      "u_id": "u_456",
      "index_position": 123
    }
  ],
  "context": {
    "related_symptoms": [...],
    "related_diagnoses": [...],
    "cross_references": [...]
  }
}
```

## 🧪 测试脚本

### 1. 快速测试
```bash
python scripts/quick_vector_test.py
```

### 2. 交互式测试
```bash
python scripts/quick_vector_test.py interactive
```

### 3. 综合测试
```bash
python scripts/test_vector_search.py --mode comprehensive
```

### 4. 性能测试
```bash
python scripts/test_vector_search.py --mode performance --num_queries 20
```

### 5. 单查询测试
```bash
python scripts/test_vector_search.py --mode single --query "chest pain" --rerank
```

## 📈 性能指标

| 指标 | 数值 |
|------|------|
| 单次查询时间 | ~100ms |
| 重排序查询时间 | ~500ms |
| 内存使用 | ~8GB (GPU) |
| 索引大小 | ~5.2GB |

## 🔍 搜索策略

### 1. 查询优化
- 使用具体的医学术语
- 避免过于宽泛的查询
- 结合症状和体征描述

### 2. 结果筛选
- 设置合适的top_k值
- 使用重排序提高准确性
- 结合相似度阈值过滤

### 3. 上下文利用
- 利用返回的上下文信息
- 结合相关症状和诊断
- 分析跨索引关联

## 🐛 常见问题

### 1. 索引不存在
```
❌ 索引目录不存在
```
**解决方案**: 先运行索引构建脚本
```bash
python scripts/enhanced_index_builder.py --start_id 1 --end_id 4000
```

### 2. 模型加载失败
```
❌ 模型加载失败
```
**解决方案**: 检查CUDA环境和网络连接
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. 内存不足
```
❌ GPU内存不足
```
**解决方案**: 减少batch_size或使用CPU
```python
# 在代码中设置device='cpu'
```

## 📚 更多示例

### 1. 医疗案例搜索
```python
# 复杂医疗案例
query = "患者65岁男性，主诉胸痛3天，心电图显示ST段抬高，肌钙蛋白升高"
results = engine.comprehensive_search(query, top_k=5, rerank=True)
```

### 2. 多语言搜索
```python
# 中英文混合查询
queries = [
    "chest pain 胸痛",
    "abdominal pain 腹痛", 
    "headache 头痛"
]

for query in queries:
    results = engine.comprehensive_search(query)
    print(f"查询: {query}")
    print(f"结果数: {len(results['results'])}")
```

### 3. 批量评估
```python
# 批量测试多个查询
test_queries = [
    "chest pain", "abdominal pain", "headache",
    "fever", "cough", "shortness of breath"
]

for query in test_queries:
    results = engine.comprehensive_search(query, top_k=3)
    print(f"{query}: {len(results['results'])} results")
```

---

**🎉 现在您可以开始使用向量检索库进行医疗诊断搜索了！**
