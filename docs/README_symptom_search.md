# 🔍 症状相似度检索

## 功能说明

基于向量相似度的症状检索系统，从test_set中找到与查询症状最相似的结果。

## 使用方法

### 1. 命令行搜索
```bash
# 搜索指定症状
python symptom_search.py --query "80 millimeter aortic valve gradient"

# 返回更多结果
python symptom_search.py --query "chest pain" --top_k 5

# 保存结果到文件
python symptom_search.py --query "shortness of breath" --save
```

### 2. 交互式搜索
```bash
python symptom_search.py
```

### 3. 运行测试
```bash
python test_symptom_search.py
```

## 输出格式

```
🔍 查询症状: '80 millimeter aortic valve gradient'
📋 找到 3 个最相似的症状:
================================================================================

🏆 排名 1 (相似度: 0.9876)
   症状: 80 millimeter aortic valve gradient
   来源: diagnostic_4000.json
   器官: Heart (Cor)
   诊断: Diagnoses: Pure hypercholesterolemia Unspecified pleural effusion...
   单元数: 10
------------------------------------------------------------

🏆 排名 2 (相似度: 0.8543)
   症状: aortic valve stenosis
   来源: diagnostic_4001.json
   器官: Heart (Cor)
   诊断: Severe aortic valve stenosis...
   单元数: 5
------------------------------------------------------------
```

## 核心特性

- ✅ 基于SapBERT医学向量模型
- ✅ FAISS高效相似度检索
- ✅ 返回相似度最高的症状
- ✅ 支持保存检索结果
- ✅ 简洁明了的输出格式

现在可以直接使用！🎯
