# ⚡ 快速开始指南

本指南帮助您快速运行医疗诊断RAG系统。如果遇到问题，请参考[环境配置指南](environment_setup.md)进行详细故障排除。

## ⚡ 5分钟快速设置

### 前置条件检查

```bash
# 检查NVIDIA GPU
nvidia-smi

# 检查conda
conda --version

# 检查Python版本（应该是3.10+）
python --version
```

### 1. 克隆和设置

```bash
# 导航到项目目录
cd /path/to/your/project

# 创建并激活conda环境
conda create -n RAG_Build python=3.10 -y
conda activate RAG_Build
```

### 2. 安装依赖

```bash
# 安装PyTorch with CUDA 12.9支持
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu129

# 安装其他必需包
pip install faiss-gpu sentence-transformers pandas pyyaml tqdm

# 修复NumPy兼容性（如果需要）
pip install "numpy<2"
```

### 3. 准备数据

```bash
# 创建到训练数据的软链接
ln -s /path/to/your/train_set data

# 验证数据访问
ls data/ | head -5
```

### 4. 测试环境

```bash
# 运行环境测试
python test_environment.py
```

### 5. 构建索引

```bash
# 运行主索引脚本
python scripts/enhanced_index_builder.py \
  --source_dir ./data \
  --output_dir ./enhanced_faiss_indexes \
  --start_id 1 --end_id 4000
```

## 🎯 接下来会发生什么

1. **模型下载**: 脚本将自动下载SapBERT模型
2. **数据处理**: 您的医疗诊断数据将被处理和向量化
3. **索引创建**: 为每个模型构建FAISS索引
4. **输出生成**: 结果将保存在`enhanced_faiss_indexes/`目录中

## 📊 预期输出

成功执行后，您将看到：

```
enhanced_faiss_indexes/
├── symptoms.index
├── units_diagnosis.index
├── units_basis.index
├── enhanced_symptoms.json
├── enhanced_units.json
├── symptom_ids.json
├── units_data.json
└── enhanced_config.json
```

## 🚨 常见快速修复

### 如果PyTorch导入失败：
```bash
pip uninstall torch torchvision -y
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu129
```

### 如果FAISS导入失败：
```bash
pip install "numpy<2"
pip uninstall faiss-gpu -y
pip install faiss-gpu
```

### 如果模型下载失败：
```bash
# 检查网络连接
ping huggingface.co

# 尝试使用VPN或不同网络
```

## 🔍 验证成功

```bash
# 检查索引是否创建
ls -la enhanced_faiss_indexes/

# 检查文件大小（每个应该几MB）
du -sh enhanced_faiss_indexes/*.index

# 测试加载索引
python -c "
import faiss
index = faiss.read_index('enhanced_faiss_indexes/symptoms.index')
print(f'索引加载成功，包含 {index.ntotal} 个向量')
"
```

## 📚 下一步

索引构建完成后：

1. **探索生成的文件**以了解结构
2. **阅读主README.md**获取详细使用说明
3. **检查API文档**了解高级功能
4. **开始构建您的医疗RAG系统**使用生成的索引

## 🆘 需要帮助？

- **环境问题**: [环境配置指南](environment_setup.md)
- **运行时错误**: [故障排除指南](troubleshooting.md)
- **性能问题**: [性能调优](performance_tuning.md)
- **API问题**: [API参考](api_reference.md)

---

**完成时间**: ~5-10分钟（取决于下载速度）  
**需要GPU**: 是（支持CUDA的NVIDIA）  
**数据大小**: 处理1K到1M+记录的数据集
