# 🔧 环境配置指南

本文档提供了运行医疗诊断RAG系统所需环境的详细配置指南。

## 🎯 系统要求

### 硬件要求
- **GPU**: NVIDIA GPU with CUDA support (RTX 4000系列或更高推荐)
- **内存**: 最低16GB，推荐32GB+
- **存储**: 至少10GB可用空间用于模型和索引
- **CPU**: 多核处理器（推荐4+核心）

### 软件要求
- **操作系统**: Linux (推荐Ubuntu 18.04+)
- **CUDA**: 版本12.0或更高
- **Python**: 3.10或3.11
- **包管理器**: Conda (Miniconda或Anaconda)

## 🚀 Installation Steps

### Step 1: Install Miniconda

```bash
# Download Miniconda installer
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Make installer executable
chmod +x Miniconda3-latest-Linux-x86_64.sh

# Run installer
./Miniconda3-latest-Linux-x86_64.sh

# Restart shell or source profile
source ~/.bashrc
```

### Step 2: Create and Activate Conda Environment

```bash
# Create new environment
conda create -n RAG_Build python=3.10 -y

# Activate environment
conda activate RAG_Build
```

### Step 3: Install PyTorch with CUDA Support

```bash
# Install PyTorch nightly build with CUDA 12.9 support
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu129
```

**Note**: We use the nightly build to ensure compatibility with CUDA 12.9. If you have a different CUDA version, adjust accordingly.

### Step 4: Install FAISS GPU

```bash
# Install FAISS GPU version
pip install faiss-gpu
```

### Step 5: Install Sentence Transformers and Dependencies

```bash
# Install sentence-transformers (this will install transformers, huggingface-hub, etc.)
pip install sentence-transformers

# Install additional required packages
pip install pandas pyyaml tqdm
```

### Step 6: Verify Installation

```bash
# Test environment
python test_environment.py
```

## 🔧 Configuration Details

### CUDA Version Compatibility

| CUDA Version | PyTorch Command | Notes |
|--------------|-----------------|-------|
| 12.9 | `--index-url https://download.pytorch.org/whl/nightly/cu129` | Recommended |
| 12.8 | `--index-url https://download.pytorch.org/whl/nightly/cu128` | Alternative |
| 12.1 | `--index-url https://download.pytorch.org/whl/cu121` | Stable release |

### Package Versions

The system has been tested with the following versions:

```yaml
PyTorch: 2.9.0.dev20250818+cu129
FAISS: 1.7.2
SentenceTransformers: 5.1.0
NumPy: 1.26.4
Pandas: 2.3.1
Transformers: 4.55.2
```

## 🐛 Troubleshooting

### Common Issues and Solutions

#### 1. CUDA Version Mismatch

**Error**: `undefined symbol: cudaGetDriverEntryPointByVersion`

**Solution**: 
```bash
# Remove existing PyTorch installation
pip uninstall torch torchvision torchaudio -y

# Install compatible version
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu129
```

#### 2. NumPy Compatibility Issues

**Error**: `_ARRAY_API not found` or NumPy 2.x compatibility issues

**Solution**:
```bash
# Downgrade to NumPy 1.x
pip install "numpy<2"
```

#### 3. FAISS Import Errors

**Error**: `numpy.core.multiarray failed to import`

**Solution**:
```bash
# Reinstall FAISS after fixing NumPy
pip uninstall faiss-gpu -y
pip install faiss-gpu
```

#### 4. SSL/Network Issues

**Error**: `SSLError: UNEXPECTED_EOF_WHILE_READING`

**Solution**: This is usually a network issue. Try:
- Using a VPN
- Checking firewall settings
- Using a different network connection

### Environment Reset

If you encounter persistent issues, you can reset the entire environment:

```bash
# Deactivate environment
conda deactivate

# Remove environment
conda env remove -n RAG_Build

# Recreate environment
conda create -n RAG_Build python=3.10 -y
conda activate RAG_Build

# Reinstall packages following steps 3-5 above
```

## 📊 Performance Optimization

### GPU Memory Management

- **Batch Size**: Adjust batch size in scripts based on available GPU memory
- **Model Loading**: Scripts automatically unload models between processing to free memory
- **Mixed Precision**: Consider using FP16 for faster processing on supported GPUs

### Index Type Selection

| Index Type | Speed | Memory | Accuracy | Use Case |
|------------|-------|--------|----------|----------|
| IndexFlatL2 | Fast | High | Best | Small datasets, exact search |
| IndexIVFFlat | Medium | Medium | Good | Large datasets, approximate search |
| IndexHNSW | Fast | Medium | Good | Real-time search applications |

## 🔍 Verification Commands

### Check CUDA Installation

```bash
# Check CUDA version
nvidia-smi

# Check PyTorch CUDA support
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"
```

### Check Package Versions

```bash
# Check all installed packages
pip list | grep -E "(torch|faiss|sentence|numpy|pandas)"

# Check specific package
python -c "import torch; print(torch.__version__)"
```

### Test GPU Memory

```bash
# Test GPU memory allocation
python -c "import torch; print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')"
```

## 📚 Additional Resources

### Official Documentation
- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)

### Model Information
- [BGE-M3 Model](https://huggingface.co/BAAI/bge-m3)
- [SapBERT Model](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext)

### CUDA Resources
- [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
- [CUDA Compatibility Matrix](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-23-12.html#rel-23-12)

## 🎉 Next Steps

After successful environment setup:

1. **Run Environment Test**: `python test_environment.py`
2. **Build Vector Indices**: `python run_evaluation_indexing.py`
3. **Check Output**: Verify generated `faiss_indexes_*` directories
4. **Proceed to Evaluation**: Use the generated indices for model comparison

---

**Note**: Keep this environment isolated from other projects to avoid dependency conflicts. If you need to use this system in production, consider creating a Docker container with the exact environment specifications.
