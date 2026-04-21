# LLM Testing Project

这个项目用于测试各种大语言模型（LLM）和 OCR 模型。

## 项目结构

```
llm-test/
├── datasets/                    # 测试数据集
│   └── handwriting/             # 手写文本数据
│       ├── whole_image/         # 完整手写页面图片
│       └── text_line/           # 手写文本行图片
├── output/                      # 输出结果
│   ├── hunyuan/                # HunyuanOCR 结果
│   ├── deepseek/               # DeepSeek OCR 结果
│   ├── qwen/                   # Qwen3-VL 结果
│   └── paddleocr_vl/           # PaddleOCR-VL 结果（不可用）
├── hunyuan/                    # HunyuanOCR 工作空间
│   ├── pyproject.toml          # 依赖配置
│   ├── test_hunyuanocr.py      # 测试脚本
│   └── README.md               # 详细说明
├── deepseek/                   # DeepSeek OCR 工作空间
│   ├── pyproject.toml          # 依赖配置
│   ├── test_deepseek_ocr_v2.py # 测试脚本
│   └── README.md               # 详细说明
├── qwen/                       # Qwen3-VL 工作空间
│   ├── pyproject.toml          # 依赖配置
│   ├── test_qwen_small.py      # 测试脚本
│   └── README.md               # 详细说明
├── paddleocr_vl/               # PaddleOCR-VL-1.5 工作空间
│   ├── pyproject.toml          # 依赖配置
│   ├── test_paddleocr_vl.py    # 测试脚本
│   ├── STATUS.md               # 兼容性测试结果
│   └── README.md               # 详细说明
└── compare_3_models.py         # 三模型对比脚本
```

## 模型测试状态

| 模型 | 状态 | 说明 |
|------|------|------|
| **HunyuanOCR** | ✅ 可用 | 腾讯混元OCR，中文识别效果好 |
| **DeepSeek-OCR-2** | ✅ 可用 | DeepSeek OCR，精度高 |
| **Qwen3-VL-4B** | ✅ 可用 | 通义千问视觉语言模型，适合8GB显存 |
| **PaddleOCR-VL-1.5** | ❌ 不可用 | 存在兼容性问题，详见 `paddleocr_vl/STATUS.md` |

## 快速开始

### HunyuanOCR（推荐用于中文）

```bash
cd hunyuan
uv sync
uv run python test_hunyuanocr.py
```

### DeepSeek OCR（推荐用于高精度）

```bash
cd deepseek
uv sync
uv run python test_deepseek_ocr_v2.py
```

### Qwen3-VL-4B（推荐用于8GB显存）

```bash
cd qwen
uv sync
uv run python test_qwen_small.py --limit 5
```

### PaddleOCR-VL-1.5（不可用）

```bash
# 当前存在兼容性问题，不建议使用
# 详见 paddleocr_vl/STATUS.md
```

## 模型对比

运行三模型对比脚本：

```bash
python compare_3_models.py
```

这将比较 DeepSeek、Hunyuan 和 Qwen 三个模型在相同数据集上的输出结果。

## 为什么使用独立工作空间？

不同的 OCR 模型可能需要不同版本的依赖库：

- **HunyuanOCR**: 需要特定版本的 transformers
- **DeepSeek OCR**: 需要 transformers==4.46.2
- **Qwen3-VL**: 需要 transformers>=4.46.0
- **PaddleOCR-VL**: 需要 transformers>=4.55.0（当前不可用）

使用独立的工作空间可以避免依赖冲突，每个模型都有自己的虚拟环境。

## 依赖管理

本项目使用 [uv](https://github.com/astral-sh/uv) 进行依赖管理，它比传统的 pip + venv 更快速、更可靠。

### 安装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 使用各模型工作空间

```bash
cd <model_directory>  # 例如: cd qwen
uv sync               # 安装依赖
uv run python test_<model>.py  # 运行测试
```

## 数据集

测试数据存储在 `datasets/handwriting/` 目录下，包含：
- `whole_image/` - 完整手写页面图片
- `text_line/` - 手写文本行图片

## 输出

结果将保存在 `output/` 目录下的相应子目录中，保持原始数据集的目录结构。

## 硬件要求

| 模型 | 最低显存 | 推荐显存 |
|------|---------|---------|
| HunyuanOCR | 8GB | 16GB |
| DeepSeek-OCR-2 | 8GB | 16GB |
| Qwen3-VL-4B | 8GB | 16GB |
| Qwen3-VL-8B | 16GB | 24GB |

## 模型选择建议

### 中文手写识别
- **推荐**: HunyuanOCR
- **原因**: 专门针对中文优化，识别效果好

### 高精度OCR
- **推荐**: DeepSeek-OCR-2
- **原因**: 精度高，支持复杂文档解析

### 受限显存（8GB）
- **推荐**: Qwen3-VL-4B
- **原因**: 仅4B参数，适合8GB显存

### 多语言支持
- **推荐**: Qwen3-VL 系列
- **原因**: 支持多种语言和复杂任务

## 参考文档

每个模型都有详细的 README 文档：
- [HunyuanOCR 文档](hunyuan/README.md)
- [DeepSeek OCR 文档](deepseek/README.md)
- [Qwen3-VL 文档](qwen/README.md)
- [PaddleOCR-VL 文档](paddleocr_vl/README.md)

## 模型对比报告

详细的模型对比结果请参考：
- [模型对比报告](model_comparison_report.md)

## 故障排除

### CUDA 相关问题
如果遇到 CUDA 相关错误：
1. 检查 GPU 驱动是否正确安装：`nvidia-smi`
2. 检查 PyTorch CUDA 版本：`python -c "import torch; print(torch.cuda.is_available())"`
3. 确保安装了正确版本的 PyTorch

### 内存不足
如果遇到显存不足：
1. 减少批处理大小
2. 使用更小的模型（如 Qwen3-VL-4B 而不是 8B）
3. 使用 CPU 模式（速度会很慢）

### 依赖冲突
如果遇到依赖冲突：
1. 确保在正确的工作空间目录下
2. 删除 `.venv` 目录并重新运行 `uv sync`
3. 检查 `pyproject.toml` 中的版本要求

## 贡献

欢迎添加更多模型的测试代码！请遵循现有的目录结构和工作空间模式。
