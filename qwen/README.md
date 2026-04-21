# Qwen3-VL OCR 测试

这个目录包含 Qwen3-VL 模型的 OCR（光学字符识别）测试脚本，专为 8GB 显存优化。

## 功能特点

- **Qwen3-VL-4B-Instruct 模型**: 适合 8GB 显存的轻量级视觉语言模型
- **批量处理**: 支持处理多种图片格式（jpg, png, jpeg）
- **手写文字识别**: 专门优化用于手写文字识别任务
- **Markdown 输出**: 自动转换为格式化的 markdown 文本
- **内存优化**: 针对 RTX 4060 Laptop GPU 等 8GB 显卡优化

## 脚本说明

### 1. quick_test.py
快速测试脚本，用于验证模型安装和基本功能。

```bash
uv run quick_test.py
```

**功能**:
- 检查依赖安装状态
- 测试模型加载
- 验证基本推理功能
- 显示 CUDA 设备信息

### 2. test_qwen_small.py
主要的 OCR 测试脚本，用于处理手写数据集。

```bash
uv run test_qwen_small.py
```

**功能**:
- 处理 `datasets/handwriting/whole_image/` 目录下的图片
- 自动创建输出目录
- 生成 markdown 格式的识别结果
- 支持 GPU 和 CPU 回退模式

## 安装依赖

使用 uv 管理依赖（推荐）：

```bash
cd qwen
uv sync
```

这将自动安装所有必需的依赖：
- `qwen-vl-utils` - Qwen 视觉语言模型工具
- `transformers` - Hugging Face transformers 库
- `torch` - PyTorch 深度学习框架
- `torchvision` - PyTorch 视觉库
- `accelerate` - 模型加速库
- `pillow` - 图像处理库
- `bitsandbytes` - 8-bit 量化支持

## 使用方法

### 快速测试

首先验证环境是否正常：

```bash
cd qwen
uv run quick_test.py
```

你应该看到类似输出：

```
==================================================
Qwen3-VL 快速测试
==================================================
检查依赖...
✓ PyTorch 版本: 2.11.0+cu130
✓ CUDA 可用: True
✓ CUDA 设备: NVIDIA GeForce RTX 4060 Laptop GPU
✓ Transformers 已安装
✓ qwen-vl-utils 已安装

测试模型加载...
正在加载模型: Qwen/Qwen3-VL-4B-Instruct
✓ 处理器加载成功
✓ 模型加载成功
✓ 模型设备: cuda:0

测试推理功能...
✓ 推理测试成功
```

### 运行 OCR 测试

处理手写数据集：

```bash
uv run test_qwen_small.py
```

脚本会：
1. 尝试使用 Qwen3-VL-4B-Instruct 模型（GPU 模式）
2. 如果 GPU 模式失败，回退到 CPU 模式
3. 处理前 2 张图片作为测试
4. 将结果保存到 `output/qwen/` 目录

## 输出结构

```
output/
└── qwen/
    ├── multiB_3336.txt
    └── multiB_8871.txt
```

每个 `.txt` 文件包含对应图片的 OCR 结果，格式为 markdown。

## 模型配置

- **模型**: Qwen/Qwen3-VL-4B-Instruct
- **架构**: Qwen3VLForConditionalGeneration
- **数据类型**: auto (自动选择最优精度)
- **设备映射**: auto (自动分配到 GPU/CPU)
- **最大输出**: 512 tokens (可根据需要调整)

## 提示词

默认使用以下提示词：

```
请提取图片中的所有文字。
```

可以根据需要在 `test_qwen_small.py` 的 `process_images` 函数中修改提示词。

## 性能优化

### 针对 8GB 显存优化

- **4B 参数模型**: 使用较小的 4B 模型而不是 8B
- **自动精度**: 使用 `dtype="auto"` 让模型自动选择最优精度
- **参数卸载**: 部分参数会自动卸载到 CPU 内存
- **显存管理**: 每张图片处理完后自动清理显存缓存

### 调整处理数量

默认处理 2 张图片，可以在 `main()` 函数中修改：

```python
process_images(processor, model, model_name, limit=5)  # 处理 5 张图片
```

### 调整输出长度

在 `process_images` 函数中修改 `max_new_tokens`：

```python
generated_ids = model.generate(**inputs, max_new_tokens=1024)  # 增加到 1024
```

## 技术实现

### 正确的模型类

使用官方推荐的 `Qwen3VLForConditionalGeneration` 类：

```python
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-4B-Instruct",
    dtype="auto",  # 自动数据类型
    device_map="auto",  # 自动设备映射
    trust_remote_code=True
)
```

### 输入处理

使用 `processor.apply_chat_template` 创建标准化的输入格式：

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text", "text": "请提取图片中的所有文字。"},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
```

## 故障排除

### 模型加载失败

如果遇到模型加载问题：

```bash
# 清理缓存并重新安装依赖
rm -rf .venv
uv sync
```

### 显存不足

如果遇到 CUDA 内存问题：

1. 减少处理的图片数量
2. 降低 `max_new_tokens` 参数
3. 使用更小的模型（4B）
4. 关闭其他占用显存的程序

### 依赖冲突

如果遇到依赖问题：

```bash
pip install --upgrade qwen-vl-utils transformers torch
```

## 官方文档

参考 [Qwen3-VL-4B-Instruct 官方文档](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 获取更多信息和最新更新。
