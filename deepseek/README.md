# DeepSeek OCR 工作空间

这个工作空间用于测试 DeepSeek OCR 模型。

## 环境设置

```bash
# 初始化 uv 环境
uv sync

# 运行测试
uv run python test_deepseek_ocr_v2.py
```

## 项目结构

- `test_deepseek_ocr_v2.py` - DeepSeek OCR 测试脚本
- `pyproject.toml` - 项目依赖配置

## 依赖版本

- `transformers` - 4.57.0+
- `torch` - 2.11.0+
- `addict` - 2.4.0+
- `einops` - 0.8.0+
- `matplotlib` - 3.10.0+
