# HunyuanOCR 工作空间

这个工作空间用于测试 HunyuanOCR 模型。

## 环境设置

```bash
# 初始化 uv 环境
uv sync

# 运行测试
uv run python test_hunyuanocr.py
```

## 项目结构

- `test_hunyuanocr.py` - HunyuanOCR 测试脚本
- `pyproject.toml` - 项目依赖配置

## 依赖版本

- `transformers` - 使用特定的 git commit 版本
- `torch` - 2.11.0+
- `pillow` - 12.2.0+
