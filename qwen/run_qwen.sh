#!/bin/bash

# Qwen3-VL 测试运行脚本

echo "======================================"
echo "Qwen3-VL-8B-Instruct OCR Testing"
echo "======================================"

# Check if uv is installed
echo "检查 uv..."
if ! command -v uv &> /dev/null; then
    echo "uv 未安装，请先安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "同步依赖..."
cd "$(dirname "$0")"
uv sync

echo ""
echo "开始运行 Qwen3-VL 测试..."
uv run python test_qwen3_vl.py

echo ""
echo "测试完成！"
