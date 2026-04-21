#!/bin/bash

# LLM Testing - 快捷运行脚本

echo "======================================"
echo "LLM Testing Project - 选择要运行的模型"
echo "======================================"
echo "1. HunyuanOCR (腾讯混元OCR)"
echo "2. DeepSeek OCR"
echo "3. 两个都运行"
echo ""
read -p "请选择 (1/2/3): " choice

case $choice in
    1)
        echo "运行 HunyuanOCR..."
        cd hunyuan
        uv run python test_hunyuanocr.py
        ;;
    2)
        echo "运行 DeepSeek OCR..."
        cd deepseek
        uv run python test_deepseek_ocr_v2.py
        ;;
    3)
        echo "运行 HunyuanOCR..."
        cd hunyuan
        uv run python test_hunyuanocr.py
        echo ""
        echo "运行 DeepSeek OCR..."
        cd ../deepseek
        uv run python test_deepseek_ocr_v2.py
        ;;
    *)
        echo "无效的选择"
        exit 1
        ;;
esac
