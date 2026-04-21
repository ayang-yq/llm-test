#!/usr/bin/env python3
"""
Qwen3-VL 快速测试脚本
用于验证模型安装和基本功能
建议使用 uv 运行: uv run python quick_test.py
"""

import sys
from pathlib import Path

def check_uv_environment():
    """检查是否在 uv 环境中运行"""
    import os
    uv_env = os.environ.get('UV_ENVIRON_METRICS_DISABLED') or \
             os.environ.get('VIRTUAL_ENV') or \
             'VIRTUAL_ENV' in os.environ
    if not uv_env:
        print("💡 提示: 建议使用 'uv run python quick_test.py' 运行此脚本")
    return True

def check_dependencies():
    """检查依赖是否安装"""
    print("检查依赖...")
    try:
        import torch
        print(f"✓ PyTorch 版本: {torch.__version__}")
        print(f"✓ CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✓ CUDA 设备: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"✗ PyTorch 未安装: {e}")
        return False

    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        print("✓ Transformers 已安装")
    except ImportError as e:
        print(f"✗ Transformers 未安装: {e}")
        return False

    try:
        import qwen_vl_utils
        print("✓ qwen-vl-utils 已安装")
    except ImportError as e:
        print(f"✗ qwen-vl-utils 未安装: {e}")
        print("  请运行: pip install qwen-vl-utils")
        return False

    return True

def test_model_loading():
    """测试模型加载"""
    print("\n测试模型加载...")
    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch

        model_name = "Qwen/Qwen3-VL-4B-Instruct"
        print(f"正在加载模型: {model_name}")

        # Load processor
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print("✓ 处理器加载成功")

        # Load model
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype="auto",  # 使用自动 dtype
            device_map="auto",
            trust_remote_code=True
        )
        print("✓ 模型加载成功")

        device = next(model.parameters()).device
        print(f"✓ 模型设备: {device}")

        return processor, model

    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return None, None

def test_simple_inference(processor, model):
    """测试简单推理"""
    print("\n测试推理功能...")
    try:
        import torch  # 确保导入 torch

        # Create a simple text-only test
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "你好，请用一句话介绍你自己。"},
                ],
            }
        ]

        # Preparation for inference using official method
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(model.device)

        # Inference using official method
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=128)

        # Trim the input tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        # Decode the output
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        print("✓ 推理测试成功")
        print(f"模型回复: {output_text[:100]}...")
        return True

    except Exception as e:
        print(f"✗ 推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("=" * 50)
    print("Qwen3-VL 快速测试")
    print("=" * 50)

    # Check uv environment
    check_uv_environment()

    # Check dependencies
    if not check_dependencies():
        print("\n✗ 依赖检查失败，请安装缺失的依赖")
        sys.exit(1)

    # Test model loading
    processor, model = test_model_loading()
    if processor is None or model is None:
        print("\n✗ 模型加载失败")
        sys.exit(1)

    # Test inference
    if not test_simple_inference(processor, model):
        print("\n✗ 推理测试失败")
        sys.exit(1)

    print("\n" + "=" * 50)
    print("✓ 所有测试通过！模型可以正常使用")
    print("=" * 50)
    print("\n运行OCR测试:")
    print("  uv run test_qwen_small.py")

if __name__ == "__main__":
    main()
