#!/usr/bin/env python3
"""快速测试PaddleOCR-VL-1.5模型"""

from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
from pathlib import Path


def quick_test():
    """快速测试模型加载和推理"""
    model_name = "PaddlePaddle/PaddleOCR-VL-1.5"

    print("=" * 60)
    print("PaddleOCR-VL-1.5 快速测试")
    print("=" * 60)

    # 加载模型
    print(f"\n加载模型: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    device = next(model.parameters()).device
    print(f"✓ 模型加载成功，设备: {device}")

    # 查找测试图片
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    datasets_path = project_root / "datasets"

    # 查找第一张图片
    image_files = list(datasets_path.glob("**/*.jpg")) + \
                  list(datasets_path.glob("**/*.png")) + \
                  list(datasets_path.glob("**/*.jpeg"))

    if not image_files:
        print("\n❌ 未找到测试图片")
        print(f"  请在 {datasets_path} 目录下放置一些测试图片")
        return

    # 使用第一张图片进行测试
    test_image = image_files[0]
    print(f"\n使用测试图片: {test_image.name}")

    # 预处理图片
    image = Image.open(test_image).convert("RGB")

    # 测试OCR任务
    print("\n测试任务: OCR")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "OCR:"},
            ],
        }
    ]

    # 准备输入
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    # 生成
    print("正在生成...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)

    # 解码
    result = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:-1])

    print("\n" + "=" * 60)
    print("识别结果:")
    print("=" * 60)
    print(result)
    print("=" * 60)

    print("\n✓ 快速测试完成！")
    print(f"\n要处理更多图片，运行:")
    print(f"  python test_paddleocr_vl.py")


if __name__ == "__main__":
    quick_test()
