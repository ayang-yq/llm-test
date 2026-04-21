#!/usr/bin/env python3
"""
PaddleOCR-VL-1.5 OCR测试脚本
参考官方文档: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5
支持多种任务: OCR, 表格, 图表, 公式, 文本定位, 印章识别
"""

from transformers import AutoProcessor, AutoModel
from PIL import Image
import torch
import argparse
from pathlib import Path


# 支持的任务类型和对应的提示词
PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}


def preprocess_image(img_path, task="ocr"):
    """预处理图片

    Args:
        img_path: 图片路径
        task: 任务类型，spotting任务需要放大图片

    Returns:
        处理后的PIL Image对象
    """
    image = Image.open(img_path).convert("RGB")
    orig_w, orig_h = image.size

    # Spotting任务需要放大小图片
    spotting_upscale_threshold = 1500
    if task == "spotting" and orig_w < spotting_upscale_threshold and orig_h < spotting_upscale_threshold:
        process_w, process_h = orig_w * 2, orig_h * 2
        try:
            resample_filter = Image.Resampling.LANCZOS
        except AttributeError:
            resample_filter = Image.LANCZOS
        image = image.resize((process_w, process_h), resample_filter)

    return image


def process_image(img_path, processor, model, device, task="ocr"):
    """处理单个图片并返回OCR结果

    Args:
        img_path: 图片路径
        processor: 模型处理器
        model: 模型
        device: 设备
        task: 任务类型
    """
    try:
        # 预处理图片
        image = preprocess_image(img_path, task)

        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPTS[task]},
                ],
            }
        ]

        # 设置max_pixels参数
        max_pixels = 2048 * 28 * 28 if task == "spotting" else 1280 * 28 * 28

        # 准备输入
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            images_kwargs={
                "size": {
                    "shortest_edge": processor.image_processor.min_pixels,
                    "longest_edge": max_pixels
                }
            },
        ).to(model.device)

        # 生成
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=4096)

        # 解码
        result = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:-1])

        return result

    except Exception as e:
        return f"Error processing {img_path}: {str(e)}"


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="PaddleOCR-VL-1.5 OCR 测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s              # 使用OCR任务处理所有图片
  %(prog)s --task table # 使用表格识别任务
  %(prog)s --limit 5    # 只处理前5张图片
  %(prog)s -l 10 -t spotting  # 文本定位任务处理前10张图片

支持的任务类型:
  ocr       - 通用OCR (默认)
  table     - 表格识别
  chart     - 图表识别
  formula   - 公式识别
  spotting  - 文本定位
  seal      - 印章识别
        """
    )
    parser.add_argument(
        "-t", "--task",
        type=str,
        default="ocr",
        choices=list(PROMPTS.keys()),
        help="任务类型 (默认: ocr)"
    )
    parser.add_argument(
        "-l", "--limit",
        type=int,
        default=None,
        help="处理图片数量限制（默认：处理所有图片）"
    )
    args = parser.parse_args()

    model_name_or_path = "PaddlePaddle/PaddleOCR-VL-1.5"
    print("=" * 60)
    print(f"PaddleOCR-VL-1.5 - {args.task.upper()} 任务")
    print("=" * 60)
    print(f"Loading model...")

    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        device = next(model.parameters()).device
        print(f"✓ Model loaded on device: {device}")

    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # 设置路径 - 脚本位于 paddleocr_vl/ 子目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    datasets_path = project_root / "datasets"
    output_dir = project_root / "output" / "paddleocr_vl" / args.task

    # 查找所有图片文件
    image_files = list(datasets_path.glob("**/*.jpg")) + \
                  list(datasets_path.glob("**/*.png")) + \
                  list(datasets_path.glob("**/*.jpeg"))

    if args.limit is not None:
        image_files = image_files[:args.limit]

    print(f"Found {len(image_files)} images to process")

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 处理每张图片
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {img_path}")
        result = process_image(str(img_path), processor, model, device, task=args.task)

        # 生成输出文件名
        relative_path = img_path.relative_to(datasets_path)
        output_filename = str(relative_path.with_suffix('.txt'))
        output_filepath = output_dir / output_filename

        # 创建子目录
        output_filepath.parent.mkdir(parents=True, exist_ok=True)

        # 写入结果
        with open(output_filepath, 'w', encoding='utf-8') as f:
            f.write(result)

        print(f"✓ Result saved to: {output_filepath}")
        print(f"  Preview: {result[:150]}...")

        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n✓ Processing complete! Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
