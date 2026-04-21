#!/usr/bin/env python3
"""
针对 8GB 显存的实用测试方案
使用官方推荐的 Qwen3VLForConditionalGeneration 类
"""

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import torch
import argparse
from pathlib import Path

def test_qwen3_vl_4b():
    """测试 Qwen3-VL-4B 模型"""
    print("尝试使用 Qwen3-VL-4B-Instruct 模型...")

    model_name = "Qwen/Qwen3-VL-4B-Instruct"  # 只有4B参数，适合8GB显存

    try:
        print(f"加载模型: {model_name}")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype="auto",  # 使用官方推荐的方式
            device_map="auto",
            trust_remote_code=True
        )

        print(f"✓ 模型加载成功，设备: {model.device}")
        return processor, model, model_name

    except Exception as e:
        print(f"❌ Qwen3-VL-4B 加载失败: {e}")
        return None, None, None

def test_with_cpu():
    """回退到CPU模式"""
    print("使用CPU模式处理（会很慢）...")

    model_name = "Qwen/Qwen3-VL-8B-Instruct"

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        device_map="cpu",
        dtype="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )

    print("✓ CPU模式加载成功")
    return processor, model, model_name

def process_images(processor, model, model_name, limit=None):
    """处理图片

    Args:
        processor: 模型处理器
        model: 模型
        model_name: 模型名称
        limit: 处理图片数量限制，None表示处理所有图片
    """
    # 设置路径
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent
    datasets_path = project_root / "datasets" / "handwriting" / "whole_image"
    output_dir = project_root / "output" / "qwen"

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找图片
    all_image_files = list(datasets_path.glob("*.jpg"))
    if limit is None:
        image_files = all_image_files
    else:
        image_files = all_image_files[:limit]

    print(f"\n找到 {len(all_image_files)} 张图片，处理 {len(image_files)} 张...")

    for i, img_path in enumerate(image_files, 1):
        try:
            print(f"[{i}/{len(image_files)}] {img_path.name}")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(img_path)},
                        {"type": "text", "text": "请提取图片中的所有文字。"},
                    ],
                }
            ]

            # 准备输入
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

            # 移动到设备
            inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                     for k, v in inputs.items()}

            # 生成（限制长度）
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)

            # 解码
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]

            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True
            )[0]

            # 保存结果
            output_path = output_dir / f"{img_path.stem}.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(output_text)

            print(f"✓ 完成: {output_path}")
            print(f"  内容: {output_text[:100]}...")

            # 清理
            del inputs, generated_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"✗ 失败: {e}")

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-4B OCR 测试 - 手写文字识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s              # 处理所有图片
  %(prog)s --limit 5    # 只处理前5张图片
  %(prog)s -l 10        # 只处理前10张图片
        """
    )
    parser.add_argument(
        "-l", "--limit",
        type=int,
        default=None,
        help="处理图片数量限制（默认：处理所有图片）"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("8GB 显存实用测试方案 - Qwen3-VL-4B")
    print("=" * 60)
    if args.limit is not None:
        print(f"处理模式: 限制处理 {args.limit} 张图片")
    else:
        print(f"处理模式: 处理所有图片")

    # 方案1: 尝试 Qwen3-VL-4B 模型
    processor, model, model_name = test_qwen3_vl_4b()

    if model is None:
        # 方案2: 回退到CPU模式
        processor, model, model_name = test_with_cpu()

    if model is not None:
        # 处理图片
        process_images(processor, model, model_name, limit=args.limit)
        print("\n✓ 处理完成！")
    else:
        print("❌ 所有方案都失败了")

if __name__ == "__main__":
    main()
