#!/usr/bin/env python3
"""
PaddleOCR-VL-1.5 OCR测试脚本 (使用官方API)
参考官方文档: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5

使用官方的 paddleocr 库进行推理，这比 transformers 方法更快且支持更多功能。
"""

from paddleocr import PaddleOCRVL
from pathlib import Path
import argparse


def process_images(limit=None):
    """处理图片

    Args:
        limit: 处理图片数量限制，None表示处理所有图片
    """
    print("=" * 60)
    print("PaddleOCR-VL-1.5 - 官方API测试")
    print("=" * 60)

    # 创建 PaddleOCR-VL pipeline
    print("\n创建 PaddleOCR-VL pipeline...")
    try:
        pipeline = PaddleOCRVL()
        print("✓ Pipeline 创建成功")
    except Exception as e:
        print(f"❌ Pipeline 创建失败: {e}")
        print("\n请确保已安装 paddleocr:")
        print("  pip install 'paddleocr[doc-parser]'")
        return

    # 设置路径 - 脚本位于 paddleocr_vl/ 子目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    datasets_path = project_root / "datasets"
    output_dir = project_root / "output" / "paddleocr_vl" / "official"

    # 查找所有图片文件
    image_files = list(datasets_path.glob("**/*.jpg")) + \
                  list(datasets_path.glob("**/*.png")) + \
                  list(datasets_path.glob("**/*.jpeg"))

    if limit is not None:
        image_files = image_files[:limit]

    print(f"Found {len(image_files)} images to process")

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 处理每张图片
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {img_path}")

        try:
            # 运行推理
            output = pipeline.predict(str(img_path))

            # 处理输出
            for res in output:
                # 保存为 markdown
                relative_path = img_path.relative_to(datasets_path)
                output_filename = str(relative_path.with_suffix('.md'))
                output_filepath = output_dir / output_filename
                output_filepath.parent.mkdir(parents=True, exist_ok=True)

                # 保存 markdown 结果
                res.save_to_markdown(save_path=str(output_filepath.parent))
                print(f"✓ Result saved to: {output_filepath}")

                # 同时保存纯文本版本
                text_filepath = output_filepath.with_suffix('.txt')
                with open(text_filepath, 'w', encoding='utf-8') as f:
                    # 提取文本内容
                    if hasattr(res, 'rec_texts'):
                        f.write('\n'.join(res.rec_texts))
                    else:
                        # 如果没有 rec_texts，保存 markdown 内容
                        with open(output_filepath, 'r', encoding='utf-8') as md_file:
                            f.write(md_file.read())
                print(f"  Text saved to: {text_filepath}")

        except Exception as e:
            print(f"✗ Error processing {img_path}: {str(e)}")
            continue

    print(f"\n✓ Processing complete! Results saved to {output_dir}/")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="PaddleOCR-VL-1.5 OCR 测试 (官方API)",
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

    process_images(limit=args.limit)


if __name__ == "__main__":
    main()
