#!/usr/bin/env python3
"""检查PaddleOCR-VL-1.5环境"""

import sys
import torch
from pathlib import Path


def check_python_version():
    """检查Python版本"""
    print(f"Python版本: {sys.version}")
    if sys.version_info >= (3, 10):
        print("✓ Python版本符合要求 (>=3.10)")
        return True
    else:
        print("❌ Python版本过低，需要 >=3.10")
        return False


def check_torch():
    """检查PyTorch"""
    print(f"\nPyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    return True


def check_transformers():
    """检查transformers库"""
    try:
        import transformers
        print(f"\n✓ transformers版本: {transformers.__version__}")
        # 检查版本是否 >= 5.0.0
        from packaging import version
        if version.parse(transformers.__version__) >= version.parse("5.0.0"):
            print("✓ transformers版本符合要求 (>=5.0.0)")
            return True
        else:
            print("⚠ transformers版本过低，建议 >=5.0.0")
            print("  升级: pip install 'transformers>=5.0.0'")
            return True  # 仍然返回True，因为可能可以工作
    except ImportError:
        print("\n❌ transformers未安装")
        return False


def check_paddleocr_vl():
    """检查PaddleOCR-VL-1.5模型（Transformers API）"""
    try:
        from transformers import AutoProcessor, AutoModel

        model_name = "PaddlePaddle/PaddleOCR-VL-1.5"
        print(f"\n正在检查模型 (Transformers API): {model_name}")

        print("加载处理器...")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print("✓ 处理器加载成功")

        print("加载模型...")
        try:
            model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            device = next(model.parameters()).device
            print(f"✓ 模型加载成功，设备: {device}")
            return True
        except KeyError as e:
            if "'default'" in str(e):
                print(f"⚠ Transformers API 存在兼容性问题: {e}")
                print("  建议：使用官方 PaddleOCR 库")
                print("  安装：pip install 'paddleocr[doc-parser]'")
                return False
            raise

    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return False


def check_paddleocr_official():
    """检查官方 PaddleOCR 库"""
    try:
        from paddleocr import PaddleOCRVL

        print("\n正在检查官方 PaddleOCR 库...")
        print("✓ PaddleOCR 库已安装")

        print("尝试创建 pipeline...")
        pipeline = PaddleOCRVL()
        print("✓ Pipeline 创建成功")

        print("\n✓ 官方 API 可用！")
        print("\n推荐使用官方 API，因为它更快且支持更多功能。")
        return True

    except ImportError:
        print("\n⚠ 官方 PaddleOCR 库未安装")
        print("  安装：pip install 'paddleocr[doc-parser]'")
        return False
    except Exception as e:
        print(f"⚠ 官方 API 检查失败: {e}")
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("PaddleOCR-VL-1.5 环境检查")
    print("=" * 60)

    checks = [
        check_python_version(),
        check_torch(),
        check_transformers(),
        check_paddleocr_official(),
        check_paddleocr_vl()
    ]

    print("\n" + "=" * 60)
    if checks[3]:  # 官方API可用
        print("✓ 官方 PaddleOCR API 可用（推荐）")
        print("\n可以运行: python test_paddleocr_vl_official.py")
    elif checks[4]:  # Transformers API可用
        print("✓ Transformers API 可用")
        print("\n可以运行: python test_paddleocr_vl.py")
    else:
        print("⚠ 建议安装官方 PaddleOCR 库:")
        print("  pip install 'paddleocr[doc-parser]'")
    print("=" * 60)


if __name__ == "__main__":
    main()
