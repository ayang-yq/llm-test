"""测试 transformers 库是否正确安装"""

import sys


def test_transformers():
    """测试 transformers 库的基本功能"""
    print("=" * 50)
    print("测试 Transformers 库安装")
    print("=" * 50)

    try:
        # 1. 检查是否可以导入 transformers
        print("\n1. 导入 transformers 模块...")
        import transformers
        print(f"   ✓ 成功导入 transformers")
        print(f"   版本: {transformers.__version__}")

        # 2. 检查核心组件
        print("\n2. 检查核心组件...")
        print("   (首次导入 transformers 可能需要 10-30 秒，请耐心等待...)")
        from transformers import (
            AutoTokenizer,
            AutoModel,
            AutoModelForCausalLM,
            pipeline,
        )
        print("   ✓ AutoTokenizer")
        print("   ✓ AutoModel")
        print("   ✓ AutoModelForCausalLM")
        print("   ✓ pipeline")

        # 3. 测试创建一个简单的 pipeline
        print("\n3. 测试创建 pipeline...")
        try:
            # 使用一个轻量级的模型进行测试
            classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
            print("   ✓ 成功创建 sentiment-analysis pipeline")

            # 4. 测试推理
            print("\n4. 测试推理...")
            result = classifier("Hello, I love using transformers!")
            print(f"   输入: 'Hello, I love using transformers!'")
            print(f"   结果: {result}")
            print("   ✓ 推理成功")

        except Exception as e:
            print(f"   ✗ Pipeline 测试失败: {e}")
            print("   提示: 可能需要下载模型，首次运行会需要网络连接")

        # 5. 检查 PyTorch 可用性
        print("\n5. 检查 PyTorch 后端...")
        import torch
        print(f"   ✓ PyTorch 版本: {torch.__version__}")
        print(f"   CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA 版本: {torch.version.cuda}")
            print(f"   GPU 设备: {torch.cuda.get_device_name(0)}")

        print("\n" + "=" * 50)
        print("所有测试完成！Transformers 库安装正确。")
        print("=" * 50)
        return True

    except ImportError as e:
        print(f"\n✗ 导入失败: {e}")
        print("\n请尝试安装 transformers:")
        print("  uv pip install transformers")
        return False
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        return False


if __name__ == "__main__":
    success = test_transformers()
    sys.exit(0 if success else 1)
