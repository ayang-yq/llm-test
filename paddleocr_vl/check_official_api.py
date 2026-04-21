#!/usr/bin/env python3
"""测试官方 API 是否可用"""

print("检查 paddleocr 库...")
try:
    from paddleocr import PaddleOCRVL
    print("✓ paddleocr 库已安装")

    print("\n尝试创建 pipeline...")
    pipeline = PaddleOCRVL()
    print("✓ Pipeline 创建成功")

    print("\n✓ 官方 API 可用！")
    print("\n可以运行: python test_paddleocr_vl_official.py")

except ImportError as e:
    print(f"❌ paddleocr 库未安装: {e}")
    print("\n请安装:")
    print("  pip install 'paddleocr[doc-parser]'")

except Exception as e:
    print(f"❌ 其他错误: {e}")
