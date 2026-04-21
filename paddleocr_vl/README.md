# PaddleOCR-VL-1.5 OCR 测试

## 模型信息
- **模型**: PaddlePaddle/PaddleOCR-VL-1.5
- **类型**: 视觉语言模型 (OCR)
- **参数量**: ~0.9B
- **官方文档**: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5
- **测试状态**: ❌ **当前所有方法均不可用**

## ⚠️ 重要提示

**PaddleOCR-VL-1.5 存在严重的兼容性问题**：

经过详细测试，发现：
- ❌ **Transformers API**: 与 transformers 4.x 和 5.x 都不兼容
- ❌ **官方 PaddleOCR API**: PaddlePaddle 版本不匹配，API 不兼容

详见 [STATUS.md](STATUS.md) 了解详细测试结果和错误信息。

## 推荐替代方案

由于 PaddleOCR-VL-1.5 不可用，推荐使用以下已验证可用的 OCR 模型：

### ✅ Qwen3-VL-4B/8B
- **状态**: 完全可用
- **目录**: `../qwen/`
- **优点**: transformers 兼容，性能良好，支持多任务
- **运行**: `cd ../qwen && python test_qwen_small.py --limit 5`

### ✅ DeepSeek-OCR-2
- **状态**: 完全可用
- **目录**: `../deepseek/`
- **优点**: transformers 兼容，精度高
- **运行**: `cd ../deepseek && python test_deepseek_ocr_v2.py`

### ✅ HunyuanOCR
- **状态**: 完全可用
- **目录**: `../hunyuan/`
- **优点**: transformers 兼容，中文识别好
- **运行**: `cd ../hunyuan && python test_hunyuanocr.py`

## PaddleOCR-VL-1.5 主要特性（不可用）

- **高精度**: 在OmniDocBench v1.5上达到94.5%准确率
- **多任务支持**: OCR、表格识别、图表识别、公式识别、文本定位、印章识别
- **多语言**: 支持藏文、孟加拉文等
- **高效**: 仅0.9B参数

## 兼容性问题详情

### Transformers API
| 版本 | 错误 |
|------|------|
| 4.57.6 | `TypeError: create_causal_mask() got an unexpected keyword argument 'inputs_embeds'` |
| 5.0.0 | `KeyError: 'default'` in rope initialization |
| 5.5.4 | `KeyError: 'default'` in rope initialization |

### 官方 PaddleOCR API
| 组件 | 版本 | 错误 |
|------|------|------|
| PaddleOCR + PaddlePaddle | 3.4.1 + 2.6.2 | `AttributeError: 'AnalysisConfig' object has no attribute 'set_optimization_level'` |

## 可能的解决方案

1. **等待上游修复** - Transformers 库或 PaddleOCR 更新
2. **使用 Docker** - 官方推荐 macOS 用户使用 Docker
3. **使用其他模型** - 推荐使用上述替代方案

## 测试文件（仅供参考）

- `test_paddleocr_vl_official.py` - 官方 API 测试脚本
- `test_paddleocr_vl.py` - Transformers API 测试脚本
- `quick_test.py` - 快速测试脚本
- `check_environment.py` - 环境检查脚本
- `STATUS.md` - 详细测试结果和问题分析

## 结论

**当前不推荐使用 PaddleOCR-VL-1.5**。

建议使用 Qwen3-VL、DeepSeek-OCR-2 或 HunyuanOCR，这些模型都已验证可在当前环境下正常工作。
