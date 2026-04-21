# PaddleOCR-VL-1.5 API 兼容性测试总结

## 测试结果

| 方法 | 版本 | 状态 | 错误 |
|------|------|------|------|
| Transformers API | 4.57.6 | ❌ 失败 | `TypeError: create_causal_mask() got an unexpected keyword argument 'inputs_embeds'` |
| Transformers API | 5.0.0 | ❌ 失败 | `KeyError: 'default'` in rope initialization |
| Transformers API | 5.5.4 | ❌ 失败 | `KeyError: 'default'` in rope initialization |
| 官方 PaddleOCR API | 3.4.1 + PaddlePaddle 2.6.2 | ❌ 失败 | `AttributeError: 'AnalysisConfig' object has no attribute 'set_optimization_level'` |

## 问题分析

### Transformers API

#### Transformers 4.x (4.57.6)
- **问题**: 模型代码与 transformers 库的 `create_causal_mask()` 函数不兼容
- **原因**: 函数参数签名变化，模型传递了 `inputs_embeds` 参数但函数不接受
- **状态**: 需要更新模型代码或使用兼容的 transformers 版本

#### Transformers 5.x (5.0.0, 5.5.4)
- **问题**: 模型配置使用 `rope_type='default'`，但 transformers 5.x 不支持此类型
- **原因**: transformers 5.x 的 `ROPE_INIT_FUNCTIONS` 字典中没有 'default' 键
- **支持的 rope_type**: `linear`, `dynamic`, `yarn`, `longrope`, `llama3`

### 官方 PaddleOCR API

#### PaddleOCR 3.4.1 + PaddlePaddle 2.6.2
- **问题**: paddlex 3.4.3 与 PaddlePaddle 2.6.2 之间的 API 不兼容
- **错误**: `AnalysisConfig.set_optimization_level()` 方法不存在
- **原因**: PaddlePaddle 2.6.2 的 API 已更改，但 paddlex 仍在使用旧 API
- **官方文档建议**: PaddlePaddle 3.2.1，但此版本不存在

## 结论

### ❌ 所有方法当前均不可用

经过测试，PaddleOCR-VL-1.5 的两种使用方式都存在严重的兼容性问题：

1. **Transformers API**: 与 transformers 4.x 和 5.x 都不兼容
2. **官方 PaddleOCR API**: PaddlePaddle 版本不匹配，API 不兼容

### 可能的解决方案

1. **等待上游修复**
   - Transformers 库更新支持 PaddleOCR-VL-1.5
   - PaddleOCR-VL-1.5 模型代码更新
   - PaddlePaddle 发布兼容的版本

2. **使用其他 OCR 模型**
   - Qwen3-VL-4B/8B（已测试可用）
   - DeepSeek-OCR-2（已测试可用）
   - HunyuanOCR（已测试可用）

3. **Docker 环境**
   - 官方文档推荐使用 Docker（macOS 用户）
   - 可能提供兼容的环境配置

## 测试文件

- `test_paddleocr_vl_official.py` - 官方 API 测试（不可用）
- `test_paddleocr_vl.py` - Transformers API 测试（不可用）
- `quick_test.py` - 快速测试脚本
- `check_environment.py` - 环境检查脚本

## 参考信息

- 模型配置显示: `"transformers_version": "4.55.0"`
- 官方文档推荐: `transformers>=5.0.0` 和 `paddlepaddle-gpu==3.2.1`
- 实际情况: 推荐的版本均不可用或不兼容

## 建议

**当前不推荐使用 PaddleOCR-VL-1.5**，建议使用其他已验证可用的 OCR 模型：

✅ **推荐模型**:
- Qwen3-VL-4B/8B - transformers 兼容，性能良好
- DeepSeek-OCR-2 - transformers 兼容，精度高
- HunyuanOCR - transformers 兼容，中文识别好

这些模型都已经过验证，可以在当前环境下正常工作。
