#!/usr/bin/env python3
"""PaddleOCR-VL-1.5 使用示例"""

from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch


# 加载模型
model_path = "PaddlePaddle/PaddleOCR-VL-1.5"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
).cuda().eval()

# 加载图片
image_path = "test.jpg"
image = Image.open(image_path).convert("RGB")

# 支持的任务
tasks = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

# 选择任务
task = "ocr"  # 可以改为 "table", "formula", "chart", "spotting", "seal"

# 构建消息
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": tasks[task]},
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
outputs = model.generate(**inputs, max_new_tokens=4096)

# 解码
result = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:-1])

print(f"任务: {task}")
print(f"结果: {result}")
