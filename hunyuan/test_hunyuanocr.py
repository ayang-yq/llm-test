from transformers import AutoProcessor, HunYuanVLForConditionalGeneration
from PIL import Image
import torch
import os
import glob
from pathlib import Path
import re

def clean_repeated_substrings(text):
    """Clean repeated substrings in text"""
    n = len(text)
    if n<8000:
        return text
    for length in range(2, n // 10 + 1):
        candidate = text[-length:]
        count = 0
        i = n - length

        while i >= 0 and text[i:i + length] == candidate:
            count += 1
            i -= length

        if count >= 10:
            return text[:n - length * (count - 1)]

    return text

def remove_coordinates(text):
    """Remove coordinate information from OCR result, keep original text formatting"""
    # Remove coordinate patterns like (123,456),(789,012)
    # Matches: (digits,digits),(digits,digits)
    text = re.sub(r'\(\d+,\d+\),\(\d+,\d+\)', '', text)
    # Also handle single coordinate pair: (digits,digits)
    text = re.sub(r'\(\d+,\d+\)', '', text)

    # Clean up extra whitespace but preserve newlines and structure
    # Remove excessive spaces while preserving line breaks
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # Remove excessive spaces but keep the line structure
        cleaned_line = ' '.join(line.split())
        if cleaned_line:  # Only add non-empty lines
            cleaned_lines.append(cleaned_line)

    return '\n'.join(cleaned_lines)

def process_image(img_path, processor, model, device):
    """Process a single image and return OCR result"""
    try:
        image_inputs = Image.open(img_path)
        messages1 = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": (
                        "检测并识别图片中的文字，将文本坐标格式化输出。"
                    )},
                ],
            }
        ]
        messages = [messages1]
        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            for msg in messages
        ]
        inputs = processor(
            text=texts,
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            inputs = inputs.to(device)
            generated_ids = model.generate(**inputs, max_new_tokens=16384, do_sample=False)

        if "input_ids" in inputs:
            input_ids = inputs.input_ids
        else:
            print(f"inputs: # fallback for {img_path}")
            input_ids = inputs.inputs

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
        ]
        output_texts = clean_repeated_substrings(processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ))
        result = output_texts[0] if output_texts else ""
        # Remove coordinates, keep only text
        result = remove_coordinates(result)
        return result
    except Exception as e:
        return f"Error processing {img_path}: {str(e)}"

def main():
    model_name_or_path = "tencent/HunyuanOCR"
    print("Loading model...")
    processor = AutoProcessor.from_pretrained(model_name_or_path, use_fast=False)
    model = HunYuanVLForConditionalGeneration.from_pretrained(
        model_name_or_path,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        device_map="auto"
    )
    device = next(model.parameters()).device
    print(f"Model loaded on device: {device}")

    # Setup paths - script is in hunyuan/ subdirectory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    datasets_path = project_root / "datasets"
    output_dir = project_root / "output" / "hunyuan"

    # Find all image files in datasets directory
    image_files = list(datasets_path.glob("**/*.jpg")) + \
                  list(datasets_path.glob("**/*.png")) + \
                  list(datasets_path.glob("**/*.jpeg"))

    print(f"Found {len(image_files)} images to process")

    # Create output directory
    output_dir.mkdir(exist_ok=True)

    # Process each image
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {img_path}")
        result = process_image(str(img_path), processor, model, device)

        # Generate output filename based on image path
        relative_path = img_path.relative_to(datasets_path)
        output_filename = str(relative_path.with_suffix('.txt'))
        output_filepath = output_dir / output_filename

        # Create subdirectories if needed
        output_filepath.parent.mkdir(parents=True, exist_ok=True)

        # Write result to file
        with open(output_filepath, 'w', encoding='utf-8') as f:
            f.write(result)

        print(f"Result saved to: {output_filepath}")
        print(f"Result preview: {result[:200]}...")

    print(f"\n✓ Processing complete! Results saved to {output_dir}/")

if __name__ == "__main__":
    main()
