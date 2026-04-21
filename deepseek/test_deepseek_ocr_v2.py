from transformers import AutoModel, AutoTokenizer
import torch
import os
import glob
from pathlib import Path
import shutil
import re

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
model_name = 'deepseek-ai/DeepSeek-OCR-2'

def clean_ocr_output(text):
    """Clean OCR output by removing format markers and coordinates, preserving text formatting"""
    # Remove special format markers first
    text = re.sub(r'<\|ref\|>text<\|/ref\|>', '', text)
    text = re.sub(r'<\|det\|>\[\[.*?\]\]<\|/det\|>', '', text)
    text = re.sub(r'<\|.*?\|>', '', text)

    # Remove any remaining coordinate patterns
    text = re.sub(r'\[\[\d+,\s*\d+,\s*\d+,\s*\d+\]\]', '', text)
    text = re.sub(r'\(\d+,\d+\),\(\d+,\d+\)', '', text)
    text = re.sub(r'\(\d+,\d+\)', '', text)

    # Clean up lines while preserving structure
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # Remove excessive spaces but keep the line structure
        cleaned_line = ' '.join(line.split())
        if cleaned_line.strip():  # Only add non-empty lines
            cleaned_lines.append(cleaned_line.strip())

    return '\n'.join(cleaned_lines)

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
try:
    # Try with FlashAttention2 first
    model = AutoModel.from_pretrained(model_name, _attn_implementation='flash_attention_2', trust_remote_code=True, use_safetensors=True)
except (ImportError, ValueError) as e:
    print(f"FlashAttention2 not available ({e}), falling back to eager attention")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, use_safetensors=True)
model = model.eval().cuda().to(torch.bfloat16)
print(f"Model loaded on device: {model.device}")

# Setup paths - script is in deepseek/ subdirectory
script_dir = Path(__file__).parent
project_root = script_dir.parent
datasets_path = project_root / "datasets" / "handwriting"
output_base_dir = project_root / "output" / "deepseek"

# Find all image files in datasets/handwriting directory
image_files = list(datasets_path.glob("**/*.jpg")) + \
              list(datasets_path.glob("**/*.png")) + \
              list(datasets_path.glob("**/*.jpeg"))

print(f"Found {len(image_files)} images to process")

# Create output directory
output_base_dir.mkdir(parents=True, exist_ok=True)

# Prompt for OCR
# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "

# Process each image
for i, image_file in enumerate(image_files, 1):
    print(f"\n[{i}/{len(image_files)}] Processing: {image_file}")

    # Generate output path maintaining directory structure
    relative_path = image_file.relative_to(datasets_path)
    output_dir = output_base_dir / relative_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Run inference
        res = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=str(image_file),
            output_path=str(output_dir),
            base_size=1024,
            image_size=768,
            crop_mode=True,
            save_results=True
        )

        # Post-process: clean the markdown file and create a clean text version
        mmd_file = output_dir / "result.mmd"
        if mmd_file.exists():
            with open(mmd_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Clean the content
            cleaned_content = clean_ocr_output(content)

            # Create a clean text file with the image name
            text_filename = image_file.stem + '.txt'
            text_filepath = output_dir / text_filename

            with open(text_filepath, 'w', encoding='utf-8') as f:
                f.write(cleaned_content)

            print(f"✓ Result saved to: {output_dir}")
            print(f"  - Clean text: {text_filepath}")

        else:
            print(f"✓ Result saved to: {output_dir}")

    except Exception as e:
        print(f"✗ Error processing {image_file}: {str(e)}")
        continue

print(f"\n✓ Processing complete! Results saved to {output_base_dir}/")
