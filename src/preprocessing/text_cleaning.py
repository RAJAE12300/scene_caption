
#!/usr/bin/env python3
"""
Text cleaning for COCO (train + val_clean) and Flickr30k captions.

Outputs (data/processed/):
 - captions_train_clean.json
 - captions_val_clean.json (overwrites val_clean text if exists)
 - flickr30k_captions_clean.json
 - text_cleaning_report.txt

Usage:
    python src/preprocessing/text_cleaning.py
"""
import json
import csv
import re
from pathlib import Path
import unicodedata
from collections import Counter

# Paths
COCO_TRAIN = Path('data') / 'coco2014' / 'annotations' / 'captions_train2014.json'
COCO_VAL_CLEAN = Path('data') / 'processed' / 'captions_val2014_clean.json'  # produced earlier
FLICKR_CSV = Path('data') / 'flickr30k_images' / 'results.csv'

OUT = Path('data') / 'processed'
OUT.mkdir(parents=True, exist_ok=True)

# Regex to separate punctuation (keeps punctuation tokens)
PUNCT_RE = re.compile(r'([.,!?;:\-\(\)\[\]\"“”«»\'`…/\\])')

# Remove control chars
CTRL_RE = re.compile(r'[\r\n\t]+')

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ''
    # Unicode normalization
    s = unicodedata.normalize('NFKC', s)
    # Lowercase
    s = s.lower()
    # Replace fancy quotes with standard
    s = s.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
    s = s.replace('«', '"').replace('»', '"')
    # Remove control chars
    s = CTRL_RE.sub(' ', s)
    # Separate punctuation with spaces (user chose "séparer ponctuation")
    s = PUNCT_RE.sub(r' \1 ', s)
    # Collapse multiple spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def clean_coco(in_path: Path, out_path: Path):
    with open(in_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Clean annotations' caption field
    empty_count = 0
    for ann in data.get('annotations', []):
        raw = ann.get('caption', '')
        cleaned = normalize_text(raw)
        if cleaned == '':
            empty_count += 1
        ann['caption'] = cleaned
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return len(data.get('images', [])), len(data.get('annotations', [])), empty_count

def clean_flickr(in_csv: Path, out_json: Path):
    # Detect delimiter (pipe '|' common)
    delim = '|'
    if not in_csv.exists():
        return 0,0,0
    with open(in_csv, 'r', encoding='utf-8') as f:
        sample = f.read(2048)
        if ',' in sample and '|' not in sample:
            delim = ','
    cleaned = []
    empty_count = 0
    total = 0
    with open(in_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            total += 1
            # attempt to find image and caption columns
            if 'image_name' in row:
                img = row['image_name'].strip()
            elif 'image' in row:
                img = row['image'].strip()
            else:
                img = list(row.values())[0].strip()
            # caption column may be called 'comment' or similar
            cap = row.get('comment') or row.get('caption') or list(row.values())[-1]
            cap = cap.strip() if cap else ''
            cap_clean = normalize_text(cap)
            if cap_clean == '':
                empty_count += 1
            cleaned.append({'image_name': img, 'caption': cap_clean})
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    return total, len(cleaned), empty_count

def main():
    report_lines = []
    # COCO train
    if COCO_TRAIN.exists():
        out_train = OUT / 'captions_train_clean.json'
        imgs, anns, empty = clean_coco(COCO_TRAIN, out_train)
        report_lines.append(f"COCO train: images={imgs}, annotations={anns}, empty_captions_after_clean={empty}")
        print(report_lines[-1])
    else:
        print("COCO train annotations not found:", COCO_TRAIN)
    # COCO val (cleaned structural file exists)
    if COCO_VAL_CLEAN.exists():
        out_val = OUT / 'captions_val2014_clean_text.json'
        imgs, anns, empty = clean_coco(COCO_VAL_CLEAN, out_val)
        report_lines.append(f"COCO val_clean: images={imgs}, annotations={anns}, empty_captions_after_clean={empty}")
        print(report_lines[-1])
    else:
        print("COCO val clean file not found (expected at):", COCO_VAL_CLEAN)
    # Flickr
    if FLICKR_CSV.exists():
        out_flickr = OUT / 'flickr30k_captions_clean.json'
        total, kept, empty = clean_flickr(FLICKR_CSV, out_flickr)
        report_lines.append(f"Flickr30k: rows={total}, cleaned_rows={kept}, empty_captions_after_clean={empty}")
        print(report_lines[-1])
    else:
        print("Flickr csv not found:", FLICKR_CSV)
    # Write report
    report_path = OUT / 'text_cleaning_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    print("Wrote text cleaning report to:", report_path)

if __name__ == '__main__':
    main()