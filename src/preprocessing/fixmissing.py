#!/usr/bin/env python3
"""
Fix missing images referenced in COCO captions_val2014.json by removing
entries that don't have a corresponding image file on disk.

Outputs (data/processed/):
 - captions_val2014_clean.json      # cleaned annotations (images + annotations)
 - removed_annotations.json         # list of removed image entries (image_id, file_name, annotations_count)
 - summary_cleaning.txt             # human-readable summary

Usage (from project root, venv activated):
    python src/preprocessing/fix_missing_annotations.py
"""
import json
from pathlib import Path
from collections import defaultdict

# Paths (adjust if needed)
ANNOT_VAL = Path('data') / 'coco2014' / 'annotations' / 'captions_val2014.json'
IMAGE_DIRS = [
    Path('data') / 'coco2014' / 'images' / 'val2014',
    Path('data') / 'coco2014' / 'images' / 'train2014',
    Path('data') / 'coco2014' / 'images' / 'test2014',
]
OUT_DIR = Path('data') / 'processed'
OUT_DIR.mkdir(parents=True, exist_ok=True)

def file_exists_in_dirs(fname, dirs):
    for d in dirs:
        p = d / fname
        if p.exists():
            return p
    return None

def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(obj, p):
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def main():
    if not ANNOT_VAL.exists():
        print("ERROR: annotations file not found:", ANNOT_VAL)
        return

    print("Loading annotations:", ANNOT_VAL)
    coco = load_json(ANNOT_VAL)
    images = coco.get('images', [])
    annots = coco.get('annotations', [])

    # map image_id -> file_name
    id2file = {img['id']: img['file_name'] for img in images}
    # group annotations per image_id
    img2ann = defaultdict(list)
    for a in annots:
        img2ann[a['image_id']].append(a)

    kept_images = []
    kept_image_ids = set()
    removed = []

    for img in images:
        img_id = img['id']
        fname = img.get('file_name')
        found_path = file_exists_in_dirs(fname, IMAGE_DIRS)
        if found_path:
            kept_images.append(img)
            kept_image_ids.add(img_id)
        else:
            # collect removal info
            removed.append({
                'image_id': img_id,
                'file_name': fname,
                'num_annotations': len(img2ann.get(img_id, []))
            })

    # build cleaned annotations list (only those whose image exists)
    kept_annotations = [a for a in annots if a['image_id'] in kept_image_ids]

    # prepare cleaned COCO-like JSON
    cleaned = coco.copy()
    cleaned['images'] = kept_images
    cleaned['annotations'] = kept_annotations

    # save outputs
    out_clean = OUT_DIR / 'captions_val2014_clean.json'
    out_removed = OUT_DIR / 'removed_annotations.json'
    out_summary = OUT_DIR / 'summary_cleaning.txt'

    save_json(cleaned, out_clean)
    save_json(removed, out_removed)

    with open(out_summary, 'w', encoding='utf-8') as f:
        total_images = len(images)
        removed_count = len(removed)
        kept_count = len(kept_images)
        f.write(f"Original images referenced: {total_images}\n")
        f.write(f"Images kept: {kept_count}\n")
        f.write(f"Images removed (missing): {removed_count}\n")
        f.write("\nRemoved image samples (first 50):\n")
        for r in removed[:50]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Cleaned annotations written to:", out_clean)
    print("Removed annotations list written to:", out_removed)
    print("Summary written to:", out_summary)
    print(f"Kept images: {kept_count} / {total_images} , removed: {removed_count}")

if __name__ == '__main__':
    main()