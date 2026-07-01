#!/usr/bin/env python3
"""
Build image_index_map.json for COCO (train + cleaned val) and Flickr30k.

Outputs:
 - data/processed/image_index_map.json

Usage:
  python src/preprocessing/build_image_index.py --use-clean-val True
"""
import json
from pathlib import Path
import argparse

COCO_TRAIN = Path('data') / 'coco2014' / 'annotations' / 'captions_train2014.json'
COCO_VAL   = Path('data') / 'coco2014' / 'annotations' / 'captions_val2014.json'
COCO_VAL_CLEAN = Path('data') / 'processed' / 'captions_val2014_clean.json'
COCO_IMAGE_DIRS = [
    Path('data') / 'coco2014' / 'images' / 'train2014',
    Path('data') / 'coco2014' / 'images' / 'val2014',
    Path('data') / 'coco2014' / 'images' / 'test2014'
]
FLICKR_CSV = Path('data') / 'flickr30k_images' / 'results.csv'
FLICKR_IMG_DIR = Path('data') / 'flickr30k_images' / 'flickr30k_images'
OUT = Path('data') / 'processed'
OUT.mkdir(parents=True, exist_ok=True)
OUT_MAP = OUT / 'image_index_map.json'

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def find_file_in_dirs(fname, dirs):
    for d in dirs:
        p = d / fname
        if p.exists():
            return str(p.as_posix())
    return None

def build_coco_map(annot_path, image_dirs):
    data = load_json(annot_path)
    images = data.get('images', [])
    mapping = {}
    for img in images:
        img_id = int(img['id'])
        fname = img['file_name']
        found = find_file_in_dirs(fname, image_dirs)
        mapping[str(img_id)] = found if found else None
    return mapping

def main(use_clean_val=False):
    final_map = {}
    # train
    if COCO_TRAIN.exists():
        print("Processing COCO train annotations...")
        m1 = build_coco_map(COCO_TRAIN, COCO_IMAGE_DIRS)
        final_map.update(m1)
    # val (choose clean if requested)
    val_path = COCO_VAL_CLEAN if use_clean_val and COCO_VAL_CLEAN.exists() else COCO_VAL
    if val_path.exists():
        print(f"Processing COCO val annotations ({val_path.name})...")
        m2 = build_coco_map(val_path, COCO_IMAGE_DIRS)
        final_map.update(m2)
    # (optional) Flickr: map by file name -> path (we store key as filename for flickr)
    if FLICKR_IMG_DIR.exists():
        print("Processing Flickr images directory...")
        # list files once
        for p in FLICKR_IMG_DIR.iterdir():
            if p.is_file():
                final_map[p.name] = str(p.as_posix())

    # write map
    with open(OUT_MAP, 'w', encoding='utf-8') as f:
        json.dump(final_map, f, ensure_ascii=False, indent=2)
    print("Wrote image_index_map:", OUT_MAP)
    print("Sample entries:", list(final_map.items())[:5])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-clean-val', action='store_true', help='Use cleaned val annotations if available')
    args = parser.parse_args()
    main(use_clean_val=args.use_clean_val)