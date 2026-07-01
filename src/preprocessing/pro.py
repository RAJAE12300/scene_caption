#!/usr/bin/env python3
"""
Inventory & integrity check for COCO and Flickr30k datasets.

Outputs:
 - data/processed/missing_images.txt
 - data/processed/clean_annotations_report.txt
 - data/processed/missing_images.json (for programmatic use)

Usage (from project root):
    # activate venv first
    python src/preprocessing/inventory_check.py --check-open False

By default the script only checks file existence. Set --check-open True to also try opening images (slower).
"""
import json
import csv
from pathlib import Path
from collections import Counter
import argparse
import traceback
import sys
import os

try:
    from PIL import Image
except Exception:
    Image = None

# ---- configure your dataset paths here (relative to project root) ----
COCO_ANNOT_TRAIN = Path('data') / 'coco2014' / 'annotations' / 'captions_train2014.json'
COCO_ANNOT_VAL   = Path('data') / 'coco2014' / 'annotations' / 'captions_val2014.json'
COCO_IMAGES_DIRS = [
    Path('data') / 'coco2014' / 'images' / 'train2014',
    Path('data') / 'coco2014' / 'images' / 'val2014',
    Path('data') / 'coco2014' / 'images' / 'test2014'
]
FLICKR_CSV       = Path('data') / 'flickr30k_images' / 'results.csv'
FLICKR_IMAGES_DIR= Path('data') / 'flickr30k_images' / 'flickr30k_images'
OUT_DIR = Path('data') / 'processed'
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def file_exists_any_dir(filename, dirs):
    for d in dirs:
        p = d / filename
        if p.exists():
            return p
    return None

def check_coco_annotations(annot_path, image_dirs, check_open=False):
    data = load_json(annot_path)
    images_list = data.get('images', [])
    ann_list = data.get('annotations', [])
    missing = []
    corrupt = []
    # map image id -> file_name
    id2file = {img['id']: img['file_name'] for img in images_list}
    for img in images_list:
        fname = img.get('file_name')
        img_path = file_exists_any_dir(fname, image_dirs)
        if img_path is None:
            missing.append({'dataset':'coco', 'annot': str(annot_path), 'image_id': img.get('id'), 'file_name': fname})
        else:
            if check_open and Image:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception as e:
                    corrupt.append({'dataset':'coco','image_id': img.get('id'), 'file_name': str(img_path), 'error': str(e)})
    return {
        'total_images': len(images_list),
        'total_annotations': len(ann_list),
        'missing': missing,
        'corrupt': corrupt,
        'id2file': id2file
    }

def check_flickr_csv(csv_path, images_dir, check_open=False):
    missing = []
    corrupt = []
    total_rows = 0
    seen_images = set()
    if not csv_path.exists():
        return {'total_rows':0, 'missing':missing, 'corrupt':corrupt, 'seen_images': list(seen_images)}
    # Try common delimiters: '|' or ','
    delim = '|'
    with open(csv_path, 'r', encoding='utf-8') as f:
        sample = f.read(2048)
        if ',' in sample and '|' not in sample:
            delim = ','
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            total_rows += 1
            # column may be named 'image_name' or 'image' etc.
            if 'image_name' in row:
                imgname = row['image_name'].strip()
            elif 'image' in row:
                imgname = row['image'].strip()
            else:
                # try first column
                imgname = list(row.values())[0].strip()
            seen_images.add(imgname)
            img_path = images_dir / imgname
            if not img_path.exists():
                missing.append({'dataset':'flickr', 'file_name': imgname})
            else:
                if check_open and Image:
                    try:
                        with Image.open(img_path) as im:
                            im.verify()
                    except Exception as e:
                        corrupt.append({'dataset':'flickr','file_name': str(img_path), 'error': str(e)})
    return {'total_rows': total_rows, 'missing': missing, 'corrupt': corrupt, 'seen_images': list(seen_images)}

def main(check_open=False):
    report = {}
    total_missing = []
    total_corrupt = []
    # COCO train
    if COCO_ANNOT_TRAIN.exists():
        r = check_coco_annotations(COCO_ANNOT_TRAIN, COCO_IMAGES_DIRS, check_open=check_open)
        report['coco_train'] = r
        total_missing.extend(r['missing'])
        total_corrupt.extend(r['corrupt'])
    if COCO_ANNOT_VAL.exists():
        r2 = check_coco_annotations(COCO_ANNOT_VAL, COCO_IMAGES_DIRS, check_open=check_open)
        report['coco_val'] = r2
        total_missing.extend(r2['missing'])
        total_corrupt.extend(r2['corrupt'])
    # Flickr
    if FLICKR_CSV.exists():
        rf = check_flickr_csv(FLICKR_CSV, FLICKR_IMAGES_DIR, check_open=check_open)
        report['flickr'] = rf
        total_missing.extend(rf['missing'])
        total_corrupt.extend(rf['corrupt'])
    # summary
    total_images = 0
    if 'coco_train' in report:
        total_images += report['coco_train']['total_images']
    if 'coco_val' in report:
        total_images += report['coco_val']['total_images']
    total_rows = report.get('flickr', {}).get('total_rows', 0)
    total_images += len(report.get('flickr', {}).get('seen_images', []))

    missing_count = len(total_missing)
    corrupt_count = len(total_corrupt)
    missing_pct = (missing_count / total_images * 100) if total_images else 0.0

    # write missing_images.txt and JSON
    txt_path = OUT_DIR / 'missing_images.txt'
    json_path = OUT_DIR / 'missing_images.json'
    with open(txt_path, 'w', encoding='utf-8') as f:
        for m in total_missing:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'missing': total_missing, 'corrupt': total_corrupt}, f, ensure_ascii=False, indent=2)

    # write clean_annotations_report.txt
    rep_path = OUT_DIR / 'clean_annotations_report.txt'
    with open(rep_path, 'w', encoding='utf-8') as f:
        f.write(f"TOTAL IMAGES (COCO train+val + Flickr distinct): {total_images}\n")
        f.write(f"TOTAL MISSING FILES: {missing_count}\n")
        f.write(f"TOTAL CORRUPT FILES: {corrupt_count}\n")
        f.write(f"MISSING PERCENTAGE: {missing_pct:.4f}%\n\n")
        f.write("Details per dataset:\n")
        for k, v in report.items():
            f.write(f"--- {k} ---\n")
            if k.startswith('coco'):
                f.write(f" images: {v.get('total_images')}\n")
                f.write(f" annotations: {v.get('total_annotations')}\n")
                f.write(f" missing_count: {len(v.get('missing',[]))}\n")
                f.write(f" corrupt_count: {len(v.get('corrupt',[]))}\n")
            else:
                f.write(f" rows: {v.get('total_rows')}\n")
                f.write(f" distinct images seen: {len(v.get('seen_images',[]))}\n")
                f.write(f" missing_count: {len(v.get('missing',[]))}\n")
                f.write(f" corrupt_count: {len(v.get('corrupt',[]))}\n")
            f.write("\n")
        f.write("Sample missing entries:\n")
        for m in total_missing[:50]:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')

    # Print summary
    print("REPORT WRITTEN:")
    print(" -", txt_path)
    print(" -", json_path)
    print(" -", rep_path)
    print(f"Total images: {total_images}, Missing: {missing_count} ({missing_pct:.4f}%) , Corrupt: {corrupt_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-open', action='store_true', help='Attempt to open/verify each image (slow)')
    args = parser.parse_args()
    try:
        main(check_open=args.check_open)
    except Exception:
        traceback.print_exc()
        sys.exit(1)