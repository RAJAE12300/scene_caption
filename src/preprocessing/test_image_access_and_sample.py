#!/usr/bin/env python3
"""
Test E — Verify image paths and open a few images via PIL.
Run: python src/tests/test_image_access_and_sample.py
"""
import json
from pathlib import Path
from PIL import Image
MAP = Path('data/processed/image_index_map.json')
if not MAP.exists():
    raise SystemExit("image_index_map.json not found")
mp = json.load(open(MAP,'r',encoding='utf-8'))
# take 15 keys and try opening
from random import sample
keys = list(mp.keys())
n = min(15, len(keys))
ok = 0
errors = []
for k in sample(keys, n):
    path = mp[k]
    if not path:
        errors.append((k, "null path"))
        continue
    p = Path(path)
    if not p.exists():
        errors.append((k, f"file not found: {p}"))
        continue
    try:
        im = Image.open(p)
        im.verify()
        ok += 1
    except Exception as e:
        errors.append((k, f"open error: {e}"))
print(f"Opened {ok}/{n} images successfully.")
if errors:
    print("Errors:")
    for e in errors:
        print(" ", e)
    raise SystemExit(1)
print("Image access test passed.")