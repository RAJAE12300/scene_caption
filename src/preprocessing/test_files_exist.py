#!/usr/bin/env python3
"""
Test A — Verify processed files exist.
Run: python src/tests/test_files_exist.py
"""
from pathlib import Path
files = [
    "data/processed/captions_train_clean.json",
    "data/processed/captions_train_indices.json",
    "data/processed/captions_val_indices.json",
    "data/processed/captions_val2014_clean.json",
    "data/processed/flickr30k_captions_clean.json",
    "data/processed/flickr30k_indices.json",
    "data/processed/image_index_map.json",
    "data/processed/spm.model",
    "data/processed/vocab_sentencepiece.json"
]
missing = []
for f in files:
    p = Path(f)
    if not p.exists():
        missing.append(f)
print("Checked files:")
for f in files:
    print(" -", f, ":", "OK" if Path(f).exists() else "MISSING")
print()
if missing:
    print("MISSING FILES:", len(missing))
    for m in missing:
        print("  ", m)
    raise SystemExit(1)
print("All required processed files are present.")