#!/usr/bin/env python3
"""
Test C+D — Vocab stats and subword length distribution.
Run: python src/tests/test_vocab_stats_and_lengths.py
"""
import json
from pathlib import Path
from collections import Counter
SPM = Path('data/processed/spm.model')
CAP_IDS = Path('data/processed/captions_train_indices.json')
import sentencepiece as spm

sp = spm.SentencePieceProcessor(model_file=str(SPM))
print("SPM vocab size:", sp.get_piece_size())

with open(CAP_IDS, 'r', encoding='utf-8') as f:
    arr = json.load(f)

lengths = []
count = 0
for item in arr:
    for cap in item.get('captions_ids', [])[:1]:  # sample first caption per image for speed
        lengths.append(len(cap))
    count += 1
    if count >= 20000:  # sample limit
        break

import numpy as np
lengths = np.array(lengths)
print("Sampled captions:", len(lengths))
print("Min:", int(lengths.min()), "Median:", int(np.median(lengths)), "Mean:", round(float(lengths.mean()),2), "Max:", int(lengths.max()))
# coverage
for L in [20,30,40,48,60]:
    pct = (lengths <= L).mean()*100
    print(f"<= {L}: {pct:.2f}%")