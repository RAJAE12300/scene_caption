#!/usr/bin/env python3
"""
Test B — Encode/decode sanity with SentencePiece.
Run: python src/tests/test_spm_encode_decode.py
"""
import sentencepiece as spm
import json
from pathlib import Path
SPM = Path('data/processed/spm.model')
VOC = Path('data/processed/vocab_sentencepiece.json')
CAPS_IDX = Path('data/processed/captions_train_indices.json')

if not SPM.exists():
    raise SystemExit("spm.model not found")
sp = spm.SentencePieceProcessor(model_file=str(SPM))
print("SPM pieces:", sp.get_piece_size())

# load some encoded captions and test decode
import random
with open(CAPS_IDX, 'r', encoding='utf-8') as f:
    arr = json.load(f)
# find first item with at least one caption ids
c = None
for item in arr:
    if item.get('captions_ids'):
        c = item
        break
if not c:
    raise SystemExit("No captions found in captions_train_indices.json")
sample_ids = c['captions_ids'][0]
print("Sample ids (first 20):", sample_ids[:20])
# remove BOS/EOS if present (common ids 2/3)
ids_clean = [i for i in sample_ids if i not in (0,1,2,3)]
decoded = sp.decode_ids(ids_clean)
print("Decoded sample:", decoded)
print("If decoded text is readable the test passes.")