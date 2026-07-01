#!/usr/bin/env python3
"""
Train SentencePiece model on cleaned captions.

Outputs:
 - data/processed/spm.model
 - data/processed/spm.vocab
 - data/processed/sentencepiece_corpus.txt (intermediate)

Usage:
    python src/preprocessing/train_sentencepiece.py --vocab_size 8000

Notes:
 - Requires: pip install sentencepiece
"""
import argparse
from pathlib import Path
import sentencepiece as spm
import json

OUT = Path('data') / 'processed'
OUT.mkdir(parents=True, exist_ok=True)

# Files produced/consumed
CORPUS = OUT / 'sentencepiece_corpus.txt'
SPM_PREFIX = OUT / 'spm'
SPM_MODEL = OUT / 'spm.model'
SPM_VOCAB = OUT / 'spm.vocab'

# Input cleaned caption files (from previous step)
COCO_TRAIN_CLEAN = OUT / 'captions_train_clean.json'
COCO_VAL_CLEAN_TEXT = OUT / 'captions_val2014_clean_text.json'
FLICKR_CLEAN = OUT / 'flickr30k_captions_clean.json'

def gather_captions(output_path: Path):
    # Aggregate captions into one line-per-sentence corpus
    with open(output_path, 'w', encoding='utf-8') as out:
        # COCO train
        if COCO_TRAIN_CLEAN.exists():
            with open(COCO_TRAIN_CLEAN, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for ann in data.get('annotations', []):
                    cap = ann.get('caption', '').strip()
                    if cap:
                        out.write(cap + '\n')
        # COCO val_clean text
        if COCO_VAL_CLEAN_TEXT.exists():
            with open(COCO_VAL_CLEAN_TEXT, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for ann in data.get('annotations', []):
                    cap = ann.get('caption', '').strip()
                    if cap:
                        out.write(cap + '\n')
        # Flickr cleaned
        if FLICKR_CLEAN.exists():
            with open(FLICKR_CLEAN, 'r', encoding='utf-8') as f:
                arr = json.load(f)
                for item in arr:
                    cap = item.get('caption','').strip()
                    if cap:
                        out.write(cap + '\n')
    print("Corpus written to", output_path)

def train_spm(corpus_path: Path, model_prefix: str, vocab_size: int):
    # Train BPE model with specific ids for special tokens
    spm.SentencePieceTrainer.Train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type='bpe',
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=''
    )
    print("Trained sentencepiece model:", model_prefix + '.model')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab_size', type=int, default=8000)
    args = parser.parse_args()
    gather_captions(CORPUS)
    train_spm(CORPUS, str(SPM_PREFIX), args.vocab_size)
    print("Model and vocab saved to:", SPM_MODEL, SPM_VOCAB)

if __name__ == '__main__':
    main()