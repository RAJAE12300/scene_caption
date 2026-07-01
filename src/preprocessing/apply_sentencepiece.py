#!/usr/bin/env python3
"""
Apply trained SentencePiece model to encode captions into ID sequences.

Outputs:
 - data/processed/vocab.json        (token -> id and id -> token)
 - data/processed/captions_train_indices.json
 - data/processed/captions_val_indices.json
 - data/processed/flickr30k_indices.json

Notes:
 - Adjust BOS_ID, EOS_ID to match training (we used bos_id=2, eos_id=3).
 - Use recommended subword_max_len (here set to 40). You chose max_len=20 words;
   for subwords we recommend subword_max_len=40 (adjust if you prefer).
"""
import json
from pathlib import Path
from collections import defaultdict
import sentencepiece as spm
import argparse

OUT = Path('data') / 'processed'
SPM_MODEL = OUT / 'spm.model'
SPM_VOCAB = OUT / 'spm.vocab'
VOCAB_JSON = OUT / 'vocab_sentencepiece.json'

COCO_TRAIN_CLEAN = OUT / 'captions_train_clean.json'
COCO_VAL_CLEAN_TEXT = OUT / 'captions_val2014_clean_text.json'
FLICKR_CLEAN = OUT / 'flickr30k_captions_clean.json'

OUT_TRAIN_IDS = OUT / 'captions_train_indices.json'
OUT_VAL_IDS = OUT / 'captions_val_indices.json'
OUT_FLICKR_IDS = OUT / 'flickr30k_indices.json'

# special ids (set when training)
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

def load_spm(model_path: Path):
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))
    return sp

def build_vocab_json(sp, out_path: Path):
    vocab = {}
    id2tok = {}
    for i in range(sp.get_piece_size()):
        tok = sp.id_to_piece(i)
        vocab[tok] = i
        id2tok[str(i)] = tok
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'token_to_id': vocab, 'id_to_token': id2tok}, f, ensure_ascii=False, indent=2)
    print("Saved vocab json:", out_path)

def encode_coco(coco_json_path: Path, sp, out_path: Path, subword_max_len=40):
    if not coco_json_path.exists():
        print("Not found:", coco_json_path)
        return
    with open(coco_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    images = data.get('images', [])
    annots = data.get('annotations', [])
    # group captions by image_id
    img_map = {img['id']: img['file_name'] for img in images}
    grouped = defaultdict(list)
    for a in annots:
        img_id = a['image_id']
        cap = a['caption'].strip()
        if cap == '':
            continue
        ids = sp.encode(cap, out_type=int)
        # add bos/eos
        seq = [BOS_ID] + ids[:max(0, subword_max_len-2)] + [EOS_ID]
        grouped[str(img_id)].append(seq)
    # prepare list per image entry
    result = []
    for img in images:
        iid = str(img['id'])
        item = {'image_id': int(iid), 'file_name': img['file_name'], 'captions_ids': grouped.get(iid, [])}
        result.append(item)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Wrote encoded captions for:", out_path)

def encode_flickr(flickr_clean_path: Path, sp, out_path: Path, subword_max_len=40):
    if not flickr_clean_path.exists():
        print("Flickr cleaned not found:", flickr_clean_path)
        return
    with open(flickr_clean_path, 'r', encoding='utf-8') as f:
        arr = json.load(f)
    # each row: image_name, caption
    grouped = defaultdict(list)
    for item in arr:
        img = item.get('image_name')
        cap = item.get('caption','').strip()
        if cap == '':
            continue
        ids = sp.encode(cap, out_type=int)
        seq = [BOS_ID] + ids[:max(0, subword_max_len-2)] + [EOS_ID]
        grouped[img].append(seq)
    # write list
    out = []
    for imgname, caps in grouped.items():
        out.append({'image_name': imgname, 'captions_ids': caps})
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Wrote flickr encoded:", out_path)

def main(subword_max_len=40):
    if not SPM_MODEL.exists():
        print("SentencePiece model not found:", SPM_MODEL)
        return
    sp = load_spm(SPM_MODEL)
    build_vocab_json(sp, VOCAB_JSON)
    # encode COCO train
    encode_coco(COCO_TRAIN_CLEAN, sp, OUT_TRAIN_IDS, subword_max_len=subword_max_len)
    # encode COCO val clean text
    encode_coco(COCO_VAL_CLEAN_TEXT, sp, OUT_VAL_IDS, subword_max_len=subword_max_len)
    # encode flickr
    encode_flickr(FLICKR_CLEAN, sp, OUT_FLICKR_IDS, subword_max_len=subword_max_len)
    print("All done. Note: subword_max_len used:", subword_max_len)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--subword_max_len', type=int, default=40, help='Max tokens in subword units (recommended 40 for SPM)')
    args = parser.parse_args()
    main(subword_max_len=args.subword_max_len)