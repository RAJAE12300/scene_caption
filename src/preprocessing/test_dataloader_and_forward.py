#!/usr/bin/env python3
"""
Test F+G — Minimal DataLoader + collate + forward pass through ResNet50.
This is a smoke test: loads 4 images, pads sequences and runs a forward on the encoder.
Run: python src/tests/test_dataloader_and_forward.py
"""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import numpy as np

OUT = Path('data/processed')
CAP_IDS = OUT / 'captions_train_indices.json'
IMG_MAP = OUT / 'image_index_map.json'
PAD_ID = 0
SUBWORD_MAX_LEN = 40  # adjust per your earlier setting
BATCH = 4
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Minimal dataset using the processed files
class SimpleCaptionDataset(Dataset):
    def __init__(self, caps_path, img_map, transform=None):
        self.caps = json.load(open(caps_path,'r',encoding='utf-8'))
        self.img_map = json.load(open(img_map,'r',encoding='utf-8'))
        self.ids = [item for item in self.caps if item.get('captions_ids')]
        self.transform = transform or T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, idx):
        item = self.ids[idx]
        img_id = str(item['image_id'])
        fname = item['file_name']
        # find path from image_map; key may be id or file_name
        path = None
        if img_id in self.img_map and self.img_map[img_id]:
            path = self.img_map[img_id]
        elif fname in self.img_map and self.img_map[fname]:
            path = self.img_map[fname]
        if path is None:
            raise FileNotFoundError(f"Image not found for {img_id} / {fname}")
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        # sample one caption randomly
        caps = item.get('captions_ids', [])
        cap = caps[0]  # deterministic sample for test
        return img, np.array(cap, dtype=np.int64)
def collate_fn(batch):
    imgs, caps = zip(*batch)
    imgs = torch.stack(imgs)
    lengths = [min(len(c), SUBWORD_MAX_LEN) for c in caps]
    maxlen = max(lengths)
    padded = np.full((len(caps), maxlen), PAD_ID, dtype=np.int64)
    for i,c in enumerate(caps):
        L = min(len(c), maxlen)
        padded[i,:L] = c[:L]
    caps_t = torch.from_numpy(padded)
    lengths_t = torch.tensor(lengths, dtype=torch.long)
    mask = (caps_t != PAD_ID).long()
    return imgs, caps_t, lengths_t, mask

# Prepare loader
ds = SimpleCaptionDataset(str(CAP_IDS), str(IMG_MAP))
loader = DataLoader(ds, batch_size=BATCH, shuffle=False, collate_fn=collate_fn, num_workers=0)
# take 1 batch
imgs, caps_t, lengths_t, mask = next(iter(loader))
print("Images shape:", imgs.shape)
print("Captions shape:", caps_t.shape)
print("Lengths:", lengths_t)
print("Mask shape:", mask.shape)
# forward pass through resnet50 (feature test)
import torchvision.models as models
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])  # remove classifier, get pool
resnet = resnet.to(device).eval()
with torch.no_grad():
    out = resnet(imgs.to(device))
print("Encoder output shape:", out.shape)  # expected (B, 2048, 1, 1) typically
print("DataLoader + Encoder test passed if shapes OK.")