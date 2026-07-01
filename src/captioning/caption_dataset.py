"""
Dataset LÉGER pour Scene Graph Captioning
"""

import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict
import numpy as np


class VGCaptionDataset(Dataset):
    """Dataset VG avec captions pré-traités (léger)"""

    def __init__(
        self,
        vg_dir: Path,
        vocabulary,
        split: str = 'train',
        max_objects: int = 50,
        max_caption_len: int = 30,
        train_ratio: float = 0.95,
    ):
        self.vg_dir = Path(vg_dir)
        self.vocab = vocabulary  # can be None for T5 training
        self.split = split
        self.max_objects = max_objects
        self.max_caption_len = max_caption_len

        self.features_dir = self.vg_dir / "features"
        self.scene_graphs_path = self.vg_dir / "vg_scene_graphs.json"

        processed_dir = self.vg_dir.parent / "processed"
        self.captions_path = processed_dir / "vg_image_captions.json"

        self.obj_vocab = self._load_json(self.vg_dir / "vg_object_vocab.json")
        self.rel_vocab = self._load_json(self.vg_dir / "vg_predicate_vocab.json")

        print(f"\n📂 Chargement VG Caption Dataset ({split})...")

        print(f"   Chargement captions...")
        with open(self.captions_path, 'r') as f:
            self.captions = json.load(f)
        self.captions = {int(k): v for k, v in self.captions.items()}
        print(f"      Captions: {len(self.captions)}")

        print(f"   Chargement scene graphs...")
        with open(self.scene_graphs_path, 'r') as f:
            sg_data = json.load(f)
        self.sg_by_id = {sg['image_id']: sg for sg in sg_data}
        print(f"      Scene graphs: {len(self.sg_by_id)}")

        self._create_samples()
        self._split_train_val(train_ratio)

        print(f"✅ Dataset prêt: {len(self)} samples")

    def _load_json(self, path):
        with open(path, 'r') as f:
            return json.load(f)

    def _create_samples(self):
        self.samples = []
        for image_id, caption in self.captions.items():
            feature_path = self.features_dir / f"{image_id}.pt"
            if not feature_path.exists():
                continue
            if image_id not in self.sg_by_id:
                continue
            self.samples.append({'image_id': image_id, 'caption': caption})
        print(f"   Samples créés: {len(self.samples)}")

    def _split_train_val(self, train_ratio):
        np.random.seed(42)
        indices = np.random.permutation(len(self.samples))
        split_idx = int(len(self.samples) * train_ratio)

        if self.split == 'train':
            self.samples = [self.samples[i] for i in indices[:split_idx]]
        else:
            self.samples = [self.samples[i] for i in indices[split_idx:]]

        print(f"   Split {self.split}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Dict:
        sample = self.samples[idx]
        image_id = sample['image_id']
        caption = sample['caption']

        feature_path = self.features_dir / f"{image_id}.pt"
        feature_data = torch.load(feature_path)

        obj_feats = feature_data['obj_feats']
        obj_labels = feature_data['obj_labels']
        boxes = feature_data['boxes']
        num_objects = obj_feats.size(0)

        sg = self.sg_by_id[image_id]
        relations = self._extract_relations(sg, num_objects)

        # truncate
        if num_objects > self.max_objects:
            obj_feats = obj_feats[:self.max_objects]
            obj_labels = obj_labels[:self.max_objects]
            boxes = boxes[:self.max_objects]
            relations = [(s, r, o) for s, r, o in relations if s < self.max_objects and o < self.max_objects]
            num_objects = self.max_objects

        # pad objects
        obj_padding_mask = torch.zeros(self.max_objects, dtype=torch.bool)
        if num_objects < self.max_objects:
            pad_size = self.max_objects - num_objects
            obj_feats = torch.cat([obj_feats, torch.zeros(pad_size, 1024)], dim=0)
            obj_labels = torch.cat([obj_labels, torch.zeros(pad_size, dtype=torch.long)], dim=0)
            boxes = torch.cat([boxes, torch.zeros(pad_size, 4)], dim=0)
            obj_padding_mask[num_objects:] = True

        out = {
            'image_id': image_id,
            'obj_feats': obj_feats,
            'obj_labels': obj_labels,
            'boxes': boxes,
            'relations': relations,
            'caption_text': caption,
            'obj_padding_mask': obj_padding_mask,
        }

        # Only create caption_tokens if vocab exists (keeps backward compatibility)
        if self.vocab is not None:
            caption_tokens = self.vocab.encode(caption, add_special_tokens=True)
            if len(caption_tokens) > self.max_caption_len:
                caption_tokens = caption_tokens[:self.max_caption_len - 1] + [self.vocab.eos_idx]

            caption_padding_mask = torch.zeros(self.max_caption_len, dtype=torch.bool)
            caption_len = len(caption_tokens)
            if caption_len < self.max_caption_len:
                pad_size = self.max_caption_len - caption_len
                caption_tokens = caption_tokens + [self.vocab.pad_idx] * pad_size
                caption_padding_mask[caption_len:] = True

            out['caption_tokens'] = torch.tensor(caption_tokens, dtype=torch.long)
            out['caption_padding_mask'] = caption_padding_mask

        return out

    def _extract_relations(self, scene_graph, max_objects):
        relationships = scene_graph.get('relationships', [])
        relations = []
        objects = scene_graph.get('objects', [])

        for rel in relationships:
            subj_id = rel.get('subject_id')
            obj_id = rel.get('object_id')
            predicate = rel.get('predicate', '')

            subj_idx = None
            obj_idx = None

            for i, obj in enumerate(objects[:max_objects]):
                if obj.get('object_id') == subj_id:
                    subj_idx = i
                if obj.get('object_id') == obj_id:
                    obj_idx = i

            if subj_idx is not None and obj_idx is not None and predicate:
                rel_idx = self.rel_vocab.get(predicate, self.rel_vocab.get('<unk>', 1))
                relations.append((subj_idx, rel_idx, obj_idx))

        return relations


def collate_fn(batch):
    # unchanged (for your old transformer training)
    return {
        'image_id': [item['image_id'] for item in batch],
        'obj_feats': torch.stack([item['obj_feats'] for item in batch]),
        'obj_labels': torch.stack([item['obj_labels'] for item in batch]),
        'boxes': torch.stack([item['boxes'] for item in batch]),
        'relations': [item['relations'] for item in batch],
        'caption_tokens': torch.stack([item['caption_tokens'] for item in batch]),
        'caption_text': [item['caption_text'] for item in batch],
        'obj_padding_mask': torch.stack([item['obj_padding_mask'] for item in batch]),
        'caption_padding_mask': torch.stack([item['caption_padding_mask'] for item in batch]),
    }