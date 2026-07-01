import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import torch
from torch.utils.data import Dataset


class VGRelationDataset(Dataset):
    """
    Dataset Visual Genome pour l'entraînement du modèle de relations (RelationModel).

    Hypothèses:
      - Tu as déjà préprocessé VG avec vg_preprocessing.py, donc tu disposes de:
          data/visual_genome/vg_scene_graphs.json
          data/visual_genome/vg_object_vocab.json
          data/visual_genome/vg_predicate_vocab.json

      - (Option A recommandée)
        Tu as (ou tu auras) des features pré-calculées pour chaque image, sauvegardées dans:
          data/visual_genome/features/<image_id>.pt

        Chaque fichier <image_id>.pt contient un dict:
          {
            "image_id": int,
            "obj_feats": FloatTensor (N, D),
            "boxes": FloatTensor (N, 4),  # [x, y, w, h]
            "obj_labels": LongTensor (N,),  # indices dans object_vocab
          }

        IMPORTANT: l'ordre des objets dans obj_feats / boxes / obj_labels
                   doit correspondre à l'ordre des objets dans vg_scene_graphs.json
                   ou alors tu as une correspondance claire via object_id.
    """

    def __init__(
        self,
        data_root: Path,
        use_precomputed_features: bool = True,
        max_pairs_per_image: Optional[int] = 512,
        negative_ratio: float = 1.0,
        min_objects: int = 2,
    ):
        """
        Args:
            data_root: chemin vers data/visual_genome
            use_precomputed_features: si True, charge <image_id>.pt dans features/
            max_pairs_per_image: nombre max de paires par image (pour limiter la taille)
            negative_ratio: ratio (#negatives / #positives) par image
            min_objects:  on ignore les images avec < min_objects objets
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.vg_dir = self.data_root

        self.use_precomputed_features = use_precomputed_features
        self.max_pairs_per_image = max_pairs_per_image
        self.negative_ratio = negative_ratio
        self.min_objects = min_objects

        # chemins de base
        self.scenes_path = self.vg_dir / "vg_scene_graphs.json"
        self.obj_vocab_path = self.vg_dir / "vg_object_vocab.json"
        self.pred_vocab_path = self.vg_dir / "vg_predicate_vocab.json"
        self.features_dir = self.vg_dir / "features"

        # Chargement des vocabulaires
        self.object_vocab = self._load_json(self.obj_vocab_path)
        self.predicate_vocab = self._load_json(self. pred_vocab_path)

        # ID spécial pour "aucune relation"
        # On suppose que "<none>" existe dans predicate_vocab (si tu l'as ajouté)
        self.none_predicate_id = self.predicate_vocab.get("<none>", None)
        if self.none_predicate_id is None:
            raise ValueError(
                "Le vocabulaire des prédicats doit contenir un token '<none>' "
                "pour représenter l'absence de relation."
            )

        # Chargement des scènes VG
        self.scenes = self._load_json(self.scenes_path)
        print(f"[VGDataset] Nb total de scènes chargées: {len(self.scenes)}")

        # Filtrer les scènes avec trop peu d'objets ou sans features
        self.valid_indices = self._build_valid_indices()
        print(f"[VGDataset] Nb de scènes utilisables: {len(self.valid_indices)}")

    @staticmethod
    def _load_json(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_valid_indices(self) -> List[int]:
        valid = []
        for idx, scene in enumerate(self.scenes):
            objects = scene.get("objects", [])
            if len(objects) < self.min_objects:
                continue

            if self. use_precomputed_features: 
                image_id = scene["image_id"]
                feat_path = self.features_dir / f"{image_id}.pt"
                if not feat_path. exists():
                    # Pas encore de features pour cette image
                    continue

            valid.append(idx)

        return valid

    def __len__(self) -> int:
        return len(self. valid_indices)

    # ------------------------------------------------------------------
    # Chargement des features d'une image
    # ------------------------------------------------------------------
    def _load_image_features(
        self, image_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Charge les features pré-calculées pour une image.

        Retour:
          obj_feats: (N, D)
          boxes: (N, 4)
          obj_labels:  (N,)
        """
        feat_path = self.features_dir / f"{image_id}.pt"
        if not feat_path.exists():
            raise FileNotFoundError(
                f"Features non trouvées pour image_id={image_id}: {feat_path}"
            )

        data = torch.load(feat_path, weights_only=False)
        obj_feats = data["obj_feats"].float()
        boxes = data["boxes"].float()
        obj_labels = data["obj_labels"].long()
        return obj_feats, boxes, obj_labels

    # ------------------------------------------------------------------
    # Construction des paires (positives + négatives)
    # ------------------------------------------------------------------
    def _build_pairs_for_scene(
        self, scene:  Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]: 
        """
        Construit: 
          - pair_indices: (P, 2)
          - rel_labels:   (P,)

        à partir des relations annotées dans 'scene["relationships"]'.
        On ajoute aussi des paires négatives avec le label "<none>".
        """
        objects = scene.get("objects", [])
        relations = scene.get("relationships", [])  # ✅ CORRIGÉ:  "relationships" au lieu de "relations"

        num_objs = len(objects)
        if num_objs < 2:
            return (
                torch.zeros((0, 2), dtype=torch.long),
                torch.zeros((0,), dtype=torch.long),
            )

        # Map object_id -> index local [0..num_objs-1]
        oid_to_idx: Dict[int, int] = {}
        for idx, obj in enumerate(objects):
            oid = int(obj["object_id"])
            oid_to_idx[oid] = idx

        # --- Paires positives ---
        pos_pairs: List[Tuple[int, int]] = []
        pos_labels: List[int] = []

        for rel in relations:
            subj_oid = int(rel["subject_id"])
            obj_oid = int(rel["object_id"])
            pred_name = rel.get("predicate", "").strip().lower()

            if subj_oid not in oid_to_idx or obj_oid not in oid_to_idx:
                continue
            if pred_name not in self. predicate_vocab:
                # prédicat trop rare / filtré
                continue

            i = oid_to_idx[subj_oid]
            j = oid_to_idx[obj_oid]
            pred_id = self.predicate_vocab[pred_name]

            pos_pairs.append((i, j))
            pos_labels. append(pred_id)

        num_pos = len(pos_pairs)
        if num_pos == 0:
            # aucune relation annotée exploitable
            return (
                torch.zeros((0, 2), dtype=torch.long),
                torch. zeros((0,), dtype=torch.long),
            )

        # --- Paires négatives ---
        # Toutes les paires possibles (i,j) sans relation -> label "<none>"
        all_pairs: List[Tuple[int, int]] = []
        for i in range(num_objs):
            for j in range(num_objs):
                if i == j: 
                    continue
                all_pairs.append((i, j))

        pos_set = set(pos_pairs)
        neg_candidates = [p for p in all_pairs if p not in pos_set]

        # Limiter le nombre de négatives
        max_neg = int(self.negative_ratio * num_pos)
        if max_neg > 0 and len(neg_candidates) > max_neg:
            # échantillonnage aléatoire
            neg_indices = torch. randperm(len(neg_candidates))[:max_neg].tolist()
            neg_pairs = [neg_candidates[k] for k in neg_indices]
        else:
            neg_pairs = neg_candidates

        neg_labels = [self.none_predicate_id] * len(neg_pairs)

        # --- Fusion ---
        all_pairs_tensor = torch.tensor(pos_pairs + neg_pairs, dtype=torch.long)
        all_labels_tensor = torch.tensor(pos_labels + neg_labels, dtype=torch.long)

        # Option: limiter le nb total de paires par image
        if self.max_pairs_per_image is not None and all_pairs_tensor.size(0) > self.max_pairs_per_image:
            perm = torch. randperm(all_pairs_tensor.size(0))[: self.max_pairs_per_image]
            all_pairs_tensor = all_pairs_tensor[perm]
            all_labels_tensor = all_labels_tensor[perm]

        return all_pairs_tensor, all_labels_tensor

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Dict[str, torch. Tensor]:
        scene_idx = self.valid_indices[idx]
        scene = self.scenes[scene_idx]
        image_id = int(scene["image_id"])

        # Charger les features d'objets
        obj_feats, boxes, obj_labels = self._load_image_features(image_id)

        # Construire les paires et labels
        pair_indices, rel_labels = self._build_pairs_for_scene(scene)

        sample = {
            "image_id": image_id,
            "obj_feats":  obj_feats,        # (N, D)
            "boxes": boxes,                # (N, 4)
            "obj_labels": obj_labels,      # (N,)
            "pair_indices": pair_indices,  # (P, 2)
            "rel_labels": rel_labels,      # (P,)
        }
        return sample