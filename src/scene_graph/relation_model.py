import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RelationModelConfig:
    """
    Configuration du modèle de prédiction de relations (Scene Graph Generation).

    - visual_dim: dimension des features visuelles d'objet (ex: 1024 ou 2048)
    - obj_emb_dim: dimension des embeddings de labels d'objet
    - geom_dim: dimension des features géométriques (définies plus bas)
    - hidden_dim: taille des couches cachées du MLP
    - num_predicates: taille du vocabulaire de relations (vg_predicate_vocab)
    - dropout: taux de dropout dans le MLP
    """
    visual_dim: int = 1024
    obj_emb_dim: int = 128
    geom_dim: int = 16
    hidden_dim: int = 512
    num_predicates: int = 5501  # à adapter à ton vocab (len(vg_predicate_vocab))
    dropout: float = 0.3


class RelationModel(nn.Module):
    """
    Modèle de prédiction de relations entre paires d'objets.

    Entrées pour un batch:
      - obj_feats:  (B, N, visual_dim)   # features visuelles des objets
      - obj_labels: (B, N)               # indices dans le vocabulaire d'objets
      - boxes:      (B, N, 4)            # [x, y, w, h] en coordonnées absolues
      - pair_indices: (B, P, 2)          # indices (i, j) des paires d'objets à considérer

    Sorties:
      - logits: (B, P, num_predicates)   # scores pour chaque predicate
    """

    def __init__(self, cfg: RelationModelConfig, num_object_classes: int):
        super().__init__()
        self.cfg = cfg

        # Embeddings pour les labels d'objets
        self.obj_embedding = nn.Embedding(num_object_classes, cfg.obj_emb_dim)

        # Projeteur optionnel des features visuelles (pour homogénéiser)
        self.visual_proj = nn.Linear(cfg.visual_dim, cfg.visual_dim)
        self.visual_ln = nn.LayerNorm(cfg.visual_dim)

        # MLP pour encoder les features géométriques (à partir de 8 features brutes)
        self.geom_encoder = nn.Sequential(
            nn.Linear(8, cfg.geom_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.geom_dim, cfg.geom_dim),
            nn.ReLU(inplace=True),
        )

        # Dimension totale en entrée du MLP final
        pair_input_dim = (
            cfg.visual_dim * 2  # f_i, f_j
            + cfg.obj_emb_dim * 2  # e_obj_i, e_obj_j
            + cfg.geom_dim  # geom_ij encodé
        )

        self.mlp = nn.Sequential(
            nn.Linear(pair_input_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_predicates),
        )

        self._init_parameters()

    def _init_parameters(self):
        # Initialisation Xavier pour les couches linéaires
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _compute_geom_features(
        boxes: torch.Tensor,
        pair_indices: torch.Tensor,
        eps: float = 1e-3,
    ) -> torch.Tensor:
        """
        Calcule des features géométriques pour chaque paire (i, j).

        boxes: (B, N, 4)  -> [x, y, w, h]
        pair_indices: (B, P, 2) -> indices i, j

        Retour:
          geom_feats: (B, P, 8)
        """
        B, N, _ = boxes.shape
        _, P, _ = pair_indices.shape

        device = boxes.device

        # Normaliser par la taille globale (approx W,H) -> max(x+w), max(y+h)
        x = boxes[..., 0]
        y = boxes[..., 1]
        w = boxes[..., 2].clamp(min=eps)
        h = boxes[..., 3].clamp(min=eps)

        x2 = x + w
        y2 = y + h

        W = x2.max(dim=1, keepdim=True).values
        H = y2.max(dim=1, keepdim=True).values

        # Sélectionner les boxes i, j
        # pair_indices: (B, P, 2) -> i, j
        idx_i = pair_indices[..., 0]  # (B, P)
        idx_j = pair_indices[..., 1]  # (B, P)

        # gather: (B, P)
        x_i = torch.gather(x, 1, idx_i)
        y_i = torch.gather(y, 1, idx_i)
        w_i = torch.gather(w, 1, idx_i)
        h_i = torch.gather(h, 1, idx_i)
        x2_i = torch.gather(x2, 1, idx_i)
        y2_i = torch.gather(y2, 1, idx_i)

        x_j = torch.gather(x, 1, idx_j)
        y_j = torch.gather(y, 1, idx_j)
        w_j = torch.gather(w, 1, idx_j)
        h_j = torch.gather(h, 1, idx_j)
        x2_j = torch.gather(x2, 1, idx_j)
        y2_j = torch.gather(y2, 1, idx_j)

        # Centres
        cx_i = x_i + 0.5 * w_i
        cy_i = y_i + 0.5 * h_i
        cx_j = x_j + 0.5 * w_j
        cy_j = y_j + 0.5 * h_j

        # Features géométriques brutes (8 dims)
        # 1) offsets normalisés
        dx = (cx_j - cx_i) / (W + eps)
        dy = (cy_j - cy_i) / (H + eps)
        dw = torch.log(w_j / w_i)
        dh = torch.log(h_j / h_i)

        # 2) tailles relatives
        w_rel = w_i / (W + eps)
        h_rel = h_i / (H + eps)
        w_rel_j = w_j / (W + eps)
        h_rel_j = h_j / (H + eps)

        # 3) IoU (approx)
        inter_x1 = torch.max(x_i, x_j)
        inter_y1 = torch.max(y_i, y_j)
        inter_x2 = torch.min(x2_i, x2_j)
        inter_y2 = torch.min(y2_i, y2_j)

        inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
        inter_area = inter_w * inter_h
        area_i = w_i * h_i
        area_j = w_j * h_j
        union_area = area_i + area_j - inter_area + eps
        iou = inter_area / union_area

        # concat en 8 dims
        geom_feats = torch.stack(
            [
                dx,
                dy,
                dw,
                dh,
                w_rel,
                h_rel,
                w_rel_j,
                h_rel_j,
            ],
            dim=-1,
        )  # (B, P, 8)

        # On pourrait aussi concaténer iou, mais ici on garde 8 dims fixes.
        # Si tu veux ajouter IoU, il suffit d'augmenter à 9 et adapter geom_dim.

        return geom_feats

    def forward(
        self,
        obj_feats: torch.Tensor,
        obj_labels: torch.Tensor,
        boxes: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        obj_feats:   (B, N, visual_dim)
        obj_labels:  (B, N)
        boxes:       (B, N, 4)   [x, y, w, h]
        pair_indices:(B, P, 2)
        pair_mask:   (B, P) bool, optionnel (True = garder, False = ignorer)

        Retour:
          logits: (B, P, num_predicates)
        """
        B, N, D = obj_feats.shape
        _, P, _ = pair_indices.shape

        device = obj_feats.device

        # Normalisation légère des features visuelles
        obj_feats_proj = self.visual_ln(self.visual_proj(obj_feats))  # (B, N, D)

        # Embeddings d'objets
        obj_emb = self.obj_embedding(obj_labels)  # (B, N, obj_emb_dim)

        # Sélection f_i, f_j, e_i, e_j selon pair_indices
        idx_i = pair_indices[..., 0]  # (B, P)
        idx_j = pair_indices[..., 1]  # (B, P)

        # gather sur la dimension N
        # Résultat: (B, P, D) / (B, P, obj_emb_dim)
        f_i = torch.gather(
            obj_feats_proj,
            1,
            idx_i.unsqueeze(-1).expand(-1, -1, D),
        )
        f_j = torch.gather(
            obj_feats_proj,
            1,
            idx_j.unsqueeze(-1).expand(-1, -1, D),
        )

        e_i = torch.gather(
            obj_emb,
            1,
            idx_i.unsqueeze(-1).expand(-1, -1, obj_emb.shape[-1]),
        )
        e_j = torch.gather(
            obj_emb,
            1,
            idx_j.unsqueeze(-1).expand(-1, -1, obj_emb.shape[-1]),
        )

        # Features géométriques
        geom_raw = self._compute_geom_features(boxes, pair_indices)  # (B, P, 8)
        geom_enc = self.geom_encoder(geom_raw)  # (B, P, geom_dim)

        # Concaténation
        pair_feat = torch.cat([f_i, f_j, e_i, e_j, geom_enc], dim=-1)  # (B, P, F)

        # Passage dans le MLP
        logits = self.mlp(pair_feat)  # (B, P, num_predicates)

        # Optionnel: si pair_mask est fourni, on peut mettre -inf pour les paires masquées
        if pair_mask is not None:
            mask = ~pair_mask  # True où l'on veut ignorer
            logits = logits.masked_fill(mask.unsqueeze(-1), float("-inf"))

        return logits