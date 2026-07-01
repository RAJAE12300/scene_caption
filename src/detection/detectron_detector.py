import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any

import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from detectron2.structures import Boxes
from detectron2.data import MetadataCatalog


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DetectronDetector:
    """
    Wrapper simple autour de Detectron2 (Mask R-CNN pré-entraîné COCO).
    """

    def __init__(
        self,
        config_name: str = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        score_thresh: float = 0.5,
        device: str = "cuda",
    ):
        self.cfg = get_cfg()
        self.cfg.merge_from_file(model_zoo.get_config_file(config_name))
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_name)
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
        self.cfg.MODEL.DEVICE = device

        self.predictor = DefaultPredictor(self.cfg)

        # Metadata COCO (noms de classes)
        self.metadata = MetadataCatalog.get(self.cfg.DATASETS.TRAIN[0])

    def _to_rgb(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def predict_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Applique le modèle à une image et renvoie:
          - boxes: (N, 4) tensor (x1, y1, x2, y2)
          - scores: (N,) tensor
          - classes: (N,) tensor (indices COCO)
          - labels: liste de noms de classes
          - image_rgb: image RGB (numpy)
          - raw_instances: objet Instances Detectron2
        """
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Impossible de lire l'image: {image_path}")
        outputs = self.predictor(image_bgr)

        instances = outputs["instances"].to("cpu")
        boxes: Boxes = instances.pred_boxes
        scores = instances.scores
        classes = instances.pred_classes

        labels = [self.metadata.thing_classes[int(c)] for c in classes]

        return {
            "boxes": boxes.tensor,   # (N, 4) tensor
            "scores": scores,        # (N,) tensor
            "classes": classes,      # (N,) tensor
            "labels": labels,        # liste de str
            "image_rgb": self._to_rgb(image_bgr),
            "raw_instances": instances,
        }

    # ------------------------------------------------------------------
    # Nouvelle méthode: extraction de features ROI pour des boxes données
    # ------------------------------------------------------------------
    def extract_roi_features(
        self,
        image_path: str,
        boxes_xywh: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extrait des features ROIAlign pour une liste de boxes [x, y, w, h] sur une image.

        Args:
            image_path: chemin vers l'image (local). Si tu veux utiliser des URLs,
                        télécharge d'abord l'image puis passe le chemin local.
            boxes_xywh: Tensor (N, 4) [x, y, w, h] en pixels (format VG).

        Retour:
            roi_feats: Tensor (N, D)  # D = dimension des features de la box head
        """
        # 1) Lire l'image
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Impossible de lire l'image: {image_path}")

        # 2) Préparer l'entrée pour Detectron2 comme dans DefaultPredictor
        height, width = image_bgr.shape[:2]
        image_rgb = image_bgr[:, :, ::-1]
        image_tensor = torch.as_tensor(image_rgb.astype("float32").transpose(2, 0, 1))

        inputs = {
            "image": image_tensor,
            "height": height,
            "width": width,
        }

        # 3) Convertir boxes_xywh -> boxes_xyxy
        if boxes_xywh.numel() == 0:
            return torch.zeros((0, self.cfg.MODEL.ROI_BOX_HEAD.FC_DIM), dtype=torch.float32)

        x = boxes_xywh[:, 0]
        y = boxes_xywh[:, 1]
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]
        boxes_xyxy = torch.stack([x, y, x + w, y + h], dim=1)  # (N, 4)

        # 4) Passer par le backbone + FPN manuellement pour récupérer les features
        #    On accède directement au modèle de DefaultPredictor.
        model = self.predictor.model
        model.eval()

        with torch.no_grad():
            images = model.preprocess_image([inputs])  # List[{"image": Tensor, ...}] -> ImageList
            features = model.backbone(images.tensor)   # dict[str, Tensor]

            # Normalement, ROIHeads fait:
            #   proposals = Boxes(...)
            #   box_features = model.roi_heads.box_pooler(features, proposals)
            #   box_features = model.roi_heads.box_head(box_features)
            #
            # Ici on construit nos propres proposals à partir des boxes GT.

            proposals = [Boxes(boxes_xyxy.to(model.device))]
            # Pooling sur les cartes de features
            box_features = model.roi_heads.box_pooler(
                [features[f] for f in model.roi_heads.in_features], proposals
            )
            # Passage dans la tête de box (MLP convolutionnel puis FC)
            box_features = model.roi_heads.box_head(box_features)  # (N, D)

        roi_feats = box_features.detach().cpu()  # on renvoie sur CPU
        return roi_feats