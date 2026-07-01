import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional

from src.detection.detectron_detector import DetectronDetector
from src.scene_graph.relation_model import RelationModel, RelationModelConfig
from src.scene_graph.vg_dataset import VGRelationDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "relation_model"


class HybridSceneGraphGenerator:
    """
    Générateur de Scene Graph HYBRIDE.

    Combine:
    1) Detectron2 (COCO) → Objets généraux + ROI features
    2) VG Dataset (GT objets + features pré-calculées) → Accessoires/détails (si image_id VG dispo)
    3) Fusion intelligente (NMS)
    4) Relation Model sur objets fusionnés

    NOTE IMPORTANT:
    - Pour une image "random" uploadée par l’utilisateur (non VG), la partie VG sera vide.
    - Ce code est surtout utile pour tester sur des images provenant de Visual Genome (avec image_id).
    """

    def __init__(
        self,
        detector_config: str = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        detector_threshold: float = 0.3,
        relation_checkpoint: Optional[Path] = None,
        device: str = "cuda",
        top_k_relations: int = 3,
        relation_conf_threshold: float = 0.05,
        nms_threshold: float = 0.7,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.top_k_relations = top_k_relations
        self.relation_conf_threshold = relation_conf_threshold
        self.nms_threshold = nms_threshold

        print(f"\n🔧 Initialisation HYBRID Scene Graph Generator...")
        print(f"   Device: {self.device}")
        print(f"   NMS Threshold: {nms_threshold}")

        # 1) Detectron2 (COCO)
        print(f"\n📦 Chargement Detectron2...")
        self.detector = DetectronDetector(
            config_name=detector_config,
            score_thresh=detector_threshold,
            device=str(self.device)
        )
        print(f"✅ Detectron2 chargé")

        # 2) Vocabulaires VG
        print(f"\n📚 Chargement vocabulaires VG...")
        self.obj_vocab = self._load_json(VG_DIR / "vg_object_vocab.json")
        self.rel_vocab = self._load_json(VG_DIR / "vg_predicate_vocab.json")

        self.idx_to_obj = {v: k for k, v in self.obj_vocab.items()}
        self.idx_to_rel = {v: k for k, v in self.rel_vocab.items()}

        print(f"   Objects:   {len(self.obj_vocab)} classes")
        print(f"   Relations: {len(self.rel_vocab)} classes")

        # 3) Relation model
        print(f"\n🧠 Chargement Relation Model...")
        if relation_checkpoint is None:
            relation_checkpoint = CHECKPOINT_DIR / "best_model.pth"
        self.relation_model = self._load_relation_model(relation_checkpoint)
        print(f"✅ Relation Model chargé")

        # 4) VG Dataset (optionnel, pour hybrid réel sur images VG)
        print(f"\n💾 Chargement VG Dataset...")
        try:
            self.vg_dataset = VGRelationDataset(
                data_root=VG_DIR,
                use_precomputed_features=True,
                max_pairs_per_image=512,
                negative_ratio=1.0,
                min_objects=2
            )
            print(f"✅ VG Dataset chargé ({len(self.vg_dataset)} scènes)")

            print(f"📊 Indexation des images...")
            self.vg_image_id_to_idx = {}
            for idx in range(len(self.vg_dataset)):
                scene = self.vg_dataset.scenes[self.vg_dataset.valid_indices[idx]]
                image_id = scene["image_id"]
                self.vg_image_id_to_idx[image_id] = idx
            print(f"   Images indexées: {len(self.vg_image_id_to_idx)}")

        except Exception as e:
            print(f"⚠️  Erreur: {e}")
            import traceback
            traceback.print_exc()
            print(f"   Mode COCO only activé")
            self.vg_dataset = None
            self.vg_image_id_to_idx = {}

        # 5) Mapping COCO → VG
        self.coco_to_vg = self._create_coco_vg_mapping()

        print(f"\n✅ Hybrid SGG prêt !\n")

    def _load_json(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_relation_model(self, checkpoint_path: Path) -> RelationModel:
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        num_rel_classes = len(self.rel_vocab)
        config = checkpoint.get("config")
        if config is None:
            config = RelationModelConfig(
                visual_dim=1024,
                obj_emb_dim=128,
                geom_dim=16,
                hidden_dim=512,
                num_predicates=num_rel_classes,
                dropout=0.3
            )

        model = RelationModel(cfg=config, num_object_classes=len(self.obj_vocab))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"   Val Acc: {checkpoint.get('val_acc', 0):.2f}%")
        return model

    def _create_coco_vg_mapping(self):
        # ton mapping actuel (inchangé)
        return {
            "person": "person",
            "bicycle": "bike",
            "car": "car",
            "motorcycle": "motorcycle",
            "airplane": "plane",
            "bus": "bus",
            "train": "train",
            "truck": "truck",
            "boat": "boat",
            "bench": "bench",
            "bird": "bird",
            "cat": "cat",
            "dog": "dog",
            "horse": "horse",
            "chair": "chair",
            "couch": "couch",
            "potted plant": "plant",
            "bed": "bed",
            "dining table": "table",
            "toilet": "toilet",
            "tv": "television",
            "laptop": "laptop",
            "cell phone": "phone",
            "book": "book",
            "clock": "clock",
            "vase": "vase",
            "bottle": "bottle",
            "wine glass": "glass",
            "cup": "cup",
            "fork": "fork",
            "knife": "knife",
            "spoon": "spoon",
            "bowl": "bowl",
            "handbag": "bag",
            "suitcase": "suitcase",
            "backpack": "backpack",
            "umbrella": "umbrella",
        }

    def generate(self, image_path: Path, image_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Génère un Scene Graph HYBRID.

        IMPORTANT (update):
        - On ne force plus int(image_path.stem) si l'image ne vient pas de VG.
          Si image_id est None et que le stem n'est pas un int → image_id = -1 (mode COCO-only + relations).
        - On ajoute 'features' dans la sortie pour permettre la phase caption (obj_feats).
        """
        image_path = Path(image_path)

        if image_id is None:
            try:
                image_id = int(image_path.stem)
            except ValueError:
                image_id = -1  # image random uploadée

        print(f"\n{'='*80}")
        print(f"🎨 Génération HYBRID Scene Graph")
        print(f"{'='*80}")
        print(f"Image: {image_path.name} (ID: {image_id})")

        # 1) COCO detect + ROI features
        print(f"\n📦 Détection COCO (Detectron2)...")
        coco_objects, coco_features = self._detect_coco_objects(image_path)
        print(f"   Objets COCO: {len(coco_objects)}")

        # 2) VG objects/features (uniquement si image_id connu dans VG dataset)
        print(f"\n📋 Chargement objets VG...")
        vg_objects, vg_features = self._load_vg_objects(image_id, image_path)
        print(f"   Objets VG: {len(vg_objects)}")

        # 3) Fusion NMS
        print(f"\n🔀 Fusion COCO + VG (NMS)...")
        merged_objects, merged_features = self._merge_objects(
            coco_objects, coco_features,
            vg_objects, vg_features
        )
        print(f"   Objets fusionnés: {len(merged_objects)}")
        print(f"   - COCO: {sum(1 for o in merged_objects if o['source'] == 'coco')}")
        print(f"   - VG: {sum(1 for o in merged_objects if o['source'] == 'vg')}")

        # 4) Relations
        print(f"\n🔗 Prédiction relations...")
        relations = self._predict_relations(merged_objects, merged_features)
        print(f"   Relations: {len(relations)}")

        # 5) Output (UPDATED: includes features)
        scene_graph = {
            "image_path": str(image_path),
            "image_id": image_id,
            "num_objects": len(merged_objects),
            "num_relations": len(relations),
            "num_coco_objects": sum(1 for o in merged_objects if o["source"] == "coco"),
            "num_vg_objects": sum(1 for o in merged_objects if o["source"] == "vg"),
            "objects": merged_objects,
            "relations": relations,
            # ✅ NEW: required for caption stage
            "features": merged_features.detach().cpu(),  # Tensor (N,1024)
        }
        return scene_graph

    def _detect_coco_objects(self, image_path: Path):
        detections = self.detector.predict_image(image_path)

        boxes_xyxy = detections["boxes"]
        boxes_xywh = self._xyxy_to_xywh(boxes_xyxy)

        if len(boxes_xyxy) > 0:
            features = self.detector.extract_roi_features(str(image_path), boxes_xywh)
        else:
            features = torch.zeros((0, 1024))

        vg_labels, vg_indices = self._map_coco_to_vg(detections["labels"])

        objects = []
        for i, (box, score, coco_label, vg_label, vg_idx) in enumerate(
            zip(boxes_xyxy, detections["scores"], detections["labels"], vg_labels, vg_indices)
        ):
            objects.append({
                "source": "coco",
                "id": i,
                "label": vg_label,
                "vg_index": int(vg_idx),
                "box": box.tolist(),
                "score": float(score),
                "coco_label": coco_label,
            })

        return objects, features

    def _load_vg_objects(self, image_id: int, image_path: Path):
        if self.vg_dataset is None or image_id not in self.vg_image_id_to_idx:
            return [], torch.zeros((0, 1024))

        try:
            dataset_idx = self.vg_image_id_to_idx[image_id]
            sample = self.vg_dataset[dataset_idx]

            obj_feats = sample["obj_feats"]      # (N,1024)
            obj_labels = sample["obj_labels"]    # (N,)
            boxes = sample["boxes"]              # (N,4) xywh normalized

            num_objects = obj_feats.size(0)

            from PIL import Image
            img = Image.open(image_path)
            img_width, img_height = img.size

            x = boxes[:, 0] * img_width
            y = boxes[:, 1] * img_height
            w = boxes[:, 2] * img_width
            h = boxes[:, 3] * img_height

            boxes_xyxy = torch.stack([x, y, x + w, y + h], dim=1)

            objects = []
            for i in range(num_objects):
                label_idx = int(obj_labels[i].item())
                label = self.idx_to_obj.get(label_idx, f"obj_{label_idx}")
                objects.append({
                    "source": "vg",
                    "id": i,
                    "label": label,
                    "vg_index": label_idx,
                    "box": boxes_xyxy[i].tolist(),
                    "score": 1.0,
                })

            return objects, obj_feats

        except Exception as e:
            print(f"⚠️  Erreur chargement VG objects pour image {image_id}: {e}")
            import traceback
            traceback.print_exc()
            return [], torch.zeros((0, 1024))

    def _merge_objects(self, coco_objs, coco_feats, vg_objs, vg_feats):
        all_objects = []
        all_features = []

        # Add COCO
        for obj, feat in zip(coco_objs, coco_feats):
            all_objects.append(obj)
            all_features.append(feat)

        # Add VG with NMS
        for vg_obj, vg_feat in zip(vg_objs, vg_feats):
            vg_box = torch.tensor(vg_obj["box"])

            keep = True
            for existing_obj in list(all_objects):
                existing_box = torch.tensor(existing_obj["box"])
                iou = self._compute_iou(vg_box, existing_box)

                if iou > self.nms_threshold:
                    if existing_obj["source"] == "coco":
                        if existing_obj["score"] > 0.5:
                            keep = False
                            break
                        else:
                            idx_to_remove = all_objects.index(existing_obj)
                            all_objects.pop(idx_to_remove)
                            all_features.pop(idx_to_remove)
                            break

            if keep:
                all_objects.append(vg_obj)
                all_features.append(vg_feat)

        # Re-index
        for i, obj in enumerate(all_objects):
            obj["id"] = i

        # Stack features
        if len(all_features) > 0:
            merged_features = torch.stack(all_features)
        else:
            merged_features = torch.zeros((0, 1024))

        return all_objects, merged_features

    def _compute_iou(self, box1, box2):
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)

        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        if union_area == 0:
            return 0.0
        return inter_area / union_area

    def _predict_relations(self, objects, features):
        num_objects = len(objects)
        if num_objects < 2:
            return []

        pair_indices = []
        for i in range(num_objects):
            for j in range(num_objects):
                if i != j:
                    pair_indices.append([i, j])
        pair_indices = torch.tensor(pair_indices, dtype=torch.long)

        boxes = torch.tensor([obj["box"] for obj in objects], dtype=torch.float32)
        vg_indices = torch.tensor([obj["vg_index"] for obj in objects], dtype=torch.long)

        x_max = boxes[:, 2].max().clamp(min=1.0)
        y_max = boxes[:, 3].max().clamp(min=1.0)

        boxes_norm = boxes.clone()
        boxes_norm[:, [0, 2]] /= x_max
        boxes_norm[:, [1, 3]] /= y_max
        boxes_norm = torch.clamp(boxes_norm, 0, 1)

        obj_feats = features.unsqueeze(0).to(self.device)
        obj_labels = vg_indices.unsqueeze(0).to(self.device)
        boxes_tensor = boxes_norm.unsqueeze(0).to(self.device)
        pairs = pair_indices.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.relation_model(obj_feats, obj_labels, boxes_tensor, pairs)
            probs = torch.softmax(logits[0], dim=-1)

        relations = []
        for i, (subj_idx, obj_idx) in enumerate(pair_indices):
            subj_idx = subj_idx.item()
            obj_idx = obj_idx.item()

            top_probs, top_indices = torch.topk(probs[i], k=self.top_k_relations)

            for prob, rel_idx in zip(top_probs, top_indices):
                rel_name = self.idx_to_rel.get(rel_idx.item(), f"rel_{rel_idx.item()}")
                confidence = float(prob.item())

                if rel_name in ["<none>", "<unk>", "none"]:
                    continue
                if confidence < self.relation_conf_threshold:
                    continue

                relations.append({
                    "subject": subj_idx,
                    "predicate": rel_name,
                    "object": obj_idx,
                    "confidence": confidence,
                })

        relations.sort(key=lambda x: x["confidence"], reverse=True)
        return relations

    def _xyxy_to_xywh(self, boxes_xyxy):
        x1 = boxes_xyxy[:, 0]
        y1 = boxes_xyxy[:, 1]
        x2 = boxes_xyxy[:, 2]
        y2 = boxes_xyxy[:, 3]
        return torch.stack([x1, y1, x2 - x1, y2 - y1], dim=1)

    def _map_coco_to_vg(self, coco_labels):
        vg_labels = []
        vg_indices = []

        for coco_label in coco_labels:
            vg_label = self.coco_to_vg.get(coco_label, coco_label)
            vg_idx = self.obj_vocab.get(vg_label, self.obj_vocab.get("<unk>", 1))
            vg_labels.append(vg_label)
            vg_indices.append(vg_idx)

        return vg_labels, torch.tensor(vg_indices, dtype=torch.long)

    def print_scene_graph(self, scene_graph: Dict[str, Any]):
        print(f"\n{'='*80}")
        print(f"📊 HYBRID SCENE GRAPH")
        print(f"{'='*80}")

        print(f"\n🖼️  Image: {Path(scene_graph['image_path']).name}")
        print(f"   ID: {scene_graph.get('image_id', 'N/A')}")
        print(f"   Objets totaux: {scene_graph['num_objects']}")
        print(f"   - COCO: {scene_graph['num_coco_objects']}")
        print(f"   - VG: {scene_graph['num_vg_objects']}")
        print(f"   Relations: {scene_graph['num_relations']}")

        print(f"\n📦 Objets détectés:")
        for obj in scene_graph["objects"]:
            source_icon = "🔵" if obj["source"] == "coco" else "🟢"
            print(f"   {source_icon} [{obj['id']}] {obj['label']} ({obj['source']}) - conf: {obj['score']:.3f}")

        print(f"\n🔗 Relations (top 30):")
        for i, rel in enumerate(scene_graph["relations"][:30], 1):
            subj = scene_graph["objects"][rel["subject"]]["label"]
            obj = scene_graph["objects"][rel["object"]]["label"]
            print(f"   {i: 2d}. [{subj}] --{rel['predicate']}--> [{obj}]  ({rel['confidence']:.3f})")

        print(f"\n{'='*80}\n")

    def save_scene_graph(self, scene_graph: Dict[str, Any], output_path: Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(scene_graph, f, indent=2, ensure_ascii=False)
        print(f"✅ Scene Graph sauvegardé: {output_path}")


def main():
    import sys

    sgg = HybridSceneGraphGenerator(
        detector_threshold=0.3,
        top_k_relations=3,
        relation_conf_threshold=0.05,
        nms_threshold=0.7
    )

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
        image_id = None
    else:
        image_id = 70
        image_path = VG_DIR / "images" / f"{image_id}.jpg"

    if not image_path.exists():
        print(f"❌ Image non trouvée: {image_path}")
        return

    scene_graph = sgg.generate(image_path, image_id=image_id)
    sgg.print_scene_graph(scene_graph)

    output_path = PROJECT_ROOT / f"scene_graph_hybrid_{image_path.stem}.json"
    sgg.save_scene_graph(scene_graph, output_path)


if __name__ == "__main__":
    main()