import torch
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

from src.detection.detectron_detector import DetectronDetector
from src.scene_graph.relation_model import RelationModel, RelationModelConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "relation_model"


class SceneGraphGenerator:
    """
    Générateur de Scene Graph complet. 
    
    Pipeline: 
        1. Détection d'objets (Detectron2)
        2. Extraction de features ROI
        3. Prédiction de relations (RelationModel)
        4. Construction du Scene Graph JSON
    """
    
    def __init__(
        self,
        detector_config: str = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        detector_threshold: float = 0.5,
        relation_checkpoint: Optional[Path] = None,
        device: str = "cuda",
        top_k_relations: int = 3,
        relation_conf_threshold: float = 0.05,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.top_k_relations = top_k_relations
        self.relation_conf_threshold = relation_conf_threshold
        
        print(f"\n🔧 Initialisation Scene Graph Generator...")
        print(f"   Device: {self.device}")
        
        # 1. Charger le detector
        print(f"\n📦 Chargement Object Detector (Detectron2)...")
        self.detector = DetectronDetector(
            config_name=detector_config,
            score_thresh=detector_threshold,
            device=str(self.device)
        )
        print(f"✅ Detector chargé (threshold: {detector_threshold})")
        
        # 2. Charger les vocabulaires VG
        print(f"\n📚 Chargement vocabulaires Visual Genome...")
        self.obj_vocab = self._load_json(VG_DIR / "vg_object_vocab.json")
        self.rel_vocab = self._load_json(VG_DIR / "vg_predicate_vocab.json")
        
        self.idx_to_obj = {v:  k for k, v in self. obj_vocab.items()}
        self.idx_to_rel = {v: k for k, v in self.rel_vocab.items()}
        
        print(f"   Objects:  {len(self.obj_vocab)} classes")
        print(f"   Relations: {len(self.rel_vocab)} classes")
        
        # 3. Charger le Relation Model
        print(f"\n🧠 Chargement Relation Model...")
        if relation_checkpoint is None:
            relation_checkpoint = CHECKPOINT_DIR / "best_model.pth"
        
        self.relation_model = self._load_relation_model(relation_checkpoint)
        print(f"✅ Relation Model chargé")
        
        # 4. Mapping COCO → VG
        self.coco_to_vg = self._create_coco_vg_mapping()
        
        print(f"\n✅ Scene Graph Generator prêt !\n")
    
    def _load_json(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_relation_model(self, checkpoint_path):
        """Charge le Relation Model depuis un checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        num_obj_classes = len(self.obj_vocab)
        num_rel_classes = len(self.rel_vocab)
        
        # Config
        config = checkpoint. get('config')
        if config is None: 
            config = RelationModelConfig(
                visual_dim=1024,
                obj_emb_dim=128,
                geom_dim=16,
                hidden_dim=512,
                num_predicates=num_rel_classes,
                dropout=0.3
            )
        
        # Modèle
        model = RelationModel(cfg=config, num_object_classes=num_obj_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"   Epoch: {checkpoint['epoch']}")
        print(f"   Val Acc: {checkpoint. get('val_acc', 0):.2f}%")
        
        return model
    
    def _create_coco_vg_mapping(self):
        """Mapping COCO classes → VG classes"""
        return {
            'person': 'person',
            'bicycle': 'bike',
            'car': 'car',
            'motorcycle': 'motorcycle',
            'airplane':  'plane',
            'bus': 'bus',
            'train': 'train',
            'truck':  'truck',
            'boat': 'boat',
            'traffic light': 'traffic light',
            'fire hydrant': 'fire hydrant',
            'stop sign': 'stop sign',
            'parking meter': 'parking meter',
            'bench': 'bench',
            'bird': 'bird',
            'cat':  'cat',
            'dog': 'dog',
            'horse': 'horse',
            'sheep': 'sheep',
            'cow': 'cow',
            'elephant': 'elephant',
            'bear': 'bear',
            'zebra':  'zebra',
            'giraffe': 'giraffe',
            'backpack': 'backpack',
            'umbrella': 'umbrella',
            'handbag': 'bag',
            'tie': 'tie',
            'suitcase': 'suitcase',
            'frisbee': 'frisbee',
            'skis': 'skis',
            'snowboard': 'snowboard',
            'sports ball': 'ball',
            'kite': 'kite',
            'baseball bat': 'bat',
            'baseball glove': 'glove',
            'skateboard': 'skateboard',
            'surfboard':  'surfboard',
            'tennis racket': 'racket',
            'bottle': 'bottle',
            'wine glass': 'glass',
            'cup': 'cup',
            'fork': 'fork',
            'knife':  'knife',
            'spoon': 'spoon',
            'bowl': 'bowl',
            'banana': 'banana',
            'apple': 'apple',
            'sandwich': 'sandwich',
            'orange':  'orange',
            'broccoli': 'broccoli',
            'carrot': 'carrot',
            'hot dog': 'hot dog',
            'pizza': 'pizza',
            'donut': 'donut',
            'cake':  'cake',
            'chair': 'chair',
            'couch': 'couch',
            'potted plant': 'plant',
            'bed': 'bed',
            'dining table': 'table',
            'toilet': 'toilet',
            'tv':  'television',
            'laptop': 'laptop',
            'mouse': 'mouse',
            'remote':  'remote',
            'keyboard': 'keyboard',
            'cell phone': 'phone',
            'microwave': 'microwave',
            'oven':  'oven',
            'toaster': 'toaster',
            'sink': 'sink',
            'refrigerator':  'refrigerator',
            'book': 'book',
            'clock': 'clock',
            'vase': 'vase',
            'scissors':  'scissors',
            'teddy bear': 'teddy bear',
            'hair drier':  'hair dryer',
            'toothbrush': 'toothbrush',
        }
    
    def generate(self, image_path: Path, min_objects: int = 2) -> Dict[str, Any]: 
        """
        Génère un Scene Graph complet pour une image.
        
        Args:
            image_path:  Chemin vers l'image
            min_objects: Nombre minimum d'objets requis
        
        Returns:
            Scene Graph dict
        """
        image_path = Path(image_path)
        
        # 1. Détection d'objets
        detections = self.detector.predict_image(image_path)
        
        num_objects = len(detections['boxes'])
        
        if num_objects < min_objects:
            return {
                'image_path': str(image_path),
                'error': f'Pas assez d\'objets détectés ({num_objects} < {min_objects})',
                'objects': [],
                'relations': []
            }
        
        # 2. Extraction des features ROI
        boxes_xyxy = detections['boxes']  # (N, 4) [x1, y1, x2, y2]
        
        # Convertir en xywh pour extract_roi_features
        boxes_xywh = self._xyxy_to_xywh(boxes_xyxy)
        
        roi_features = self.detector.extract_roi_features(
            str(image_path),
            boxes_xywh
        )  # (N, 1024)
        
        # 3. Mapper COCO → VG labels
        vg_labels, vg_indices = self._map_coco_to_vg(detections['labels'])
        
        # 4. Préparer les objets
        objects = self._create_objects_list(
            boxes_xyxy,
            detections['scores'],
            detections['labels'],
            vg_labels,
            vg_indices
        )
        
        # 5. Prédire les relations
        relations = self._predict_relations(
            roi_features,
            vg_indices,
            boxes_xyxy,
            num_objects
        )
        
        # 6. Construire le Scene Graph
        scene_graph = {
            'image_path': str(image_path),
            'image_size': detections['image_rgb'].shape[:2],  # (H, W)
            'num_objects': num_objects,
            'num_relations': len(relations),
            'objects': objects,
            'relations': relations
        }
        
        return scene_graph
    
    def _xyxy_to_xywh(self, boxes_xyxy):
        """Convertit [x1, y1, x2, y2] → [x, y, w, h]"""
        x1 = boxes_xyxy[:, 0]
        y1 = boxes_xyxy[:, 1]
        x2 = boxes_xyxy[:, 2]
        y2 = boxes_xyxy[:, 3]
        
        x = x1
        y = y1
        w = x2 - x1
        h = y2 - y1
        
        return torch. stack([x, y, w, h], dim=1)
    
    def _map_coco_to_vg(self, coco_labels):
        """Map COCO labels → VG labels et indices"""
        vg_labels = []
        vg_indices = []
        
        for coco_label in coco_labels:
            # Mapper vers VG
            vg_label = self.coco_to_vg.get(coco_label, coco_label)
            
            # Obtenir l'index VG
            if vg_label in self.obj_vocab:
                vg_idx = self.obj_vocab[vg_label]
            else:
                vg_idx = self.obj_vocab. get('<unk>', 1)
            
            vg_labels.append(vg_label)
            vg_indices. append(vg_idx)
        
        return vg_labels, torch.tensor(vg_indices, dtype=torch.long)
    
    def _create_objects_list(self, boxes, scores, coco_labels, vg_labels, vg_indices):
        """Crée la liste des objets pour le Scene Graph"""
        objects = []
        
        for i, (box, score, coco_label, vg_label, vg_idx) in enumerate(
            zip(boxes, scores, coco_labels, vg_labels, vg_indices)
        ):
            objects.append({
                'id':  i,
                'coco_label': coco_label,
                'vg_label': vg_label,
                'vg_index': int(vg_idx),
                'box': box. tolist(),  # [x1, y1, x2, y2]
                'score': float(score)
            })
        
        return objects
    
    def _predict_relations(self, roi_features, vg_indices, boxes, num_objects):
        """Prédit les relations entre objets"""
        
        # Créer toutes les paires possibles
        pair_indices = []
        for i in range(num_objects):
            for j in range(num_objects):
                if i != j:
                    pair_indices.append([i, j])
        
        if len(pair_indices) == 0:
            return []
        
        pair_indices = torch.tensor(pair_indices, dtype=torch.long)
        
        # Normaliser les boxes [0, 1]
        # Supposer image_size depuis boxes (approximatif)
        x_max = boxes[:, 2].max()
        y_max = boxes[: , 3].max()
        
        boxes_norm = boxes.clone()
        boxes_norm[:, [0, 2]] /= x_max
        boxes_norm[:, [1, 3]] /= y_max
        boxes_norm = torch.clamp(boxes_norm, 0, 1)
        
        # Préparer les inputs (batch=1)
        obj_feats = roi_features.unsqueeze(0).to(self.device)  # (1, N, 1024)
        obj_labels = vg_indices.unsqueeze(0).to(self.device)   # (1, N)
        boxes_tensor = boxes_norm.unsqueeze(0).to(self.device) # (1, N, 4)
        pairs = pair_indices.unsqueeze(0).to(self.device)      # (1, P, 2)
        
        # Forward pass
        with torch.no_grad():
            logits = self.relation_model(obj_feats, obj_labels, boxes_tensor, pairs)  # (1, P, num_rel)
            probs = torch.softmax(logits[0], dim=-1)  # (P, num_rel)
        
        # Extraire top-k relations par paire
        relations = []
        
        for i, (subj_idx, obj_idx) in enumerate(pair_indices):
            subj_idx = subj_idx.item()
            obj_idx = obj_idx. item()
            
            # Top-k prédictions
            top_probs, top_indices = torch.topk(probs[i], k=self.top_k_relations)
            
            for prob, rel_idx in zip(top_probs, top_indices):
                rel_name = self.idx_to_rel. get(rel_idx.item(), f"rel_{rel_idx.item()}")
                confidence = prob.item()
                
                # Filtrer <none>, <unk> et faible confiance
                if rel_name in ['<none>', '<unk>', 'none']: 
                    continue
                
                if confidence < self.relation_conf_threshold:
                    continue
                
                relations.append({
                    'subject': subj_idx,
                    'predicate': rel_name,
                    'object': obj_idx,
                    'confidence': confidence
                })
        
        # Trier par confiance
        relations.sort(key=lambda x: x['confidence'], reverse=True)
        
        return relations
    
    def save_scene_graph(self, scene_graph:  Dict, output_path: Path):
        """Sauvegarde le Scene Graph en JSON"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(scene_graph, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Scene Graph sauvegardé:  {output_path}")
    
    def print_scene_graph(self, scene_graph: Dict):
        """Affiche le Scene Graph de manière lisible"""
        print(f"\n{'='*80}")
        print(f"📊 SCENE GRAPH")
        print(f"{'='*80}")
        
        if 'error' in scene_graph:
            print(f"❌ Erreur: {scene_graph['error']}")
            return
        
        print(f"\n🖼️  Image: {Path(scene_graph['image_path']).name}")
        print(f"   Taille: {scene_graph['image_size']}")
        print(f"   Objets: {scene_graph['num_objects']}")
        print(f"   Relations: {scene_graph['num_relations']}")
        
        print(f"\n📦 Objets détectés:")
        for obj in scene_graph['objects']: 
            print(f"   [{obj['id']}] {obj['vg_label']} (COCO: {obj['coco_label']}) - conf: {obj['score']:.3f}")
        
        print(f"\n🔗 Relations (top 20):")
        for i, rel in enumerate(scene_graph['relations'][:20], 1):
            subj = scene_graph['objects'][rel['subject']]['vg_label']
            obj = scene_graph['objects'][rel['object']]['vg_label']
            print(f"   {i: 2d}. [{subj}] --{rel['predicate']}--> [{obj}]  ({rel['confidence']:.3f})")
        
        print(f"\n{'='*80}\n")


def main():
    """Test du Scene Graph Generator"""
    import sys
    
    # Créer le générateur
    sgg = SceneGraphGenerator(
        detector_threshold=0.3,
        top_k_relations=3,
        relation_conf_threshold=0.05
    )
    
    # Image de test
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        # Image par défaut
        image_path = VG_DIR / "images" / "2407890. jpg"
    
    if not image_path.exists():
        print(f"❌ Image non trouvée: {image_path}")
        return
    
    print(f"\n🎨 Génération du Scene Graph pour:  {image_path. name}\n")
    
    # Générer
    scene_graph = sgg. generate(image_path)
    
    # Afficher
    sgg.print_scene_graph(scene_graph)
    
    # Sauvegarder
    output_path = PROJECT_ROOT / f"scene_graph_{image_path.stem}.json"
    sgg. save_scene_graph(scene_graph, output_path)


if __name__ == "__main__":
    main()