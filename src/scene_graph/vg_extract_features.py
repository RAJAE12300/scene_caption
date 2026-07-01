import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
from tqdm import tqdm

from src. detection.detectron_detector import DetectronDetector


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_name_to_obj_id(object_vocab:  Dict[str, int]) -> Dict[str, int]:
    """
    Inverse le vocabulaire objets: nom -> id.

    object_vocab: mapping str -> int (vg_object_vocab. json)
    """
    return {name.lower(): idx for name, idx in object_vocab.items()}


def get_vg_image_path(scene:  Dict[str, Any]) -> str:
    """
    Retourne le chemin local de l'image VG. 

    Les images sont dans data/visual_genome/images/<image_id>.jpg
    """
    image_id = int(scene["image_id"])
    img_dir = VG_DIR / "images"
    
    # Chercher avec extension . jpg
    p = img_dir / f"{image_id}.jpg"
    if p.exists():
        return str(p)
    
    # Si pas trouvé, essayer .jpeg ou . png (au cas où)
    for ext in [".jpeg", ". png"]:
        p = img_dir / f"{image_id}{ext}"
        if p. exists():
            return str(p)
    
    raise FileNotFoundError(f"Image VG locale introuvable pour image_id={image_id}")


def extract_features_for_scene(
    detector: DetectronDetector,
    scene: Dict[str, Any],
    name_to_obj_id: Dict[str, int],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Extrait les features pour tous les objets annotés d'une scène VG.

    Retourne un dict contenant: 
      - image_id: int
      - obj_feats: FloatTensor (N, D)
      - boxes: FloatTensor (N, 4) [x, y, w, h]
      - obj_labels: LongTensor (N,)
    """
    image_id = int(scene["image_id"])
    objects = scene.get("objects", [])
    if len(objects) == 0:
        raise ValueError(f"Aucun objet dans la scène VG image_id={image_id}")

    # BBoxes VG au format [x, y, w, h]
    boxes = []
    obj_label_ids = []

    for obj in objects:
        x, y, w, h = obj["bbox"]
        boxes.append([x, y, w, h])
        name = obj.get("name", "").lower().strip()
        # On mappe le nom au vocab d'objets; sinon <unk> (id 0 généralement)
        obj_id = name_to_obj_id.get(name, name_to_obj_id.get("<unk>", 0))
        obj_label_ids.append(obj_id)

    boxes_tensor = torch.tensor(boxes, dtype=torch.float32, device=device)
    obj_labels_tensor = torch.tensor(obj_label_ids, dtype=torch.long, device=device)

    # Extraction des features ROI via Detectron2
    image_path = get_vg_image_path(scene)
    with torch.no_grad():
        roi_feats = detector.extract_roi_features(image_path, boxes_tensor)  # (N, D)
        roi_feats = roi_feats.to(device)

    data = {
        "image_id": image_id,
        "obj_feats": roi_feats.cpu(),      # on stocke sur CPU pour économiser VRAM
        "boxes": boxes_tensor.cpu(),
        "obj_labels":  obj_labels_tensor.cpu(),
    }
    return data


def main():
    device = torch.device("cuda" if torch. cuda.is_available() else "cpu")
    print(f"[VG Features] Device: {device}")

    # Chemins
    scenes_path = VG_DIR / "vg_scene_graphs.json"
    obj_vocab_path = VG_DIR / "vg_object_vocab.json"
    features_dir = VG_DIR / "features"
    features_dir. mkdir(parents=True, exist_ok=True)

    # Chargement
    scenes = load_json(scenes_path)
    object_vocab = load_json(obj_vocab_path)
    name_to_obj_id = build_name_to_obj_id(object_vocab)

    print(f"[VG Features] Nb de scènes: {len(scenes)}")

    # Initialisation du détecteur Detectron2
    detector = DetectronDetector(
        config_name="COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        score_thresh=0.5,
        device=str(device),
    )

    # Boucle sur les scènes
    for scene in tqdm(scenes, desc="Extraction des features VG"):
        image_id = int(scene["image_id"])
        out_path = features_dir / f"{image_id}.pt"

        # Si les features existent déjà, on saute (reprise possible)
        if out_path.exists():
            continue

        try:
            data = extract_features_for_scene(detector, scene, name_to_obj_id, device)
        except Exception as e:
            print(f"\n[VG Features] Erreur pour image_id={image_id}: {e}")
            continue

        torch.save(data, out_path)

    print("[VG Features] Extraction terminée.")


if __name__ == "__main__":
    main()