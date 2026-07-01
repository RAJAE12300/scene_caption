import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Any, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"


# -------------------------------------------------------------------
# Utilitaires de lecture
# -------------------------------------------------------------------
def load_json(path: Path):
    print(f"[VG] Chargement JSON: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_object_name(obj: Dict[str, Any]) -> str:
    """
    Retourne un nom d'objet propre à partir du champ 'names'.
    VG stocke souvent 'names' comme une liste.
    """
    names = obj.get("names", [])
    if isinstance(names, list) and len(names) > 0:
        return str(names[0]).lower().strip()
    if isinstance(names, str):
        return names.lower().strip()
    return ""


# -------------------------------------------------------------------
# Construction des scènes (objets + relations par image)
# -------------------------------------------------------------------
def build_vg_scene_graphs(
    objects_json_path: Path,
    relationships_json_path: Path,
) -> List[Dict[str, Any]]:
    """
    Construit une liste de scènes VG à partir de objects.json et relationships.json.
    Chaque entrée correspond à une image VG avec:
      - image_id
      - objects: [{object_id, name, bbox}]
      - relations: [{subject_id, object_id, predicate}]
    """
    objects_data = load_json(objects_json_path)
    rels_data = load_json(relationships_json_path)

    print(f"[VG] Nb entrées dans objects.json: {len(objects_data)}")
    print(f"[VG] Nb entrées dans relationships.json: {len(rels_data)}")

    image_id_to_scene: Dict[int, Dict[str, Any]] = {}

    # ---- 1) Parcourir les objets ----
    for img_entry in objects_data:
        # Selon la version, la clé peut être 'image_id' ou 'id'
        image_id = img_entry.get("image_id") or img_entry.get("id")
        if image_id is None:
            raise ValueError(
                "Impossible de trouver image_id dans une entrée de objects.json"
            )

        image_id = int(image_id)
        objs = []
        for obj in img_entry.get("objects", []):
            obj_id = obj.get("object_id") or obj.get("id")
            if obj_id is None:
                continue

            name = normalize_object_name(obj)
            x, y, w, h = obj.get("x"), obj.get("y"), obj.get("w"), obj.get("h")
            bbox = [x, y, w, h]

            objs.append(
                {
                    "object_id": int(obj_id),
                    "name": name,
                    "bbox": bbox,
                }
            )

        image_id_to_scene[image_id] = {
            "image_id": image_id,
            "objects": objs,
            "relationships": [],
        }

    # ---- 2) Parcourir les relations ----
    nb_rels_total = 0
    nb_img_with_rels = 0

    for img_entry in rels_data:
        image_id = img_entry.get("image_id") or img_entry.get("id")
        if image_id is None:
            raise ValueError(
                "Impossible de trouver image_id dans une entrée de relationships.json"
            )

        image_id = int(image_id)
        if image_id not in image_id_to_scene:
            # Certaines images peuvent exister dans rels mais pas dans objects (ou inversement)
            continue

        scene = image_id_to_scene[image_id]

        rels_for_image = 0
        for rel in img_entry.get("relationships", []):
            subj = rel.get("subject", {})
            obj = rel.get("object", {})
            predicate = str(rel.get("predicate", "")).lower().strip()

            subj_id = subj.get("object_id") or subj.get("id")
            obj_id = obj.get("object_id") or obj.get("id")
            if subj_id is None or obj_id is None:
                continue

            scene["relationships"].append(
                {
                    "subject_id": int(subj_id),
                    "object_id": int(obj_id),
                    "predicate": predicate,
                }
            )
            nb_rels_total += 1
            rels_for_image += 1

        if rels_for_image > 0:
            nb_img_with_rels += 1

    scenes = list(image_id_to_scene.values())
    print(f"[VG] Nb de scènes construites (images): {len(scenes)}")
    print(f"[VG] Nb d'images avec au moins une relation: {nb_img_with_rels}")
    print(f"[VG] Nb total de relations: {nb_rels_total}")
    return scenes


# -------------------------------------------------------------------
# Construction des vocabulaires objets / relations
# -------------------------------------------------------------------
def build_vocabs(
    scenes: List[Dict[str, Any]],
    min_obj_freq: int = 5,
    min_pred_freq: int = 5,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Construit deux vocabulaires:
      - object_vocab: nom_objet -> id
      - predicate_vocab: nom_relation -> id

    On applique un seuil de fréquence minimale pour enlever les termes trop rares.
    """
    obj_counter = Counter()
    pred_counter = Counter()

    for scene in scenes:
        for obj in scene["objects"]:
            name = obj.get("name", "").strip()
            if name:
                obj_counter[name] += 1

        for rel in scene["relationships"]:
            pred = rel.get("predicate", "").strip()
            if pred:
                pred_counter[pred] += 1

    print(f"[VG] Nb types d'objets bruts: {len(obj_counter)}")
    print(f"[VG] Nb types de predicates bruts: {len(pred_counter)}")

    # Filtrer selon fréquence minimale
    obj_vocab_tokens = [
        name for name, c in obj_counter.items() if c >= min_obj_freq
    ]
    pred_vocab_tokens = [
        name for name, c in pred_counter.items() if c >= min_pred_freq
    ]

    # On ajoute des tokens spéciaux
    obj_vocab_tokens = ["<unk>"] + sorted(obj_vocab_tokens)
    pred_vocab_tokens = ["<none>", "<unk>"] + sorted(pred_vocab_tokens)

    object_vocab = {name: idx for idx, name in enumerate(obj_vocab_tokens)}
    predicate_vocab = {name: idx for idx, name in enumerate(pred_vocab_tokens)}

    print(f"[VG] Taille vocab objets (après filtre): {len(object_vocab)}")
    print(f"[VG] Taille vocab predicates (après filtre): {len(predicate_vocab)}")

    return object_vocab, predicate_vocab


def save_json(path: Path, data: Any):
    print(f"[VG] Écriture: {path}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    # chemins adaptés à TA structure:
    # data/visual_genome/objects.json/objects.json
    # data/visual_genome/relationships.json/relationships.json
    objects_json_path = VG_DIR / "objects.json" / "objects.json"
    relationships_json_path = VG_DIR / "relationships.json" / "relationships.json"

    if not objects_json_path.exists():
        raise FileNotFoundError(f"{objects_json_path} introuvable")
    if not relationships_json_path.exists():
        raise FileNotFoundError(f"{relationships_json_path} introuvable")

    # 1) Construire les scènes
    scenes = build_vg_scene_graphs(objects_json_path, relationships_json_path)

    # 2) Construire les vocabulaires
    object_vocab, predicate_vocab = build_vocabs(
        scenes,
        min_obj_freq=5,
        min_pred_freq=5,
    )

    # 3) Sauvegarder
    VG_DIR.mkdir(parents=True, exist_ok=True)

    scenes_out = VG_DIR / "vg_scene_graphs.json"
    obj_vocab_out = VG_DIR / "vg_object_vocab.json"
    pred_vocab_out = VG_DIR / "vg_predicate_vocab.json"

    save_json(scenes_out, scenes)
    save_json(obj_vocab_out, object_vocab)
    save_json(pred_vocab_out, predicate_vocab)

    print("[VG] Préprocessing Visual Genome terminé.")


if __name__ == "__main__":
    main()