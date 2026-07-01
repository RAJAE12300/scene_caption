import torch
import json
from pathlib import Path
import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
FEATURES_DIR = VG_DIR / "features"

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json. load(f)

def main():
    # Charger les scènes et vocabulaires
    scenes = load_json(VG_DIR / "vg_scene_graphs.json")
    obj_vocab = load_json(VG_DIR / "vg_object_vocab.json")
    rel_vocab = load_json(VG_DIR / "vg_predicate_vocab.json")
    
    # Inverser les vocabs (id → nom)
    id_to_obj = {v:  k for k, v in obj_vocab.items()}
    id_to_rel = {v: k for k, v in rel_vocab.items()}
    
    # Prendre une scène au hasard qui a des features ET des relations
    available_scenes = [s for s in scenes 
                       if (FEATURES_DIR / f"{s['image_id']}.pt").exists() 
                       and len(s. get("relationships", [])) > 0]
    
    if not available_scenes:  
        print("❌ Aucune scène avec features et relations disponible")
        return
    
    print(f"ℹ️  Scènes disponibles avec relations: {len(available_scenes)}")
    
    scene = random.choice(available_scenes)
    image_id = scene["image_id"]
    
    print("\n" + "="*70)
    print(f"Image ID:   {image_id}")
    print("="*70)
    
    # Charger les features
    features = torch.load(FEATURES_DIR / f"{image_id}.pt", map_location="cpu", weights_only=False)
    
    print(f"\nNombre d'objets:   {len(features['obj_labels'])}")
    
    # Afficher quelques objets
    print("\n📦 Objets détectés:")
    for i in range(min(5, len(features['obj_labels']))):
        obj_id = features['obj_labels'][i]. item()
        obj_name = id_to_obj.get(obj_id, f"<unk_{obj_id}>")
        bbox = features['boxes'][i].tolist()
        bbox_str = f"[{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]"
        print(f"  [{i}] {obj_name} @ bbox={bbox_str}")
    
    # Afficher les relations annotées (ground truth)
    relationships = scene.get("relationships", [])
    
    print(f"\n🔗 Relations annotées (ground truth) - Total: {len(relationships)}")
    print("─"*70)
    
    # Afficher les 10 premières relations
    for i, rel in enumerate(relationships[:10]):
        subj_id = rel["subject_id"]
        obj_id = rel["object_id"]
        predicate = rel["predicate"]  # ✅ Nom texte du predicate
        
        # Récupérer les noms des objets depuis leurs IDs
        subj_name = None
        obj_name = None
        
        for obj in scene["objects"]:
            if obj["object_id"] == subj_id:
                subj_name = obj["name"]
            if obj["object_id"] == obj_id:
                obj_name = obj["name"]
        
        if subj_name is None: 
            subj_name = f"<obj_{subj_id}>"
        if obj_name is None: 
            obj_name = f"<obj_{obj_id}>"
        
        print(f"  {i+1}. {subj_name} **{predicate}** {obj_name}")
    
    if len(relationships) > 10:
        print(f"  ...   et {len(relationships) - 10} autres relations")
    
    print("\n" + "="*70)
    print("✅ Ces relations sont les annotations Visual Genome (ground truth)")
    print("⏳ Pour prédire automatiquement, il faut entraîner RelationModel")
    print("="*70 + "\n")

if __name__ == "__main__":  
    main()