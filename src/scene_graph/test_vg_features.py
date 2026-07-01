import torch
from pathlib import Path
import random

# Chemin vers les features
FEATURES_DIR = Path("data/visual_genome/features")

def inspect_feature_file(pt_path:  Path):
    """Charge et affiche les infos d'un fichier .pt"""
    print(f"\n{'='*60}")
    print(f"Fichier: {pt_path. name}")
    print(f"{'='*60}")
    
    data = torch.load(pt_path, map_location="cpu")
    
    print(f"Image ID: {data['image_id']}")
    print(f"Nombre d'objets: {len(data['obj_labels'])}")
    print(f"\nShapes:")
    print(f"  - obj_feats: {data['obj_feats'].shape}  (N objets, D dimensions)")
    print(f"  - boxes: {data['boxes']. shape}  (N objets, 4 coords [x,y,w,h])")
    print(f"  - obj_labels: {data['obj_labels'].shape}  (N objets)")
    
    print(f"\nPremiers objets (max 5):")
    n_show = min(5, len(data['obj_labels']))
    for i in range(n_show):
        label_id = data['obj_labels'][i]. item()
        bbox = data['boxes'][i].tolist()
        bbox_rounded = [round(x, 1) for x in bbox]
        feat_norm = data['obj_feats'][i].norm().item()
        print(f"  [{i}] label_id={label_id}, bbox={bbox_rounded}, feat_norm={feat_norm:.2f}")
    
    # Vérifications
    print(f"\nVérifications:")
    has_nan = torch.isnan(data['obj_feats']).any().item()
    boxes_valid = (data['boxes'] >= 0).all().item()
    print(f"  ✓ Toutes les features sont finies (pas de NaN): {not has_nan}")
    print(f"  ✓ Toutes les boxes sont valides: {boxes_valid}")
    print(f"  ✓ Feature dimension:  {data['obj_feats']. shape[1]}")

def main():
    # Lister tous les fichiers .pt
    all_files = list(FEATURES_DIR. glob("*.pt"))
    
    print(f"Nombre total de fichiers .pt: {len(all_files)}")
    
    if len(all_files) == 0:
        print("❌ Aucun fichier .pt trouvé!")
        return
    
    # Prendre 3 échantillons aléatoires
    sample_files = random.sample(all_files, min(3, len(all_files)))
    
    for pt_file in sample_files:
        try: 
            inspect_feature_file(pt_file)
        except Exception as e:
            print(f"\n❌ Erreur lors du chargement de {pt_file.name}: {e}")
            import traceback
            traceback. print_exc()
    
    print(f"\n{'='*60}")
    print("✅ Test terminé")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()