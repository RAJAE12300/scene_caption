"""
Prétraite region_descriptions. json pour créer un index léger
"""

import json
from pathlib import Path
from tqdm import tqdm
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def preprocess_region_descriptions():
    """
    Extrait UNE caption par image depuis region_descriptions.json
    """
    
    print(f"\n📂 Preprocessing VG region descriptions...")
    
    region_desc_path = VG_DIR / "region_descriptions.json"
    features_dir = VG_DIR / "features"
    output_path = OUTPUT_DIR / "vg_image_captions.json"
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Scanner features
    print(f"   Scanning features...")
    print(f"      Chemin: {features_dir}")
    
    if not features_dir.exists():
        print(f"      ❌ Dossier features n'existe pas!")
        return None
    
    # Lister fichiers . pt
    all_files = os.listdir(features_dir)
    feature_files = [f for f in all_files if f.endswith('.pt')]
    
    print(f"      Fichiers . pt trouvés: {len(feature_files)}")
    
    # Extraire image IDs
    available_ids = set()
    for filename in feature_files:
        try:
            image_id = int(filename.replace('.pt', ''))
            available_ids.add(image_id)
        except ValueError:
            continue
    
    print(f"      Image IDs disponibles:  {len(available_ids)}")
    
    if len(available_ids) == 0:
        print(f"      ❌ Aucune feature valide!")
        return None
    
    # Vérifier que region_descriptions existe
    print(f"   Vérification region_descriptions.json...")
    print(f"      Chemin:  {region_desc_path}")
    print(f"      Existe: {region_desc_path. exists()}")
    
    if not region_desc_path.exists():
        # Essayer variantes
        alternatives = [
            VG_DIR / "region_descriptions.json",
            VG_DIR / "region_descriptions.json.1",
            VG_DIR / "region_descriptions.json.2",
        ]
        
        print(f"      ❌ Fichier introuvable, essai alternatives...")
        
        for alt_path in alternatives:
            print(f"         Essai: {alt_path}")
            if alt_path.exists():
                region_desc_path = alt_path
                print(f"         ✅ Trouvé: {alt_path}")
                break
        else:
            print(f"      ❌ Aucun fichier trouvé!")
            print(f"\n💡 Fichiers disponibles dans {VG_DIR}:")
            for f in os.listdir(VG_DIR):
                if 'region' in f.lower():
                    print(f"         - {f}")
            return None
    
    # Charger region descriptions
    print(f"   Chargement region_descriptions.json...")
    try:
        with open(region_desc_path, 'r', encoding='utf-8') as f:
            region_data = json.load(f)
    except Exception as e:
        print(f"      ❌ Erreur de chargement: {e}")
        return None
    
    print(f"      Images: {len(region_data)}")
    
    # Extraire captions
    image_captions = {}
    
    print(f"   Extraction captions...")
    for img_data in tqdm(region_data):
        image_id = img_data['id']
        
        # Skip si pas de features
        if image_id not in available_ids:
            continue
        
        regions = img_data. get('regions', [])
        if len(regions) == 0:
            continue
        
        # Prendre région la plus longue
        best_region = max(regions, key=lambda r: len(r.get('phrase', '')))
        caption = best_region.get('phrase', '').strip()
        
        if caption:
            image_captions[image_id] = caption
    
    print(f"      Captions extraites:  {len(image_captions)}")
    
    if len(image_captions) == 0:
        print(f"      ❌ Aucune caption extraite!")
        return None
    
    # Sauvegarder
    print(f"   Sauvegarde...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(image_captions, f, indent=2)
    
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n✅ Preprocessing terminé!")
    print(f"   Output: {output_path}")
    print(f"   Taille: {size_mb:.1f} MB")
    print(f"   Captions:  {len(image_captions)}")
    
    # Exemples
    print(f"\n🔤 Exemples (5 premiers):")
    for i, (img_id, caption) in enumerate(list(image_captions.items())[:5]):
        print(f"   {img_id}: {caption}")
    
    return image_captions


if __name__ == "__main__":
    preprocess_region_descriptions()