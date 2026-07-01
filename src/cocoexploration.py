# Cell 1 — imports and file existence check
import os, json
from pathlib import Path

# Paths (update if your structure differs)
ANNOT_TRAIN = Path('data') / 'coco2014' / 'annotations' / 'captions_train2014.json'
ANNOT_VAL   = Path('data') / 'coco2014' / 'annotations' / 'captions_val2014.json'
IMAGES_DIR  = Path('data') / 'coco2014' / 'images' / 'train2014'

print("Train annotations exists:", ANNOT_TRAIN.exists())
print("Val annotations exists:  ", ANNOT_VAL.exists())
print("Sample images folder exists:", IMAGES_DIR.exists())


#!/usr/bin/env python3
"""
Exploration basique des annotations COCO (captions_train2014.json).
Exécuter depuis la racine du projet :
    venv\Scripts\activate    # (Windows) ou source venv/bin/activate (Mac/Linux)
    python src/coco_exploration.py
"""
import os
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# --- chemins (modifie si nécessaire) ---
ANNOT_TRAIN = Path('data') / 'coco2014' / 'annotations' / 'captions_train2014.json'
ANNOT_VAL   = Path('data') / 'coco2014' / 'annotations' / 'captions_val2014.json'
IMAGES_DIR  = Path('data') / 'coco2014' / 'images' / 'train2014'

def load_annotations(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier d'annotations introuvable: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def caption_length_stats(captions):
    lengths = [len(c.split()) for c in captions]
    stats = {
        'count': len(captions),
        'min': int(np.min(lengths)),
        'max': int(np.max(lengths)),
        'mean': float(np.mean(lengths)),
        'median': float(np.median(lengths)),
        'lengths': lengths
    }
    return stats

def show_image_with_captions(coco_data, img_entry, images_root):
    """
    Affiche l'image et ses 5 captions.
    coco_data : le dictionnaire JSON chargé
    img_entry : élément de coco_data['images']
    images_root: dossier contenant les images
    """
    img_filename = img_entry.get('file_name')
    img_path = images_root / img_filename
    if not img_path.exists():
        print(f"[WARN] Image manquante: {img_path}")
        return
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"[ERROR] Impossible d'ouvrir {img_path}: {e}")
        return

    # Récupère toutes les captions pour cette image
    img_id = img_entry.get('id')
    caps = [a['caption'] for a in coco_data['annotations'] if a['image_id'] == img_id]

    plt.figure(figsize=(6,6))
    plt.imshow(img)
    plt.axis('off')
    # affiche les captions sous forme de titre (limite la longueur d'affichage)
    title = "\n".join([f"{i+1}. {c[:200]}" for i, c in enumerate(caps)])
    plt.title(title, fontsize=9)
    plt.tight_layout()
    plt.show()

def main():
    # Vérifications initiales
    print("Train annotations exists: ", ANNOT_TRAIN.exists())
    print("Val annotations exists:   ", ANNOT_VAL.exists())
    print("Sample images folder exists:", IMAGES_DIR.exists())
    # Charge les annotations
    coco = load_annotations(ANNOT_TRAIN)
    # Top-level keys & counts
    print("Top-level keys:", list(coco.keys()))
    print("Number of images in train JSON:", len(coco.get('images', [])))
    print("Number of annotations (captions) in train JSON:", len(coco.get('annotations', [])))
    # Affiche un échantillon d'entrées JSON
    first_image = coco['images'][0]
    first_annot = coco['annotations'][0]
    print("\nSample image entry:", first_image)
    print("\nSample annotation entry:", first_annot)
    print("Annotation image_id exists among images:",
          any(img['id'] == first_annot['image_id'] for img in coco['images']))

    # Statistiques de longueur des captions
    captions = [ann['caption'] for ann in coco['annotations']]
    stats = caption_length_stats(captions)
    print("\nCaptions total:", stats['count'])
    print("Min words:", stats['min'])
    print("Max words:", stats['max'])
    print("Mean words:", round(stats['mean'], 2))
    print("Median words:", round(stats['median'], 2))

    # Histogramme
    plt.figure(figsize=(8,4))
    plt.hist(stats['lengths'], bins=40, color='C0', alpha=0.8)
    plt.xlabel('Caption length (words)')
    plt.ylabel('Frequency')
    plt.title('COCO train: caption length distribution')
    plt.show()

    # Affiche 5 images d'exemple avec leurs captions
    print("\nDisplaying 5 sample images with captions...")
    for i in range(5):
        img_entry = coco['images'][i]
        show_image_with_captions(coco, img_entry, IMAGES_DIR)

    # Exemple rapide de tokens fréquents (échantillon)
    sample_caps = captions[:5000]  # limite pour rapidité
    tokens = [w.lower() for c in sample_caps for w in c.split()]
    freq = Counter(tokens)
    print("\nMost common tokens (sample):", freq.most_common(20))

if __name__ == "__main__":
    main()