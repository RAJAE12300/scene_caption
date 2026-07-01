import json
import random
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt

# Racine du projet = dossier scene_caption
PROJECT_ROOT = Path(__file__).resolve().parents[2]

COCO_IMG_DIR = PROJECT_ROOT / "data" / "coco2014" / "images" / "val2014"
CAPTIONS_JSON = PROJECT_ROOT / "data" / "coco2014" / "annotations" / "captions_val2014.json"
# NOTE : ici j'utilise le JSON brut COCO dans data/coco2014/annotations,
# pas le fichier "processed". On utilisera ce fichier pour visualiser.


def load_coco_annotations():
    """Charge le fichier COCO brut et construit:
       - id_to_filename: {image_id (int): file_name (str)}
       - img_to_captions: {file_name (str): [captions]}
    """
    with open(CAPTIONS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    # image_id (int) -> file_name (str)
    id_to_filename = {img["id"]: img["file_name"] for img in images}

    # file_name (str) -> [captions]
    img_to_captions = {}
    for ann in annotations:
        image_id = ann["image_id"]
        caption = ann["caption"]
        file_name = id_to_filename[image_id]
        img_to_captions.setdefault(file_name, []).append(caption)

    return img_to_captions


def choose_random_image(img_to_captions):
    filenames = list(img_to_captions.keys())
    filename = random.choice(filenames)
    return filename


def get_image_path(filename: str) -> Path:
    """Ici filename est déjà du type 'COCO_val2014_000000391895.jpg'."""
    return COCO_IMG_DIR / filename


def show_image_with_captions(img_path: Path, captions):
    img = Image.open(img_path).convert("RGB")

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis("off")

    captions_text = "\n".join(f"- {c}" for c in captions[:5])
    plt.title(captions_text, fontsize=10)
    plt.tight_layout()
    plt.show()


def main():
    if not COCO_IMG_DIR.exists():
        raise FileNotFoundError(f"Répertoire images COCO introuvable: {COCO_IMG_DIR}")
    if not CAPTIONS_JSON.exists():
        raise FileNotFoundError(f"Fichier captions COCO brut introuvable: {CAPTIONS_JSON}")

    img_to_captions = load_coco_annotations()
    print(f"Nombre d'images avec légendes: {len(img_to_captions)}")

    filename = choose_random_image(img_to_captions)
    captions = img_to_captions[filename]

    print(f"Image sélectionnée: {filename}")
    print("Captions associées:")
    for c in captions:
        print("  -", c)

    img_path = get_image_path(filename)
    print(f"Chemin image: {img_path}")
    if not img_path.exists():
        raise FileNotFoundError(f"L'image n'existe pas: {img_path}")

    show_image_with_captions(img_path, captions)


if __name__ == "__main__":
    main()