from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from .detectron_detector import DetectronDetector
from ..preprocessing.visualize_image_and_caption import PROJECT_ROOT


def visualize_detections(image_rgb, boxes, labels, scores, score_thresh=0.5):
    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(image_rgb)
    ax.axis("off")

    for box, label, score in zip(boxes, labels, scores):
        if float(score) < score_thresh:
            continue
        x1, y1, x2, y2 = box.tolist()
        w, h = x2 - x1, y2 - y1

        rect = patches.Rectangle(
            (x1, y1), w, h,
            linewidth=2, edgecolor="lime", facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(
            x1, max(y1 - 2, 0),
            f"{label} {float(score):.2f}",
            fontsize=8,
            color="yellow",
            bbox=dict(facecolor="black", alpha=0.5, pad=1),
        )

    plt.tight_layout()
    plt.show()


def main():
    img_dir = PROJECT_ROOT / "data" / "coco2014" / "images" / "val2014"
    img_path = next(img_dir.glob("*.jpg"))  # première image trouvée

    print(f"Test Detectron2 sur: {img_path}")

    detector = DetectronDetector(score_thresh=0.6, device="cuda")
    outputs = detector.predict_image(img_path)

    boxes = outputs["boxes"]
    labels = outputs["labels"]
    scores = outputs["scores"]
    image_rgb = outputs["image_rgb"]

    print(f"Nb détections: {len(labels)}")
    for l, s in zip(labels[:10], scores[:10]):
        print(f" - {l}: {float(s):.2f}")

    visualize_detections(image_rgb, boxes, labels, scores, score_thresh=0.6)


if __name__ == "__main__":
    main()