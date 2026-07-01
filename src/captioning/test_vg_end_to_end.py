import argparse
import json
from pathlib import Path

import torch

from src.scene_graph.scene_graph_hybrid import HybridSceneGraphGenerator
from src.captioning.graph_encoder import SceneGraphCaptioner
from src.captioning.build_vocab import VocabularyBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "caption_vocab.json"


def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def xyxy_pixels_to_xywh_norm(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    """
    Training boxes in VGCaptionDataset come from feature_data['boxes'] which are normalized xywh.
    So we convert our xyxy (pixels) -> xywh normalized [0,1].
    """
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]

    w = (x2 - x1).clamp(min=1.0)
    h = (y2 - y1).clamp(min=1.0)

    # normalize using max extents (approx, same spirit as your relation code)
    x_max = x2.max().clamp(min=1.0)
    y_max = y2.max().clamp(min=1.0)

    x = (x1 / x_max).clamp(0, 1)
    y = (y1 / y_max).clamp(0, 1)
    w = (w / x_max).clamp(0, 1)
    h = (h / y_max).clamp(0, 1)

    return torch.stack([x, y, w, h], dim=1)


def pad_to_max_objects(obj_feats, obj_labels, boxes, relations, max_objects: int):
    """
    Match VGCaptionDataset padding:
    - pad obj_feats with zeros to (max_objects, 1024)
    - pad obj_labels with zeros to (max_objects,)
    - pad boxes with zeros to (max_objects, 4)
    - obj_padding_mask: True for padded positions
    - truncate relations if indices exceed max_objects
    """
    num_objects = obj_feats.size(0)

    # truncate
    if num_objects > max_objects:
        obj_feats = obj_feats[:max_objects]
        obj_labels = obj_labels[:max_objects]
        boxes = boxes[:max_objects]
        relations = [(s, r, o) for (s, r, o) in relations if s < max_objects and o < max_objects]
        num_objects = max_objects

    obj_padding_mask = torch.zeros(max_objects, dtype=torch.bool)

    # pad
    if num_objects < max_objects:
        pad_size = max_objects - num_objects
        obj_feats = torch.cat([obj_feats, torch.zeros(pad_size, 1024)], dim=0)
        obj_labels = torch.cat([obj_labels, torch.zeros(pad_size, dtype=torch.long)], dim=0)
        boxes = torch.cat([boxes, torch.zeros(pad_size, 4)], dim=0)
        obj_padding_mask[num_objects:] = True

    return obj_feats, obj_labels, boxes, relations, obj_padding_mask


def build_captioner(checkpoint_path: Path, device: torch.device):
    vocab = VocabularyBuilder.load(VOCAB_PATH)

    obj_vocab = load_json(VG_DIR / "vg_object_vocab.json")
    rel_vocab = load_json(VG_DIR / "vg_predicate_vocab.json")

    # MUST match training hyperparams
    model = SceneGraphCaptioner(
        visual_dim=1024,
        obj_vocab_size=len(obj_vocab),
        rel_vocab_size=len(rel_vocab),
        caption_vocab_size=len(vocab),
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=512 * 4,
        dropout=0.1,
        max_objects=50,
        max_caption_len=30,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    return model, vocab


def scene_graph_to_training_format(scene_graph: dict, device: torch.device, max_objects: int = 50):
    """
    Convert HybridSceneGraphGenerator output into EXACT training-like format.
    """
    if "features" not in scene_graph:
        raise KeyError("scene_graph missing 'features'. Update HybridSceneGraphGenerator to return merged_features as 'features'.")

    # obj_feats
    obj_feats = scene_graph["features"]
    if not isinstance(obj_feats, torch.Tensor):
        obj_feats = torch.tensor(obj_feats)

    # obj_labels
    obj_labels = torch.tensor([o.get("vg_index", 1) for o in scene_graph["objects"]], dtype=torch.long)

    # boxes: scene_graph uses xyxy pixels; training uses normalized xywh
    boxes_xyxy = torch.tensor([o["box"] for o in scene_graph["objects"]], dtype=torch.float32)
    boxes = xyxy_pixels_to_xywh_norm(boxes_xyxy)

    # relations: training format is list[(subj_idx, rel_idx, obj_idx)]
    rel_vocab = load_json(VG_DIR / "vg_predicate_vocab.json")
    relations = []
    for r in scene_graph.get("relations", []):
        s = int(r["subject"])
        o = int(r["object"])
        pred_name = r["predicate"]
        rel_idx = int(rel_vocab.get(pred_name, rel_vocab.get("<unk>", 1)))
        relations.append((s, rel_idx, o))

    # pad/truncate exactly like dataset
    obj_feats, obj_labels, boxes, relations, obj_padding_mask = pad_to_max_objects(
        obj_feats, obj_labels, boxes, relations, max_objects=max_objects
    )

    # add batch dimension (B=1)
    return {
        "obj_feats": obj_feats.unsqueeze(0).to(device),              # (1,50,1024)
        "obj_labels": obj_labels.unsqueeze(0).to(device),            # (1,50)
        "boxes": boxes.unsqueeze(0).to(device),                      # (1,50,4) normalized xywh
        "relations": [relations],                                    # list per image
        "obj_padding_mask": obj_padding_mask.unsqueeze(0).to(device) # (1,50)
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_id", type=int, required=True)
    ap.add_argument("--caption_ckpt", type=str, required=True)
    args = ap.parse_args()

    image_path = VG_DIR / "images" / f"{args.image_id}.jpg"
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    caption_model, vocab = build_captioner(Path(args.caption_ckpt), device=device)

    sgg = HybridSceneGraphGenerator(
        detector_threshold=0.3,
        top_k_relations=3,
        relation_conf_threshold=0.05,
        nms_threshold=0.7,
        device=str(device),
    )

    sg = sgg.generate(image_path, image_id=args.image_id)
    sgg.print_scene_graph(sg)

    inputs = scene_graph_to_training_format(sg, device=device, max_objects=50)

    tokens = caption_model.generate(
        obj_feats=inputs["obj_feats"],
        obj_labels=inputs["obj_labels"],
        boxes=inputs["boxes"],
        relations=inputs["relations"],
        obj_padding_mask=inputs["obj_padding_mask"],
        start_token_id=vocab.bos_idx,
        end_token_id=vocab.eos_idx,
        max_len=30,
        temperature=0.7,
        top_p=0.9,
    )

    caption = vocab.decode(tokens[0].detach().cpu().tolist())
    print("\n" + "=" * 80)
    print("FINAL CAPTION:")
    print(caption)
    print("=" * 80)


if __name__ == "__main__":
    main()