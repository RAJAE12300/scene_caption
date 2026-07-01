import argparse
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.scene_graph.scene_graph_hybrid import HybridSceneGraphGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"

HARD_OBJ_BLACKLIST = {"<unk>", "none", ""}

BAD_OBJECTS_FOR_TEXT = {
    "right", "left", "line", "empty", "<unk>",
    "green", "black", "white", "blue", "red", "yellow", "brown",
    "orange", "pink", "purple", "gray", "grey",
}

GOOD_PREDICATES = {"in", "on", "wearing", "holding", "has", "with", "near", "next to", "sitting on"}

BAD_HEAD_OBJECTS = {"fire"}  # common nonsense: fire in hands


def select_objects(objects, max_objects=45, max_per_label=5):
    filtered = []
    for o in objects:
        label = str(o.get("label", "")).strip().lower()
        if label in HARD_OBJ_BLACKLIST:
            continue
        filtered.append(o)

    grouped = defaultdict(list)
    for o in filtered:
        grouped[str(o.get("label", "")).strip().lower()].append(o)

    kept = []
    for label, items in grouped.items():
        items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        kept.extend(items[:max_per_label])

    def priority(o):
        score = float(o.get("score", 0.0))
        source = o.get("source", "coco")
        bonus = 0.03 if source == "vg" else 0.0
        return score + bonus

    kept.sort(key=priority, reverse=True)
    kept = kept[:max_objects]
    kept.sort(key=lambda o: int(o.get("id", 0)))
    return kept


def select_relations(relations, max_relations=300, min_conf=0.08):
    rels = [r for r in relations if float(r.get("confidence", 0.0)) >= min_conf]
    rels.sort(key=lambda r: float(r.get("confidence", 0.0)), reverse=True)
    return rels[:max_relations]


def reindex_after_object_selection(objects, relations):
    old_ids = [int(o["id"]) for o in objects]
    old_to_new = {old: new for new, old in enumerate(old_ids)}

    objects2 = []
    for new_id, o in enumerate(objects):
        oo = dict(o)
        oo["id"] = new_id
        objects2.append(oo)

    relations2 = []
    for r in relations:
        s_old = int(r["subject"])
        o_old = int(r["object"])
        if s_old in old_to_new and o_old in old_to_new:
            rr = dict(r)
            rr["subject"] = old_to_new[s_old]
            rr["object"] = old_to_new[o_old]
            relations2.append(rr)

    return objects2, relations2


def rename_people_semantic(objects):
    counters = {"woman": 0, "man": 0, "person": 0}
    mapping = {}

    for i, o in enumerate(objects):
        lab = str(o.get("label", "")).strip().lower()
        if lab in counters:
            counters[lab] += 1
            mapping[i] = f"{lab}_{counters[lab]}"

    out = []
    for i, o in enumerate(objects):
        oo = dict(o)
        if i in mapping:
            oo["label"] = mapping[i]
        out.append(oo)
    return out


def is_fact_ok(objects, r):
    pred = str(r.get("predicate", "")).strip().lower()
    if pred not in GOOD_PREDICATES:
        return False

    s = str(objects[int(r["subject"])]["label"]).strip().lower()
    o = str(objects[int(r["object"])]["label"]).strip().lower()

    if s in BAD_OBJECTS_FOR_TEXT or o in BAD_OBJECTS_FOR_TEXT:
        return False
    if s in BAD_HEAD_OBJECTS or o in BAD_HEAD_OBJECTS:
        return False

    return True


def build_facts(objects, relations, max_facts=18):
    rels = [r for r in relations if is_fact_ok(objects, r)]
    rels.sort(key=lambda r: float(r.get("confidence", 0.0)), reverse=True)

    facts = []
    used = set()
    pred_count = defaultdict(int)

    for r in rels:
        s = int(r["subject"])
        o = int(r["object"])
        pred = str(r["predicate"]).strip().lower()

        key = (s, pred, o)
        if key in used:
            continue

        if pred_count[pred] >= (7 if pred in {"on", "in"} else 3):
            continue

        used.add(key)
        pred_count[pred] += 1

        s_lab = objects[s]["label"]
        o_lab = objects[o]["label"]
        facts.append((s_lab, pred, o_lab))

        if len(facts) >= max_facts:
            break

    return facts


def normalize_facts_for_text(facts):
    """
    Convert awkward facts into human-readable ones and remove redundancy.
    - X in hands -> someone holding X
    - remove "sunglasses on woman" if "woman wearing sunglasses" exists
    """
    out = []
    has_wearing_sunglasses = set()

    for s, pred, o in facts:
        if pred == "wearing" and o.lower() == "sunglasses":
            has_wearing_sunglasses.add(s)

    for s, pred, o in facts:
        sl = s.lower()
        ol = o.lower()

        # drop redundancy: sunglasses on woman if wearing sunglasses exists
        if pred == "on" and sl == "sunglasses" and o in has_wearing_sunglasses:
            continue

        # rewrite hands
        if pred == "in" and ol == "hands":
            # e.g., phone in hands -> someone holding phone
            out.append(("someone", "holding", s))  # NOTE: subject/object swap -> "someone holding phone"
            continue

        out.append((s, pred, o))

    # dedupe final
    seen = set()
    deduped = []
    for t in out:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def facts_to_lines(facts):
    return [f"- {s} {pred} {o}." for (s, pred, o) in facts]


def prompt_caption(objects, fact_lines):
    # keep only a subset of object names so prompt doesn't explode
    obj_list = ", ".join([o["label"] for o in objects[:25]])

    return f"""
You are a caption writer.

Write a coherent caption from the provided facts.

Hard rules:
- Use ONLY the facts below. Do NOT invent any new actions (no eating, no biting, no guessing).
- Output exactly 2 full sentences.
- Each sentence must be grammatical (no fragments like "Woman_1 holding papers.").
- Do NOT output bullet points, arrows, or lists.
- Do not repeat the same phrase many times.

Objects (subset):
{obj_list}

Facts:
{chr(10).join(fact_lines)}

Caption (exactly 2 sentences):
""".strip()


@torch.no_grad()
def flan_generate(model, tokenizer, prompt, device, max_new_tokens=70):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(device)

    # Deterministic decoding tends to reduce hallucinations
    out = model.generate(
        **inputs,
        num_beams=6,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        no_repeat_ngram_size=4,
        repetition_penalty=1.25,
        length_penalty=1.0,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_id", type=int, default=70)
    ap.add_argument("--image_path", type=str, default=None)
    ap.add_argument("--model", type=str, default="google/flan-t5-base")
    ap.add_argument("--max_objects", type=int, default=45)
    ap.add_argument("--max_relations", type=int, default=300)
    ap.add_argument("--min_rel_conf", type=float, default=0.08)
    ap.add_argument("--max_facts", type=int, default=18)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sgg = HybridSceneGraphGenerator(
        detector_threshold=0.3,
        top_k_relations=3,
        relation_conf_threshold=0.05,
        nms_threshold=0.7,
        device=str(device),
    )

    if args.image_path:
        image_path = Path(args.image_path)
        image_id = None
    else:
        image_id = args.image_id
        image_path = VG_DIR / "images" / f"{image_id}.jpg"

    sg = sgg.generate(image_path, image_id=image_id)
    sgg.print_scene_graph(sg)

    objects = select_objects(sg["objects"], max_objects=args.max_objects, max_per_label=5)
    relations = select_relations(sg.get("relations", []), max_relations=args.max_relations, min_conf=args.min_rel_conf)

    objects2, relations2 = reindex_after_object_selection(objects, relations)
    objects2 = rename_people_semantic(objects2)

    facts = build_facts(objects2, relations2, max_facts=args.max_facts)
    facts = normalize_facts_for_text(facts)
    fact_lines = facts_to_lines(facts)

    print("\n" + "=" * 80)
    print("FACTS USED (NORMALIZED):")
    for l in fact_lines:
        print(l)
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    model.eval()

    prompt = prompt_caption(objects2, fact_lines)
    caption = flan_generate(model, tokenizer, prompt, device=device, max_new_tokens=70)

    print("\n" + "=" * 80)
    print("FINAL CAPTION (FLAN-T5):")
    print(caption)
    print("=" * 80)


if __name__ == "__main__":
    main()