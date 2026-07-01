import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from collections import defaultdict

from src.scene_graph.scene_graph_hybrid import HybridSceneGraphGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"

HARD_OBJ_BLACKLIST = {"<unk>", "none", ""}

BAD_OBJECTS_FOR_TEXT = {
    "right",
    "left",
    "line",
    "empty",
    "<unk>",
    "green",
    "black",
    "white",
    "blue",
    "red",
    "yellow",
    "brown",
    "orange",
    "pink",
    "purple",
    "gray",
    "grey",
}

GOOD_PREDICATES = {"in", "on", "wearing", "holding", "sitting on"}

BAD_HEAD_OBJECTS = {"fire"}

PEOPLE_PREFIXES = ("woman_", "man_", "person_")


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


def dedupe_relations_best_by_subject_predicate(
    relations,
    predicates=("on", "in"),
):
    """
    Keep only the highest-confidence relation for each (subject, predicate)
    for the specified predicates.

    This prevents contradictions like:
      tv on wall
      tv on stand
      tv on entertainment center
    which often leads LLMs to infer multiple TVs.
    """
    best = {}  # (subject_id, pred) -> relation
    kept_others = []  # relations whose predicate isn't in `predicates`

    for r in relations:
        pred = str(r.get("predicate", "")).strip().lower()

        if pred not in predicates:
            kept_others.append(r)
            continue

        key = (int(r["subject"]), pred)
        if key not in best:
            best[key] = r
            continue

        if float(r.get("confidence", 0.0)) > float(best[key].get("confidence", 0.0)):
            best[key] = r

    return kept_others + list(best.values())


def select_relations(relations, max_relations=400, min_conf=0.08):
    rels = [r for r in relations if float(r.get("confidence", 0.0)) >= min_conf]

    # NEW: dedupe ambiguous predicates by keeping the highest-confidence one per subject
    rels = dedupe_relations_best_by_subject_predicate(rels, predicates=("on", "in"))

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


def build_facts(objects, relations, max_facts=30):
    rels = [r for r in relations if is_fact_ok(objects, r)]
    rels.sort(key=lambda r: float(r.get("confidence", 0.0)), reverse=True)

    facts = []
    seen = set()
    for r in rels:
        s = int(r["subject"])
        o = int(r["object"])
        pred = str(r["predicate"]).strip().lower()
        key = (s, pred, o)
        if key in seen:
            continue
        seen.add(key)
        facts.append((objects[s]["label"], pred, objects[o]["label"]))
        if len(facts) >= max_facts:
            break
    return facts


def choose_default_person(objects, prefer_man=True):
    labels = [str(o.get("label", "")).strip() for o in objects]
    if prefer_man:
        for preferred in ("man_1", "woman_1", "person_1"):
            if preferred in labels:
                return preferred
    else:
        for preferred in ("woman_1", "man_1", "person_1"):
            if preferred in labels:
                return preferred
    return "someone"


def normalize_facts_for_text(facts, default_person):
    out = []

    wearing_sunglasses = set()
    for s, pred, o in facts:
        if pred == "wearing" and o.lower() == "sunglasses":
            wearing_sunglasses.add(s)

    for s, pred, o in facts:
        if pred == "on" and s.lower() == "sunglasses" and o in wearing_sunglasses:
            continue

        if pred == "in" and o.lower() == "hands":
            out.append((default_person, "holding", s))
            continue

        out.append((s, pred, o))

    specific_holds = set()
    for s, pred, o in out:
        if pred == "holding" and s.lower().startswith(PEOPLE_PREFIXES):
            specific_holds.add(o)

    cleaned = []
    for s, pred, o in out:
        if s == "someone" and pred == "holding" and o in specific_holds:
            continue
        cleaned.append((s, pred, o))

    dedup = []
    seen = set()
    for t in cleaned:
        if t not in seen:
            seen.add(t)
            dedup.append(t)

    return dedup


def facts_to_lines(facts):
    return [f"{s} {pred} {o}" for s, pred, o in facts]


def object_list_for_prompt(objects, limit=40):
    out = []
    for o in objects:
        lab = str(o.get("label", "")).strip()
        if lab.lower() in BAD_OBJECTS_FOR_TEXT:
            continue
        out.append(lab)
        if len(out) >= limit:
            break
    return ", ".join(out)


def build_required_facts(fact_lines, objects):
    required = []

    def add_if_contains(substr):
        for line in fact_lines:
            if substr in line.lower() and line not in required:
                required.append(line)
                return True
        return False

    add_if_contains("holding phone")
    add_if_contains("painting on wall")
    add_if_contains("wearing sunglasses")
    add_if_contains("suitcase on floor")
    add_if_contains("picture on wall")
    add_if_contains("newspaper on floor")
    add_if_contains("holding newspaper")
    add_if_contains("holding papers")
    add_if_contains("laptop on couch")
    add_if_contains("bag on floor")
    add_if_contains("holding bag")
    add_if_contains("white box in room")
    add_if_contains("white box on floor")
    add_if_contains("holding glass")

    has_man = any(str(o.get("label", "")).startswith("man_") for o in objects)
    if has_man:
        for line in fact_lines:
            if line.lower().startswith("man_") and line not in required:
                required.append(line)
                break

    return required[:10]


def build_prompt(objects, fact_lines, required_facts, sentences=3, min_facts=12):
    objs = object_list_for_prompt(objects, limit=40)
    required_block = "\n".join([f"- {r}" for r in required_facts]) if required_facts else "(none)"

    return f"""
Write an image caption from scene-graph facts.

NON-NEGOTIABLE RULES:
- Use ONLY the provided facts and object names. Do NOT invent objects or actions.
- Do NOT add style/fluff words like "cozy", "peaceful", "calm", "vibrant", etc.
- Do NOT add uncertainty words like "likely", "maybe", "probably", "appears", or "seems".
- Do NOT imply multiple instances (e.g., "another", "second", "two") unless the object labels explicitly show multiple instances (e.g., tv_1, tv_2).
- Write exactly {sentences} full sentences.
- You MUST explicitly use at least {min_facts} DIFFERENT facts from the list.
- You MUST include ALL required facts listed below.
- Do not output bullet points or lists.

Objects:
{objs}

Required facts (must appear in the caption):
{required_block}

All facts (use these only):
{chr(10).join('- ' + f for f in fact_lines)}

Caption:
""".strip()


def ollama_generate_http(
    model: str,
    prompt: str,
    temperature: float = 0.12,
    top_p: float = 0.9,
    num_predict: int = 260,
):
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


# ===========================
# Translation (EN -> FR)
# ===========================
def translate_text_hf(
    text: str,
    model_name: str = "Helsinki-NLP/opus-mt-en-fr",
    device: str = "cpu",
) -> str:
    """
    Translate English -> French using a dedicated MT model (MarianMT).
    """
    from transformers import pipeline

    dev = 0 if device.startswith("cuda") else -1
    translator = pipeline("translation", model=model_name, device=dev)
    out = translator(text, max_length=512)
    return out[0]["translation_text"].strip()


# ===========================
# TTS (Piper) - Offline
# ===========================
def speak_with_piper(text: str, piper_model: str, out_wav: str) -> None:
    """
    Uses the `piper` CLI to synthesize speech into a wav file.

    Requirements:
      - `piper` must be installed and available in PATH
      - piper model file must exist (e.g., models/piper/fr_FR-*.onnx)
    """
    cmd = ["piper", "--model", piper_model, "--output_file", out_wav]
    subprocess.run(cmd, input=text.encode("utf-8"), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_id", type=int, default=70)
    ap.add_argument("--model", type=str, default="llama3:8b")

    ap.add_argument("--max_objects", type=int, default=45)
    ap.add_argument("--max_relations", type=int, default=400)
    ap.add_argument("--min_rel_conf", type=float, default=0.08)

    ap.add_argument("--max_facts", type=int, default=30)
    ap.add_argument("--sentences", type=int, default=3)
    ap.add_argument("--min_facts", type=int, default=12)

    ap.add_argument("--temperature", type=float, default=0.12)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--num_predict", type=int, default=260)

    ap.add_argument("--prefer_man", action="store_true", default=True)

    # translation flags (optional)
    ap.add_argument("--translate_to", type=str, default="", help="Set to 'fr' to translate final caption to French")
    ap.add_argument("--translator_model", type=str, default="Helsinki-NLP/opus-mt-en-fr")
    ap.add_argument("--translator_device", type=str, default="cpu", help="cpu or cuda")

    # TTS flags (optional)
    ap.add_argument("--tts", action="store_true", help="Enable text-to-speech (Piper) to generate a .wav")
    ap.add_argument("--tts_lang", type=str, default="en", help="Which caption to speak: en or fr")
    ap.add_argument("--piper_model", type=str, default="", help="Path to Piper .onnx model file")
    ap.add_argument("--tts_out", type=str, default="", help="Path to output wav (e.g., outputs/caption.wav)")

    args = ap.parse_args()

    sgg = HybridSceneGraphGenerator(
        detector_threshold=0.3,
        top_k_relations=3,
        relation_conf_threshold=0.05,
        nms_threshold=0.7,
        device="cuda",
    )

    image_path = VG_DIR / "images" / f"{args.image_id}.jpg"
    sg = sgg.generate(image_path, image_id=args.image_id)
    sgg.print_scene_graph(sg)

    objects = select_objects(sg["objects"], max_objects=args.max_objects, max_per_label=5)
    relations = select_relations(
        sg.get("relations", []),
        max_relations=args.max_relations,
        min_conf=args.min_rel_conf,
    )

    objects2, relations2 = reindex_after_object_selection(objects, relations)
    objects2 = rename_people_semantic(objects2)

    facts = build_facts(objects2, relations2, max_facts=args.max_facts)

    default_person = choose_default_person(objects2, prefer_man=args.prefer_man)
    facts = normalize_facts_for_text(facts, default_person=default_person)

    fact_lines = facts_to_lines(facts)
    required = build_required_facts(fact_lines, objects2)

    print("\n" + "=" * 80)
    print("DEFAULT PERSON (for hands->holding):", default_person)
    print("\nFACTS USED (NORMALIZED):")
    for l in fact_lines:
        print("-", l)
    print("\nREQUIRED FACTS:")
    for r in required:
        print("-", r)
    print("=" * 80)

    prompt = build_prompt(objects2, fact_lines, required, sentences=args.sentences, min_facts=args.min_facts)
    caption_en = ollama_generate_http(
        args.model,
        prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        num_predict=args.num_predict,
    )

    caption_fr = None

    print("\n" + "=" * 80)
    print("FINAL CAPTION (EN) (OLLAMA HTTP):")
    print(caption_en)
    print("=" * 80)

    if args.translate_to.lower() == "fr":
        caption_fr = translate_text_hf(
            caption_en,
            model_name=args.translator_model,
            device=args.translator_device,
        )
        print("\n" + "=" * 80)
        print("FINAL CAPTION (FR) (Helsinki-NLP/opus-mt-en-fr):")
        print(caption_fr)
        print("=" * 80)

    # TTS output
    if args.tts:
        # choose which text to speak
        if args.tts_lang.lower() == "fr":
            if caption_fr is None:
                raise ValueError("tts_lang=fr but no French caption available. Use --translate_to fr first.")
            tts_text = caption_fr
            default_out = f"outputs/caption_{args.image_id}_fr.wav"
        else:
            tts_text = caption_en
            default_out = f"outputs/caption_{args.image_id}_en.wav"

        out_wav = args.tts_out.strip() or default_out

        if not args.piper_model.strip():
            raise ValueError("Missing --piper_model. Example: --piper_model models/piper/fr_FR-*.onnx")

        # ensure output directory exists
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)

        speak_with_piper(tts_text, piper_model=args.piper_model, out_wav=out_wav)
        print("\n" + "=" * 80)
        print("TTS WAV GENERATED:", out_wav)
        print("=" * 80)


if __name__ == "__main__":
    main()