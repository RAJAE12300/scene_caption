"""
Gradio UI for the scene-caption project.

Goals:
- User selects an image from your local dataset folder (Visual Genome by image_id)
- Generate EN caption immediately
- Two buttons:
  1) Translate to French (shows FR text)
  2) Generate voice (Piper) and return an audio player
- Professional-ish layout (Gradio Blocks, sections, status)

Run:
  python -m src.gradio_app
"""

from __future__ import annotations
import json
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

from src.scene_graph.scene_graph_hybrid import HybridSceneGraphGenerator
from src.captioning.caption_with_ollama import (
    select_objects,
    select_relations,
    reindex_after_object_selection,
    rename_people_semantic,
    build_facts,
    choose_default_person,
    normalize_facts_for_text,
    facts_to_lines,
    build_required_facts,
    build_prompt,
    translate_text_hf,
    speak_with_piper,
)

# --- Monkey patch for gradio_client JSON schema parsing (handles boolean schemas) ---
import gradio_client.utils as _gcu

if not hasattr(_gcu, "_patched_boolean_json_schema"):
    _orig_json_schema_to_python_type = _gcu.json_schema_to_python_type
    _orig__json_schema_to_python_type = _gcu._json_schema_to_python_type

    def _patched__json_schema_to_python_type(schema, defs=None):
        if schema is True or schema is False or schema is None:
            return "Any"
        return _orig__json_schema_to_python_type(schema, defs)

    def _patched_json_schema_to_python_type(schema):
        if schema is True or schema is False or schema is None:
            return "Any"
        return _orig_json_schema_to_python_type(schema)

    _gcu._json_schema_to_python_type = _patched__json_schema_to_python_type
    _gcu.json_schema_to_python_type = _patched_json_schema_to_python_type
    _gcu._patched_boolean_json_schema = True
# --- end monkey patch ---

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
VG_IMAGES_DIR = VG_DIR / "test"

@dataclass
class AppConfig:
    detector_threshold: float = 0.3
    top_k_relations: int = 3
    relation_conf_threshold: float = 0.05
    nms_threshold: float = 0.7
    device: str = "cuda"

    max_objects: int = 45
    max_relations: int = 400
    min_rel_conf: float = 0.08
    max_facts: int = 30

    sentences: int = 3
    min_facts: int = 12

    temperature: float = 0.05
    top_p: float = 0.9
    num_predict: int = 200

    translator_model: str = "Helsinki-NLP/opus-mt-en-fr"
    translator_device: str = "cpu"

    default_piper_model_fr: str = "models/piper/fr_FR-upmc-medium.onnx"


CFG = AppConfig()


def _ollama_generate_http(model: str, prompt: str, temperature: float, top_p: float, num_predict: int) -> str:
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "top_p": top_p, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("response", "") or "").strip()


def _safe_image_path_from_id(image_id: int) -> Path:
    p = VG_IMAGES_DIR / f"{int(image_id)}.jpg"
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    return p


def generate_caption_en(image_id: int, model: str, temperature: float, sentences: int, min_facts: int) -> Tuple[str, str, str]:
    sgg = HybridSceneGraphGenerator(
        detector_threshold=CFG.detector_threshold,
        top_k_relations=CFG.top_k_relations,
        relation_conf_threshold=CFG.relation_conf_threshold,
        nms_threshold=CFG.nms_threshold,
        device=CFG.device,
    )

    image_path = _safe_image_path_from_id(image_id)
    sg = sgg.generate(image_path, image_id=image_id)

    objects = select_objects(sg["objects"], max_objects=CFG.max_objects, max_per_label=5)
    relations = select_relations(sg.get("relations", []), max_relations=CFG.max_relations, min_conf=CFG.min_rel_conf)

    objects2, relations2 = reindex_after_object_selection(objects, relations)
    objects2 = rename_people_semantic(objects2)

    facts = build_facts(objects2, relations2, max_facts=CFG.max_facts)
    default_person = choose_default_person(objects2, prefer_man=True)
    facts = normalize_facts_for_text(facts, default_person=default_person)

    fact_lines = facts_to_lines(facts)
    required = build_required_facts(fact_lines, objects2)
    prompt = build_prompt(objects2, fact_lines, required, sentences=sentences, min_facts=min_facts)

    caption_en = _ollama_generate_http(
        model=model,
        prompt=prompt,
        temperature=temperature,
        top_p=CFG.top_p,
        num_predict=CFG.num_predict,
    )

    facts_text = "\n".join(f"- {l}" for l in fact_lines)
    return caption_en, facts_text, "Caption generated."


def translate_to_fr(caption_en: str) -> Tuple[str, str]:
    if not caption_en.strip():
        return "", "No English caption available to translate."
    caption_fr = translate_text_hf(caption_en, model_name=CFG.translator_model, device=CFG.translator_device)
    return caption_fr, "Translation generated."


def synthesize_voice(text: str, piper_model: str) -> Tuple[Optional[str], str]:
    if not text.strip():
        return None, "No text to speak."

    model_path = Path(piper_model)
    if not model_path.exists():
        return None, f"Piper model not found: {model_path}"

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(prefix="gradio_tts_", suffix=".wav", dir=str(out_dir), delete=False) as f:
        out_wav = f.name

    speak_with_piper(text, piper_model=str(model_path), out_wav=out_wav)
    return out_wav, f"Audio generated: {Path(out_wav).name}"

def build_ui():
    custom_css = """
    .app-title { font-size: 22px; font-weight: 700; }
    .section-title { font-size: 14px; font-weight: 700; margin: 8px 0 4px; }
    .hint { color: #666; font-size: 12px; }
    """

    with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
        gr.Markdown('<div class="app-title">Scene Caption By Rajae & Khadija</div>')

        state_caption_en = gr.State("")
        state_caption_fr = gr.State("")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown('<div class="section-title">Input</div>')
                image_id = gr.Number(value=30, precision=0, label="Image ID")
                model = gr.Dropdown(
                    choices=["qwen2.5:7b-instruct", "mistral:7b-instruct", "llama3:8b"],
                    value="qwen2.5:7b-instruct",
                    label="Ollama model",
                )
                temperature = gr.Slider(0.0, 0.6, value=CFG.temperature, step=0.01, label="Temperature")
                sentences = gr.Slider(1, 5, value=CFG.sentences, step=1, label="Sentences")
                min_facts = gr.Slider(4, 20, value=CFG.min_facts, step=1, label="Minimum facts to use")

                gr.Markdown('<div class="section-title">Actions</div>')
                btn_generate = gr.Button("Generate caption (EN)", variant="primary")
                with gr.Row():
                    btn_translate = gr.Button("Translate to French (FR)")
                    btn_voice = gr.Button("Generate voice (FR)")

                piper_model = gr.Textbox(
                    value=CFG.default_piper_model_fr,
                    label="Piper model (.onnx)",
                    placeholder="models/piper/fr_FR-upmc-medium.onnx",
                )

                status = gr.Markdown("Ready.")

                # ✅ Facts used NOW under Actions
                with gr.Accordion("Facts used (for debugging/transparency)", open=False):
                    facts_box = gr.Textbox(lines=12, label="FACTS USED (NORMALIZED)", interactive=False)

                gr.Markdown('<div class="hint">Tip: If an image ID does not exist, you will get an error.</div>')

            with gr.Column(scale=1):
                gr.Markdown('<div class="section-title">Preview</div>')
                img = gr.Image(label="Image", type="filepath", interactive=False)

                gr.Markdown('<div class="section-title">Caption (EN)</div>')
                caption_en_box = gr.Textbox(lines=6, label="", interactive=False)

                gr.Markdown('<div class="section-title">Translation (FR)</div>')
                caption_fr_box = gr.Textbox(lines=6, label="", interactive=False)

                gr.Markdown('<div class="section-title">Audio (FR)</div>')
                audio_out = gr.Audio(label="", type="filepath", interactive=False)

        def _load_image_for_preview(image_id_val: float):
            try:
                p = _safe_image_path_from_id(int(image_id_val))
                return str(p)
            except Exception:
                return None

        image_id.change(fn=_load_image_for_preview, inputs=[image_id], outputs=[img])

        def _on_generate(image_id_val, model_val, temp_val, sentences_val, min_facts_val):
            try:
                img_path = _safe_image_path_from_id(int(image_id_val))
                caption_en, facts_text, st = generate_caption_en(
                    image_id=int(image_id_val),
                    model=str(model_val),
                    temperature=float(temp_val),
                    sentences=int(sentences_val),
                    min_facts=int(min_facts_val),
                )
                return (
                    str(img_path),
                    caption_en,
                    "",
                    None,
                    facts_text,
                    caption_en,
                    "",
                    st,
                )
            except Exception as e:
                return (
                    _load_image_for_preview(image_id_val),
                    "",
                    "",
                    None,
                    "",
                    "",
                    "",
                    f"Error: {e}",
                )

        btn_generate.click(
            fn=_on_generate,
            inputs=[image_id, model, temperature, sentences, min_facts],
            outputs=[img, caption_en_box, caption_fr_box, audio_out, facts_box, state_caption_en, state_caption_fr, status],
        )

        def _on_translate(caption_en_val: str):
            caption_fr, st = translate_to_fr(caption_en_val)
            return caption_fr, caption_fr, st

        btn_translate.click(
            fn=_on_translate,
            inputs=[state_caption_en],
            outputs=[caption_fr_box, state_caption_fr, status],
        )

        def _on_voice(caption_fr_val: str, piper_model_val: str):
            audio_path, st = synthesize_voice(caption_fr_val, piper_model=piper_model_val)
            return audio_path, st

        btn_voice.click(
            fn=_on_voice,
            inputs=[state_caption_fr, piper_model],
            outputs=[audio_out, status],
        )

        demo.load(fn=_load_image_for_preview, inputs=[image_id], outputs=[img])

    return demo

def main():
    (PROJECT_ROOT / "outputs").mkdir(parents=True, exist_ok=True)
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True, show_api=False)


if __name__ == "__main__":
    main()