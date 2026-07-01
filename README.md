# 🖼️ Scene Caption

**Fact-grounded image captioning with French translation and voice generation**

Scene Caption turns an image into a rich, factually-grounded English caption, translates it to French, and generates natural French speech from it — all through a simple Gradio interface.

Built by **Rajae & Khadija**.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![License](https://img.shields.io/badge/license-MIT-green)

---

## ✨ Features

- **Fact-grounded caption generation** — instead of hallucinating a description, the model is conditioned on a set of scene facts (objects, attributes, relationships) tied to each image, producing accurate, verifiable captions.
- **Configurable generation** — control the LLM used, the sampling temperature, the number of sentences, and the minimum number of facts injected into the prompt.
- **Local LLM inference via [Ollama](https://ollama.com/)** — no external API calls, works fully offline (e.g. `qwen2.5:7b-instruct`).
- **English → French translation** of the generated caption.
- **French text-to-speech** using [Piper](https://github.com/rhasspy/piper) `.onnx` voice models (e.g. `fr_FR-upmc-medium`).
- **Transparency panel** — inspect the exact facts used to generate each caption, for debugging and explainability.
- **Simple web UI** built with Gradio — just enter an image ID and click.

---

## 🖥️ Preview

The app takes an **Image ID** from a dataset (e.g. an image + its associated ground-truth facts / scene graph), lets you tune generation parameters, and produces:

1. **Caption (EN)** — a natural-language description grounded in the image's facts.
2. **Translation (FR)** — the caption translated into French.
3. **Audio (FR)** — the French translation read aloud, generated with Piper TTS.

Example output:

> **Caption (EN):** A man stands on the sidewalk near a wastebasket and a stop light, while a van is parked in the intersection. Cars and an SUV are on the street, with one SUV having a light attached to it. At the corner, a building with a brick facade has an awning over its entrance, and a traffic light marks the intersection.
>
> **Translation (FR):** Un homme se tient sur le trottoir près d'un panier à ordures et d'un feu d'arrêt, tandis qu'un van est garé à l'intersection...

---

## 🏗️ How it works

1. **Input** — the user selects an image by its **Image ID** from the dataset.
2. **Fact retrieval** — the system looks up the facts (objects/attributes/relationships) associated with that image.
3. **Caption generation** — an LLM served locally through Ollama (default: `qwen2.5:7b-instruct`) is prompted with a subset of those facts (governed by `Minimum facts to use`), and generates a caption of the requested length (`Sentences`) at the given `Temperature`.
4. **Translation** — the English caption is translated to French.
5. **Speech synthesis** — the French text is converted to audio using a Piper `.onnx` voice model.
6. **Output** — the caption, translation, audio, and the underlying facts (for transparency) are displayed in the UI.

---

## 📦 Requirements

- **WSL2** (Windows Subsystem for Linux) with a Linux distro (e.g. Ubuntu) — this project was developed and tested inside **WSL**, not natively on Windows.
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running **inside WSL**, with a compatible model pulled (e.g. `ollama pull qwen2.5:7b-instruct`)
- [Piper TTS](https://github.com/rhasspy/piper) with a French `.onnx` voice model (e.g. `fr_FR-upmc-medium.onnx`)
- Gradio
- An image dataset with associated facts/annotations (e.g. Visual Genome–style scene graphs)

> ⚠️ **Note:** This project relies on a WSL environment (Linux paths, Ollama server, audio generation via Piper). It has not been tested running natively on Windows — use WSL2 to avoid path, permission, and dependency issues.

---

## 🚀 Installation (inside WSL)

1. Make sure you're working from a WSL terminal (Ubuntu recommended), not PowerShell/CMD.
2. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/scene-caption.git
   cd scene-caption
   ```
3. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Install and run Ollama inside WSL, then pull the model:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull qwen2.5:7b-instruct
   ```
6. Place your Piper French voice model:
   ```bash
   mkdir -p models/piper
   # copy your fr_FR-upmc-medium.onnx (and its .json config) into models/piper/
   ```

---

## ▶️ Usage

1. Start Ollama (inside WSL):
   ```bash
   ollama serve
   ```
2. Launch the app (inside WSL):
   ```bash
   python app.py
   ```
3. Open the local Gradio URL shown in the terminal — this works from your Windows browser even though the server runs inside WSL, since WSL2 forwards `localhost` automatically.
4. Enter an **Image ID**, choose your model/parameters, and click:
   - **Generate caption (EN)**
   - **Translate to French (FR)**
   - **Generate voice (FR)**

### 💡 WSL tips
- Store the project files inside the Linux filesystem (e.g. `~/projects/scene-caption`) rather than under `/mnt/c/...` — this avoids the slow I/O and permission issues that come with accessing Windows-mounted drives from WSL.
- If `ollama serve` doesn't start automatically, run it manually in a separate WSL terminal before launching the app.
- If audio playback or file access seems off, double-check you're referencing paths in Linux format (`/home/...`) and not Windows format (`C:\...`).

---

## ⚙️ Configuration options

| Parameter            | Description                                              | Example                        |
|-----------------------|------------------------------------------------------------|---------------------------------|
| Image ID              | ID of the image in the dataset                              | `45`                            |
| Ollama model           | LLM used for caption generation                             | `qwen2.5:7b-instruct`           |
| Temperature            | Sampling temperature for generation                         | `0.05`                          |
| Sentences              | Number of sentences in the generated caption                | `3`                              |
| Minimum facts to use   | Minimum number of grounding facts injected into the prompt  | `12`                             |
| Piper model (.onnx)    | Path to the French voice model used for TTS                 | `models/piper/fr_FR-upmc-medium.onnx` |

---

## 📁 Project structure

```
scene-caption/
├── app.py                  # Gradio application entry point
├── models/
│   └── piper/               # Piper .onnx voice models
├── data/                    # Dataset images + facts/annotations
├── requirements.txt
└── README.md
```

*(Adjust this structure to match your actual repository layout.)*

---

## 🙌 Credits

Developed by **Rajae & Khadija** as part of a project on grounded image captioning, multilingual translation, and speech synthesis.

- [Ollama](https://ollama.com/) for local LLM inference
- [Piper](https://github.com/rhasspy/piper) for French text-to-speech
- [Gradio](https://www.gradio.app/) for the web interface

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
