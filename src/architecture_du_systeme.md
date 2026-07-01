# Architecture du système (Image → Scene Graph → Caption → Traduction → TTS)

## Objectif
Le système vise à générer automatiquement une description textuelle d’une image (**caption**), puis à proposer une traduction en français et une synthèse vocale. L’approche choisie est **composée** (pipeline) et s’appuie sur une représentation intermédiaire structurée : le **scene graph**. Cette étape rend la génération plus “grounded” (ancrée), car le modèle de langage reçoit une liste d’objets et de relations extraits de l’image.

---

## Schéma bloc (vue d’ensemble)

```text
┌──────────────┐
│    Image     │
│  (jpg/png)   │
└──────┬───────┘
       ▼
┌──────────────────────────────┐
│ Détection d’objets (Detectron2)│
│ - boxes (x1,y1,x2,y2)          │
│ - labels (COCO classes)        │
│ - scores                        │
│ - ROI features (embeddings)     │
└──────┬────────────────────────┘
       ▼
┌──────────────────────────────┐
│ Génération du Scene Graph     │
│ (HybridSceneGraphGenerator)   │
│ - fusion objets (COCO + VG*)  │
│ - NMS (suppression doublons)  │
│ - prédiction de relations     │
│   (RelationModel)             │
└──────┬────────────────────────┘
       ▼
┌──────────────────────────────┐
│ Sélection & normalisation     │
│ des “facts”                   │
│ - sélection objets/relations  │
│ - reindex / rename people     │
│ - facts = phrases courtes     │
└──────┬────────────────────────┘
       ▼
┌──────────────────────────────┐
│ LLM (Ollama: Qwen/Mistral/…)  │
│ Génération Caption EN         │
│ - prompt = facts + contraintes│
│ - temperature/top_p           │
└──────┬────────────────────────┘
       ▼
┌──────────────────────────────┐
│ Traduction EN → FR            │
│ (Helsinki-NLP opus-mt-en-fr)  │
└──────┬────────────────────────┘
       ▼
┌──────────────────────────────┐
│ TTS (Piper)                   │
│ Texte FR → audio .wav         │
└──────────────┘

---

## Description des modules

### 1) Détection d’objets (Detectron2 – Mask R-CNN COCO)
Le système commence par appliquer un détecteur d’objets pré-entraîné (Mask R-CNN). Le détecteur retourne :
- **Bounding boxes** : localisation des objets dans l’image  
- **Labels** : catégorie (person, chair, table, …)  
- **Scores** : confiance associée à chaque détection  
En parallèle, le système extrait des **ROI features** (embeddings visuels) via ROIAlign + box head. Ces vecteurs représentent le contenu visuel de chaque objet détecté et sont essentiels pour la prédiction de relations.

### 2) Scene Graph (HybridSceneGraphGenerator + RelationModel)
Un **scene graph** représente la scène comme un ensemble :
- d’**objets** (nœuds) : {label, box, score, features}
- de **relations** (arêtes) : subject — predicate → object (+ confidence)

Le module hybride peut enrichir la détection en combinant les objets COCO et, si disponible, des objets liés à Visual Genome (VG). Une fusion via **NMS** (IoU threshold) supprime les doublons.  
Ensuite, le **RelationModel** évalue les paires d’objets et prédit les prédicats les plus probables (ex : “on”, “near”, “behind”), ce qui produit une structure relationnelle exploitable.

### 3) Construction de “facts” (sélection, normalisation)
À partir du scene graph brut, une étape de post-traitement produit une liste de faits textuels courts :
- sélection des objets et relations les plus pertinents (top-k, seuil de confiance)
- reindexation après filtrage
- normalisation (ex : harmoniser les labels, gérer “person/people”)
Le résultat est une base structurée et contrôlable pour guider la génération de la caption.

### 4) Génération de caption en anglais (LLM via Ollama)
Le modèle de langage (Qwen / Mistral / Llama3, etc.) est utilisé pour transformer la liste de faits en une caption fluide.  
Le prompt inclut :
- les facts extraits (objets + relations)
- des contraintes (nombre de phrases, minimum de facts à utiliser)
Les paramètres **temperature** et **top_p** contrôlent la diversité de génération : une température basse favorise des captions plus stables et moins “hallucinées”.

### 5) Traduction EN → FR (opus-mt-en-fr)
La traduction est assurée par un modèle Transformer seq2seq spécialisé. Cette séparation “captioning puis translation” simplifie le contrôle (on vérifie d’abord la caption EN, puis on traduit).

### 6) Synthèse vocale (Piper TTS)
Enfin, Piper convertit le texte français en audio (wav). La sortie est directement intégrée dans l’interface Gradio pour lecture.

---


---