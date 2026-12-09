# ResuMatch — Intelligent NLP Resume-to-Job Matching & Fit Classification System

**DEPi Round 5 Graduation Project (`SHR5_AIS2_S2` — Microsoft Machine Learning Engineer Track)**

[![Live V3 App](https://img.shields.io/badge/Live%20Demo%20(V3%20SVM)-resumatch--ai--experimental.onrender.com-047954?style=for-the-badge)](https://resumatch-ai-experimental.onrender.com)
[![Stable Production](https://img.shields.io/badge/Stable%20Production-resumatch--ai--uctz.onrender.com-336EA8?style=for-the-badge)](https://resumatch-ai-uctz.onrender.com)

**ResuMatch** is a privacy-first, full-stack NLP & Machine Learning web platform that parses resumes directly inside the browser (via Mozilla `PDF.js` — zero server-side PDF storage), ranks the **Top-5 matching job roles**, and classifies candidate-to-job compatibility into **Good Fit**, **Potential Fit**, or **No Fit** using a custom-trained **LinearSVC V3** model aligned with quantized `uint8 ONNX` embeddings.

---

## Key Features

- **Privacy-First PDF.js Extraction:** Multi-page PDF resumes are parsed in browser RAM; only extracted plain text is sent to the API.
- **Three Selectable AI Engines:**
  1. **TF-IDF (`tfidf`):** Statistical lexical retrieval (`5,000` unigrams) + Cosine Similarity (Static & Live).
  2. **SBERT Baseline (`sbert`):** Externally pre-trained frozen `sentence-transformers/all-MiniLM-L6-v2` running via quantized `uint8 ONNX` Runtime + Cosine Similarity + calibrated static thresholds (`>= 0.5835` Good Fit, `>= 0.4753` Potential Fit).
  3. **SBERT + SVM V3 (`sbert_clf` — Experimental):** Custom supervised **3-class `LinearSVC`** (`C=0.2`, `class_weight='balanced'`) trained from scratch on `51,600` labeled double-holdout pairs using `1,537`-dimensional interaction features `[u, v, |u-v|, u*v, cos(u,v)]` with `0.0%` train-to-runtime ONNX drift.
- **Static & Live Remote Job Feeds:** Match against 15 curated IT roles or 20 live global remote postings fetched in real time via the **Jobicy API v2** (experimental V3 classifier is intentionally disabled in Live mode).
- **Interactive UI & ResuBot:** Top-5 ranked match cards, proportional 0–100% progress bars, SVG score rings, fit badges, role keyword breakdowns, and the interactive **ResuBot** career assistant.
- **Lightweight Cloud Deployment:** Quantized `uint8 ONNX` Runtime reduces peak container memory from `671 MB` (PyTorch OOM) to **`~258 MB`**, running smoothly on Render's `512 MB` Free Tier.

---

## Model Evaluation (Untouched Double-Holdout Test Set, N = 3,100)

Dataset: `51,600` training pairs (`513` unique resumes, `224` JDs) and `3,100` untouched test pairs (`129` unseen resumes, `56` unseen JDs) with **0 resume overlap** and **0 JD cluster overlap** (`>= 0.90`).

| Model Version | Accuracy | Macro F1 | Weighted F1 | No Fit F1 | Potential Fit F1 | Good Fit F1 | Runtime ONNX Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (SBERT Thresholds) | 73.87% | 53.49% | 72.31% | 0.86 | 0.38 | 0.36 | N/A |
| **V1** (Raw text + fp32 LinearSVC) | **75.65%** | **56.31%** | 74.26% | 0.87 | 0.41 | **0.41** | Preprocessing + fp32 gap |
| **V2** (`clean_text()` + fp32 LinearSVC) | 75.26% | 55.83% | **74.33%** | 0.87 | 0.43 | 0.37 | 5.0% flips on ONNX (`74.39%` Acc) |
| **V3 (Active)** (`clean_text()` + `uint8 ONNX`) | **74.74%** | **55.61%** | **74.32%** | **0.87** | **0.45** | 0.34 | **0.0% (Exact Parity)** |

> **Honest Note:** `all-MiniLM-L6-v2` is used as a frozen pre-trained semantic encoder; the custom supervised model trained by the team is the 3-class `LinearSVC` classifier (`models/experimental/sbert_svm_fit_classifier_v3_onnx.pkl`, `37.5 KB`). Experimental labels (`generated_smart`) are synthetic and pending independent human expert validation.

---

## REST API Reference

Base URL (Live V3): `https://resumatch-ai-experimental.onrender.com` (or `http://127.0.0.1:5000` locally)

| Endpoint | Method | Payload | Description |
|---|---|---|---|
| `/` | `GET` | — | Serves the ResuMatch Single-Page Application (`frontend/index .html`). |
| `/fields` | `GET` | — | Returns available static job field metadata (`fields`, `job_counts`). |
| `/match` | `POST` | `{"resume": "<text>", "model": "tfidf" \| "sbert" \| "sbert_clf"}` | Returns Top-5 static IT job matches ranked by cosine similarity, plus `fit` (`Good Fit` / `Potential Fit` / `No Fit`) for `sbert` and `sbert_clf`. |
| `/live-jobs` | `POST` | `{"resume": "<text>", "model": "tfidf" \| "sbert"}` | Fetches 20 live remote postings from Jobicy API v2 and returns Top-5 matches (omits static `fit` labels; safely falls back `sbert_clf` → `sbert`). |

### Example Request & Response (`POST /match`)
```bash
curl -X POST https://resumatch-ai-experimental.onrender.com/match \
  -H "Content-Type: application/json" \
  -d '{"resume": "Machine Learning Engineer Python Scikit-learn TensorFlow NLP SQL", "model": "sbert_clf"}'
```
```json
{
  "model_used": "sbert_clf",
  "matches": [
    {"job_title": "Machine Learning", "score": 64.36, "fit": "Potential Fit"}
  ]
}
```

---

## Project Structure

```text
ResuMatch-AI/
├── app.py                                      # Flask entry point & frontend route
├── routes/match.py                             # /fields, /match (TF-IDF, SBERT, V3 SVM), /live-jobs
├── preprocessing/cleaner.py                    # NLTK clean_text() (HTML/URL strip, stopwords, lemmatizer)
├── frontend/index .html                        # Dark SPA UI, PDF.js extraction, progress bars & ResuBot
├── models/
│   ├── tfidf_vectorizer.pkl                    # Fitted 5,000-term TF-IDF vectorizer
│   ├── job_vectors.pkl                         # Static TF-IDF job matrix
│   ├── job_embeddings_sbert.npy                # Baseline SBERT static job embeddings
│   └── experimental/
│       ├── sbert_svm_fit_classifier_v3_onnx.pkl # Active V3 LinearSVC classifier (37.5 KB)
│       ├── job_embeddings_sbert_v3_onnx.npy     # ONNX-aligned static job embeddings
│       ├── model_metadata_v3_onnx.json          # V3 evaluation & provenance metadata
│       └── ...                                  # Preserved V1 & V2 artifacts for reproducibility
├── data/                                       # Static IT job & resume CSV datasets
├── resumatch_dev.ipynb                         # Exploratory NLP & IR evaluation notebook
├── Dockerfile                                  # Lightweight python:3.12-slim + ONNX + Gunicorn container
└── requirements.txt                            # Core Python dependencies
```

---

## Run Locally

```powershell
git clone -b experimental-classifier https://github.com/mazen-wagih-selim/ResuMatch-AI.git
cd ResuMatch-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

### Run with Docker
```bash
docker build -t resumatch-v3 .
docker run -p 10000:10000 resumatch-v3
```

---

## Roadmap

- [x] **V1:** Dual NLP retrieval (`TF-IDF` + `ONNX SBERT`) + live Jobicy remote job feed + ResuBot.
- [x] **V2:** Calibrated 3-class SBERT thresholds + aligned `clean_text()` preprocessing pipeline.
- [x] **V3 (Current):** Custom-trained 3-class `LinearSVC` on `uint8 ONNX` embeddings (`0.0%` drift), proportional progress bars, and isolated cloud deployment on Render.
- [ ] **V4 (Planned):** Independent human HR expert validation & `CalibratedClassifierCV` probability outputs.
- [ ] **V5 (Planned):** Lightweight cross-encoder re-ranking to improve `Good Fit` recall (`0.30` → higher) and backend token-level skill-gap explainability.
- [ ] **V6 (Planned):** Multilingual Arabic/English sentence embeddings for MENA job markets.

---

## Team ResuMatch (DEPi Round 5)

| Member | Role |
|---|---|
| **Mazen Wagih Abdullah** *(Team Leader)* | System Architecture, ONNX Optimization, Custom ML Classifier (V1–V3) & Cloud |
| **Mohamed Ahmed Mohamed Osman** | NLP Text Cleaning Pipeline, NLTK Lemmatization & Data Engineering |
| **Mohamed Mahmoud Abdelkader** | TF-IDF Vectorization, SBERT Retrieval & Double-Holdout Experiments |
| **Khaled Waleed Abo Musallam Gad** | Flask REST API Blueprints, Guardrails & Live Jobicy API Integration |
| **Ibrahim Mesbah Ismail** | Frontend SPA, Client-Side PDF.js, Fit Badges, Progress Bars & ResuBot |
| **Ayman Ahmed Mohamed** | Evaluation Benchmarks, Playwright E2E QA & Technical Documentation |
