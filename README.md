# ResuMatch — Intelligent Resume-to-Job Matching System

**ResuMatch** is an NLP-powered web application that matches candidate resumes (PDF upload or plain text) with relevant job roles using both lexical (**TF-IDF**) and semantic (**SBERT — `all-MiniLM-L6-v2`**) similarity models, supporting both a curated static dataset and live remote jobs fetched in real time.

## Key Features
- **PDF & Text Resume Input:** Client-side PDF text extraction (`PDF.js`) or direct text paste.
- **Dual NLP Matching Engines:** Switch seamlessly between **TF-IDF** (keyword overlap) and **SBERT** (384-dim semantic embeddings) with Cosine Similarity ranking.
- **Static & Live Job Sources:** Match against pre-indexed roles or live remote job postings via the Jobicy API.
- **Interactive Match Breakdown:** Top 5 ranked job cards with animated match scores, role keywords, recommendations, and an interactive helper bot (`ResuBot`).

## Tech Stack
- **Backend:** Python, Flask, Flask-CORS
- **NLP & ML:** Scikit-Learn (`TF-IDF`, `Cosine Similarity`), NLTK (`Stopwords`, `WordNet Lemmatizer`), Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, PDF.js

## Run Locally (Windows PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open **`http://127.0.0.1:5000`** in your browser.
