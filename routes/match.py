import gc
import os
from flask import Blueprint, request, jsonify
import pickle
import numpy as np
import pandas as pd
from preprocessing.cleaner import clean_text
from sklearn.metrics.pairwise import cosine_similarity

match_bp = Blueprint('match', __name__)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Load TF-IDF ───────────────────────────────────────
with open(os.path.join(BASE_DIR, 'models', 'tfidf_vectorizer.pkl'), 'rb') as f:
    tfidf = pickle.load(f)

with open(os.path.join(BASE_DIR, 'models', 'job_vectors.pkl'), 'rb') as f:
    job_vectors = pickle.load(f)

# ── Load SBERT (ONNX preferred for low RAM; SentenceTransformer fallback) ──
_sbert_encoder = None
job_embeddings = np.load(os.path.join(BASE_DIR, 'models', 'job_embeddings_sbert.npy'))


def _encode_texts_sbert(texts):
    global _sbert_encoder
    if _sbert_encoder is None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            from huggingface_hub import hf_hub_download

            tok_path = hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'tokenizer.json')
            onnx_path = hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'onnx/model_quint8_avx2.onnx')

            tokenizer = Tokenizer.from_file(tok_path)
            tokenizer.enable_truncation(max_length=256)
            tokenizer.enable_padding(length=None)

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=['CPUExecutionProvider'])
            input_names = [inp.name for inp in session.get_inputs()]

            def _onnx_encode(batch_texts):
                all_embs = []
                for start in range(0, len(batch_texts), 2):
                    chunk = batch_texts[start:start + 2]
                    encodings = tokenizer.encode_batch(chunk)
                    input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
                    attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
                    feeds = {'input_ids': input_ids, 'attention_mask': attention_mask}
                    if 'token_type_ids' in input_names:
                        feeds['token_type_ids'] = np.array([e.type_ids for e in encodings], dtype=np.int64)
                    token_embs = session.run(None, feeds)[0]
                    mask_exp = attention_mask[..., None].astype(np.float32)
                    summed = (token_embs * mask_exp).sum(axis=1)
                    counts = np.clip(mask_exp.sum(axis=1), a_min=1e-9, a_max=None)
                    embs = summed / counts
                    norms = np.linalg.norm(embs, axis=1, keepdims=True)
                    embs = embs / np.clip(norms, a_min=1e-12, a_max=None)
                    all_embs.append(embs.astype(np.float32))
                return np.vstack(all_embs)

            _sbert_encoder = _onnx_encode
        except Exception:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            _sbert_encoder = lambda batch_texts: model.encode(batch_texts, batch_size=2, show_progress_bar=False)
    return _sbert_encoder(texts)

# ── Load Jobs ─────────────────────────────────────────
df_jobs = pd.read_csv(os.path.join(BASE_DIR, 'data', 'cleaned_jobs_unique.csv'))

# ── SBERT fit classification (static dataset only) ────
# Thresholds are calibrated for raw SBERT cosine similarity against the
# static job set. They must NOT be applied to TF-IDF scores or live jobs.
SBERT_GOOD_FIT_THRESHOLD = 0.5835
SBERT_POTENTIAL_FIT_THRESHOLD = 0.4753

_sbert_fit_classifier = None
_sbert_v3_job_embeddings = None
EXP_CLASSIFIER_PATH = os.path.join(BASE_DIR, 'models', 'experimental', 'sbert_svm_fit_classifier_v3_onnx.pkl')
EXP_JOB_EMBEDDINGS_PATH = os.path.join(BASE_DIR, 'models', 'experimental', 'job_embeddings_sbert_v3_onnx.npy')


def _get_sbert_fit_classifier():
    global _sbert_fit_classifier
    if _sbert_fit_classifier is None:
        with open(EXP_CLASSIFIER_PATH, 'rb') as f:
            _sbert_fit_classifier = pickle.load(f)
    return _sbert_fit_classifier


def _get_sbert_v3_job_embeddings():
    global _sbert_v3_job_embeddings
    if _sbert_v3_job_embeddings is None:
        _sbert_v3_job_embeddings = np.load(EXP_JOB_EMBEDDINGS_PATH)
    return _sbert_v3_job_embeddings


def classify_sbert_fit(similarity):
    """Map a raw SBERT cosine similarity (0..1 scale) to a fit category."""
    try:
        value = float(similarity)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    if value >= SBERT_GOOD_FIT_THRESHOLD:
        return 'Good Fit'
    if value >= SBERT_POTENTIAL_FIT_THRESHOLD:
        return 'Potential Fit'
    return 'No Fit'


def classify_sbert_svm(resume_vec, job_vecs, cos_scores):
    """Predict 3-class fit labels using the experimental LinearSVC classifier."""
    clf = _get_sbert_fit_classifier()
    u = np.asarray(resume_vec, dtype=np.float32).reshape(1, -1)
    v = np.asarray(job_vecs, dtype=np.float32)
    u_tiled = np.repeat(u, len(v), axis=0)
    cos_col = np.asarray(cos_scores, dtype=np.float32).reshape(-1, 1)
    features = np.hstack([u_tiled, v, np.abs(u_tiled - v), u_tiled * v, cos_col]).astype(np.float32)
    return [str(label) for label in clf.predict(features)]


@match_bp.route('/fields', methods=['GET'])
def get_fields():
    if 'Field' in df_jobs.columns:
        counts = df_jobs['Field'].value_counts().to_dict()
        return jsonify({'fields': list(counts.keys()), 'job_counts': counts})
    return jsonify({'fields': [], 'job_counts': {}})


@match_bp.route('/match', methods=['POST'])
def match():
    data = request.get_json(silent=True) or {}
    resume_text = str(data.get('resume', '')).strip()
    model_type = data.get('model', 'tfidf')

    if not resume_text:
        return jsonify({'error': 'No resume text provided'}), 400

    cleaned = clean_text(resume_text)
    if not cleaned:
        return jsonify({'error': 'Could not extract valid English text from the resume'}), 400

    if model_type == 'sbert':
        resume_vec = _encode_texts_sbert([cleaned])
        scores = cosine_similarity(resume_vec, job_embeddings)[0]
    elif model_type == 'sbert_clf':
        resume_vec = _encode_texts_sbert([cleaned])
        try:
            exp_job_embs = _get_sbert_v3_job_embeddings()
            scores = cosine_similarity(resume_vec, exp_job_embs)[0]
        except Exception as e:
            return jsonify({'error': f'Experimental classifier unavailable: {str(e)}'}), 500
    else:
        resume_vec = tfidf.transform([cleaned])
        scores = cosine_similarity(resume_vec, job_vectors)[0]

    top_indices = scores.argsort()[::-1][:5]
    svm_fits = None
    if model_type == 'sbert_clf':
        try:
            svm_fits = classify_sbert_svm(resume_vec, exp_job_embs[top_indices], scores[top_indices])
        except Exception as e:
            return jsonify({'error': f'Experimental classifier unavailable: {str(e)}'}), 500

    results = []
    for idx_pos, i in enumerate(top_indices):
        result = {
            'job_title': df_jobs['Job Title'][i],
            'score': round(float(scores[i]) * 100, 2)
        }
        if model_type == 'sbert':
            fit = classify_sbert_fit(scores[i])
            if fit is not None:
                result['fit'] = fit
        elif model_type == 'sbert_clf' and svm_fits is not None:
            result['fit'] = svm_fits[idx_pos]
        results.append(result)

    return jsonify({
        'matches': results,
        'model_used': model_type
    })

import re as _re

@match_bp.route('/live-jobs', methods=['POST'])
def live_jobs():
    import requests as req

    data = request.get_json(silent=True) or {}
    resume_text = str(data.get('resume', '')).strip()
    model_type = data.get('model', 'tfidf')

    if not resume_text:
        return jsonify({'error': 'No resume text provided'}), 400

    # Fetch live jobs from Jobicy
    try:
        response = req.get(
            'https://jobicy.com/api/v2/remote-jobs?count=20',
            headers={'User-Agent': 'ResuMatch/1.0'},
            timeout=15
        )
        response.raise_for_status()
        jobs = response.json().get('jobs', [])
    except Exception as e:
        return jsonify({'error': f'Failed to fetch live jobs: {str(e)}'}), 500

    if not jobs:
        return jsonify({'error': 'No live jobs available right now'}), 502

    # Strip HTML from job descriptions
    def strip_html(text):
        return _re.sub(r'<[^>]+>', ' ', text)

    # Clean and vectorize
    job_texts = [clean_text(strip_html(j.get('jobDescription', ''))) for j in jobs]
    cleaned_resume = clean_text(resume_text)
    if not cleaned_resume:
        return jsonify({'error': 'Could not extract valid English text from the resume'}), 400

    if model_type in ('sbert', 'sbert_clf'):
        job_vecs = _encode_texts_sbert(job_texts)
        resume_vec = _encode_texts_sbert([cleaned_resume])
        scores = cosine_similarity(resume_vec, job_vecs)[0]
        del job_vecs, resume_vec
        gc.collect()
        # Experimental static classifier is not applied to live Jobicy jobs
        effective_model = 'sbert'
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        live_tfidf = TfidfVectorizer(max_features=5000)
        all_texts = [cleaned_resume] + job_texts
        live_tfidf.fit(all_texts)
        job_vecs = live_tfidf.transform(job_texts)
        resume_vec = live_tfidf.transform([cleaned_resume])
        scores = cosine_similarity(resume_vec, job_vecs)[0]
        effective_model = model_type

    top_indices = scores.argsort()[::-1][:5]
    results = []
    for i in top_indices:
        j = jobs[i]
        results.append({
            'job_title': j.get('jobTitle', ''),
            'company': j.get('companyName', ''),
            'industry': (j.get('jobIndustry') or [''])[0],
            'location': j.get('jobGeo', ''),
            'type': (j.get('jobType') or [''])[0],
            'url': j.get('url', ''),
            'score': round(float(scores[i]) * 100, 2)
        })

    return jsonify({'matches': results, 'model_used': effective_model, 'source': 'live'})