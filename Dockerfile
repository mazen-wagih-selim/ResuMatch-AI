FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/home/user/.cache/huggingface \
    NLTK_DATA=/home/user/nltk_data

WORKDIR /home/user/app

# Install lightweight runtime dependencies (ONNX Runtime instead of heavy PyTorch to stay under 512MB RAM)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      flask flask-cors gunicorn pandas nltk scikit-learn==1.8.0 numpy requests \
      onnxruntime tokenizers huggingface-hub

# Pre-download NLTK corpora and official quantized all-MiniLM-L6-v2 ONNX files during build
RUN python -c "import nltk; nltk.download('stopwords', download_dir='/home/user/nltk_data'); nltk.download('wordnet', download_dir='/home/user/nltk_data'); from huggingface_hub import hf_hub_download; hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'tokenizer.json'); hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'onnx/model_quint8_avx2.onnx')"

COPY --chown=user . .

EXPOSE 10000

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 120"]
