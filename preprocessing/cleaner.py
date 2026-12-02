import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def _ensure_nltk_data(pkg, paths):
    for p in paths:
        try:
            nltk.data.find(p)
            return
        except LookupError:
            continue
    nltk.download(pkg, quiet=True)


_ensure_nltk_data('stopwords', ('corpora/stopwords', 'corpora/stopwords.zip'))
_ensure_nltk_data('wordnet', ('corpora/wordnet', 'corpora/wordnet.zip'))

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)