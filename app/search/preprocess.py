import re
from functools import lru_cache
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

def ensure_nltk_data():
    try:
        _ = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")

@lru_cache(maxsize=1)
def _stopwords_set():
    ensure_nltk_data()
    return set(stopwords.words("english"))

@lru_cache(maxsize=1)
def _stemmer():
    return PorterStemmer()

def preprocess_text(text: str):
    text = (text or "").lower()
    tokens = _WORD_RE.findall(text)
    sw = _stopwords_set()
    stemmer = _stemmer()
    return [stemmer.stem(t) for t in tokens if t not in sw and len(t) > 2]

def preprocess_for_tfidf(text: str):
    return " ".join(preprocess_text(text))