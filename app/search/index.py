from functools import lru_cache
from pathlib import Path
from app.core.config import settings
from app.data.loader import load_documents
from app.search.tfidf_ranker import TfidfRanker
from app.search.bm25_ranker import BM25Ranker
import joblib

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)
TFIDF_PATH = ARTIFACTS / "tfidf.joblib"

def _build():
    docs = load_documents(settings.dataset_path)
    tfidf = TfidfRanker()
    tfidf.fit(docs)
    joblib.dump(tfidf, TFIDF_PATH)
    bm25 = BM25Ranker()
    bm25.fit(docs)
    return {"tfidf": tfidf, "bm25": bm25}

def _load():
    docs = load_documents(settings.dataset_path)
    tfidf = joblib.load(TFIDF_PATH)
    bm25 = BM25Ranker()
    bm25.fit(docs)
    return {"tfidf": tfidf, "bm25": bm25}

@lru_cache(maxsize=1)
def get_rankers():
    if TFIDF_PATH.exists():
        return _load()
    return _build()