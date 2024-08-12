from dataclasses import dataclass
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.search.preprocess import preprocess_for_tfidf
from app.data.loader import Document

@dataclass
class RankedResult:
    doc: Document
    score: float

class TfidfRanker:
    def __init__(self):
        self.vectorizer = None
        self.doc_matrix = None
        self.documents = []

    def fit(self, documents: List[Document]):
        self.documents = documents
        corpus = [preprocess_for_tfidf(d.title + " " + d.text) for d in documents]
        self.vectorizer = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2)
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 10):
        q_clean = preprocess_for_tfidf(query)
        q_vec = self.vectorizer.transform([q_clean])
        scores = cosine_similarity(q_vec, self.doc_matrix).flatten()
        idx = np.argsort(scores)[::-1][:k]
        return [
            RankedResult(self.documents[i], float(scores[i]))
            for i in idx if scores[i] > 0
        ]