from dataclasses import dataclass
from typing import List
from rank_bm25 import BM25Okapi
from app.search.preprocess import preprocess_text
from app.data.loader import Document

@dataclass
class RankedResult:
    doc: Document
    score: float

class BM25Ranker:
    def __init__(self, k1=1.5, b=0.75):
        self.documents = []
        self.bm25 = None
        self.k1 = k1
        self.b = b

    def fit(self, documents: List[Document]):
        self.documents = documents
        tokenized = [preprocess_text(d.title + " " + d.text) for d in documents]
        self.bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)

    def search(self, query: str, k: int = 10):
        scores = self.bm25.get_scores(preprocess_text(query))
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            RankedResult(self.documents[i], float(scores[i]))
            for i in idx if scores[i] > 0
        ]