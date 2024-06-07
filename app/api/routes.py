from fastapi import APIRouter, Query, HTTPException
from app.search.index import get_rankers

router = APIRouter()

@router.get("/health")
def health():
    return {"status": "ok"}

@router.get("/search")
def search(q: str = Query(min_length=1), k: int = 10, method: str = "tfidf"):
    rankers = get_rankers()
    if method not in rankers:
        raise HTTPException(status_code=400, detail="Unsupported method")
    results = rankers[method].search(q, k)
    return {
        "query": q,
        "method": method,
        "results": [
            {"doc_id": r.doc.doc_id, "title": r.doc.title, "score": round(r.score, 4)}
            for r in results
        ],
    }