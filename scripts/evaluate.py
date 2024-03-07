import json
from pathlib import Path
from app.search.index import get_rankers
from app.search.evaluator import precision_at_k, mean_reciprocal_rank

if __name__ == "__main__":
    queries = json.loads(Path("datasets/eval_queries.json").read_text())
    rankers = get_rankers()
    for method, ranker in rankers.items():
        print("\nMethod:", method)
        for item in queries:
            results = ranker.search(item["query"], 10)
            ids = [r.doc.doc_id for r in results]
            print(item["query"],
                  "P@5:", precision_at_k(ids, item["relevant"], 5),
                  "MRR:", mean_reciprocal_rank(ids, item["relevant"]))