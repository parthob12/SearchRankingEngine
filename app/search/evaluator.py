def precision_at_k(results, relevant, k):
    if k <= 0:
        return 0.0
    hits = sum(1 for r in results[:k] if r in set(relevant))
    return hits / k

def mean_reciprocal_rank(results, relevant):
    relevant_set = set(relevant)
    for idx, r in enumerate(results):
        if r in relevant_set:
            return 1.0 / (idx + 1)
    return 0.0