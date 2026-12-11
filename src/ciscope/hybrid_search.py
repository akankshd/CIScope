def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def min_max(results):
    if not results:
        return {}
    values = [score for _, score in results]
    lo, hi = min(values), max(values)
    if hi == lo:
        return {doc_id: 1.0 for doc_id, _ in results}
    return {doc_id: (score - lo) / (hi - lo) for doc_id, score in results}


def weighted_fusion(bm25_results, embed_results, alpha):
    bm25_norm = min_max(bm25_results)
    embed_norm = min_max(embed_results)
    scores = {}
    for doc_id in list(bm25_norm) + list(embed_norm):
        scores[doc_id] = alpha * bm25_norm.get(doc_id, 0.0) + (1 - alpha) * embed_norm.get(doc_id, 0.0)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridIndex:
    def __init__(self, bm25_index, embed_index, method="rrf", alpha=0.5, depth=50):
        self.bm25_index = bm25_index
        self.embed_index = embed_index
        self.method = method
        self.alpha = alpha
        self.depth = depth

    def search(self, query, k=10, exclude_id=None):
        bm25_results = self.bm25_index.search(query, k=self.depth, exclude_id=exclude_id)
        embed_results = self.embed_index.search(query, k=self.depth, exclude_id=exclude_id)
        if self.method == "rrf":
            fused = reciprocal_rank_fusion([bm25_results, embed_results])
        else:
            fused = weighted_fusion(bm25_results, embed_results, self.alpha)
        return fused[:k]
