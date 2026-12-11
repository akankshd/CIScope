import math
from collections import Counter

from sklearn.metrics import adjusted_rand_score


def precision_at_k(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / k


def reciprocal_rank(ranked_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def purity(true_labels, cluster_labels):
    clusters = {}
    for true, cluster in zip(true_labels, cluster_labels):
        clusters.setdefault(cluster, []).append(true)
    majority_total = sum(Counter(members).most_common(1)[0][1] for members in clusters.values())
    return majority_total / len(true_labels)


def adjusted_rand(true_labels, cluster_labels):
    return adjusted_rand_score(true_labels, cluster_labels)
