import re

import numpy as np
from rank_bm25 import BM25Okapi

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text):
    tokens = []
    for word in WORD_RE.findall(text):
        tokens.append(word.lower())
        parts = []
        for piece in word.split("_"):
            parts.extend(CAMEL_RE.findall(piece))
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return tokens


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.ids = []
        self.bm25 = None

    def build(self, ids, texts):
        self.ids = list(ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts], k1=self.k1, b=self.b)

    def search(self, query, k=10, exclude_id=None):
        scores = self.bm25.get_scores(tokenize(query))
        results = []
        for i in np.argsort(-scores, kind="stable"):
            if self.ids[i] == exclude_id:
                continue
            results.append((self.ids[i], float(scores[i])))
            if len(results) == k:
                break
        return results
