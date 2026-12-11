import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MAX_CHARS = 1000
EXCEPTION_RE = re.compile(r"\b\w+(?:error|exception)\b", re.IGNORECASE)
E_SEGMENT_RE = re.compile(r"(?:^|\s)E\s+(.+?)(?=\sE\s|$)")


def text_for_embedding(text):
    if len(text) <= MAX_CHARS:
        return text
    e_lines = [m.strip() for m in E_SEGMENT_RE.findall(text)]
    if e_lines:
        exceptions = list(dict.fromkeys(EXCEPTION_RE.findall(text)))
        return " ".join(exceptions + e_lines)[:MAX_CHARS]
    return text[-MAX_CHARS:]


class EmbeddingIndex:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.ids = []
        self.vectors = None

    def encode(self, texts):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name, device="cpu")
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                 convert_to_numpy=True)

    def build(self, ids, texts, cache_path=None, ids_path=None):
        self.ids = list(ids)
        if cache_path and ids_path and Path(cache_path).exists() and Path(ids_path).exists():
            cached_ids = pd.read_csv(ids_path, dtype=str)["failure_id"].tolist()
            if cached_ids == [str(i) for i in self.ids]:
                self.vectors = np.load(cache_path)
                return
        self.vectors = self.encode([text_for_embedding(t) for t in texts])
        if cache_path and ids_path:
            np.save(cache_path, self.vectors)
            pd.DataFrame({"failure_id": self.ids}).to_csv(ids_path, index=False)

    def search(self, query, k=10, exclude_id=None):
        query_vec = self.encode([text_for_embedding(query)])[0]
        scores = self.vectors @ query_vec
        results = []
        for i in np.argsort(-scores, kind="stable"):
            if self.ids[i] == exclude_id:
                continue
            results.append((self.ids[i], float(scores[i])))
            if len(results) == k:
                break
        return results
