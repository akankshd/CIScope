import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import time

import pandas as pd

from ciscope.bm25_search import BM25Index
from ciscope.config import load_config, project_path
from ciscope.embed_search import EmbeddingIndex


def main():
    config = load_config()
    paths = config["paths"]
    retrieval = config["retrieval"]

    failures_path = project_path(paths["failures_csv"])
    if not failures_path.exists():
        sys.exit(f"{failures_path} not found. Build the dataset first (scripts/build_dataset.py).")

    df = pd.read_csv(failures_path, dtype=str).fillna("")
    ids = df["failure_id"].tolist()
    texts = df["norm_text"].tolist()
    print(f"Loaded {len(df)} failures")

    start = time.perf_counter()
    embed_index = EmbeddingIndex(retrieval["model_name"])
    embed_index.build(ids, texts,
                      cache_path=project_path(paths["embeddings"]),
                      ids_path=project_path(paths["embedding_ids"]))
    print(f"Embeddings ready {embed_index.vectors.shape} in {time.perf_counter() - start:.1f}s")

    start = time.perf_counter()
    bm25 = BM25Index(k1=retrieval["bm25_k1"], b=retrieval["bm25_b"])
    bm25.build(ids, texts)
    n_queries = min(100, len(df))
    for i in range(n_queries):
        bm25.search(texts[i], k=10, exclude_id=ids[i])
    print(f"BM25 build + {n_queries} queries in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
