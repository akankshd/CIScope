import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from ciscope.config import load_config, project_path
from ciscope.embed_search import EmbeddingIndex

EMBED_THRESHOLD = 0.5
TFIDF_THRESHOLD = 0.7
KMEANS_K_VALUES = [5, 10, 15, 20, 30, 40]


def tfidf_features(texts):
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=5000)
    matrix = vectorizer.fit_transform(texts)
    return matrix.toarray(), vectorizer


def cluster_agglomerative(vectors, distance_threshold):
    vectors = np.array(vectors, dtype=float)
    zero_rows = ~vectors.any(axis=1)
    vectors[zero_rows, 0] = 1e-9
    model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                    distance_threshold=distance_threshold)
    return model.fit_predict(vectors)


def cluster_kmeans(vectors, k_values=KMEANS_K_VALUES):
    n = len(vectors)
    best_labels, best_k, best_score = None, None, -1.0
    for k in k_values:
        if k < 2 or k >= n:
            continue
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(vectors)
        score = silhouette_score(vectors, labels, metric="cosine",
                                 sample_size=min(2000, n), random_state=0)
        if score > best_score:
            best_labels, best_k, best_score = labels, k, score
    return best_labels, best_k


def cluster_all_variants(texts, embed_vectors):
    tfidf, _ = tfidf_features(texts)
    variants = {}
    chosen_k = {}
    for feature_name, vectors, threshold in [("embeddings", embed_vectors, EMBED_THRESHOLD),
                                             ("tfidf", tfidf, TFIDF_THRESHOLD)]:
        variants[f"{feature_name}_agglomerative"] = cluster_agglomerative(vectors, threshold)
        labels, best_k = cluster_kmeans(vectors)
        variants[f"{feature_name}_kmeans"] = labels
        chosen_k[feature_name] = best_k
    return variants, chosen_k


def first_line(text):
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()[:160]
    return ""


def summarize_clusters(df, labels, vectors, top_n=10, n_terms=5):
    tfidf, vectorizer = tfidf_features(df["norm_text"].tolist())
    terms = vectorizer.get_feature_names_out()
    labels = np.asarray(labels)
    cluster_ids, sizes = np.unique(labels, return_counts=True)
    largest = cluster_ids[np.argsort(-sizes, kind="stable")][:top_n]

    rows = []
    for cluster_id in largest:
        members = np.where(labels == cluster_id)[0]
        mean_tfidf = tfidf[members].mean(axis=0)
        top_terms = [terms[i] for i in np.argsort(-mean_tfidf)[:n_terms] if mean_tfidf[i] > 0]
        centroid = vectors[members].mean(axis=0)
        central = members[np.argmax(vectors[members] @ centroid)]
        repos = df.iloc[members]["repo"].value_counts()
        rows.append({
            "cluster_id": cluster_id,
            "size": len(members),
            "top_terms": ", ".join(top_terms),
            "central_failure_id": df.iloc[central]["failure_id"],
            "central_first_line": first_line(df.iloc[central]["raw_text"]),
            "repos": ", ".join(f"{repo} ({count})" for repo, count in repos.items()),
        })
    return pd.DataFrame(rows)


def predict_cluster(query_vector, vectors, labels):
    scores = np.asarray(vectors) @ np.asarray(query_vector)
    return labels[int(np.argmax(scores))]


def load_failures_and_embeddings(config):
    paths = config["paths"]
    df = pd.read_csv(project_path(paths["failures_csv"]), dtype=str).fillna("")
    index = EmbeddingIndex(config["retrieval"]["model_name"])
    index.build(df["failure_id"].tolist(), df["norm_text"].tolist(),
                cache_path=project_path(paths["embeddings"]),
                ids_path=project_path(paths["embedding_ids"]))
    return df, index


def main():
    config = load_config()
    df, index = load_failures_and_embeddings(config)
    variants, chosen_k = cluster_all_variants(df["norm_text"].tolist(), index.vectors)

    out = pd.DataFrame({"failure_id": df["failure_id"],
                        "cluster_id": variants["embeddings_agglomerative"]})
    for name, labels in variants.items():
        out[name] = labels

    out_dir = project_path(config["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "clustering_results.csv", index=False)

    summary = summarize_clusters(df, variants["embeddings_agglomerative"], index.vectors)
    summary.to_csv(out_dir / "clusters_summary.csv", index=False)

    for name, labels in variants.items():
        print(f"{name}: {len(set(labels))} clusters")
    print(f"k chosen by silhouette: {chosen_k}")


if __name__ == "__main__":
    main()
