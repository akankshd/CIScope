import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import streamlit as st

from ciscope.bm25_search import BM25Index
from ciscope.cluster import predict_cluster
from ciscope.config import load_config, project_path
from ciscope.embed_search import EmbeddingIndex, text_for_embedding
from ciscope.hybrid_search import HybridIndex
from ciscope.normalize import normalize

config = load_config()
paths = config["paths"]
retrieval = config["retrieval"]

FAILURES_CSV = project_path(paths["failures_csv"])
EMBEDDINGS = project_path(paths["embeddings"])
EMBEDDING_IDS = project_path(paths["embedding_ids"])
CLUSTERS_CSV = project_path(paths["results_dir"]) / "clustering_results.csv"
FLAKY_CSV = project_path(paths["results_dir"]) / "flaky_ranking.csv"


@st.cache_resource
def load_indexes():
    failures = pd.read_csv(FAILURES_CSV, dtype=str).fillna("")
    ids = failures["failure_id"].tolist()
    texts = failures["norm_text"].tolist()

    bm25 = BM25Index(k1=retrieval["bm25_k1"], b=retrieval["bm25_b"])
    bm25.build(ids, texts)
    embed = EmbeddingIndex(model_name=retrieval["model_name"])
    embed.build(ids, texts, cache_path=EMBEDDINGS, ids_path=EMBEDDING_IDS)
    hybrid = HybridIndex(bm25, embed, method="rrf", depth=retrieval["fusion_depth"])

    indexes = {"BM25": bm25, "Embeddings": embed, "Hybrid": hybrid}
    return failures.set_index("failure_id"), indexes


@st.cache_data
def load_clusters():
    if not CLUSTERS_CSV.exists():
        return None
    return pd.read_csv(CLUSTERS_CSV, dtype={"failure_id": str})


@st.cache_data
def load_flaky():
    if not FLAKY_CSV.exists():
        return None
    return pd.read_csv(FLAKY_CSV)


def show_cluster(query_norm, failures, embed, clusters):
    st.sidebar.subheader("Predicted cluster")
    if clusters is None:
        st.sidebar.error("results/clustering_results.csv not found. Run `make cluster`.")
        return
    if not query_norm:
        st.sidebar.write("Paste an error message to see its cluster.")
        return

    cluster_of = dict(zip(clusters["failure_id"], clusters["cluster_id"]))
    keep = [i for i, fid in enumerate(embed.ids) if fid in cluster_of]
    vectors = embed.vectors[keep]
    labels = [cluster_of[embed.ids[i]] for i in keep]

    query_vector = embed.encode([text_for_embedding(query_norm)])[0]
    cluster_id = predict_cluster(query_vector, vectors, labels)

    members = clusters[clusters["cluster_id"] == cluster_id]["failure_id"]
    st.sidebar.write(f"Cluster **{cluster_id}** ({len(members)} failures)")
    names = [failures.loc[fid, "test_name"] for fid in members if fid in failures.index]
    names = [n for n in dict.fromkeys(names) if n]
    if names:
        st.sidebar.write("Example tests:")
        for name in names[:3]:
            st.sidebar.code(name, language=None)


def show_flaky(flaky):
    st.sidebar.subheader("Flakiest tests")
    if flaky is None:
        st.sidebar.error("results/flaky_ranking.csv not found. Run `make flaky`.")
        return
    cols = ["test_name", "repo", "runs", "flaky_score"]
    st.sidebar.dataframe(flaky[cols].head(15), hide_index=True)


def main():
    st.set_page_config(page_title="CIScope", layout="wide")
    st.title("CIScope")
    st.caption("Find past CI failures similar to the one you are looking at.")

    if not FAILURES_CSV.exists():
        st.error(f"{FAILURES_CSV} not found. Run `make data` first.")
        return
    if not EMBEDDINGS.exists() or not EMBEDDING_IDS.exists():
        st.error("Cached embeddings not found. Run `make index` first.")
        return

    with st.spinner("Loading search indexes (the first load can take half a minute)..."):
        failures, indexes = load_indexes()

    query = st.text_area("Paste a CI error message", height=200)
    method = st.selectbox("Retrieval method", ["BM25", "Embeddings", "Hybrid"])
    query_norm = normalize(query) if query.strip() else ""

    show_cluster(query_norm, failures, indexes["Embeddings"], load_clusters())
    show_flaky(load_flaky())

    if not query_norm:
        return

    st.write(f"Normalized query: `{query_norm[:300]}`")
    results = indexes[method].search(query_norm, k=10)
    for rank, (fid, score) in enumerate(results, start=1):
        row = failures.loc[fid]
        url = f"https://github.com/{row['repo']}/actions/runs/{row['run_id']}"
        test_name = row["test_name"] or "(unknown test)"
        st.markdown(f"**{rank}. {row['repo']}** · `{test_name}` · score {score:.4f} · [GitHub run]({url})")
        st.text(row["norm_text"][:500])
        with st.expander("Raw log snippet"):
            st.code(row["raw_text"], language=None)


main()
