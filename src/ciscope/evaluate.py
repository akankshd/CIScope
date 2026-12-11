import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ciscope.bm25_search import BM25Index
from ciscope.cluster import cluster_all_variants
from ciscope.config import load_config, project_path
from ciscope.embed_search import EmbeddingIndex
from ciscope.flakiness import flaky_ranking
from ciscope.hybrid_search import HybridIndex
from ciscope.load_datasets import load_idoft
from ciscope.metrics import adjusted_rand, ndcg_at_k, precision_at_k, purity, reciprocal_rank
from ciscope.normalize import normalize

TOP_K = 10
METRICS = ["p@5", "p@10", "mrr", "ndcg@10"]
METRIC_NAMES = {"p@5": "P@5", "p@10": "P@10", "mrr": "MRR", "ndcg@10": "nDCG@10"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def check_inputs(paths):
    missing = [p for p in paths if not p.exists()]
    for path in missing:
        print(f"Missing required file: {path}")
    if missing:
        sys.exit(1)


def markdown_table(df, float_format="{:.3f}"):
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value).replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider] + rows)


def build_queries(labeled, queries_df):
    members = labeled.groupby("root_cause_label")["failure_id"].apply(list).to_dict()

    run_of = dict(zip(labeled["failure_id"], labeled["run_id"]))
    loo, loo_same_run = [], []
    for _, row in labeled.iterrows():
        same_label = members[row["root_cause_label"]]
        if len(same_label) < 2:
            continue
        query = {
            "query_id": row["failure_id"],
            "label": row["root_cause_label"],
            "raw_text": row["raw_text"],
            "norm_text": row["norm_text"],
            "exclude": {row["failure_id"]},
            "relevant": [fid for fid in same_label if fid != row["failure_id"]],
        }
        loo_same_run.append(query)

        same_run = {fid for fid, run in run_of.items() if run == row["run_id"]}
        relevant = [fid for fid in query["relevant"] if fid not in same_run]
        if relevant:
            loo.append({**query, "exclude": same_run, "relevant": relevant})

    paraphrased = []
    for _, row in queries_df.iterrows():
        label = row["root_cause_label"]
        if label not in members:
            print(f"Skipping query {row['query_id']}: no labeled failures with label '{label}'")
            continue
        paraphrased.append({
            "query_id": row["query_id"],
            "label": label,
            "raw_text": row["query_text"],
            "norm_text": normalize(row["query_text"]),
            "exclude": set(),
            "relevant": members[label],
        })
    return {"loo": loo, "loo_same_run": loo_same_run, "paraphrased": paraphrased}


def run_queries(index, queries, text_field):
    per_query = []
    for q in queries:
        hits = index.search(q[text_field], k=TOP_K + len(q["exclude"]))
        ranked = [doc_id for doc_id, _ in hits if doc_id not in q["exclude"]][:TOP_K]
        per_query.append({
            "query_id": q["query_id"],
            "ranked": ranked,
            "p@5": precision_at_k(ranked, q["relevant"], 5),
            "p@10": precision_at_k(ranked, q["relevant"], 10),
            "mrr": reciprocal_rank(ranked, q["relevant"]),
            "ndcg@10": ndcg_at_k(ranked, q["relevant"], 10),
        })
    return per_query


def build_indexes(config, failures, corpus):
    retrieval = config["retrieval"]
    paths = config["paths"]
    ids = corpus["failure_id"].tolist()

    bm25_raw = BM25Index(k1=retrieval["bm25_k1"], b=retrieval["bm25_b"])
    bm25_raw.build(ids, corpus["raw_text"].tolist())
    bm25_norm = BM25Index(k1=retrieval["bm25_k1"], b=retrieval["bm25_b"])
    bm25_norm.build(ids, corpus["norm_text"].tolist())

    full_embed = EmbeddingIndex(retrieval["model_name"])
    full_embed.build(failures["failure_id"].tolist(), failures["norm_text"].tolist(),
                     cache_path=project_path(paths["embeddings"]),
                     ids_path=project_path(paths["embedding_ids"]))
    row_of = {fid: i for i, fid in enumerate(full_embed.ids)}
    embed = EmbeddingIndex(retrieval["model_name"])
    embed.model = full_embed.model
    embed.ids = ids
    embed.vectors = full_embed.vectors[[row_of[fid] for fid in ids]]

    depth = retrieval["fusion_depth"]
    methods = {
        "bm25_raw": (bm25_raw, "bm25", "raw_text"),
        "bm25": (bm25_norm, "bm25", "norm_text"),
        "embeddings": (embed, "embeddings", "norm_text"),
        "hybrid_rrf": (HybridIndex(bm25_norm, embed, method="rrf", depth=depth), "hybrid_rrf", "norm_text"),
    }
    for alpha in retrieval["alphas"]:
        methods[f"hybrid_weighted_{alpha}"] = (
            HybridIndex(bm25_norm, embed, method="weighted", alpha=alpha, depth=depth),
            f"hybrid_weighted (alpha={alpha})", "norm_text")
    return methods, full_embed


def retrieval_experiments(methods, query_sets, alphas):
    per_query = {}
    for key, (index, _, text_field) in methods.items():
        for set_name, queries in query_sets.items():
            if queries:
                per_query[(key, set_name)] = run_queries(index, queries, text_field)

    plan = [
        ("E1", ["bm25_raw", "bm25"], ["loo"]),
        ("E2", ["bm25", "embeddings", "hybrid_rrf"], ["loo", "loo_same_run"]),
        ("E3", [f"hybrid_weighted_{a}" for a in alphas], ["loo"]),
        ("E4", ["bm25", "embeddings", "hybrid_rrf"], ["loo", "paraphrased"]),
    ]
    rows = []
    for experiment, keys, sets in plan:
        for set_name in sets:
            for key in keys:
                results = per_query.get((key, set_name))
                if not results:
                    continue
                _, method_name, text_field = methods[key]
                row = {"experiment": experiment, "method": method_name, "text_field": text_field,
                       "query_set": set_name, "n_queries": len(results)}
                for metric in METRICS:
                    row[metric] = float(np.mean([r[metric] for r in results]))
                rows.append(row)
    return pd.DataFrame(rows), per_query


def clustering_experiment(failures, embed_vectors, label_of):
    variants, chosen_k = cluster_all_variants(failures["norm_text"].tolist(), embed_vectors)
    labeled_mask = failures["failure_id"].isin(label_of).to_numpy()
    true_labels = [label_of[fid] for fid in failures["failure_id"][labeled_mask]]
    rows = []
    for name, labels in variants.items():
        features, algorithm = name.split("_")
        labeled_clusters = np.asarray(labels)[labeled_mask]
        rows.append({
            "features": features,
            "algorithm": algorithm,
            "k_from_silhouette": chosen_k[features] if algorithm == "kmeans" else "",
            "n_clusters_all": len(set(labels)),
            "n_clusters_labeled": len(set(labeled_clusters)),
            "purity": purity(true_labels, labeled_clusters),
            "ari": adjusted_rand(true_labels, labeled_clusters),
        })
    return pd.DataFrame(rows)


def test_function(test_name):
    name = str(test_name).split("::")[-1]
    return name.split("[")[0].strip()


def flakiness_experiment(config):
    runs_path = project_path(config["paths"]["test_runs_csv"])
    if not runs_path.exists():
        return f"Not run: `{config['paths']['test_runs_csv']}` does not exist.", {}

    runs = pd.read_csv(runs_path, dtype=str)
    runs["run_attempt"] = runs["run_attempt"].astype(int)
    settings = config["flakiness"]
    ranking = flaky_ranking(runs, settings["min_runs"], settings["retry_weight"], settings["flip_weight"])
    ranking["repo_key"] = ranking["repo"].str.lower()
    numbers = {"ranked_tests": len(ranking)}
    top_score = ranking["flaky_score"].max() if len(ranking) else 0.0
    text = (f"{len(ranking)} tests have at least {settings['min_runs']} observed runs; the highest flaky "
            f"score is {top_score:.2f} (full ranking in `results/flaky_ranking.csv`).")

    try:
        idoft = load_idoft()
    except OSError as err:
        return text + f" IDoFT could not be loaded ({err}).", numbers

    known = set(zip(idoft["repo"], idoft["test_name"].map(test_function)))
    shared_repos = sorted(set(idoft["repo"]) & set(ranking["repo_key"]))
    in_shared = ranking[ranking["repo_key"].isin(shared_repos)].reset_index(drop=True)
    in_shared["in_idoft"] = [(r, test_function(t)) in known
                             for r, t in zip(in_shared["repo_key"], in_shared["test_name"])]
    numbers.update({"shared_repos": len(shared_repos), "idoft_tests_observed": int(in_shared["in_idoft"].sum())})
    if len(in_shared) >= 10 and numbers["idoft_tests_observed"] > 0:
        numbers["precision@10"] = float(in_shared["in_idoft"].head(10).mean())
        text += f" Precision@10 against IDoFT: {numbers['precision@10']:.2f}."
    else:
        text += (f" Repos shared with IDoFT: {len(shared_repos)}, so precision@10 against IDoFT "
                 "could not be computed.")
    return text, numbers


def bar_chart(groups, series, values, ylabel, title, path):
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values[i], width * 0.92,
               label=name, color=COLORS[i % len(COLORS)])
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(results, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    metric_labels = [METRIC_NAMES[m] for m in METRICS]

    e2 = results[(results["experiment"] == "E2") & (results["query_set"] == "loo")]
    if len(e2):
        bar_chart(metric_labels, e2["method"].tolist(), e2[METRICS].to_numpy(), "score",
                  "E2: retrieval on normalized text (leave-one-out)", fig_dir / "metrics_by_method.png")
        made.append(("Metric by method (E2)", "metrics_by_method.png"))

    e1 = results[results["experiment"] == "E1"]
    if len(e1):
        bar_chart(metric_labels, [f"BM25 on {f}" for f in e1["text_field"]], e1[METRICS].to_numpy(), "score",
                  "E1: BM25 on raw vs normalized text (leave-one-out)", fig_dir / "raw_vs_normalized.png")
        made.append(("Raw vs normalized text (E1)", "raw_vs_normalized.png"))

    e4 = results[results["experiment"] == "E4"]
    if e4["query_set"].nunique() == 2:
        pivot = e4.pivot(index="query_set", columns="method", values="mrr")
        methods = ["bm25", "embeddings", "hybrid_rrf"]
        bar_chart(methods, list(pivot.index), pivot[methods].to_numpy(), "MRR",
                  "E4: leave-one-out vs paraphrased queries", fig_dir / "loo_vs_paraphrased.png")
        made.append(("Leave-one-out vs paraphrased queries (E4)", "loo_vs_paraphrased.png"))
    return made


def error_analysis(per_query, corpus):
    bm25_runs = {r["query_id"]: r for r in per_query[("bm25", "loo")]}
    embed_runs = {r["query_id"]: r for r in per_query[("embeddings", "loo")]}
    label_of = dict(zip(corpus["failure_id"], corpus["root_cause_label"]))

    diffs = sorted(((run["mrr"] - embed_runs[qid]["mrr"], qid) for qid, run in bm25_runs.items()), reverse=True)
    lines = [f"Reciprocal rank per query: BM25 higher on "
             f"{sum(1 for d in diffs if d[0] > 0)}, embeddings higher on {sum(1 for d in diffs if d[0] < 0)}, "
             f"tied on {sum(1 for d in diffs if d[0] == 0)}.", ""]
    for diff, qid in [diffs[0], diffs[-1]]:
        if diff == 0:
            continue
        winner = "BM25" if diff > 0 else "Embeddings"
        lines.append(f"- Largest {winner} win: `{label_of[qid]}`, RR {bm25_runs[qid]['mrr']:.2f} vs "
                     f"{embed_runs[qid]['mrr']:.2f}.")
    return "\n".join(lines)


def results_table(results, experiment):
    table = results[results["experiment"] == experiment].drop(columns=["experiment"])
    return table.rename(columns=METRIC_NAMES)


def write_report(path, setup, label_counts, results, clustering, flaky_text, figures, errors, config):
    retrieval = config["retrieval"]
    lines = [
        "### Setup",
        "",
        f"- {setup['n_labeled']} labeled failures, {setup['n_labels']} root causes; {setup['n_loo']} leave-one-out "
        "queries, relevant = same root cause.",
        f"- Failures from the query's own run are hidden; `loo_same_run` ({setup['n_loo_same_run']} queries) keeps them.",
        f"- {setup['n_paraphrased']} paraphrased queries.",
        f"- Metrics: P@5, P@10, MRR, nDCG@10. BM25 k1={retrieval['bm25_k1']}, b={retrieval['bm25_b']}; "
        f"RRF k={retrieval['rrf_k']}.",
        "",
        "### E1: Raw vs normalized text (BM25)",
        "",
        markdown_table(results_table(results, "E1")),
        "",
        "### E2: BM25 vs embeddings vs hybrid",
        "",
        markdown_table(results_table(results, "E2")),
        "",
        "### E3: Weighted hybrid, alpha sweep",
        "",
        markdown_table(results_table(results, "E3")),
        "",
        "### E4: Leave-one-out vs paraphrased queries",
        "",
        markdown_table(results_table(results, "E4")) if (results["experiment"] == "E4").any()
        else "_No paraphrased queries matched a label._",
        "",
        "### E5: Clustering vs labels",
        "",
        markdown_table(clustering.rename(columns={"purity": "Purity", "ari": "ARI"})),
        "",
        "### E6: Flakiness vs IDoFT",
        "",
        flaky_text,
        "",
    ]
    for caption, filename in figures[:2]:
        lines.append(f"![{caption}](results/figures/{filename})")
        lines.append("")
    lines.extend(["### Error analysis", "", errors, ""])
    insert_into_readme(path, "\n".join(lines))


START_MARK = "<!-- evaluation:start -->"
END_MARK = "<!-- evaluation:end -->"


def insert_into_readme(path, block):
    text = path.read_text()
    if START_MARK not in text or END_MARK not in text:
        sys.exit(f"{path} has no {START_MARK} / {END_MARK} markers to write the results between")
    before = text[:text.index(START_MARK) + len(START_MARK)]
    after = text[text.index(END_MARK):]
    path.write_text(before + "\n" + block.rstrip() + "\n" + after)


def main():
    config = load_config()
    paths = config["paths"]
    failures_path = project_path(paths["failures_csv"])
    labels_path = project_path(paths["root_causes"])
    queries_path = project_path(paths["queries"])
    check_inputs([failures_path, labels_path, queries_path])

    failures = pd.read_csv(failures_path, dtype=str).fillna("")
    labels = pd.read_csv(labels_path, dtype=str).fillna("")[["failure_id", "root_cause_label"]]
    labels["root_cause_label"] = labels["root_cause_label"].str.strip()
    labels = labels[labels["root_cause_label"] != ""]
    queries_df = pd.read_csv(queries_path, dtype=str).fillna("")

    corpus = failures.merge(labels, on="failure_id")
    unknown = len(labels) - len(corpus)
    if unknown:
        print(f"Warning: {unknown} labeled failure ids are not in failures.csv and were ignored")
    if corpus.empty:
        sys.exit("No labeled failures match failures.csv")

    query_sets = build_queries(corpus, queries_df)
    print(f"Corpus: {len(corpus)} labeled failures, {len(query_sets['loo'])} LOO queries, "
          f"{len(query_sets['paraphrased'])} paraphrased queries")

    methods, full_embed = build_indexes(config, failures, corpus)
    results, per_query = retrieval_experiments(methods, query_sets, config["retrieval"]["alphas"])

    print("Running clustering (E5)")
    label_of = dict(zip(corpus["failure_id"], corpus["root_cause_label"]))
    row_of = {fid: i for i, fid in enumerate(full_embed.ids)}
    embed_vectors = full_embed.vectors[[row_of[fid] for fid in failures["failure_id"]]]
    clustering = clustering_experiment(failures, embed_vectors, label_of)

    print("Running flakiness validation (E6)")
    flaky_text, _ = flakiness_experiment(config)

    results_dir = project_path(paths["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "retrieval_results.csv", index=False)
    clustering.to_csv(results_dir / "clustering_eval.csv", index=False)
    figures = make_figures(results, results_dir / "figures")

    label_counts = corpus["root_cause_label"].value_counts().rename_axis("root_cause_label")
    label_counts = label_counts.reset_index(name="failures").sort_values(["failures", "root_cause_label"], ascending=[False, True])
    setup = {
        "n_failures": len(failures),
        "n_repos": failures["repo"].nunique(),
        "n_labeled": len(corpus),
        "n_labels": len(label_counts),
        "n_singleton": int((label_counts["failures"] == 1).sum()),
        "n_loo": len(query_sets["loo"]),
        "n_loo_same_run": len(query_sets["loo_same_run"]),
        "n_paraphrased": len(query_sets["paraphrased"]),
    }
    errors = error_analysis(per_query, corpus) if query_sets["loo"] else "_No LOO queries._"
    write_report(project_path("README.md"), setup, label_counts, results, clustering,
                 flaky_text, figures, errors, config)

    print(results.to_string(index=False))
    print(clustering.to_string(index=False))
    print("Wrote results/retrieval_results.csv, results/clustering_eval.csv, results/figures/ and the README's Evaluation section")


if __name__ == "__main__":
    main()
