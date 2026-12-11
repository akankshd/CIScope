# CIScope

CS410 Text Information Systems, Fall 2026. Akanksh Divyananda (asd18), solo project.

CIScope searches past CI failures. Paste an error message from a failed GitHub Actions run and it returns similar past failures, the failure cluster it most likely belongs to, and the flakiest tests in the dataset.

CI logs are long and full of paths, timestamps, hex addresses and identifiers that change between runs, so developers keep re-investigating failures that have happened before. The question behind the project: **for this kind of text, does lexical retrieval (BM25), semantic retrieval (embeddings) or a hybrid work best, and does log normalization help?**

## Setup and running

Requires Python 3.10+.

```
make setup   # create .venv and install requirements
make data    # optional: re-download logs (needs a read-only GITHUB_TOKEN in your environment)
make index   # build the BM25 index and cache embeddings
make eval    # clustering, flakiness ranking and all experiments -> results/ and this README
make demo    # start the demo at http://localhost:8501
```

The dataset is committed, so `make data` is only needed for fresh logs. GitHub deletes Actions logs after 90 days, so a new download covers a different window. Settings (repos, model, k values) are in `config.yaml`.

## Data

431 failures from 5 Python repos that run pytest, collected from the GitHub Actions REST API on 2026-12-10 (runs from 2026-09-13 to 2026-12-10). Logs are cached in `data/raw/` (gitignored).

| Repository | Failures | Runs | With test name |
|---|---|---|---|
| encode/httpx | 42 | 27 | 19 |
| fastapi/fastapi | 170 | 55 | 82 |
| pallets/flask | 6 | 6 | 0 |
| psf/requests | 11 | 11 | 5 |
| pydantic/pydantic | 202 | 37 | 30 |

- **Collection:** last 100 failed runs per repo, plus retried runs. Flask and requests are small because old logs expire.
- **Extraction:** pytest tracebacks and test names; non-test jobs use the last 40 log lines. Max 10 blocks per job.
- **Outcomes:** pass/fail per test per attempt in `test_runs.csv`; a pass is inferred from a successful retry.
- **Duplicates:** 187 failures repeat another, mostly one job on several Python versions.

## Methods

**Normalization** replaces run-specific tokens, in this order, while keeping exception names, function names, file basenames and assertion text:

| Rule | Example | Becomes |
|---|---|---|
| Timestamps | `2026-11-03T14:02:11Z` | `<TIME>` |
| Hex addresses, hashes | `0x7f3a2c` | `<HEX>` |
| UUIDs | `3f2a9c1e-7b4d-...` | `<UUID>` |
| Absolute paths | `/tmp/pytest-3/test_x0/a.py` | `<PATH>/a.py` |
| Line numbers | `line 142`, `:142:` | `line <N>`, `:<N>:` |
| Durations | `in 3.21s` | `<DUR>` |
| IPs and ports | `127.0.0.1:54321` | `<IP>:<PORT>` |
| Numbers with 4+ digits | `build 48213` | `<NUM>` |

**Tokenization** lowercases, splits on non-alphanumerics and also splits CamelCase and snake_case while keeping the whole token, so `ConnectionRefusedError` matches "connection refused".

**BM25** is `rank_bm25.BM25Okapi` (k1 = 1.5, b = 0.75). **Embeddings** are `all-MiniLM-L6-v2` on CPU; long blocks are cut to the exception names and pytest `E` lines, or to their last 1,000 characters, because the model reads about 256 word pieces. **Hybrid** fuses the top 50 of each by reciprocal rank fusion, `score(d) = sum 1 / (60 + rank_i(d))`, with a weighted-sum variant (`alpha * bm25 + (1 - alpha) * embedding` on min-max scores).

**Clustering** uses agglomerative clustering on embeddings (cosine, average linkage), compared with k-means and TF-IDF features. **Flaky score** = 0.7 x retry flip rate + 0.3 x build-to-build flip rate, for tests with at least 3 runs.

## Evaluation

<!-- evaluation:start -->
### Setup

- 120 labeled failures, 26 root causes; 88 leave-one-out queries, relevant = same root cause.
- Failures from the query's own run are hidden; `loo_same_run` (112 queries) keeps them.
- 20 paraphrased queries.
- Metrics: P@5, P@10, MRR, nDCG@10. BM25 k1=1.5, b=0.75; RRF k=60.

### E1: Raw vs normalized text (BM25)

| method | text_field | query_set | n_queries | P@5 | P@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| bm25 | raw_text | loo | 88 | 0.725 | 0.545 | 0.926 | 0.806 |
| bm25 | norm_text | loo | 88 | 0.725 | 0.555 | 0.927 | 0.815 |

### E2: BM25 vs embeddings vs hybrid

| method | text_field | query_set | n_queries | P@5 | P@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| bm25 | norm_text | loo | 88 | 0.725 | 0.555 | 0.927 | 0.815 |
| embeddings | norm_text | loo | 88 | 0.655 | 0.459 | 0.872 | 0.713 |
| hybrid_rrf | norm_text | loo | 88 | 0.664 | 0.493 | 0.909 | 0.755 |
| bm25 | norm_text | loo_same_run | 112 | 0.750 | 0.554 | 0.943 | 0.854 |
| embeddings | norm_text | loo_same_run | 112 | 0.693 | 0.473 | 0.917 | 0.768 |
| hybrid_rrf | norm_text | loo_same_run | 112 | 0.704 | 0.500 | 0.937 | 0.805 |

### E3: Weighted hybrid, alpha sweep

| method | text_field | query_set | n_queries | P@5 | P@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| hybrid_weighted (alpha=0.3) | norm_text | loo | 88 | 0.648 | 0.494 | 0.874 | 0.739 |
| hybrid_weighted (alpha=0.5) | norm_text | loo | 88 | 0.652 | 0.509 | 0.913 | 0.764 |
| hybrid_weighted (alpha=0.7) | norm_text | loo | 88 | 0.700 | 0.544 | 0.917 | 0.804 |

### E4: Leave-one-out vs paraphrased queries

| method | text_field | query_set | n_queries | P@5 | P@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| bm25 | norm_text | loo | 88 | 0.725 | 0.555 | 0.927 | 0.815 |
| embeddings | norm_text | loo | 88 | 0.655 | 0.459 | 0.872 | 0.713 |
| hybrid_rrf | norm_text | loo | 88 | 0.664 | 0.493 | 0.909 | 0.755 |
| bm25 | norm_text | paraphrased | 20 | 0.690 | 0.560 | 0.854 | 0.782 |
| embeddings | norm_text | paraphrased | 20 | 0.610 | 0.500 | 0.742 | 0.687 |
| hybrid_rrf | norm_text | paraphrased | 20 | 0.710 | 0.520 | 0.852 | 0.746 |

### E5: Clustering vs labels

| features | algorithm | k_from_silhouette | n_clusters_all | n_clusters_labeled | Purity | ARI |
|---|---|---|---|---|---|---|
| embeddings | agglomerative |  | 33 | 28 | 0.817 | 0.530 |
| embeddings | kmeans | 40 | 40 | 37 | 0.892 | 0.456 |
| tfidf | agglomerative |  | 49 | 41 | 0.942 | 0.605 |
| tfidf | kmeans | 40 | 40 | 38 | 0.908 | 0.507 |

### E6: Flakiness vs IDoFT

17 tests have at least 3 observed runs; the highest flaky score is 0.00 (full ranking in `results/flaky_ranking.csv`). Repos shared with IDoFT: 0, so precision@10 against IDoFT could not be computed.

![Metric by method (E2)](results/figures/metrics_by_method.png)

![Raw vs normalized text (E1)](results/figures/raw_vs_normalized.png)

### Error analysis

Reciprocal rank per query: BM25 higher on 8, embeddings higher on 3, tied on 77.

- Largest BM25 win: `type-check-error`, RR 1.00 vs 0.00.
- Largest Embeddings win: `lint-formatting`, RR 0.50 vs 1.00.
<!-- evaluation:end -->

## Discussion

- **BM25 wins:** failures with the same cause share exact identifiers (exception names, error codes).
- **Normalization barely helps:** nDCG@10 0.806 to 0.815.
- **Embeddings help on plain-English queries:** the gap shrinks and hybrid gets the best P@5.
- **What gets embedded matters:** error lines instead of setup noise added 0.07 MRR.
- **Hybrids should lean on BM25:** alpha = 0.7 nearly matches BM25 alone.
- **Clustering agrees:** TF-IDF beats embeddings on ARI.
- **Flakiness found nothing:** 7 retried runs and almost no pass outcomes, so every score is 0.

## Limitations and future work

- Small labeled set (120 failures) with one annotator.
- Python and pytest only.
- Logs expire after 90 days, so the dataset is a snapshot.
- Future: more repos and frameworks, JUnit XML for flakiness, a PR bot.

## Project layout

```
app/streamlit_app.py        demo
config.yaml                 repos, paths, model and evaluation settings
data/processed/             failures.csv, test_runs.csv, embedding ids
data/labels/                root_causes.csv, queries.csv
results/                    retrieval, clustering and flakiness outputs, figures
scripts/build_dataset.py    fetch + extract + normalize
scripts/build_index.py      BM25 + embedding cache
src/ciscope/                fetch_github, extract, normalize, bm25_search, embed_search,
                            hybrid_search, cluster, flakiness, metrics, evaluate
```
