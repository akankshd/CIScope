import pandas as pd

from ciscope.config import load_config, project_path


def retry_stats(test_df):
    groups_with_retries = 0
    flips = 0
    for _, group in test_df.groupby(["commit_sha", "job_name"]):
        if len(group) < 2:
            continue
        groups_with_retries += 1
        outcomes = set(group["outcome"])
        if "pass" in outcomes and "fail" in outcomes:
            flips += 1
    return groups_with_retries, flips


def flip_rate(test_df):
    ordered = test_df.sort_values(["timestamp", "run_attempt", "job_name"])
    outcomes = list(ordered["outcome"])
    if len(outcomes) < 2:
        return 0.0
    changes = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return changes / (len(outcomes) - 1)


def flaky_ranking(test_runs_df, min_runs=3, retry_weight=0.7, flip_weight=0.3):
    df = test_runs_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["job_name"] = df["job_name"].fillna("")

    rows = []
    for (repo, test_name), test_df in df.groupby(["repo", "test_name"]):
        runs = len(test_df)
        if runs < min_runs:
            continue
        with_retries, flips = retry_stats(test_df)
        retry_rate = flips / with_retries if with_retries else 0.0
        flips_between_runs = flip_rate(test_df)
        rows.append({
            "test_name": test_name,
            "repo": repo,
            "runs": runs,
            "commits_with_retries": with_retries,
            "retry_flips": flips,
            "retry_flip_rate": retry_rate,
            "flip_rate": flips_between_runs,
            "flaky_score": retry_weight * retry_rate + flip_weight * flips_between_runs,
        })

    columns = ["test_name", "repo", "runs", "commits_with_retries", "retry_flips",
               "retry_flip_rate", "flip_rate", "flaky_score"]
    ranking = pd.DataFrame(rows, columns=columns)
    ranking = ranking.sort_values(["flaky_score", "runs"], ascending=False)
    return ranking.reset_index(drop=True)


def main():
    config = load_config()
    runs = pd.read_csv(project_path(config["paths"]["test_runs_csv"]), dtype=str)
    runs["run_attempt"] = runs["run_attempt"].astype(int)
    settings = config["flakiness"]
    ranking = flaky_ranking(runs, settings["min_runs"], settings["retry_weight"], settings["flip_weight"])

    out_dir = project_path(config["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(out_dir / "flaky_ranking.csv", index=False)
    print(f"Ranked {len(ranking)} tests with >= {settings['min_runs']} runs")
    print(ranking.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
