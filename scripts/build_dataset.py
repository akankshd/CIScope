import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
from collections import defaultdict

import pandas as pd

from ciscope.config import load_config, project_path
from ciscope.extract import extract_failures, extract_test_outcomes
from ciscope.fetch_github import download_job_log, list_failed_runs, list_jobs, list_retried_success_runs
from ciscope.normalize import normalize

FAILURE_COLUMNS = ["failure_id", "repo", "run_id", "run_attempt", "job_id", "job_name", "commit_sha",
                   "test_name", "raw_text", "norm_text", "timestamp"]
TEST_RUN_COLUMNS = ["repo", "test_name", "commit_sha", "run_id", "run_attempt", "job_name", "timestamp", "outcome"]


def process_run(repo, run, max_jobs, max_failures, failures, test_runs, verbose_passes):
    seen_job_ids = set()
    failed_tests = defaultdict(set)
    successful_jobs = []

    for attempt in range(1, run["run_attempt"] + 1):
        jobs = [j for j in list_jobs(repo, run["id"], attempt) if j["id"] not in seen_job_ids]
        seen_job_ids.update(j["id"] for j in jobs)
        successful_jobs += [(attempt, j) for j in jobs if j["conclusion"] == "success"]

        for job in [j for j in jobs if j["conclusion"] == "failure"][:max_jobs]:
            log = download_job_log(repo, job["id"])
            if log is None:
                continue
            base = {"repo": repo, "commit_sha": run["head_sha"], "run_id": run["id"],
                    "run_attempt": attempt, "job_name": job["name"]}

            found = extract_failures(log)
            for failure in found[:max_failures]:
                failures.append({**base, "job_id": job["id"], "test_name": failure["test_name"],
                                 "raw_text": failure["raw_text"], "timestamp": run["run_started_at"]})

            outcomes = extract_test_outcomes(log)
            failed = {t for t, outcome in outcomes if outcome == "fail"}
            failed |= {f["test_name"] for f in found if f["test_name"]}
            for test in sorted(failed):
                test_runs.append({**base, "test_name": test, "timestamp": job["started_at"], "outcome": "fail"})
                failed_tests[job["name"]].add((test, attempt))
            for test, outcome in outcomes:
                if outcome == "pass":
                    verbose_passes.append({**base, "test_name": test, "timestamp": job["started_at"],
                                           "outcome": "pass"})

    for attempt, job in successful_jobs:
        tests = {t for t, a in failed_tests.get(job["name"], set()) if a != attempt}
        for test in sorted(tests):
            test_runs.append({"repo": repo, "test_name": test, "commit_sha": run["head_sha"],
                              "run_id": run["id"], "run_attempt": attempt, "job_name": job["name"],
                              "timestamp": job["started_at"], "outcome": "pass"})


def count_flaky_pairs(test_runs):
    if test_runs.empty:
        return 0
    pairs = 0
    for _, group in test_runs.groupby(["repo", "commit_sha", "job_name", "test_name"]):
        fails = group[group["outcome"] == "fail"]["timestamp"]
        passes = group[group["outcome"] == "pass"]["timestamp"]
        if len(fails) and len(passes) and fails.min() < passes.max():
            pairs += 1
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-runs", type=int, help="max failed runs per repo (for quick tests)")
    args = parser.parse_args()

    config = load_config()
    max_runs = args.limit_runs or config["fetch"]["max_runs_per_repo"]
    max_jobs = config["fetch"]["max_jobs_per_run"]
    max_failures = config["fetch"]["max_failures_per_job"]

    failures, test_runs, verbose_passes = [], [], []
    retried_runs = 0
    for repo in config["repos"]:
        runs = list_failed_runs(repo, max_runs)
        retried = list_retried_success_runs(repo, config["fetch"]["success_pages"])
        print(f"{repo}: {len(runs)} failed runs, {len(retried)} runs that passed on retry")
        for run in runs + retried:
            if run["run_attempt"] > 1:
                retried_runs += 1
            process_run(repo, run, max_jobs, max_failures, failures, test_runs, verbose_passes)

    failures = pd.DataFrame(failures, columns=FAILURE_COLUMNS[1:]).reset_index(drop=True)
    failures.insert(0, "failure_id", [f"f_{i + 1:06d}" for i in range(len(failures))])
    failures["norm_text"] = failures["raw_text"].map(normalize)
    failures = failures[FAILURE_COLUMNS]

    test_runs = pd.DataFrame(test_runs, columns=TEST_RUN_COLUMNS)
    failed_keys = set(zip(test_runs["repo"], test_runs["test_name"]))
    passes = [p for p in verbose_passes if (p["repo"], p["test_name"]) in failed_keys]
    test_runs = pd.concat([test_runs, pd.DataFrame(passes, columns=TEST_RUN_COLUMNS)], ignore_index=True)
    test_runs = test_runs.drop_duplicates()

    failures_path = project_path(config["paths"]["failures_csv"])
    test_runs_path = project_path(config["paths"]["test_runs_csv"])
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures.to_csv(failures_path, index=False)
    test_runs.to_csv(test_runs_path, index=False)

    named = failures[failures["test_name"] != ""]
    print()
    print(f"repos:        {failures['repo'].nunique()}")
    print(f"failures:     {len(failures)}")
    print(f"unique tests: {named.groupby(['repo', 'test_name']).ngroups}")
    print(f"retried runs: {retried_runs}")
    print(f"flaky pairs:  {count_flaky_pairs(test_runs)}")
    print(f"wrote {failures_path} and {test_runs_path}")


if __name__ == "__main__":
    main()
