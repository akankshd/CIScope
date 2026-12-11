import json
import os
import time

import requests

from ciscope.config import load_config, project_path

API = "https://api.github.com"
_session = None


def get_session():
    global _session
    if _session is None:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise SystemExit(
                "GITHUB_TOKEN is not set. Create a read-only token for public repos and run: "
                "export GITHUB_TOKEN=..."
            )
        _session = requests.Session()
        _session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
    return _session


def wait_for_rate_limit(response):
    remaining = response.headers.get("X-RateLimit-Remaining")
    reset = response.headers.get("X-RateLimit-Reset")
    if remaining is None or reset is None:
        return
    if int(remaining) < load_config()["fetch"]["min_rate_limit"]:
        wait = max(0, int(reset) - time.time()) + 5
        print(f"rate limit low ({remaining} left), sleeping {wait:.0f}s")
        time.sleep(wait)


def get(url, params=None, retries=3):
    for attempt in range(retries):
        try:
            response = get_session().get(url, params=params, timeout=60)
            break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1:
                raise
            print(f"request failed, retrying in {10 * (attempt + 1)}s: {url}")
            time.sleep(10 * (attempt + 1))
    wait_for_rate_limit(response.history[0] if response.history else response)
    return response


def repo_dir(repo):
    path = project_path(load_config()["paths"]["raw_dir"]) / repo.replace("/", "__")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_cache(path):
    with open(path) as f:
        return json.load(f)


def write_cache(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def list_runs(repo, status, max_pages, cache_name):
    cache = repo_dir(repo) / cache_name
    if cache.exists():
        return read_cache(cache)

    runs = []
    for page in range(1, max_pages + 1):
        response = get(f"{API}/repos/{repo}/actions/runs",
                       params={"status": status, "per_page": 100, "page": page})
        response.raise_for_status()
        batch = response.json()["workflow_runs"]
        if not batch:
            break
        runs.extend(batch)
    write_cache(cache, runs)
    return runs


def list_failed_runs(repo, max_runs):
    pages = (max_runs + 99) // 100
    return list_runs(repo, "failure", pages, f"runs_failure_{pages}.json")[:max_runs]


def list_retried_success_runs(repo, max_pages):
    runs = list_runs(repo, "success", max_pages, f"runs_success_{max_pages}.json")
    return [r for r in runs if r["run_attempt"] > 1]


def list_jobs(repo, run_id, attempt):
    cache = repo_dir(repo) / f"jobs_{run_id}_{attempt}.json"
    if cache.exists():
        return read_cache(cache)

    jobs = []
    page = 1
    while True:
        response = get(f"{API}/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs",
                       params={"per_page": 100, "page": page})
        response.raise_for_status()
        data = response.json()
        jobs.extend(data["jobs"])
        if len(jobs) >= data["total_count"] or not data["jobs"]:
            break
        page += 1
    write_cache(cache, jobs)
    return jobs


def download_job_log(repo, job_id):
    cache = repo_dir(repo) / f"{job_id}.log"
    if cache.exists():
        return cache.read_text(errors="replace")

    response = get(f"{API}/repos/{repo}/actions/jobs/{job_id}/logs")
    if response.status_code in (404, 410):
        return None
    response.raise_for_status()
    cache.write_bytes(response.content)
    return response.content.decode("utf-8", errors="replace")
