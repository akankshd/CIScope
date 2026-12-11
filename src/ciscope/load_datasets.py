
import pandas as pd
import requests

from ciscope.config import project_path

IDOFT_URL = "https://raw.githubusercontent.com/TestingResearchIllinois/idoft/main/py-data.csv"


def load_idoft():
    path = project_path("data/raw/idoft/py-data.csv")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(IDOFT_URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)

    df = pd.read_csv(path)
    test_col = [c for c in df.columns if c.startswith("Pytest Test Name")][0]
    df = df.rename(columns={
        test_col: "test_name",
        "SHA Detected": "sha",
        "Category": "category",
        "Status": "status",
    })
    url = df["Project URL"].str.strip().str.rstrip("/").str.removesuffix(".git")
    df["repo"] = url.str.split("/").str[-2:].str.join("/").str.lower()
    return df[["repo", "test_name", "sha", "category", "status"]]
