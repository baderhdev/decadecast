"""Download, verify, and load Robert Shiller's monthly US market data.

The file is the tidy CSV of Shiller's "Irrational Exuberance" workbook kept by
the datahub.io core datasets (github.com/datasets/s-and-p-500). It has the S&P
Composite level, dividends, earnings, the consumer price index, and a long-term
government bond yield for every month since January 1871. Each value is a
monthly average of daily figures, except the newest month, which Shiller marks
as provisional (a single day's close). The download is pinned to a commit and
checked against a SHA-256, so the inputs cannot change underneath the results.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data/raw")
FILE_NAME = "shiller_monthly.csv"

REPO_COMMIT = "e047b638c47206bc4edddc1c52be1c94d6e6baf1"
URL = f"https://raw.githubusercontent.com/datasets/s-and-p-500/{REPO_COMMIT}/data/data.csv"
SHA256 = "fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d"

# December 2026 is provisional in this file (one day's close), so the study
# stops at the last month whose figures are monthly averages.
FIRST_MONTH = "1871-01"
LAST_MONTH = "2026-11"

COLUMNS = {
    "SP500": "price",
    "Dividend": "dividend",
    "Earnings": "earnings",
    "Consumer Price Index": "cpi",
    "Long Interest Rate": "long_yield",
}


def fetch(url: str, sha256: str, path: Path) -> Path:
    """Download `url` to `path` once and check it against a pinned SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != sha256:
            raise ValueError(f"{url} has SHA-256 {digest}, expected {sha256}")
        path.write_bytes(payload)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path} does not match the pinned SHA-256; delete it and rerun")
    return path


def download(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Fetch the pinned Shiller file once and check its hash. Returns its path."""
    return fetch(URL, SHA256, data_dir / FILE_NAME)


def read_shiller(path: Path) -> pd.DataFrame:
    """Parse the CSV into a monthly frame indexed by period, with short column names.

    The yield is converted from percent to a decimal. Dividends and earnings are
    published with a lag, so the newest months are blank; they stay blank here
    and each consumer decides how to handle them.
    """
    raw = pd.read_csv(path, parse_dates=["Date"])
    frame = raw[["Date", *COLUMNS]].rename(columns=COLUMNS)
    frame.index = pd.PeriodIndex(frame.pop("Date"), freq="M", name="month")
    frame["long_yield"] = frame["long_yield"] / 100.0
    return frame.loc[FIRST_MONTH:LAST_MONTH]


def validate(frame: pd.DataFrame) -> None:
    """Raise if the data breaks an assumption the rest of the code relies on."""
    index = frame.index
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("months must be unique and increasing")
    expected = pd.period_range(index[0], index[-1], freq="M")
    if len(expected) != len(index):
        raise ValueError("months must be consecutive")
    for column in ("price", "cpi", "long_yield"):
        values = frame[column].to_numpy()
        if np.isnan(values).any() or (values <= 0).any():
            raise ValueError(f"{column} must be present and positive in every month")
    # Only the trailing months may lack dividends or earnings (publication lag).
    for column in ("dividend", "earnings"):
        missing = frame[column].isna().to_numpy()
        if missing.any():
            first_gap = int(np.argmax(missing))
            if not missing[first_gap:].all():
                raise ValueError(f"{column} has a gap before the publication lag")


def load(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Download if needed, parse, validate, and return the monthly frame."""
    frame = read_shiller(download(data_dir))
    validate(frame)
    return frame
