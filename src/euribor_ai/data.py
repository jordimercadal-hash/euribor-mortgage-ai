"""Download, cache and align the raw data.

Raw files are saved untouched in data/raw/ so that the results can be reproduced offline.
`load_all(refresh=False)` uses the cache if it exists, and downloads otherwise.
"""
from __future__ import annotations

import json
import time
from datetime import date

import pandas as pd
import requests

from . import config as C


def _get(url: str, tries: int = 4) -> str:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:  # network hiccups: retry with backoff
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"Download failed: {url}") from last


def _cache_path(name: str):
    return C.RAW_DIR / f"{name}.csv"


def download_all(refresh: bool = False) -> None:
    """Download every raw series into data/raw (skips files already cached)."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {name: C.ECB_API.format(key=key) for name, key in C.ECB_SERIES.items()}
    jobs.update({f"yc_sr_{m}y": C.ECB_API.format(key=C.YC_KEY.format(m=m)) for m in C.YC_MATURITIES})
    jobs.update({name: C.FRED_API.format(key=key) for name, key in C.FRED_SERIES.items()})
    fetched = []
    for name, url in jobs.items():
        path = _cache_path(name)
        if path.exists() and not refresh:
            continue
        path.write_text(_get(url))
        fetched.append(name)
    if fetched:
        manifest = C.RAW_DIR / "MANIFEST.json"
        meta = json.loads(manifest.read_text()) if manifest.exists() else {}
        for name in fetched:
            meta[name] = {"url": jobs[name], "downloaded": date.today().isoformat()}
        manifest.write_text(json.dumps(meta, indent=2, sort_keys=True))


def _read_ecb(name: str) -> pd.Series:
    d = pd.read_csv(_cache_path(name))
    s = pd.Series(d["OBS_VALUE"].astype(float).values, index=pd.to_datetime(d["TIME_PERIOD"]))
    return s.sort_index().rename(name)


def _read_fred(name: str) -> pd.Series:
    d = pd.read_csv(_cache_path(name))
    s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(d.iloc[:, 0])
    return s.dropna().sort_index().rename(name)


def _to_month(s: pd.Series, how: str = "mean") -> pd.Series:
    """Put a series on a month-start PeriodIndex (monthly averages for daily data)."""
    p = s.index.to_period("M")
    g = s.groupby(p)
    return (g.mean() if how == "mean" else g.last()).rename(s.name)


def load_all(refresh: bool = False) -> dict[str, pd.Series]:
    """Return every input as a monthly series indexed by pandas Period('M')."""
    download_all(refresh=refresh)
    out = {}
    for name in C.ECB_SERIES:
        out[name] = _to_month(_read_ecb(name))
    for m in C.YC_MATURITIES:
        out[f"yc_sr_{m}y"] = _to_month(_read_ecb(f"yc_sr_{m}y"))
    for name in C.FRED_SERIES:
        out[name] = _to_month(_read_fred(name))
    return out

