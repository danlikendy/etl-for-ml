from __future__ import annotations

import json
from pathlib import Path

from etl_for_ml.types import parse_dt, repo_root, RunLog
import pandas as pd


def load_events(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def extract_incremental(
    df: pd.DataFrame,
    watermark,
    lookback_days: int = 3,
    until=None,
    time_col: str = "event_time",
    log: RunLog | None = None,
) -> pd.DataFrame:
    """Slice by event_time. Never use inserted_at as the production watermark."""
    n_in = len(df)
    work = df.copy()
    work["_t"] = work[time_col].map(parse_dt)
    wm = parse_dt(watermark)
    end = parse_dt(until) if until is not None else wm
    since = wm - pd.Timedelta(days=lookback_days)
    out = work[(work["_t"] >= since) & (work["_t"] < end)].drop(columns=["_t"])
    if log is not None:
        dropped = work.loc[~work.index.isin(out.index)]
        for eid in dropped.get("event_id", pd.Series(dtype=str)):
            log.drop(eid, "extract", f"outside_window_{time_col}")
        log.mark("extract", n_in, len(out))
    return out.reset_index(drop=True)


def default_raw_path() -> Path:
    return repo_root() / "data" / "raw" / "events.jsonl"
