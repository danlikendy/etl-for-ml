from __future__ import annotations

from pathlib import Path

import pandas as pd

from etl_for_ml.types import RunLog, repo_root


def load_internal_ids(path: Path | None = None) -> set[str]:
    p = path or (repo_root() / "configs" / "internal_user_ids.txt")
    return {line.strip() for line in p.read_text().splitlines() if line.strip() and not line.startswith("#")}


def validate_frame(df: pd.DataFrame, log: RunLog | None = None) -> pd.DataFrame:
    n_in = len(df)
    work = df.copy()
    required = ["event_id", "user_id", "session_id", "event_time", "user_text"]
    mask = pd.Series(True, index=work.index)
    for col in required:
        bad = work[col].isna() | (work[col].astype(str).str.strip() == "")
        if log is not None:
            for eid in work.loc[bad, "event_id"]:
                log.drop(eid, "validate", f"null_{col}")
        mask &= ~bad
    empty_text = work["user_text"].astype(str).str.strip().str.len() == 0
    mask &= ~empty_text
    out = work.loc[mask].reset_index(drop=True)
    if log is not None:
        log.mark("validate", n_in, len(out))
    return out


def dedup_and_filter(
    df: pd.DataFrame,
    internal_ids: set[str] | None = None,
    log: RunLog | None = None,
) -> pd.DataFrame:
    n_in = len(df)
    internal = internal_ids if internal_ids is not None else load_internal_ids()
    work = df.copy()
    if log is not None:
        dups = work[work.duplicated("event_id", keep="first")]
        for eid in dups["event_id"]:
            log.drop(eid, "dedup", "duplicate_event_id")
    work = work.drop_duplicates("event_id", keep="first")
    bots = work["user_id"].isin(internal) | work.get("is_bot", pd.Series(False, index=work.index)).fillna(False)
    if "is_bot" in work.columns:
        bots = work["user_id"].isin(internal) | work["is_bot"].fillna(False).astype(bool)
    else:
        bots = work["user_id"].isin(internal)
    if log is not None:
        for eid in work.loc[bots, "event_id"]:
            log.drop(eid, "filter", "internal_or_bot")
    out = work.loc[~bots].reset_index(drop=True)
    if log is not None:
        log.mark("filter", n_in, len(out))
    return out


def distribution_shift(current: pd.Series, previous: pd.Series, threshold: float = 0.25) -> dict[str, float]:
    cur = current.value_counts(normalize=True)
    prev = previous.value_counts(normalize=True)
    keys = set(cur.index) | set(prev.index)
    deltas = {str(k): float(cur.get(k, 0) - prev.get(k, 0)) for k in keys}
    return {k: v for k, v in deltas.items() if abs(v) >= threshold}
