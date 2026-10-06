from __future__ import annotations

import hashlib

import pandas as pd

from etl_for_ml.types import RunLog


def _bucket(user_id: str) -> int:
    h = hashlib.md5(str(user_id).encode()).hexdigest()
    return int(h, 16) % 10


def split_by_user(
    df: pd.DataFrame,
    user_col: str = "user_id",
    log: RunLog | None = None,
) -> dict[str, pd.DataFrame]:
    """8/1/1 by hashed user_id. Never split rows independently."""
    n_in = len(df)
    work = df.copy()
    work["_bucket"] = work[user_col].map(_bucket)
    parts = {
        "train": work[work["_bucket"] < 8].drop(columns=["_bucket"]).reset_index(drop=True),
        "val": work[work["_bucket"] == 8].drop(columns=["_bucket"]).reset_index(drop=True),
        "test": work[work["_bucket"] == 9].drop(columns=["_bucket"]).reset_index(drop=True),
    }
    if log is not None:
        log.mark("split", n_in, n_in)
        log.counts["train"] = len(parts["train"])
        log.counts["val"] = len(parts["val"])
        log.counts["test"] = len(parts["test"])
    return parts


def user_overlap(train: pd.DataFrame, test: pd.DataFrame, user_col: str = "user_id") -> set[str]:
    return set(train[user_col]) & set(test[user_col])


def text_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    hash_col: str = "text_hash",
) -> pd.DataFrame:
    th = set(train[hash_col])
    mask = test[hash_col].isin(th)
    cols = [c for c in ["event_id", "user_id", "user_text", hash_col] if c in test.columns]
    return test.loc[mask, cols].reset_index(drop=True)
