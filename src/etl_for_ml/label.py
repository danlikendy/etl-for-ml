from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from etl_for_ml.types import RunLog, repo_root

CREATE = re.compile(r"\b(create|add|new|завед|созда)\w*", re.I)
QUERY = re.compile(r"\b(show|list|find|status|покажи|найди|статус)\w*", re.I)


def text_hash(text: str) -> str:
    norm = " ".join(str(text).lower().split())
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def rule_label(text: str) -> str | None:
    has_c = bool(CREATE.search(text))
    has_q = bool(QUERY.search(text))
    if has_c and has_q:
        return None
    if has_c:
        return "create"
    if has_q:
        return "query"
    return "other"


def load_golden(path: Path | None = None) -> dict[str, str]:
    p = path or (repo_root() / "data" / "golden" / "golden_set.jsonl")
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[text_hash(row["user_text"])] = row["intent"]
    return out


def attach_labels(
    df: pd.DataFrame,
    golden: dict[str, str] | None = None,
    log: RunLog | None = None,
) -> pd.DataFrame:
    n_in = len(df)
    gold = golden if golden is not None else load_golden()
    work = df.copy()
    hashes = work["user_text"].map(text_hash)
    work["text_hash"] = hashes
    labels = []
    sources = []
    for text, h in zip(work["user_text"], hashes):
        if h in gold:
            labels.append(gold[h])
            sources.append("golden")
            continue
        rule = rule_label(text)
        if rule:
            labels.append(rule)
            sources.append("rules")
        else:
            labels.append(None)
            sources.append("unlabeled")
    work["intent"] = labels
    work["label_source"] = sources
    work["label_version"] = "human_v1+rules_v1"
    unlabeled = work["intent"].isna()
    if log is not None:
        for eid in work.loc[unlabeled, "event_id"]:
            log.drop(eid, "label", "unlabeled")
        log.mark("label", n_in, int((~unlabeled).sum()))
    return work.loc[~unlabeled].reset_index(drop=True)
