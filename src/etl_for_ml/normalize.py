from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from etl_for_ml.types import RunLog, iso, parse_dt, repo_root

STATUS_MAP = {
    "success": "ok",
    "ok": "ok",
    "OK": "ok",
    "0": "ok",
    0: "ok",
    "fail": "fail",
    "failure": "fail",
    "FAIL": "fail",
    "1": "fail",
    1: "fail",
}


def load_migrations(path: Path | None = None) -> dict:
    p = path or (repo_root() / "configs" / "migrations.json")
    return json.loads(p.read_text())


def apply_status(value):
    if value in STATUS_MAP:
        return STATUS_MAP[value]
    if isinstance(value, str) and value.lower() in STATUS_MAP:
        return STATUS_MAP[value.lower()]
    return None


def normalize(
    df: pd.DataFrame,
    migrations: dict | None = None,
    allow_unmapped_outcome: bool = False,
    log: RunLog | None = None,
) -> pd.DataFrame:
    n_in = len(df)
    notes = (migrations or load_migrations()).get("notes", [])
    outcome_map = next((n for n in notes if n.get("from_field") == "outcome"), None)
    keep = []
    for row in df.to_dict(orient="records"):
        eid = row.get("event_id", "")
        status = row.get("status")
        outcome = row.get("outcome")
        if status is None or (isinstance(status, float) and pd.isna(status)):
            status = None
        if (
            status is None
            and outcome is not None
            and not (isinstance(outcome, float) and pd.isna(outcome))
        ):
            if outcome_map is None and not allow_unmapped_outcome:
                if log:
                    log.drop(eid, "normalize", "schema_drift_outcome_no_migration")
                continue
            mapping = (outcome_map or {}).get("map", {})
            raw = row["outcome"]
            status = mapping.get(raw, apply_status(raw))
            if status is None:
                if log:
                    log.drop(eid, "normalize", "unknown_outcome")
                continue
        mapped = apply_status(status)
        if mapped is None:
            if log:
                log.drop(eid, "normalize", "unknown_status")
            continue
        row["status"] = mapped
        row.pop("outcome", None)
        row["event_time"] = iso(parse_dt(row["event_time"]))
        if "inserted_at" in row:
            row["inserted_at"] = iso(parse_dt(row["inserted_at"]))
        value = row.get("user_text")
        text = value.strip() if isinstance(value, str) else ""
        row["user_text"] = text
        row["schema_version"] = row.get("schema_version") or "2026-03-01"
        keep.append(row)
    out = pd.DataFrame(keep)
    if log is not None:
        log.mark("normalize", n_in, len(out))
    return out
