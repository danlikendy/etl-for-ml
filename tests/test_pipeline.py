from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from etl_for_ml.extract import extract_incremental, load_events
from etl_for_ml.label import attach_labels
from etl_for_ml.normalize import normalize
from etl_for_ml.pipeline import GateError, PipelineConfig, run_pipeline
from etl_for_ml.split import split_by_user, text_overlap, user_overlap
from etl_for_ml.types import RunLog
from etl_for_ml.validate import dedup_and_filter, validate_frame

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "events.jsonl"
UNTIL = datetime(2026, 4, 16, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_events(RAW)


def test_event_time_keeps_stale_insertion_timestamps(raw):
    """inserted_at can be 40 days behind event_time. Watermark must follow event_time."""
    wm = UNTIL - timedelta(days=1)
    by_event = extract_incremental(raw, watermark=wm, lookback_days=2, until=UNTIL, time_col="event_time")
    by_insert = extract_incremental(raw, watermark=wm, lookback_days=2, until=UNTIL, time_col="inserted_at")
    kept_event = set(by_event["event_id"])
    kept_insert = set(by_insert["event_id"])
    assert len(by_event) > len(by_insert)
    # rows whose inserted_at is stale still appear when slicing event_time
    stale = raw[pd.to_datetime(raw["inserted_at"], utc=True) < (UNTIL - timedelta(days=30))]
    stale_in_window = stale[
        (pd.to_datetime(stale["event_time"], utc=True) >= wm - timedelta(days=2))
        & (pd.to_datetime(stale["event_time"], utc=True) < UNTIL)
    ]
    assert len(stale_in_window)
    assert set(stale_in_window["event_id"]) <= kept_event
    assert set(stale_in_window["event_id"]).isdisjoint(kept_insert)


def test_schema_without_migration_drops_outcome(raw):
    log = RunLog()
    drifted = raw[raw["outcome"].notna()] if "outcome" in raw.columns else raw.head(0)
    assert len(drifted)
    out = normalize(drifted, migrations={"notes": []}, log=log)
    assert len(out) == 0
    assert any(d.reason == "schema_drift_outcome_no_migration" for d in log.drops)


def test_schema_with_migration_keeps_outcome(raw):
    drifted = raw[raw["outcome"].notna()]
    out = normalize(drifted)
    assert len(out) == len(drifted)
    assert set(out["status"]) <= {"ok", "fail"}
    assert "outcome" not in out.columns


def test_dedup_and_internal(raw):
    log = RunLog()
    n = normalize(raw)
    v = validate_frame(n, log=log)
    clean = dedup_and_filter(v, log=log)
    assert clean["event_id"].is_unique
    assert not set(clean["user_id"]) & {"internal_qa_1", "loadtest_bot", "demo_account"}
    assert any(d.reason == "duplicate_event_id" for d in log.drops)


def test_user_split_has_no_user_leak(raw):
    labeled = attach_labels(dedup_and_filter(validate_frame(normalize(raw))))
    parts = split_by_user(labeled)
    assert not user_overlap(parts["train"], parts["test"])
    assert not user_overlap(parts["train"], parts["val"])


def test_row_shuffle_split_leaks_users(raw):
    labeled = attach_labels(dedup_and_filter(validate_frame(normalize(raw))))
    shuffled = labeled.sample(frac=1, random_state=0).reset_index(drop=True)
    cut = int(len(shuffled) * 0.8)
    train, test = shuffled.iloc[:cut], shuffled.iloc[cut:]
    assert user_overlap(train, test)


def test_text_overlap_finds_twin_accounts(raw):
    labeled = attach_labels(dedup_and_filter(validate_frame(normalize(raw))))
    parts = split_by_user(labeled)
    twins = labeled[labeled["user_id"].str.startswith("user_email_") | labeled["user_id"].str.startswith("user_phone_")]
    assert len(twins) == 2
    assert twins["text_hash"].nunique() == 1
    leaked = text_overlap(parts["train"], parts["test"])
    assert len(leaked)
    assert "box 9911" in leaked["user_text"].iloc[0]


def test_strict_gate_on_text_overlap(tmp_path):
    cfg = PipelineConfig(
        raw_path=RAW,
        out_dir=tmp_path / "ds",
        watermark=UNTIL - timedelta(days=1),
        lookback_days=14,
        until=UNTIL,
        strict_text_overlap=True,
    )
    with pytest.raises(GateError, match="Text overlap"):
        run_pipeline(cfg)


def test_pipeline_writes_metadata(tmp_path):
    cfg = PipelineConfig(
        raw_path=RAW,
        out_dir=tmp_path / "ds",
        watermark=UNTIL - timedelta(days=1),
        lookback_days=14,
        until=UNTIL,
        strict_text_overlap=False,
    )
    out = run_pipeline(cfg)
    assert (out / "train.parquet").exists()
    assert (out / "metadata.json").exists()
    assert (out / "drop_log.csv").exists()
    meta = __import__("json").loads((out / "metadata.json").read_text())
    assert meta["split_strategy"] == "by_user_id"
    assert meta["rows"]["train"] > 0
    assert meta["schema_version"] == "2026-03-01"
