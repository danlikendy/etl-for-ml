import json
from pathlib import Path

import pandas as pd
import pytest

from etl_for_ml.cli import main
from etl_for_ml.pipeline import default_config, GateError, run_pipeline
from etl_for_ml.split import _bucket

ROOT = Path(__file__).resolve().parents[1]


def snapshot(tmp_path, records):
    cfg = default_config()
    cfg.raw_path = tmp_path / "events.jsonl"
    cfg.raw_path.write_text("\n".join(map(json.dumps, records)))
    cfg.out_dir = tmp_path / "data"
    return cfg


def event(**fields):
    return dict(
        {
            "event_id": "one",
            "user_id": "u",
            "session_id": "s",
            "status": "ok",
            "event_time": "2026-04-01T00:00:00Z",
            "inserted_at": "2026-04-02T00:00:00Z",
            "user_text": "hello",
            "true_intent": "hidden",
        },
        **fields,
    )


def test_both_upper_bounds_are_exclusive(tmp_path):
    end = "2026-04-16T00:00:00Z"
    cfg = snapshot(
        tmp_path,
        [
            event(),
            event(event_id="two", inserted_at=end),
            event(event_id="three", event_time=end),
        ],
    )
    out = run_pipeline(cfg)
    rows = pd.concat(pd.read_parquet(p) for p in out.glob("*.parquet"))
    assert rows.event_id.tolist() == ["one"]
    assert "true_intent" not in rows
    assert set(pd.read_csv(out / "drop_log.csv").stage) == {"extract", "availability"}


def test_earliest_retry_wins_in_either_order(tmp_path):
    items = [event(), event(inserted_at="2026-04-03T00:00:00Z")]
    for records in (items, items[::-1]):
        out = run_pipeline(snapshot(tmp_path, records))
        rows = pd.concat(pd.read_parquet(p) for p in out.glob("*.parquet"))
        assert rows.inserted_at.tolist() == ["2026-04-02T00:00:00Z"]


def test_conflicting_payload(tmp_path):
    with pytest.raises(GateError, match="Conflicting"):
        run_pipeline(snapshot(tmp_path, [event(), event(user_text="other")]))


def test_strict_validation_overlap_before_export(tmp_path):
    users = [next(str(i) for i in range(1000) if _bucket(str(i)) == k) for k in (8, 9)]
    cfg = snapshot(tmp_path, [event(event_id=u, user_id=u) for u in users])
    cfg.strict_text_overlap = True
    with pytest.raises(GateError, match="val_test"):
        run_pipeline(cfg)
    assert not cfg.out_dir.exists()


def test_rejected_run_preserves_previous_build(tmp_path, capsys):
    args = ["--out", str(tmp_path)]
    assert main(args) == 0
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert main(args + ["--strict-text-overlap"]) == 2
    assert "9911" not in capsys.readouterr().out
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("enabled", [True, False])
def test_published_counts(tmp_path, enabled):
    expected = json.loads((ROOT / "docs/data/funnel.json").read_text())
    if not enabled:
        expected = expected["without_migration"]
    cfg = default_config()
    cfg.out_dir = tmp_path
    cfg.apply_migrations = enabled
    run_pipeline(cfg)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["rows"] == {k: expected[k] for k in ("train", "val", "test")}
    assert meta["text_overlap_test_rows"] == expected["text_overlap_test_rows"]
    assert len(meta["input_sha256"]["raw"]) == 64
    assert (
        len(pd.read_csv(tmp_path / "drop_log.csv")) + sum(meta["rows"].values())
        == expected["raw"]
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_novel_text_mode(tmp_path, enabled):
    cfg = default_config()
    cfg.out_dir = tmp_path
    cfg.strict_text_overlap = True
    cfg.exclude_seen_text = True
    cfg.apply_migrations = enabled
    run_pipeline(cfg)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["gate"] == "pass"
    assert not any(meta["text_overlap_rows"].values())
    assert meta["counts"]["novelty_dropped"] == 1
    assert meta["rows"]["test"] == (42 if enabled else 36)
    assert (
        sum(meta["rows"].values()) + len(pd.read_csv(tmp_path / "drop_log.csv")) == 723
    )
