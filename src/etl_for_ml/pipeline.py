from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from etl_for_ml.export import write_dataset
from etl_for_ml.extract import extract_incremental, load_events
from etl_for_ml.label import attach_labels
from etl_for_ml.normalize import load_migrations, normalize
from etl_for_ml.split import split_by_user, text_overlap, user_overlap
from etl_for_ml.types import RunLog, repo_root
from etl_for_ml.validate import dedup_and_filter, validate_frame


class GateError(RuntimeError):
    pass


@dataclass
class PipelineConfig:
    raw_path: Path
    out_dir: Path
    watermark: datetime
    lookback_days: int = 3
    until: datetime | None = None
    strict_text_overlap: bool = False
    apply_migrations: bool = True
    dataset_version: str = "intent-clf-v1"


def default_config() -> PipelineConfig:
    root = repo_root()
    until = datetime(2026, 4, 16, tzinfo=timezone.utc)
    return PipelineConfig(
        raw_path=root / "data" / "raw" / "events.jsonl",
        out_dir=root / "artifacts" / "datasets" / "intent-clf-v1",
        watermark=until - timedelta(days=1),
        lookback_days=14,
        until=until,
    )


def run_pipeline(cfg: PipelineConfig | None = None) -> Path:
    cfg = cfg or default_config()
    log = RunLog()
    raw = load_events(cfg.raw_path)
    extracted = extract_incremental(
        raw,
        watermark=cfg.watermark,
        lookback_days=cfg.lookback_days,
        until=cfg.until,
        time_col="event_time",
        log=log,
    )
    migrations = load_migrations() if cfg.apply_migrations else {"notes": []}
    normed = normalize(extracted, migrations=migrations, log=log)
    valid = validate_frame(normed, log=log)
    clean = dedup_and_filter(valid, log=log)
    labeled = attach_labels(clean, log=log)
    parts = split_by_user(labeled, log=log)

    overlap_users = user_overlap(parts["train"], parts["test"])
    if overlap_users:
        raise GateError(f"user_id leak train∩test={sorted(overlap_users)[:5]}")

    leaked = text_overlap(parts["train"], parts["test"])
    extra = {
        "dataset_version": cfg.dataset_version,
        "text_overlap_test_rows": int(len(leaked)),
        "watermark": cfg.watermark.isoformat(),
        "lookback_days": cfg.lookback_days,
        "time_column": "event_time",
        "gate": "pass" if not len(leaked) else "warn_text_overlap",
    }
    if cfg.strict_text_overlap and len(leaked):
        extra["gate"] = "fail_text_overlap"
        write_dataset(parts, cfg.out_dir, log, extra_meta=extra)
        sample = leaked["user_text"].head(3).tolist()
        raise GateError(
            "normalized text appears in both train and test "
            f"(n={len(leaked)}). Often one person, two user_id. sample={sample}"
        )

    return write_dataset(parts, cfg.out_dir, log, extra_meta=extra)
