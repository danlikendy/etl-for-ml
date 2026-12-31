from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from itertools import combinations
from hashlib import sha256

from etl_for_ml.export import write_dataset
from etl_for_ml.extract import extract_incremental, load_events
from etl_for_ml.label import attach_labels
from etl_for_ml.normalize import load_migrations, normalize
from etl_for_ml.split import split_by_user, text_overlap, user_overlap
from etl_for_ml.types import RunLog, repo_root, parse_dt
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
    dataset_version: str = "intent-clf-v2"
    exclude_seen_text: bool = False


def default_config() -> PipelineConfig:
    root = repo_root()
    until = datetime(2026, 4, 16, tzinfo=timezone.utc)
    return PipelineConfig(
        raw_path=root / "data" / "raw" / "events.jsonl",
        out_dir=root / "artifacts" / "datasets" / "intent-clf-v2",
        watermark=until - timedelta(days=1),
        lookback_days=14,
        until=until,
    )


def run_pipeline(cfg: PipelineConfig | None = None) -> Path:
    cfg = cfg or default_config()
    log = RunLog()
    end = parse_dt(cfg.until if cfg.until is not None else cfg.watermark)
    watermark = parse_dt(cfg.watermark)
    if cfg.lookback_days < 0 or end < watermark:
        raise GateError("Invalid lookback or end before watermark")
    raw = load_events(cfg.raw_path)
    if raw.empty:
        raise GateError("Empty source")
    extracted = extract_incremental(
        raw,
        watermark=cfg.watermark,
        lookback_days=cfg.lookback_days,
        until=cfg.until,
        time_col="event_time",
        log=log,
    )
    if extracted.empty:
        raise GateError("Empty event window")
    if "inserted_at" not in extracted or extracted.inserted_at.isna().any():
        raise GateError("Missing insertion timestamp")
    available = extracted.inserted_at.map(parse_dt) < end
    for eid in extracted.loc[~available, "event_id"]:
        log.drop(eid, "availability", "not_yet_inserted")
    log.mark("availability", len(extracted), int(available.sum()))
    extracted = extracted.loc[available]
    migrations = load_migrations() if cfg.apply_migrations else {"notes": []}
    normed = normalize(extracted, migrations=migrations, log=log)
    if normed.empty:
        raise GateError("No available normalized events")
    valid = validate_frame(normed, log=log)
    # Retries may differ in arrival time only. Never resolve a payload conflict by row order.
    payload = valid.drop(columns="inserted_at").drop_duplicates()
    if payload.event_id.duplicated().any():
        raise GateError("Conflicting payloads for one event_id")
    valid = valid.sort_values(["event_id", "inserted_at"])
    clean = dedup_and_filter(valid, log=log)
    labeled = attach_labels(clean, log=log)
    if labeled.empty:
        raise GateError("No labeled events")
    columns = [
        "event_id",
        "user_id",
        "event_time",
        "inserted_at",
        "user_text",
        "text_hash",
        "intent",
        "label_source",
        "label_version",
    ]
    parts = split_by_user(labeled[columns], log=log)

    if cfg.exclude_seen_text:
        seen = set()
        for name in ("train", "val", "test"):
            frame = parts[name]
            repeated = frame.text_hash.isin(seen)
            for eid in frame.loc[repeated, "event_id"]:
                log.drop(eid, "novelty", f"seen_before_{name}")
            parts[name] = frame.loc[~repeated].reset_index(drop=True)
            if not frame.empty and parts[name].empty:
                raise GateError(f"Text exclusion emptied {name}")
            log.counts[name] = len(parts[name])
            seen.update(frame.text_hash)
        log.mark("novelty", len(labeled), sum(map(len, parts.values())))

    overlaps = {}
    for left, right in combinations(parts, 2):
        if user_overlap(parts[left], parts[right]):
            raise GateError(f"Shared users in {left} and {right}")
        overlaps[f"{left}_{right}"] = len(text_overlap(parts[left], parts[right]))
    if cfg.strict_text_overlap and any(overlaps.values()):
        raise GateError(
            f"Text overlap across partitions (distinct user IDs): {overlaps}"
        )

    sources = {"raw": cfg.raw_path}
    for path in [
        "configs/schema.json",
        "configs/internal_user_ids.txt",
        "data/golden/golden_set.jsonl",
    ]:
        sources[path] = repo_root() / path
    if cfg.apply_migrations:
        sources["configs/migrations.json"] = repo_root() / "configs/migrations.json"
    extra = {
        "dataset_version": cfg.dataset_version,
        "text_overlap_test_rows": overlaps["train_test"],
        "text_overlap_rows": overlaps,
        "watermark": watermark.isoformat(),
        "until_exclusive": end.isoformat(),
        "lookback_days": cfg.lookback_days,
        "time_column": "event_time",
        "availability_column": "inserted_at",
        "apply_migrations": cfg.apply_migrations,
        "strict_text_overlap": cfg.strict_text_overlap,
        "exclude_seen_text": cfg.exclude_seen_text,
        "input_sha256": {
            k: sha256(v.read_bytes()).hexdigest() for k, v in sources.items()
        },
        "gate": "warn_text_overlap" if any(overlaps.values()) else "pass",
    }
    return write_dataset(parts, cfg.out_dir, log, extra_meta=extra)
