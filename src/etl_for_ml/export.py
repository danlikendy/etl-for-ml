from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from etl_for_ml.types import RunLog, git_sha, iso, utc_now


def write_dataset(
    parts: dict[str, pd.DataFrame],
    out_dir: Path,
    log: RunLog,
    extra_meta: dict | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in parts.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)

    drops = pd.DataFrame([d.__dict__ for d in log.drops])
    if len(drops):
        drops.to_csv(out_dir / "drop_log.csv", index=False)
    else:
        pd.DataFrame(columns=["event_id", "stage", "reason"]).to_csv(out_dir / "drop_log.csv", index=False)

    reason_counts = (
        drops.groupby(["stage", "reason"]).size().reset_index(name="n") if len(drops) else pd.DataFrame()
    )
    stats_lines = ["# stats", ""]
    for split, frame in parts.items():
        stats_lines.append(f"## {split} n={len(frame)}")
        if "intent" in frame.columns and len(frame):
            vc = frame["intent"].value_counts()
            for k, v in vc.items():
                stats_lines.append(f"- {k}: {int(v)}")
        stats_lines.append("")
    (out_dir / "stats.md").write_text("\n".join(stats_lines) + "\n")

    val_lines = ["# validation", "", "## drop reasons", ""]
    if len(reason_counts):
        for row in reason_counts.to_dict(orient="records"):
            val_lines.append(f"- {row['stage']}/{row['reason']}: {row['n']}")
    else:
        val_lines.append("- none")
    val_lines += ["", "## gates", ""]
    unlabeled_ok = all("intent" in p.columns and p["intent"].isna().sum() == 0 for p in parts.values())
    val_lines.append(f"- unlabeled_in_export: {'pass' if unlabeled_ok else 'fail'}")
    if extra_meta:
        val_lines.append(f"- split gate: {extra_meta.get('gate', 'unchecked')}")
        for pair, n in extra_meta.get("text_overlap_rows", {}).items():
            val_lines.append(f"- {pair} overlapping rows: {n}")
    (out_dir / "validation.md").write_text("\n".join(val_lines) + "\n")

    meta = {
        "dataset_version": extra_meta.get("dataset_version", "intent-clf-v1") if extra_meta else "intent-clf-v1",
        "created_at": iso(utc_now()),
        "pipeline_git_sha": git_sha(),
        "schema_version": "2026-03-01",
        "rows": {k: int(len(v)) for k, v in parts.items()},
        "filters": ["drop_internal_users", "dedup_event_id", "min_text_len_1", "require_status_or_migrated_outcome"],
        "split_strategy": "by_user_id",
        "label_version": "human_v1+rules_v1",
        "counts": log.counts,
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir
