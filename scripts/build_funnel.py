"""Rebuild the public aggregate examples from the synthetic fixture only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from etl_for_ml.pipeline import default_config, run_pipeline
from etl_for_ml.types import repo_root


def summarize(migrations, out, exclude=False):
    cfg = default_config()
    cfg.apply_migrations = migrations
    cfg.out_dir = out
    cfg.exclude_seen_text = exclude
    run_pipeline(cfg)
    meta = json.loads((out / "metadata.json").read_text())
    counts = meta["counts"]
    drops = pd.read_csv(out / "drop_log.csv").groupby(["stage", "reason"]).size()
    return {
        "raw": counts["extract_in"],
        "after_extract": counts["extract_out"],
        "available": counts["availability_out"],
        "normalized": counts["normalize_out"],
        "after_validate": counts["validate_out"],
        "after_filter": counts["filter_out"],
        **meta["rows"],
        "text_overlap_test_rows": meta["text_overlap_test_rows"],
        "drops": [dict(stage=s, reason=r, n=int(n)) for (s, r), n in drops.items()],
    }


def build():
    with TemporaryDirectory() as tmp:
        result = summarize(True, Path(tmp) / "mapped")
        result["without_migration"] = summarize(False, Path(tmp) / "unmapped")
        result["novel"] = summarize(True, Path(tmp) / "novel", True)
        result["without_migration"]["novel"] = summarize(
            False, Path(tmp) / "both", True
        )
        return result


if __name__ == "__main__":
    target = repo_root() / "docs/data/funnel.json"
    target.write_text(json.dumps(build(), indent=2) + "\n")
