from __future__ import annotations

import argparse
from datetime import datetime, timezone

from etl_for_ml.pipeline import GateError, PipelineConfig, default_config, run_pipeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build train/val/test parquet + metadata.json")
    p.add_argument("--raw", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--watermark", default=None, help="ISO UTC, default: config")
    p.add_argument("--lookback-days", type=int, default=None)
    p.add_argument(
        "--strict-text-overlap",
        action="store_true",
        help="fail if normalized text is in both train and test",
    )
    p.add_argument("--no-migrations", action="store_true", help="reproduce schema-drift drop")
    args = p.parse_args(argv)

    cfg = default_config()
    if args.raw:
        cfg.raw_path = __import__("pathlib").Path(args.raw)
    if args.out:
        cfg.out_dir = __import__("pathlib").Path(args.out)
    if args.watermark:
        cfg.watermark = datetime.fromisoformat(args.watermark.replace("Z", "+00:00"))
        if cfg.watermark.tzinfo is None:
            cfg.watermark = cfg.watermark.replace(tzinfo=timezone.utc)
    if args.lookback_days is not None:
        cfg.lookback_days = args.lookback_days
    cfg.strict_text_overlap = args.strict_text_overlap
    cfg.apply_migrations = not args.no_migrations

    try:
        out = run_pipeline(cfg)
    except GateError as exc:
        print(f"GATE FAIL: {exc}")
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
