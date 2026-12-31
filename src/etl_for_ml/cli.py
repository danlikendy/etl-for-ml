from __future__ import annotations

import argparse
from pathlib import Path
from etl_for_ml.types import parse_dt

from etl_for_ml.pipeline import GateError, default_config, run_pipeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build train/val/test parquet + metadata.json"
    )
    p.add_argument("--raw", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--until", help="Exclusive UTC cutoff for event and insertion times")
    p.add_argument("--watermark", default=None, help="ISO UTC, default: config")
    p.add_argument("--lookback-days", type=int, default=None)
    p.add_argument(
        "--strict-text-overlap",
        action="store_true",
        help="fail if normalized text is shared across any two splits",
    )
    p.add_argument(
        "--no-migrations", action="store_true", help="reproduce schema-drift drop"
    )
    p.add_argument(
        "--exclude-seen-text",
        action="store_true",
        help="Keep repeated text only in its earliest split (train, val, test)",
    )
    args = p.parse_args(argv)

    cfg = default_config()
    if args.raw:
        cfg.raw_path = Path(args.raw)
    if args.out:
        cfg.out_dir = Path(args.out)
    try:
        if args.watermark:
            cfg.watermark = parse_dt(args.watermark)
        if args.until:
            cfg.until = parse_dt(args.until)
    except ValueError as exc:
        p.error(str(exc))
    if args.lookback_days is not None:
        cfg.lookback_days = args.lookback_days
    cfg.exclude_seen_text = args.exclude_seen_text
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
