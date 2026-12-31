# What was available at training time?

[Interactive study](https://danlikendy.github.io/etl-for-ml/) · [Pipeline](src/etl_for_ml/pipeline.py) · [Regression tests](tests/test_snapshot.py)

Build an intent classification dataset from 723 synthetic LLM gateway events. The experiment separates three questions. Did the event happen in the window? Had the record arrived by the cutoff? Has the same text already appeared in another split?

## Reproduce

Use Python 3.11 or newer from the project root. Synthetic inputs are included.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python scripts/run.py --exclude-seen-text --strict-text-overlap --out artifacts/novel
```

Inspect metadata.json, validation.md, stats.md and drop_log.csv alongside the three Parquet files. The feature for this example is **user_text** and the target is **intent**. IDs, timestamps, hashes and label provenance are audit fields. The generator's true_intent is excluded from v2.

## Measured results

| Policy | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Default, report overlap | 367 | 62 | 43 | 472 |
| Exclude previously seen text | 367 | 62 | 42 | 471 |
| Disable migration | 350 | 60 | 37 | 447 |
| Disable migration and exclude seen text | 350 | 60 | 36 | 446 |

The event window starts at the watermark minus 14 days (1 April 2026 inclusive) and ends at 16 April 2026 00:00 UTC exclusive. Of 518 in-window events, 42 arrivals are at or beyond the cutoff. The remaining 476 lose one blank text and three internal or bot rows. The sample also contains deliberately stale insertion clocks. This availability check assumes insertion timestamps are trustworthy. It cannot repair clock skew.

Retries retain the earliest available insertion. Conflicting normalized payloads for the same ID stop the build. Frozen labels take precedence over rules. Rule-derived targets cannot independently validate a classifier trained to imitate those rules.

## Compare policies

```bash
python scripts/run.py
python scripts/run.py --no-migrations --out artifacts/drift
python scripts/run.py --strict-text-overlap --out artifacts/rejected
python scripts/build_funnel.py
```

The third command intentionally exits 2 before writing. The default output is artifacts/datasets/intent-clf-v2/. Use separate directories to preserve successful runs. Rebuild the page aggregates with the last command after changing fixtures.

Users are assigned to deterministic 80/10/10 hash buckets. All three partition pairs are checked. The default warns about one matching test text. With --exclude-seen-text, training takes priority over validation, then test. Within-split repetitions remain. This measures performance on novel normalized wording, which can differ from ordinary unseen-user performance. A text match alone does not establish shared identity. Neither split estimates future performance.

Set --watermark and --until together for another interval. The pipeline rebuilds a bounded snapshot, with no persisted incremental cursor. Metadata records source and configuration digests, policy flags, effective boundaries and Git revision when available. Compare Parquet contents in the same environment. Creation timestamps vary.

The [v0.1.0 release](https://github.com/danlikendy/etl-for-ml/releases/tag/v0.1.0) documents the earlier event-only pipeline. Running scripts/generate_raw.py rewrites both synthetic inputs, including the golden fixture.

Artem Tsygantsov · [Portfolio](https://tsygantsov.ru/) · MIT
