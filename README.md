# Dataset pipeline for ML, not a warehouse job

Companion to the Habr piece: **ETL для ML**. Synthetic LLM-gateway logs → parquet splits + `metadata.json`.

The point is the contract, not Airflow. If you cannot rebuild train in six months and explain every dropped row, do not `fit()`.

Live write-up (static, no backend): **[danlikendy.github.io/etl-for-ml](https://danlikendy.github.io/etl-for-ml/)**

Repo: [github.com/danlikendy/etl-for-ml](https://github.com/danlikendy/etl-for-ml) · release [v0.1.0](https://github.com/danlikendy/etl-for-ml/releases/tag/v0.1.0)

---

## What breaks (reproduced here)

| Failure | How it is planted in `data/raw` | What the pipeline does |
|---|---|---|
| Watermark on `inserted_at` | 12 events with `event_time` now, `inserted_at` −40d | Extract uses **`event_time`** + lookback |
| JSON key rename `status` → `outcome` | 25 events with `outcome` only | Drop unless `configs/migrations.json` maps the field |
| One person, two `user_id` | `user_email_*` / `user_phone_*`, same text | Split by user, then **text-hash overlap** (`--strict-text-overlap`) |
| Dupes + internal users | cloned `event_id`, qa/bot ids | Dedup, filter `configs/internal_user_ids.txt` |

Row-wise `train_test_split` leaks users. Test: `test_row_shuffle_split_leaks_users`.

---

## Chain

```
raw jsonl
  → extract (event_time, lookback)
  → normalize (enum, UTC, schema migration)
  → validate + dedup + drop internal
  → labels (rules + frozen golden set)
  → split by user_id
  → train/val/test.parquet + metadata.json + drop_log.csv + stats.md + validation.md
```

Every stage logs `in / out / dropped / reason`.

---

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/generate_raw.py
python scripts/run.py
pytest -q
```

Output: `artifacts/datasets/intent-clf-v1/`.

```bash
python scripts/run.py --no-migrations          # schema drift: outcome rows dropped
python scripts/run.py --strict-text-overlap    # exit 2 if the same utterance is in train and test
```

`metadata.json` stores `pipeline_git_sha`, `schema_version`, row counts, `split_strategy=by_user_id`, drop counts.

---

## Layout

```
configs/       schema.json, migrations.json, internal_user_ids.txt
data/raw/      events.jsonl (generated, synthetic)
data/golden/   frozen labels, never overwritten by rules
src/etl_for_ml/
scripts/       generate_raw.py, run.py
tests/
```

No customer data. Counts are from the generator (`SEED=42`).

---

Artem Tsygantsov · [tsygantsov.ru](https://tsygantsov.ru) · MIT
