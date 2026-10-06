from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from etl_for_ml.split import _bucket
from etl_for_ml.types import iso, repo_root

SEED = 42
UNTIL = datetime(2026, 4, 16, tzinfo=timezone.utc)

CREATE = [
    "create a new task for tomorrow",
    "add reminder about the invoice",
    "создай задачу позвонить клиенту",
    "заведи тикет на оплату",
]
QUERY = [
    "show my open tickets",
    "find status of order 4412",
    "покажи список задач на сегодня",
    "найди статус доставки",
]
OTHER = [
    "thanks that's all",
    "ok wait a second",
    "просто проверка связи",
    "hello",
]


def _id(prefix: str, n: int) -> str:
    return f"{prefix}_{n:04d}"


def generate(n_users: int = 80, events_per_user: int = 8) -> list[dict]:
    rng = random.Random(SEED)
    rows: list[dict] = []
    event_n = 0
    templates = [(CREATE, "create"), (QUERY, "query"), (OTHER, "other")]

    for u in range(n_users):
        user_id = _id("user", u)
        session = _id("sess", u)
        for k in range(events_per_user):
            event_n += 1
            bucket, intent = templates[k % 3]
            text = f"{bucket[rng.randrange(len(bucket))]} [{user_id}]"
            t = UNTIL - timedelta(days=rng.randint(0, 20), hours=rng.randint(0, 20), minutes=rng.randint(0, 50))
            inserted = t + timedelta(minutes=rng.choice([2, 5, 90, 60 * 24 * 2]))
            row = {
                "event_id": _id("evt", event_n),
                "user_id": user_id,
                "session_id": session,
                "event_time": iso(t),
                "inserted_at": iso(inserted),
                "user_text": text,
                "status": rng.choice(["ok", "OK", "success", "0"]),
                "schema_version": "2026-03-01",
                "model_id": "gateway-intent-x",
                "prompt_template_id": "tpl-17",
                "latency_ms": rng.randint(40, 900),
                "is_bot": False,
                "true_intent": intent,
            }
            rows.append(row)

    # duplicate event_ids after a "release"
    for src in rows[:40]:
        clone = dict(src)
        clone["inserted_at"] = iso(UNTIL)
        rows.append(clone)

    # internal / bots
    for i, uid in enumerate(["internal_qa_1", "loadtest_bot", "demo_account"]):
        event_n += 1
        t = UNTIL - timedelta(days=1, hours=i)
        rows.append(
            {
                "event_id": _id("evt", event_n),
                "user_id": uid,
                "session_id": "sess_internal",
                "event_time": iso(t),
                "inserted_at": iso(t),
                "user_text": "create a new task for qa",
                "status": "ok",
                "schema_version": "2026-03-01",
                "model_id": "gateway-intent-x",
                "prompt_template_id": "tpl-17",
                "latency_ms": 10,
                "is_bot": uid == "loadtest_bot",
                "true_intent": "create",
            }
        )

    # schema drift: outcome instead of status (needs migration note)
    for i in range(25):
        event_n += 1
        t = UNTIL - timedelta(days=2, minutes=i)
        rows.append(
            {
                "event_id": _id("evt", event_n),
                "user_id": _id("user", i % 10),
                "session_id": _id("sess", i % 10),
                "event_time": iso(t),
                "inserted_at": iso(t + timedelta(minutes=3)),
                "user_text": QUERY[i % len(QUERY)] + f" [{_id('user', i % 10)}]",
                "outcome": "success",
                "schema_version": "2026-04-01",
                "model_id": "gateway-intent-x",
                "prompt_template_id": "tpl-17",
                "latency_ms": 80,
                "is_bot": False,
                "true_intent": "query",
            }
        )

    # empty text
    event_n += 1
    rows.append(
        {
            "event_id": _id("evt", event_n),
            "user_id": "user_0001",
            "session_id": "sess_0001",
            "event_time": iso(UNTIL - timedelta(days=1)),
            "inserted_at": iso(UNTIL - timedelta(days=1)),
            "user_text": "   ",
            "status": "ok",
            "schema_version": "2026-03-01",
            "model_id": "gateway-intent-x",
            "prompt_template_id": "tpl-17",
            "latency_ms": 12,
            "is_bot": False,
            "true_intent": "other",
        }
    )

    # late events: event_time is recent, inserted_at delayed — watermark must use event_time
    for i in range(12):
        event_n += 1
        t = UNTIL - timedelta(hours=6, minutes=i)
        rows.append(
            {
                "event_id": _id("evt", event_n),
                "user_id": _id("user", 50 + i),
                "session_id": _id("sess", 50 + i),
                "event_time": iso(t),
                "inserted_at": iso(t - timedelta(days=40)),
                "user_text": CREATE[i % len(CREATE)] + f" [{_id('user', 50 + i)}]",
                "status": "ok",
                "schema_version": "2026-03-01",
                "model_id": "gateway-intent-x",
                "prompt_template_id": "tpl-17",
                "latency_ms": 50,
                "is_bot": False,
                "true_intent": "create",
            }
        )

    # one person, two ids, identical text (leakage if split by user_id only)
    twin_text = "show delivery status for box 9911 please"
    email_id = phone_id = None
    for i in range(400):
        e, p = f"user_email_{i}", f"user_phone_{i}"
        if _bucket(e) < 8 and _bucket(p) == 9:
            email_id, phone_id = e, p
            break
    assert email_id and phone_id
    for uid in (email_id, phone_id):
        event_n += 1
        t = UNTIL - timedelta(days=3, hours=4)
        rows.append(
            {
                "event_id": _id("evt", event_n),
                "user_id": uid,
                "session_id": f"sess_{uid}",
                "event_time": iso(t),
                "inserted_at": iso(t),
                "user_text": twin_text,
                "status": "ok",
                "schema_version": "2026-03-01",
                "model_id": "gateway-intent-x",
                "prompt_template_id": "tpl-17",
                "latency_ms": 70,
                "is_bot": False,
                "true_intent": "query",
            }
        )

    rng.shuffle(rows)
    return rows


def write_raw(path: Path | None = None) -> Path:
    path = path or (repo_root() / "data" / "raw" / "events.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate()
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return path


def write_golden(path: Path | None = None) -> Path:
    path = path or (repo_root() / "data" / "golden" / "golden_set.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for text, intent in [
        ("thanks that's all", "other"),
        ("ok wait a second", "other"),
        ("просто проверка связи", "other"),
        ("hello", "other"),
        ("show delivery status for box 9911 please", "query"),
    ]:
        items.append({"user_text": text, "intent": intent, "frozen": True})
    path.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n")
    return path


if __name__ == "__main__":
    print(write_raw())
    print(write_golden())
