from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ISO = "%Y-%m-%dT%H:%M:%SZ"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime(ISO)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_sha(root: Path | None = None) -> str:
    import subprocess

    cwd = root or repo_root()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@dataclass
class Drop:
    event_id: str
    stage: str
    reason: str


@dataclass
class RunLog:
    drops: list[Drop] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def mark(self, stage: str, n_in: int, n_out: int) -> None:
        self.counts[f"{stage}_in"] = n_in
        self.counts[f"{stage}_out"] = n_out
        self.counts[f"{stage}_dropped"] = n_in - n_out

    def drop(self, event_id: str, stage: str, reason: str) -> None:
        self.drops.append(Drop(str(event_id), stage, reason))
