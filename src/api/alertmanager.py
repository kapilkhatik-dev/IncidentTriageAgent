"""Alertmanager payload mapping and durable webhook idempotency."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class Alert(BaseModel):
    status: Literal["firing", "resolved"]
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)
    fingerprint: str = ""
    startsAt: str = ""


class AlertmanagerPayload(BaseModel):
    status: Literal["firing", "resolved"]
    alerts: list[Alert] = Field(max_length=5)


def alert_query(alert: Alert) -> str:
    """Build a bounded triage query from the most useful alert fields."""
    fields = [
        "Incident alert: " + alert.labels.get("alertname", "unknown"),
        alert.annotations.get("summary", ""),
        alert.annotations.get("description", ""),
        " ".join(f"{key}={value}" for key, value in sorted(alert.labels.items())
                 if key != "alertname"),
    ]
    return " | ".join(part for part in fields if part)[:4000]


def event_key(alert: Alert) -> str:
    identity = alert.fingerprint or json.dumps(alert.labels, sort_keys=True)
    return hashlib.sha256(f"{identity}|{alert.startsAt}".encode()).hexdigest()


class IncidentCache:
    """SQLite cache that avoids repeating paid LLM work on webhook retries."""

    def __init__(self, path: str, ttl_seconds: int = 86400, lease_seconds: int = 120):
        self.path = Path(path)
        self.ttl_seconds = ttl_seconds
        self.lease_seconds = lease_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def reserve(self, key: str) -> tuple[str, dict | None]:
        now = time.time()
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS incidents (key TEXT PRIMARY KEY, state TEXT NOT NULL, result TEXT, updated REAL NOT NULL)")
                conn.execute("DELETE FROM incidents WHERE updated < ? OR (state = 'processing' AND updated < ?)",
                             (now - self.ttl_seconds, now - self.lease_seconds))
                inserted = conn.execute(
                    "INSERT OR IGNORE INTO incidents (key, state, updated) VALUES (?, 'processing', ?)",
                    (key, now),
                ).rowcount
                if inserted:
                    return "new", None
                state, result = conn.execute(
                    "SELECT state, result FROM incidents WHERE key = ?", (key,)
                ).fetchone()
                return state, json.loads(result) if result else None

    def finish(self, key: str, result: dict) -> None:
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            with conn:
                conn.execute(
                    "UPDATE incidents SET state = 'cached', result = ?, updated = ? WHERE key = ?",
                    (json.dumps(result), time.time(), key),
                )

    def fail(self, key: str) -> None:
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            with conn:
                conn.execute("DELETE FROM incidents WHERE key = ? AND state = 'processing'", (key,))
