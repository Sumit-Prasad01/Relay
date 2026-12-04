"""Structured event logging store with correlation IDs and monotonic sequences (Section 17 & Harness Phase 9)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from Relay.storage.database import Database
from Relay.utils.logging import redact_secrets_recursive

STANDARD_TRACE_EVENTS = frozenset(
    {
        "model_request",
        "model_response",
        "tool_requested",
        "permission_decision",
        "tool_executed",
        "retry",
        "self_correction",
        "compaction",
        "elision",
        "stop",
        "nudge",
        "taint_set",
    }
)


class EventStore:
    """Appends and queries secret-redacted structured trace and audit events."""

    def __init__(self, db: Database):
        self.db = db

    def record_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        session_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        parent_correlation_id: Optional[str] = None,
    ) -> str:
        """Record an event with automatic secret redaction and monotonic per-session sequence."""
        event_id = str(uuid.uuid4())
        sanitized = redact_secrets_recursive(payload)
        safe_payload = json.dumps(sanitized, ensure_ascii=False)
        now_utc = datetime.now(timezone.utc).isoformat()

        with self.db.transaction() as conn:
            if session_id:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM events WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM events").fetchone()
            next_seq = int(row["max_seq"] if row else 0) + 1

            conn.execute(
                """
                INSERT INTO events (
                    id, session_id, correlation_id, parent_correlation_id,
                    seq, event_type, payload, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    correlation_id,
                    parent_correlation_id,
                    next_seq,
                    event_type,
                    safe_payload,
                    now_utc,
                ),
            )
        return event_id

    def list_events_for_session(self, session_id: str) -> List[Dict[str, Any]]:
        """List all session events in monotonic trace order."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY seq ASC, created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                keys = r.keys()
                out.append(
                    {
                        "id": r["id"],
                        "session_id": r["session_id"],
                        "correlation_id": r["correlation_id"],
                        "parent_correlation_id": r["parent_correlation_id"] if "parent_correlation_id" in keys else None,
                        "seq": int(r["seq"]) if "seq" in keys and r["seq"] is not None else 0,
                        "event_type": r["event_type"],
                        "payload": json.loads(r["payload"]),
                        "created_at": r["created_at"],
                    }
                )
            return out
