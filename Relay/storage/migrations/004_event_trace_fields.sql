-- Migration 004: Trace sequence numbers and parent correlation linkage (Harness Phase 9.1)

ALTER TABLE events ADD COLUMN parent_correlation_id TEXT;
ALTER TABLE events ADD COLUMN seq INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);
