-- Migration 003: Subagent session lineage tracking (Harness Phase 4.1)

ALTER TABLE sessions ADD COLUMN parent_session_id TEXT;
ALTER TABLE sessions ADD COLUMN correlation_id TEXT;
ALTER TABLE sessions ADD COLUMN role TEXT;
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_id);
