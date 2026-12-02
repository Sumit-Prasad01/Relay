-- Migration 002: Undo, Rewind, and Turn Tracking (Harness Phase 6.1)

ALTER TABLE file_changes ADD COLUMN turn INTEGER NOT NULL DEFAULT 0;
ALTER TABLE file_changes ADD COLUMN undone INTEGER NOT NULL DEFAULT 0;
ALTER TABLE messages ADD COLUMN rewound INTEGER NOT NULL DEFAULT 0;
