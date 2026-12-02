"""Pre-change snapshotting and rollback manager with persistent blobs (Section 8.2 & Harness Phase 6.1)."""

import difflib
import hashlib
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class FileSnapshot:
    path: str
    content: str
    sha256: str
    timestamp: str


class SnapshotManager:
    """Maintains pre-change snapshots (in-memory + .relay/snapshots blobs) for diff and rollback."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()
        self.snapshot_dir = self.workspace_root / ".relay" / "snapshots"
        self._snapshots: Dict[str, List[FileSnapshot]] = {}

    @staticmethod
    def hash_bytes(raw: bytes) -> str:
        """Compute SHA-256 hex digest of raw bytes."""
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def file_sha256(cls, path: Path) -> Optional[str]:
        """Return SHA-256 hex digest of a file on disk, or None if missing."""
        if not path.is_file():
            return None
        try:
            return cls.hash_bytes(path.read_bytes())
        except Exception:
            return None

    def store_blob(self, raw: bytes) -> str:
        """Persist raw content bytes into content-addressed .relay/snapshots/<sha256>."""
        digest = self.hash_bytes(raw)
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            blob_path = self.snapshot_dir / digest
            if not blob_path.exists():
                blob_path.write_bytes(raw)
        except Exception:
            pass
        return digest

    def load_blob(self, digest: str) -> Optional[bytes]:
        """Load raw bytes for a previously stored snapshot digest."""
        if not digest:
            return None
        blob_path = self.snapshot_dir / digest
        if not blob_path.is_file():
            return None
        try:
            return blob_path.read_bytes()
        except Exception:
            return None

    def capture_snapshot(self, path: Path) -> Optional[FileSnapshot]:
        """Capture state of an existing file before modification (and persist exact bytes blob)."""
        if not path.is_file():
            return None

        try:
            raw = path.read_bytes()
            h = self.store_blob(raw)
            content = raw.decode("utf-8", errors="replace")
            rel_path = path.relative_to(self.workspace_root).as_posix()
            snapshot = FileSnapshot(
                path=rel_path,
                content=content,
                sha256=h,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            self._snapshots.setdefault(rel_path, []).append(snapshot)
            return snapshot
        except Exception:
            return None

    def rollback(self, path: Path) -> bool:
        """Roll back file to its latest in-memory snapshot (raw bytes preserved if stored)."""
        try:
            rel_path = path.relative_to(self.workspace_root).as_posix()
        except Exception:
            return False

        snapshots = self._snapshots.get(rel_path, [])
        if not snapshots:
            return False

        last_snapshot = snapshots.pop()
        raw = self.load_blob(last_snapshot.sha256)
        if raw is not None:
            path.write_bytes(raw)
        else:
            path.write_text(last_snapshot.content, encoding="utf-8")
        return True

    def record_change(
        self,
        path: Path,
        before_snapshot: Optional[FileSnapshot],
        after_bytes: bytes,
        context: object,
        diff_text: Optional[str] = None,
    ) -> Optional[str]:
        """Store post-change blob and persist a reversible file_changes row when session context is present."""
        after_hash = self.store_blob(after_bytes)
        session_store = getattr(context, "session_store", None)
        session_id = getattr(context, "session_id", None)
        if session_store is None or not session_id:
            return None

        try:
            rel_path = path.resolve().relative_to(self.workspace_root).as_posix()
        except Exception:
            rel_path = path.as_posix()

        before_hash = before_snapshot.sha256 if before_snapshot is not None else None
        if diff_text is None:
            before_text = before_snapshot.content if before_snapshot is not None else ""
            after_text = after_bytes.decode("utf-8", errors="replace")
            diff_text = self.create_diff(before_text, after_text, rel_path)

        turn_num = int(getattr(context, "turn_number", 0) or 0)
        return session_store.record_file_change(
            session_id=session_id,
            path=rel_path,
            before_hash=before_hash,
            after_hash=after_hash,
            diff=diff_text,
            turn=turn_num,
        )

    @staticmethod
    def create_diff(before_text: str, after_text: str, file_name: str = "file") -> str:
        """Generate unified diff between before and after versions."""
        before_lines = before_text.splitlines(keepends=True)
        after_lines = after_text.splitlines(keepends=True)
        diff = difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{file_name}",
            tofile=f"b/{file_name}",
        )
        return "".join(diff)


def create_git_safety_ref(workspace_root: Path, session_id: str) -> Optional[str]:
    """Create refs/relay/<session_id>/start when inside a git repo with a clean working tree."""
    ws = workspace_root.resolve()
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
            return None

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if status.returncode != 0:
            return None
        dirty_lines = [
            ln for ln in status.stdout.splitlines() if ln.strip() and not ln[3:].strip().startswith(".relay")
        ]
        if dirty_lines:
            return None

        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if head.returncode != 0 or not head.stdout.strip():
            return None

        oid = head.stdout.strip()
        ref_name = f"refs/relay/{session_id}/start"
        upd = subprocess.run(
            ["git", "update-ref", ref_name, oid],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if upd.returncode == 0:
            return ref_name
    except Exception:
        return None
    return None
