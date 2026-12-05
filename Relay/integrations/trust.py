"""User-level workspace trust store for repo-provided hooks and skills (Harness Phase 10.1 & 10.2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from Relay.security.approval import ApprovalHandler
from Relay.utils.paths import get_user_config_dir

ExtensionKind = Literal["hooks", "skills"]


def compute_sha256_bytes(parts: list[bytes]) -> str:
    """Compute canonical SHA-256 hex digest over ordered byte chunks."""
    hasher = hashlib.sha256()
    for chunk in parts:
        hasher.update(len(chunk).to_bytes(8, "big"))
        hasher.update(chunk)
    return hasher.hexdigest()


class TrustStore:
    """Stores user trust confirmations outside the workspace so cloned repos cannot self-approve."""

    def __init__(self, trust_file: Optional[Path] = None):
        self.trust_file = trust_file or (get_user_config_dir() / "trusted_extensions.json")
        self._session_trusted: set[Tuple[str, str, str]] = set()

    def _load(self) -> Dict[str, Dict[str, str]]:
        if not self.trust_file.is_file():
            return {"hooks": {}, "skills": {}}
        try:
            raw = json.loads(self.trust_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {"hooks": {}, "skills": {}}
            return {
                "hooks": dict(raw.get("hooks") or {}),
                "skills": dict(raw.get("skills") or {}),
            }
        except Exception:
            return {"hooks": {}, "skills": {}}

    def _save(self, data: Dict[str, Dict[str, str]]) -> None:
        self.trust_file.parent.mkdir(parents=True, exist_ok=True)
        self.trust_file.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def _ws_key(workspace_root: Path) -> str:
        return str(workspace_root.resolve())

    def is_trusted(self, kind: ExtensionKind, workspace_root: Path, content_hash: str) -> bool:
        """Return True only when the workspace path and current content hash are explicitly trusted."""
        if not content_hash:
            return False
        ws_key = self._ws_key(workspace_root)
        if (kind, ws_key, content_hash) in self._session_trusted:
            return True
        data = self._load()
        return data.get(kind, {}).get(ws_key) == content_hash

    def trust(
        self,
        kind: ExtensionKind,
        workspace_root: Path,
        content_hash: str,
        *,
        persist: bool = True,
    ) -> None:
        """Record user confirmation for the given workspace extension hash."""
        ws_key = self._ws_key(workspace_root)
        self._session_trusted.add((kind, ws_key, content_hash))
        if persist:
            data = self._load()
            data.setdefault(kind, {})[ws_key] = content_hash
            self._save(data)

    def revoke(self, kind: ExtensionKind, workspace_root: Path) -> bool:
        """Remove stored trust for a workspace extension kind."""
        ws_key = self._ws_key(workspace_root)
        removed = False
        for item in [x for x in self._session_trusted if x[0] == kind and x[1] == ws_key]:
            self._session_trusted.discard(item)
            removed = True
        data = self._load()
        if ws_key in data.get(kind, {}):
            del data[kind][ws_key]
            self._save(data)
            removed = True
        return removed

    def ensure_trusted(
        self,
        kind: ExtensionKind,
        workspace_root: Path,
        content_hash: str,
        summary: str,
        prompter: Optional[Callable[[str, str], Any]] = None,
    ) -> bool:
        """Verify trust or prompt once; hash changes automatically re-trigger confirmation."""
        if self.is_trusted(kind, workspace_root, content_hash):
            return True

        ws_key = self._ws_key(workspace_root)
        ask_reason = (
            f"Trust workspace {kind} for '{workspace_root.name}'? "
            f"Repo content changed or is unverified (sha256:{content_hash[:12]}). {summary}"
        )
        fn = prompter or ApprovalHandler.request_approval
        with ApprovalHandler.scope_policy(allow_persist=True, suggested_rule=f"trust:{kind}:{workspace_root.name}"):
            result = fn(ask_reason, ws_key)

        if isinstance(result, bool):
            approved = result
            persist = result
        else:
            approved = bool(getattr(result, "approved", False))
            action = getattr(result, "action", None)
            scope = getattr(result, "scope", None)
            persist = action == "allow_workspace" or scope == "workspace" or (approved and action == "allow" and scope is None)

        if approved:
            self.trust(kind, workspace_root, content_hash, persist=persist)
        return approved
