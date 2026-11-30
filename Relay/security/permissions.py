"""Permission policy evaluation across execution modes (Section 9.1 & Harness Phase 5.3/5.4)."""

from __future__ import annotations

import os
import re
from enum import Enum
from pathlib import Path
from typing import Literal, Optional, Tuple

from Relay.security.command_policy import CommandPolicy, CommandRisk

PermissionMode = Literal["plan", "ask", "auto-edit", "full-auto"]

_UNC_RE = re.compile(r"^(?:\\\\|//)[^\\/]+")
_WIN_EXTENDED_UNC_RE = re.compile(r"^\\\\\?\\UNC\\", re.IGNORECASE)
_WIN_DRIVE_REL_RE = re.compile(r"^[A-Za-z]:(?:$|[^\\/])")
_WIN_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")


class PermissionAction(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


def resolve_workspace_path(workspace_root: Path, raw_path: str) -> Tuple[bool, Optional[Path], Optional[str]]:
    """Validate and resolve a user/model path strictly inside workspace_root.

    Blocks null bytes, UNC paths, drive-relative paths (e.g. C:foo.txt),
    cross-drive paths, ``..`` traversals, and symlinks pointing outside workspace_root.
    """
    if not isinstance(raw_path, str):
        return False, None, "Invalid path: expected string."
    if "\x00" in raw_path:
        return False, None, "Path blocked: null byte in path."

    cleaned = raw_path.strip()
    if _WIN_EXTENDED_UNC_RE.match(cleaned):
        return False, None, f"Path blocked: UNC network path '{raw_path}' is not permitted."

    # Strip extended-length prefix \\?\ only for absolute drive paths (\\?\C:\...)
    if cleaned.startswith("\\\\?\\"):
        stripped = cleaned[4:]
        if not _WIN_DRIVE_ABS_RE.match(stripped):
            return False, None, f"Path blocked: unsupported device/extended path '{raw_path}'."
        cleaned = stripped
    elif _UNC_RE.match(cleaned):
        return False, None, f"Path blocked: UNC network path '{raw_path}' is not permitted."

    if _WIN_DRIVE_REL_RE.match(cleaned):
        return False, None, f"Path blocked: drive-relative path '{raw_path}' is not permitted."

    # Block NTFS Alternate Data Streams (e.g. file.txt:stream) on Windows
    body_after_drive = cleaned[2:] if _WIN_DRIVE_ABS_RE.match(cleaned) else cleaned
    if os.name == "nt" and ":" in body_after_drive:
        return False, None, f"Path blocked: colon/ADS stream syntax in '{raw_path}' is not permitted."

    # On non-Windows hosts, reject Windows drive-letter paths outright
    if os.name != "nt" and _WIN_DRIVE_ABS_RE.match(cleaned):
        return False, None, f"Path blocked: Windows drive path '{raw_path}' escapes workspace root."

    try:
        ws = workspace_root.resolve()
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = ws / candidate
        resolved = candidate.resolve()
    except Exception as e:
        return False, None, f"Path resolution failed for '{raw_path}': {e}"

    if resolved == ws or resolved.is_relative_to(ws):
        return True, resolved, None
    return False, resolved, f"Path traversal blocked: target '{raw_path}' escapes workspace root."


def is_safe_file_glob(file_glob: str) -> bool:
    """Validate search_code file_glob does not attempt parent traversal or absolute escape."""
    if not isinstance(file_glob, str):
        return False
    if "\x00" in file_glob:
        return False
    norm = file_glob.strip().replace("\\", "/")
    if norm.startswith("/") or _WIN_DRIVE_ABS_RE.match(file_glob.strip()) or _WIN_DRIVE_REL_RE.match(file_glob.strip()):
        return False
    parts = [p for p in norm.split("/") if p]
    return ".." not in parts


class PermissionManager:
    """Authoritative gatekeeper evaluating tool operations against policy and active mode."""

    def __init__(self, workspace_root: Path, mode: PermissionMode = "ask"):
        self.workspace_root = workspace_root.resolve()
        self.mode: PermissionMode = mode

    def check_file_path(self, target_path: Path) -> bool:
        """Verify target path is strictly within the workspace root (prevent path traversal)."""
        ok, _, _ = resolve_workspace_path(self.workspace_root, str(target_path))
        return ok

    def evaluate_tool(
        self,
        tool_name: str,
        category: str,  # read, write, execute, git
        arguments: dict,
        tainted: bool = False,
    ) -> Tuple[PermissionAction, Optional[str]]:
        """Determine whether tool invocation is allowed, needs human approval, or is denied."""
        # 1. Plan mode: Absolutely no mutations or command executions
        if self.mode == "plan":
            if category in ("write", "execute", "git"):
                return PermissionAction.DENY, "Operation denied: session is in 'plan' mode (read-only)."
            # Still enforce workspace path containment in plan mode!

        # 2. Filesystem path containment check
        path_arg = arguments.get("path") or arguments.get("file")
        if path_arg is not None and str(path_arg).strip():
            ok, _, err_reason = resolve_workspace_path(self.workspace_root, str(path_arg))
            if not ok:
                return PermissionAction.DENY, err_reason or f"Path traversal blocked: target '{path_arg}' escapes workspace root."

        glob_arg = arguments.get("file_glob")
        if glob_arg is not None and str(glob_arg).strip():
            if not is_safe_file_glob(str(glob_arg)):
                return PermissionAction.DENY, f"Path traversal blocked: unsafe file_glob '{glob_arg}'."

        # 3. Untrusted MCP or network-class tools under taint require explicit approval
        if tainted and tool_name.startswith("mcp__"):
            return PermissionAction.ASK, f"Tainted session: MCP tool '{tool_name}' requires explicit approval."
        if category == "network":
            if self.mode == "full-auto" and not tainted:
                return PermissionAction.ALLOW, None
            prefix = "Tainted session: network tool requires approval" if tainted else "Network tool"
            return PermissionAction.ASK, f"{prefix}: '{tool_name}'."

        # 4. Read operations are silently allowed within workspace
        if category == "read":
            return PermissionAction.ALLOW, None

        # 5. Command execution policy
        if tool_name in ("run_command", "run_tests"):
            cmd = arguments.get("command", "") or "pytest"
            risk, _ = CommandPolicy.classify(cmd)

            if risk == CommandRisk.PRIVILEGED:
                return PermissionAction.DENY, f"Blocked privileged operation (sudo/admin): '{cmd}'."
            if risk == CommandRisk.DESTRUCTIVE:
                prefix = "Tainted session: high-risk destructive command" if tainted else "High-risk destructive command"
                return PermissionAction.ASK, f"{prefix}: '{cmd}'."
            if risk == CommandRisk.NETWORK:
                if self.mode == "full-auto" and not tainted:
                    return PermissionAction.ALLOW, None
                prefix = "Tainted session: network operation requires approval" if tainted else "Network operation"
                return PermissionAction.ASK, f"{prefix}: '{cmd}'."
            if risk == CommandRisk.READ_ONLY:
                return PermissionAction.ALLOW, None
            if risk == CommandRisk.MUTATION:
                if self.mode in ("auto-edit", "full-auto"):
                    return PermissionAction.ALLOW, None
                return PermissionAction.ASK, f"Command with side effects: '{cmd}'."
            # UNKNOWN risk
            if self.mode == "full-auto" and not tainted:
                return PermissionAction.ALLOW, None
            prefix = "Tainted session: unverified command requires approval" if tainted else "Command requires approval"
            return PermissionAction.ASK, f"{prefix}: '{cmd}'."

        # 6. File modifications (write, edit, patch)
        if category == "write":
            if self.mode in ("auto-edit", "full-auto"):
                return PermissionAction.ALLOW, None
            return PermissionAction.ASK, f"Modify file: '{path_arg}'."

        # 6. Git mutations (git_commit, git_branch)
        if category == "git":
            if self.mode == "full-auto" and not tainted:
                return PermissionAction.ALLOW, None
            return PermissionAction.ASK, f"Git mutation: {tool_name}."

        return PermissionAction.ASK, f"Action requires approval: {tool_name}."
