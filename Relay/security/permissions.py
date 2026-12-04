"""Permission policy evaluation across execution modes (Section 9.1 & Harness Phase 5.3/5.4)."""

from __future__ import annotations

import fnmatch
import os
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from Relay.config.schemas import DEFAULT_DENY_PATHS, SecurityConfig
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


_RISK_LEVEL: Dict[CommandRisk, int] = {
    CommandRisk.READ_ONLY: 0,
    CommandRisk.MUTATION: 1,
    CommandRisk.UNKNOWN: 2,
    CommandRisk.NETWORK: 3,
    CommandRisk.DESTRUCTIVE: 4,
    CommandRisk.PRIVILEGED: 5,
}
_SUBCOMMAND_EXES = {"git", "npm", "pnpm", "yarn", "pip", "pip3", "uv", "cargo", "go", "docker", "kubectl"}
_SAFE_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}


@dataclass
class PermissionRule:
    """Scoped structural allow rule stored for a session, workspace, or CLI run."""

    id: str
    pattern: str
    scope: Literal["session", "workspace", "cli"]
    baseline_risk: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _match_path_pattern(path_posix: str, name: str, rel_posix: Optional[str], pattern: str) -> bool:
    pat = pattern.strip().replace("\\", "/")
    if not pat:
        return False
    if pat.startswith("~"):
        expanded = Path(pat).expanduser().as_posix()
        pat_low = expanded.lower()
        target_low = path_posix.lower()
        if pat_low.endswith("/**"):
            prefix = pat_low[:-3].rstrip("/")
            return target_low == prefix or target_low.startswith(prefix + "/")
        return fnmatch.fnmatch(target_low, pat_low)

    pat_low = pat.lower()
    if rel_posix is not None:
        rel_low = rel_posix.lower()
        if fnmatch.fnmatch(rel_low, pat_low):
            return True
        if pat_low.startswith("**/") and fnmatch.fnmatch(rel_low, pat_low[3:]):
            return True
        if pat_low.startswith("**/") and pat_low.endswith("/**"):
            mid = pat_low[3:-3].strip("/")
            if f"/{mid}/" in f"/{rel_low}/":
                return True

    if "/" not in pat_low and fnmatch.fnmatch(name.lower(), pat_low):
        return True
    if pat_low.startswith("**/") and "/" not in pat_low[3:] and fnmatch.fnmatch(name.lower(), pat_low[3:]):
        return True
    if fnmatch.fnmatch(path_posix.lower(), pat_low):
        return True
    return False


def is_path_denied(
    target: Path | str,
    workspace_root: Path,
    deny_patterns: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Return matching deny pattern if target (or its resolved symlink target) matches any secret/deny rule."""
    patterns = list(DEFAULT_DENY_PATHS) if deny_patterns is None else list(deny_patterns)
    if not patterns:
        return None

    ws = workspace_root.resolve()
    raw_str = str(target).strip()
    if not raw_str:
        return None
    if raw_str.startswith("~"):
        cand_path = Path(raw_str).expanduser()
    else:
        p = Path(raw_str)
        cand_path = p if p.is_absolute() else (ws / p)

    candidates: List[Path] = [cand_path]
    try:
        resolved = cand_path.resolve()
        if resolved != cand_path:
            candidates.append(resolved)
    except Exception:
        pass

    for cand in candidates:
        name = cand.name.lower()
        if name in _SAFE_ENV_TEMPLATES and name not in {p.lower() for p in patterns}:
            continue
        cand_posix = cand.as_posix()
        rel_posix: Optional[str] = None
        try:
            rel_posix = cand.relative_to(ws).as_posix()
        except Exception:
            try:
                rel_posix = cand.resolve().relative_to(ws).as_posix()
            except Exception:
                rel_posix = None
        for pat in patterns:
            if _match_path_pattern(cand_posix, cand.name, rel_posix, pat):
                return pat
    return None


def _extract_mcp_server(tool_name: str) -> Optional[str]:
    if not tool_name.startswith("mcp__"):
        return None
    parts = tool_name.split("__", 2)
    return parts[1] if len(parts) >= 3 and parts[1] else "unknown"


def _toml_quote(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class PermissionManager:
    """Authoritative gatekeeper evaluating tool operations against policy, scopes, deny paths, and MCP trust."""

    def __init__(
        self,
        workspace_root: Path,
        mode: PermissionMode = "ask",
        allow_rules: Optional[Sequence[str]] = None,
        deny_rules: Optional[Sequence[str]] = None,
        deny_paths: Optional[Sequence[str]] = None,
        trusted_mcp_servers: Optional[Sequence[str]] = None,
        security_config: Optional[SecurityConfig] = None,
        load_persisted_rules: bool = True,
    ):
        self.workspace_root = workspace_root.resolve()
        self.mode: PermissionMode = mode
        self.security_config = security_config
        self.cli_allow_rules: List[PermissionRule] = [
            PermissionRule(id=f"c{i + 1}", pattern=r.strip(), scope="cli")
            for i, r in enumerate(allow_rules or [])
            if r and r.strip()
        ]
        self.deny_rules: List[str] = [r.strip() for r in (deny_rules or []) if r and r.strip()]
        self.deny_paths: List[str] = (
            [str(p).strip() for p in deny_paths if str(p).strip()]
            if deny_paths is not None
            else (security_config.effective_deny_paths() if security_config is not None else list(DEFAULT_DENY_PATHS))
        )
        trusted: set[str] = {s.strip() for s in (trusted_mcp_servers or []) if s and s.strip()}
        if security_config is not None:
            trusted.update(s.strip() for s in security_config.trusted_mcp_servers if s and s.strip())
            trusted.update(name for name, cfg in security_config.mcp_servers.items() if cfg.trusted)
        self.trusted_mcp_servers: set[str] = trusted

        self.session_rules: List[PermissionRule] = []
        self.workspace_rules: List[PermissionRule] = []
        self._rule_seq = 0
        if load_persisted_rules:
            self.load_workspace_rules()

    @property
    def allow_rules(self) -> List[str]:
        return [r.pattern for r in self.list_rules()]

    @property
    def permissions_file(self) -> Path:
        return self.workspace_root / ".relay" / "permissions.toml"

    def load_workspace_rules(self) -> None:
        """Load persisted workspace allow rules from .relay/permissions.toml."""
        self.workspace_rules.clear()
        p_file = self.permissions_file
        if not p_file.is_file():
            return
        try:
            data = tomllib.loads(p_file.read_text(encoding="utf-8"))
        except Exception:
            return
        for idx, item in enumerate(data.get("rules") or [], start=1):
            if not isinstance(item, dict):
                continue
            pat = str(item.get("pattern") or "").strip()
            if not pat or not self.is_persistable_pattern(pat):
                continue
            self.workspace_rules.append(
                PermissionRule(
                    id=str(item.get("id") or f"w{idx}"),
                    pattern=pat,
                    scope="workspace",
                    baseline_risk=item.get("baseline_risk"),
                    created_at=str(item.get("created_at") or ""),
                )
            )

    def save_workspace_rules(self) -> None:
        """Persist workspace-scoped allow rules to .relay/permissions.toml."""
        p_file = self.permissions_file
        p_file.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Persisted workspace permission rules (managed by Relay)", ""]
        for r in self.workspace_rules:
            lines.append("[[rules]]")
            lines.append(f"id = {_toml_quote(r.id)}")
            lines.append(f"pattern = {_toml_quote(r.pattern)}")
            lines.append('scope = "workspace"')
            if r.baseline_risk:
                lines.append(f"baseline_risk = {_toml_quote(r.baseline_risk)}")
            if r.created_at:
                lines.append(f"created_at = {_toml_quote(r.created_at)}")
            lines.append("")
        p_file.write_text("\n".join(lines), encoding="utf-8")

    def list_rules(self) -> List[PermissionRule]:
        """Return all active allow rules across CLI, session, and workspace scopes."""
        return [*self.cli_allow_rules, *self.session_rules, *self.workspace_rules]

    def is_persistable_pattern(self, pattern: str) -> bool:
        """Reject persisting destructive, privileged, or deny-path rules."""
        spec = (pattern or "").strip()
        if not spec:
            return False
        if ":" in spec:
            prefix, target = spec.split(":", 1)
            p_low = prefix.strip().lower()
            t_str = target.strip()
            if p_low in ("run_command", "run_tests"):
                risk, _ = CommandPolicy.classify(t_str.replace("*", "safe_arg"))
                if risk in (CommandRisk.DESTRUCTIVE, CommandRisk.PRIVILEGED):
                    return False
            elif p_low in ("read_file", "write_file", "edit_file", "multi_edit", "apply_patch"):
                if is_path_denied(t_str, self.workspace_root, self.deny_paths):
                    return False
        return True

    def derive_rule_signature(
        self,
        tool_name: str,
        category: str,
        arguments: dict,
        tainted: bool = False,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Compute canonical allow-rule signature and whether persistence is permitted."""
        if tainted:
            return False, None, None

        if tool_name in ("run_command", "run_tests"):
            cmd = str(arguments.get("command") or ("pytest" if tool_name == "run_tests" else ""))
            risk, segments = CommandPolicy.classify(cmd)
            if risk in (CommandRisk.DESTRUCTIVE, CommandRisk.PRIVILEGED) or not segments or len(segments) > 1:
                return False, None, risk.value
            tokens = CommandPolicy._tokenize(segments[0])
            core, _ = CommandPolicy._strip_env_and_wrappers(tokens)
            if not core:
                return False, None, risk.value
            exe = core[0].lower()
            if exe in _SUBCOMMAND_EXES and len(core) >= 2 and not core[1].startswith("-"):
                sig = f"{tool_name}:{core[0]} {core[1]} *" if len(core) > 2 else f"{tool_name}:{core[0]} {core[1]}"
            else:
                sig = f"{tool_name}:{core[0]} *" if len(core) > 1 else f"{tool_name}:{core[0]}"
            return True, sig, risk.value

        if tool_name.startswith("mcp__"):
            return True, f"tool:{tool_name}", "mcp"

        path_arg = arguments.get("path") or arguments.get("file")
        if path_arg is not None and str(path_arg).strip():
            ok, resolved, _ = resolve_workspace_path(self.workspace_root, str(path_arg))
            if not ok or resolved is None:
                return False, None, None
            if is_path_denied(resolved, self.workspace_root, self.deny_paths):
                return False, None, None
            rel = resolved.relative_to(self.workspace_root).as_posix()
            return True, f"{tool_name}:{rel}", category

        return False, None, None

    def add_scoped_rule(
        self,
        pattern: str,
        scope: Literal["session", "workspace"],
        baseline_risk: Optional[str] = None,
    ) -> Optional[PermissionRule]:
        """Register a session or persisted workspace allow rule after safety verification."""
        if not self.is_persistable_pattern(pattern):
            return None
        target_list = self.workspace_rules if scope == "workspace" else self.session_rules
        for existing in target_list:
            if existing.pattern == pattern:
                return existing
        self._rule_seq += 1
        prefix = "w" if scope == "workspace" else "s"
        existing_ids = {r.id for r in self.list_rules()}
        idx = self._rule_seq
        while f"{prefix}{idx}" in existing_ids:
            idx += 1
        rule = PermissionRule(
            id=f"{prefix}{idx}",
            pattern=pattern,
            scope=scope,
            baseline_risk=baseline_risk,
        )
        target_list.append(rule)
        if scope == "workspace":
            self.save_workspace_rules()
        return rule

    def revoke_rule(self, identifier: str) -> Optional[PermissionRule]:
        """Revoke a session or workspace rule by ID or exact pattern."""
        target = identifier.strip()
        for lst, is_ws in ((self.session_rules, False), (self.workspace_rules, True)):
            for idx, r in enumerate(lst):
                if r.id == target or r.pattern == target:
                    removed = lst.pop(idx)
                    if is_ws:
                        self.save_workspace_rules()
                    return removed
        return None

    def _matches_single_command_pattern(self, segment: str, pattern: str) -> bool:
        """Structurally match a parsed command segment against an argv/prefix pattern."""
        tokens = CommandPolicy._tokenize(segment)
        core_tokens, _ = CommandPolicy._strip_env_and_wrappers(tokens)
        if not core_tokens:
            return False
        canonical = " ".join(core_tokens).lower()
        pat = pattern.strip().lower()
        return fnmatch.fnmatch(canonical, pat) or canonical == pat

    def _matches_rule(
        self,
        rule: str,
        tool_name: str,
        category: str,
        arguments: dict,
        is_allow: bool,
        baseline_risk: Optional[str] = None,
    ) -> bool:
        """Evaluate whether a structural allow/deny rule matches the tool invocation."""
        spec = rule.strip()
        if not spec:
            return False

        # Tool-scoped rules: e.g. "edit_file:*.py", "run_command:pytest *", "tool:write_file", or exact tool name
        if spec.lower() == tool_name.lower() or spec.lower() == f"tool:{tool_name.lower()}":
            return True

        target_pattern = spec
        if ":" in spec:
            prefix, rest = spec.split(":", 1)
            prefix_low = prefix.strip().lower()
            if prefix_low == "tool" and rest.strip().lower() == tool_name.lower():
                return True
            if prefix_low != tool_name.lower():
                return False
            target_pattern = rest.strip()

        if tool_name in ("run_command", "run_tests"):
            cmd = str(arguments.get("command") or ("pytest" if tool_name == "run_tests" else ""))
            seg_ops = CommandPolicy.split_command_with_ops(cmd)
            if not seg_ops:
                return False
            if is_allow and baseline_risk:
                try:
                    base_enum = CommandRisk(baseline_risk)
                    curr_risk, _ = CommandPolicy.classify(cmd)
                    if _RISK_LEVEL[curr_risk] > _RISK_LEVEL[base_enum]:
                        return False
                except ValueError:
                    pass
            segments = [seg for seg, _ in seg_ops]
            if is_allow:
                # For allow rules, EVERY segment in a compound command must satisfy the pattern
                return all(self._matches_single_command_pattern(seg, target_pattern) for seg in segments)
            return any(self._matches_single_command_pattern(seg, target_pattern) for seg in segments)

        path_arg = arguments.get("path") or arguments.get("file")
        if path_arg:
            ok, resolved, _ = resolve_workspace_path(self.workspace_root, str(path_arg))
            rel = (
                resolved.relative_to(self.workspace_root).as_posix()
                if (ok and resolved is not None)
                else str(path_arg).replace("\\", "/")
            )
            pat = target_pattern.replace("\\", "/")
            if fnmatch.fnmatch(rel.lower(), pat.lower()) or fnmatch.fnmatch(Path(rel).name.lower(), pat.lower()):
                return True

        return False

    def check_file_path(self, target_path: Path) -> bool:
        """Verify target path is strictly within the workspace root (prevent path traversal)."""
        ok, _, _ = resolve_workspace_path(self.workspace_root, str(target_path))
        return ok

    def evaluate_tool_with_details(
        self,
        tool_name: str,
        category: str,  # read, write, execute, git
        arguments: dict,
        tainted: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate tool permission and return structured audit metadata + explanation."""
        target_str = str(arguments.get("command") or arguments.get("path") or arguments.get("file") or "").strip()
        risk_str = category
        if tool_name in ("run_command", "run_tests"):
            cmd = str(arguments.get("command") or ("pytest" if tool_name == "run_tests" else ""))
            cmd_risk, _ = CommandPolicy.classify(cmd)
            risk_str = cmd_risk.value

        action, reason = self._evaluate_base_policy(tool_name, category, arguments, tainted=tainted)

        # Explicit deny_paths & deny_rules win across ALL modes (including full-auto)
        if action != PermissionAction.DENY:
            path_arg = arguments.get("path") or arguments.get("file")
            if path_arg is not None and str(path_arg).strip():
                matched_deny_path = is_path_denied(str(path_arg), self.workspace_root, self.deny_paths)
                if matched_deny_path:
                    deny_reason = f"Access denied: '{path_arg}' matches protected deny rule '{matched_deny_path}'."
                    return {
                        "action": PermissionAction.DENY,
                        "reason": deny_reason,
                        "mode": self.mode,
                        "risk": risk_str,
                        "rule": f"deny_path:{matched_deny_path}",
                        "target": str(path_arg),
                        "explanation": f"Blocked by deny rule '{matched_deny_path}' (applies across all modes including '{self.mode}')",
                    }

        if action != PermissionAction.DENY and self.deny_rules:
            for rule in self.deny_rules:
                if self._matches_rule(rule, tool_name, category, arguments, is_allow=False):
                    deny_reason = f"Blocked by explicit deny rule '{rule}'."
                    return {
                        "action": PermissionAction.DENY,
                        "reason": deny_reason,
                        "mode": self.mode,
                        "risk": risk_str,
                        "rule": f"deny:{rule}",
                        "target": target_str or tool_name,
                        "explanation": f"Blocked by explicit deny rule '{rule}'",
                    }

        # Explicit allow rules (CLI, session, workspace) promote ASK -> ALLOW when session is untainted
        if action == PermissionAction.ASK and not tainted:
            for rule_obj in self.list_rules():
                if self._matches_rule(
                    rule_obj.pattern,
                    tool_name,
                    category,
                    arguments,
                    is_allow=True,
                    baseline_risk=rule_obj.baseline_risk,
                ):
                    return {
                        "action": PermissionAction.ALLOW,
                        "reason": None,
                        "mode": self.mode,
                        "risk": risk_str,
                        "rule": f"{rule_obj.scope}:{rule_obj.id}:{rule_obj.pattern}",
                        "target": target_str or tool_name,
                        "explanation": f"Approved by {rule_obj.scope} rule {rule_obj.id} ('{rule_obj.pattern}')",
                    }

        if action == PermissionAction.DENY:
            explanation = reason or f"Denied in '{self.mode}' mode for '{tool_name}'"
            matched_rule = f"mode:{self.mode}" if self.mode == "plan" else f"policy:{risk_str}"
        elif action == PermissionAction.ASK:
            if tool_name.startswith("mcp__"):
                srv = _extract_mcp_server(tool_name)
                explanation = (
                    f"Tainted session requires approval for MCP server '{srv}'"
                    if tainted
                    else f"Untrusted MCP server '{srv}' requires explicit approval (mode: {self.mode})"
                )
                matched_rule = f"mcp_trust:{srv}"
            elif tool_name in ("run_command", "run_tests"):
                explanation = f"Classified {risk_str} by CommandPolicy: '{target_str}' (mode: {self.mode})"
                matched_rule = f"command_policy:{risk_str}"
            elif tainted:
                explanation = f"Tainted session requires approval for '{tool_name}' ({category})"
                matched_rule = "taint_gating"
            else:
                explanation = f"Mode '{self.mode}' requires confirmation for {category} tool '{tool_name}'"
                matched_rule = f"mode:{self.mode}"
        else:
            if tool_name in ("run_command", "run_tests"):
                explanation = f"Classified {risk_str} by CommandPolicy: '{target_str}' (allowed in '{self.mode}')"
                matched_rule = f"command_policy:{risk_str}"
            else:
                explanation = f"Allowed in '{self.mode}' mode ({category})"
                matched_rule = f"mode:{self.mode}"

        return {
            "action": action,
            "reason": reason,
            "mode": self.mode,
            "risk": risk_str,
            "rule": matched_rule,
            "target": target_str or tool_name,
            "explanation": explanation,
        }

    def evaluate_tool(
        self,
        tool_name: str,
        category: str,  # read, write, execute, git
        arguments: dict,
        tainted: bool = False,
    ) -> Tuple[PermissionAction, Optional[str]]:
        """Determine whether tool invocation is allowed, needs human approval, or is denied."""
        details = self.evaluate_tool_with_details(tool_name, category, arguments, tainted=tainted)
        return details["action"], details["reason"]

    def _evaluate_base_policy(
        self,
        tool_name: str,
        category: str,  # read, write, execute, git
        arguments: dict,
        tainted: bool = False,
    ) -> Tuple[PermissionAction, Optional[str]]:
        """Evaluate baseline mode/path/command policy before explicit rule overrides."""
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

        # 3. MCP trust policy (default all untrusted MCP servers to ASK regardless of mode;
        # even trusted MCP servers still require ASK when session is tainted)
        if tool_name.startswith("mcp__"):
            srv = _extract_mcp_server(tool_name)
            if tainted:
                return (
                    PermissionAction.ASK,
                    f"Tainted session: MCP server '{srv}' tool '{tool_name}' requires explicit approval.",
                )
            if srv not in self.trusted_mcp_servers:
                return (
                    PermissionAction.ASK,
                    f"MCP server '{srv}' is not marked trusted; approve '{tool_name}'?",
                )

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
