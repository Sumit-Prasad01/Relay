"""Configurable lifecycle HookDispatcher with workspace trust gating, scrubbed env, and bounded I/O (Harness Phase 10.1)."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from Relay.integrations.trust import TrustStore, compute_sha256_bytes
from Relay.security.sandbox import NON_INTERACTIVE_ENV
from Relay.utils.logging import get_logger, redact_secrets
from Relay.utils.platform import terminate_process_tree

logger = get_logger(__name__)

MAX_HOOK_OUTPUT_BYTES = 16_384

_SECRET_ENV_RE = re.compile(
    r"(?:API[_-]?KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH|PRIVATE[_-]?KEY)",
    re.IGNORECASE,
)


class HookType(str, Enum):
    SESSION_START = "session_start"
    USER_PROMPT_SUBMIT = "user_prompt_submit"
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    PERMISSION_REQUEST = "permission_request"
    PRE_COMPACT = "pre_compact"
    STOP = "stop"
    # Backward-compatible aliases
    SESSION_END = "session_end"
    PRE_TOOL_EXECUTE = "pre_tool_execute"
    POST_TOOL_EXECUTE = "post_tool_execute"
    PRE_FILE_MODIFY = "pre_file_modify"
    POST_FILE_MODIFY = "post_file_modify"


_HOOK_ALIASES: Dict[str, str] = {
    "pre_tool_execute": "pre_tool_use",
    "post_tool_execute": "post_tool_use",
}


def _canonical_event_name(hook_type: HookType | str) -> str:
    raw = hook_type.value if isinstance(hook_type, HookType) else str(hook_type).strip().lower()
    return _HOOK_ALIASES.get(raw, raw)


def _coerce_hook_type(raw: str) -> HookType:
    low = (raw or "").strip().lower()
    for member in HookType:
        if member.value == low:
            return member
    canon = _HOOK_ALIASES.get(low, low)
    for member in HookType:
        if member.value == canon:
            return member
    raise ValueError(f"Unsupported hook event '{raw}'")


@dataclass
class HookConfig:
    hook_type: HookType
    command: str
    timeout_seconds: int = 15
    matcher: Optional[str] = None
    source: str = "programmatic"  # "programmatic" | "workspace"


@dataclass
class HookOutcome:
    blocked: bool = False
    reason: Optional[str] = None
    updated_arguments: Optional[Dict[str, Any]] = None
    additional_context: Optional[str] = None
    tainted: bool = False
    timed_out: bool = False
    results: List[Dict[str, Any]] = field(default_factory=list)


class HookDispatcher:
    """Executes lifecycle hooks with scrubbed env, timeouts, bounded output, and repo trust verification.

    Note: Trusted hooks execute inside the workspace under the user's host account with provider/secret
    environment variables removed (`_SECRET_ENV_RE`), closed/JSON-fed stdin, and process-tree timeout cleanup.
    """

    def __init__(
        self,
        workspace_root: Path,
        hooks: Optional[List[HookConfig]] = None,
        trust_store: Optional[TrustStore] = None,
        trust_prompter: Optional[Callable[[str, str], Any]] = None,
        max_output_bytes: int = MAX_HOOK_OUTPUT_BYTES,
    ):
        self.workspace_root = workspace_root.resolve()
        self.hooks = list(hooks or [])
        self.trust_store = trust_store or TrustStore()
        self.trust_prompter = trust_prompter
        self.max_output_bytes = max_output_bytes
        self._workspace_hooks_hash: Optional[str] = None

    @classmethod
    def from_workspace(
        cls,
        workspace_root: Path,
        config: Optional[Any] = None,
        trust_store: Optional[TrustStore] = None,
        trust_prompter: Optional[Callable[[str, str], Any]] = None,
    ) -> "HookDispatcher":
        dispatcher = cls(
            workspace_root=workspace_root,
            trust_store=trust_store,
            trust_prompter=trust_prompter,
        )
        dispatcher.load_workspace_hooks(config=config)
        return dispatcher

    def load_workspace_hooks(self, config: Optional[Any] = None) -> List[HookConfig]:
        """Discover project-level hooks from .relay/hooks.toml and workspace [hooks] config."""
        discovered: List[HookConfig] = []
        hash_chunks: List[bytes] = []

        hooks_toml = self.workspace_root / ".relay" / "hooks.toml"
        if hooks_toml.is_file():
            try:
                raw_bytes = hooks_toml.read_bytes()
                data = tomllib.loads(raw_bytes.decode("utf-8"))
                hash_chunks.append(b"hooks.toml:" + raw_bytes)
                for item in data.get("hooks") or []:
                    if isinstance(item, dict) and item.get("command") and (item.get("event") or item.get("type")):
                        try:
                            ht = _coerce_hook_type(str(item.get("event") or item.get("type")))
                            discovered.append(
                                HookConfig(
                                    hook_type=ht,
                                    command=str(item["command"]),
                                    timeout_seconds=max(1, min(60, int(item.get("timeout_seconds", 15)))),
                                    matcher=str(item["matcher"]).strip() if item.get("matcher") else None,
                                    source="workspace",
                                )
                            )
                        except ValueError:
                            logger.warning(f"Ignoring invalid hook event in {hooks_toml}: {item}")
            except Exception as e:
                logger.warning(f"Failed to load {hooks_toml}: {e}")

        if config is not None:
            hooks_cfg = getattr(config, "hooks", None)
            if hooks_cfg is not None and getattr(hooks_cfg, "enabled", True):
                for rule in getattr(hooks_cfg, "rules", []) or []:
                    try:
                        ht = _coerce_hook_type(rule.event)
                        discovered.append(
                            HookConfig(
                                hook_type=ht,
                                command=rule.command,
                                timeout_seconds=rule.timeout_seconds,
                                matcher=rule.matcher,
                                source="workspace",
                            )
                        )
                        hash_chunks.append(
                            json.dumps(
                                {
                                    "event": rule.event,
                                    "command": rule.command,
                                    "timeout": rule.timeout_seconds,
                                    "matcher": rule.matcher,
                                },
                                sort_keys=True,
                            ).encode("utf-8")
                        )
                    except ValueError:
                        logger.warning(f"Ignoring invalid hook event in config.hooks: {rule.event}")

        self.hooks = [h for h in self.hooks if h.source != "workspace"] + discovered
        self._workspace_hooks_hash = compute_sha256_bytes(hash_chunks) if discovered else None
        return discovered

    def _build_hook_env(self, context: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        env: Dict[str, str] = {}
        for k, v in os.environ.items():
            if _SECRET_ENV_RE.search(k):
                continue
            env[k] = v
        for k, v in NON_INTERACTIVE_ENV.items():
            env[k] = v
        env["RELAY_WORKSPACE"] = str(self.workspace_root)
        if context:
            for k, v in context.items():
                key_name = f"RELAY_HOOK_{str(k).upper()}"
                if not _SECRET_ENV_RE.search(str(k)):
                    env[key_name] = redact_secrets(str(v))
        return env

    @staticmethod
    def _matches_hook(hook: HookConfig, hook_type: HookType, tool_name: Optional[str]) -> bool:
        if _canonical_event_name(hook.hook_type) != _canonical_event_name(hook_type):
            return False
        if hook.matcher and tool_name:
            return fnmatch.fnmatch(tool_name, hook.matcher) or bool(re.search(hook.matcher, tool_name))
        if hook.matcher and not tool_name:
            return False
        return True

    def _ensure_workspace_trusted(self, workspace_hooks: List[HookConfig]) -> bool:
        if not workspace_hooks:
            return True
        if not self._workspace_hooks_hash:
            chunks = [
                json.dumps(
                    {
                        "event": h.hook_type.value,
                        "command": h.command,
                        "timeout": h.timeout_seconds,
                        "matcher": h.matcher,
                    },
                    sort_keys=True,
                ).encode("utf-8")
                for h in workspace_hooks
            ]
            self._workspace_hooks_hash = compute_sha256_bytes(chunks)
        cmds_preview = "; ".join(f"{h.hook_type.value}: {h.command[:50]}" for h in workspace_hooks[:3])
        return self.trust_store.ensure_trusted(
            kind="hooks",
            workspace_root=self.workspace_root,
            content_hash=self._workspace_hooks_hash,
            summary=f"Hooks ({len(workspace_hooks)}): {cmds_preview}",
            prompter=self.trust_prompter,
        )

    def _run_hook_subprocess(
        self,
        hook: HookConfig,
        hook_type: HookType,
        env: Dict[str, str],
        stdin_json: str,
    ) -> Dict[str, Any]:
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(
            hook.command,
            shell=True,
            cwd=self.workspace_root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=(sys.platform != "win32"),
            creationflags=creationflags,
        )
        timed_out = False
        try:
            stdout_raw, stderr_raw = proc.communicate(input=stdin_json, timeout=hook.timeout_seconds)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process_tree(proc.pid)
            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=2)
            except Exception:
                stdout_raw, stderr_raw = "", ""
            rc = -1

        def _cap(text: str) -> str:
            raw_b = (text or "").encode("utf-8", errors="replace")
            if len(raw_b) > self.max_output_bytes:
                raw_b = raw_b[: self.max_output_bytes]
                return redact_secrets(raw_b.decode("utf-8", errors="replace")) + "\n[hook output truncated]"
            return redact_secrets(text or "")

        return {
            "command": hook.command,
            "source": hook.source,
            "event": _canonical_event_name(hook_type),
            "exit_code": rc,
            "timed_out": timed_out,
            "stdout": _cap(stdout_raw),
            "stderr": _cap(stderr_raw),
        }

    def dispatch(
        self,
        hook_type: HookType | str,
        context: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> HookOutcome:
        """Execute matching hooks safely, enforcing workspace trust, blocking/modifying args, and tainting output."""
        resolved_type = _coerce_hook_type(hook_type.value if isinstance(hook_type, HookType) else str(hook_type))
        canon_event = _canonical_event_name(resolved_type)
        tool_name = str((payload or context or {}).get("tool") or (payload or context or {}).get("tool_name") or "").strip() or None

        matching = [h for h in self.hooks if self._matches_hook(h, resolved_type, tool_name)]
        if not matching:
            return HookOutcome()

        ws_matching = [h for h in matching if h.source == "workspace"]
        ws_trusted = self._ensure_workspace_trusted(ws_matching) if ws_matching else True

        outcome = HookOutcome()
        env = self._build_hook_env(context)
        stdin_payload = json.dumps(
            {
                "event": canon_event,
                "context": context or {},
                "payload": payload or {},
            }
        )
        added_contexts: List[str] = []

        for h in matching:
            if h.source == "workspace" and not ws_trusted:
                logger.warning(f"Skipping untrusted workspace hook '{canon_event}': {h.command}")
                outcome.results.append({"command": h.command, "skipped_untrusted": True})
                continue

            try:
                res = self._run_hook_subprocess(h, resolved_type, env, stdin_payload)
            except Exception as e:
                logger.warning(f"Failed to execute hook {canon_event}: {e}")
                outcome.results.append({"command": h.command, "error": redact_secrets(str(e))})
                continue

            outcome.results.append(res)
            if res["timed_out"]:
                outcome.timed_out = True
                logger.warning(f"Hook {canon_event} timed out after {h.timeout_seconds}s")
                continue

            stdout_str = (res["stdout"] or "").strip()
            parsed_json: Optional[Dict[str, Any]] = None
            if stdout_str.startswith("{") and stdout_str.endswith("}"):
                try:
                    cand = json.loads(stdout_str)
                    if isinstance(cand, dict):
                        parsed_json = cand
                except Exception:
                    parsed_json = None

            if canon_event == "pre_tool_use":
                if parsed_json is not None:
                    dec = str(parsed_json.get("decision") or "").lower()
                    if dec in ("block", "deny") or parsed_json.get("allow") is False:
                        outcome.blocked = True
                        outcome.reason = str(parsed_json.get("reason") or "Blocked by pre_tool_use hook")
                        break
                    upd = parsed_json.get("updated_arguments")
                    if upd is None:
                        upd = parsed_json.get("arguments")
                    if isinstance(upd, dict):
                        outcome.updated_arguments = dict(upd)
                if res["exit_code"] != 0:
                    outcome.blocked = True
                    outcome.reason = (
                        res["stderr"].strip()
                        or stdout_str
                        or f"Blocked by pre_tool_use hook (exit code {res['exit_code']})"
                    )
                    break

            elif canon_event == "user_prompt_submit":
                if parsed_json is not None:
                    dec = str(parsed_json.get("decision") or "").lower()
                    if dec in ("block", "deny") or parsed_json.get("allow") is False or res["exit_code"] != 0:
                        outcome.blocked = True
                        outcome.reason = str(parsed_json.get("reason") or res["stderr"].strip() or "Blocked by user_prompt_submit hook")
                        break
                    ctx_txt = parsed_json.get("additional_context")
                    if isinstance(ctx_txt, str) and ctx_txt.strip():
                        added_contexts.append(redact_secrets(ctx_txt.strip()))
                elif stdout_str and res["exit_code"] == 0:
                    added_contexts.append(stdout_str)

            elif canon_event == "post_tool_use":
                ctx_txt = None
                if parsed_json is not None:
                    raw_c = parsed_json.get("additional_context")
                    if isinstance(raw_c, str) and raw_c.strip():
                        ctx_txt = redact_secrets(raw_c.strip())
                elif stdout_str and res["exit_code"] == 0:
                    ctx_txt = stdout_str
                if ctx_txt:
                    added_contexts.append(ctx_txt)

            elif res["exit_code"] != 0:
                logger.warning(f"Hook {canon_event} exited with status {res['exit_code']}: {res['stderr']}")

        if added_contexts:
            combined = "\n".join(added_contexts)
            outcome.additional_context = f'<hook_output event="{canon_event}" trust="untrusted">\n{combined}\n</hook_output>'
            outcome.tainted = True

        return outcome

    def execute_hook(
        self,
        hook_type: HookType | str,
        context: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> HookOutcome:
        """Backward-compatible wrapper delegating to dispatch()."""
        return self.dispatch(hook_type=hook_type, context=context, payload=payload)


# Alias matching Harness Phase 10 specification & existing tests
HookManager = HookDispatcher
