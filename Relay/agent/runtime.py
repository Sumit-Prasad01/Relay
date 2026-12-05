"""Agent runtime orchestrator managing session lifecycle, permissions, and execution (Section 7.1)."""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from Relay.agent.events import AgentEvent
from Relay.agent.loop import AgentLoop
from Relay.agent.messages import deserialize_from_storage, validate_and_repair_history
from Relay.agent.state import AgentState
from Relay.app import AppContext, create_app_context
from Relay.context.builder import ContextBuilder
from Relay.context.tokenizer import TokenBudget
from Relay.providers.base import ModelMessage
from Relay.integrations.hooks import HookDispatcher, HookType
from Relay.providers.factory import create_provider
from Relay.security.permissions import PermissionManager
from Relay.security.sandbox import BackgroundProcessManager
from Relay.security.snapshots import SnapshotManager
from Relay.tools.mcp.manager import MCPManager
from Relay.tools.registry import create_default_registry


@dataclass
class UndoReport:
    """Result or dry-run preview of an /undo or /rewind file rollback operation."""

    ok: bool
    reverted_files: List[str] = field(default_factory=list)
    deleted_files: List[str] = field(default_factory=list)
    conflicts: List[Dict[str, str]] = field(default_factory=list)
    diffs: Dict[str, str] = field(default_factory=dict)
    target_turn: Optional[int] = None
    rewound_messages: int = 0
    message: str = ""


class AgentRuntime:
    """Coordinates session lifecycle, tool registries, permission manager, and agent execution."""

    def __init__(
        self,
        app_context: Optional[AppContext] = None,
        workspace_root: Optional[Path] = None,
        permission_manager: Optional[PermissionManager] = None,
    ):
        self.app_context = app_context or create_app_context(workspace_root=workspace_root)
        self.workspace_root = self.app_context.workspace_root
        self.config = self.app_context.config

        # 1. Security and permissions
        self.permission_manager = permission_manager or PermissionManager(
            mode=self.config.permission_mode,
            workspace_root=self.workspace_root,
            security_config=self.config.security,
        )

        # 2. Tool registry & configured MCP servers
        self.tool_registry = create_default_registry(permission_manager=self.permission_manager)
        for srv_name, srv_cfg in self.config.mcp.servers.items():
            if srv_cfg.trusted:
                self.permission_manager.trusted_mcp_servers.add(srv_name)
        self.mcp_manager = MCPManager(self.workspace_root)
        if self.config.mcp.servers:
            self.mcp_manager.attach_from_config(self.tool_registry, self.config.mcp)

        # 3. Context builder
        budget = TokenBudget(
            max_context_tokens=self.config.agent.max_context_tokens,
            discovery_max_pct=self.config.context.discovery_max_pct,
            discovery_max_tokens=self.config.context.discovery_max_tokens,
            retrieval_max_pct=self.config.context.retrieval_max_pct,
            retrieval_max_tokens=self.config.context.retrieval_max_tokens,
        )
        self.context_builder = ContextBuilder(
            workspace_root=self.workspace_root,
            budget=budget,
            elision_config=self.config.context.elision,
            context_config=self.config.context,
        )

        # 4. Snapshots & session background processes
        self.snapshots = SnapshotManager(workspace_root=self.workspace_root)
        self.background_manager = BackgroundProcessManager(
            workspace_root=self.workspace_root,
            max_buffer_bytes=self.config.terminal.background_buffer_bytes,
        )
        self.hook_dispatcher = HookDispatcher.from_workspace(self.workspace_root, config=self.config)

        # 5. Base system prompt
        prompts_dir = Path(__file__).parent / "prompts"
        sys_path = prompts_dir / "system.md"
        if sys_path.is_file():
            self.base_system_prompt = sys_path.read_text(encoding="utf-8")
        else:
            self.base_system_prompt = "You are Relay, an autonomous AI software engineering agent."

    def create_session(
        self,
        title: str = "New session",
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> AgentState:
        """Create a new persistent conversation session."""
        selected_provider = provider or self.config.default_provider
        p_cfg = self.config.providers.get(selected_provider)
        selected_model = model or (p_cfg.model if p_cfg and p_cfg.model else self.config.default_model)

        session_id = self.app_context.session_store.create_session(
            workspace=self.workspace_root,
            provider=selected_provider,
            model=selected_model,
            title=title,
        )

        self.app_context.event_store.record_event(
            event_type="session_started",
            payload={
                "provider": selected_provider,
                "model": selected_model,
                "title": title,
                "workspace": str(self.workspace_root),
            },
            session_id=session_id,
        )
        self.hook_dispatcher.dispatch(
            HookType.SESSION_START,
            context={"session_id": session_id, "provider": selected_provider, "model": selected_model},
        )

        return AgentState(
            session_id=session_id,
            workspace_root=self.workspace_root,
            provider_name=selected_provider,
            model_name=selected_model,
        )

    def resume_session(self, session_id: str) -> AgentState:
        """Load an existing session, applying latest active compaction summary and repairing dangling tool calls."""
        session_data = self.app_context.session_store.get_session(session_id)
        if not session_data:
            raise ValueError(f"Session with ID '{session_id}' not found.")

        raw_messages = self.app_context.session_store.get_messages(session_id)
        todos: list[dict[str, str]] = []
        latest_compaction: Optional[Dict[str, Any]] = None
        git_safety_ref: Optional[str] = None
        subagent_prompt_tokens = 0
        subagent_completion_tokens = 0
        subagent_total_tokens = 0
        subagent_runs_count = 0
        last_permission_decision: Optional[Dict[str, Any]] = None
        for ev in self.app_context.event_store.list_events_for_session(session_id):
            ev_type = ev.get("event_type")
            payload = ev.get("payload") or {}
            if ev_type == "todo_updated" and isinstance(payload.get("todos"), list):
                todos = [dict(t) for t in payload["todos"]]
            elif ev_type == "compaction" and payload.get("summary"):
                latest_compaction = payload
            elif ev_type == "rewind":
                # Invalidate compactions/todos captured prior to a rewind boundary
                latest_compaction = None
                if isinstance(payload.get("todos"), list):
                    todos = [dict(t) for t in payload["todos"]]
            elif ev_type == "git_safety_ref_created" and payload.get("ref"):
                git_safety_ref = str(payload["ref"])
            elif ev_type == "subagent_completed":
                p_tok = int(payload.get("prompt_tokens", 0) or 0)
                c_tok = int(payload.get("completion_tokens", 0) or 0)
                subagent_prompt_tokens += p_tok
                subagent_completion_tokens += c_tok
                subagent_total_tokens += p_tok + c_tok
                subagent_runs_count += 1
            elif ev_type == "permission_decision" and isinstance(payload, dict):
                last_permission_decision = dict(payload)

        if latest_compaction is not None:
            cut_seq = latest_compaction.get("compacted_up_to_sequence")
            tail_rows = (
                [m for m in raw_messages if m["sequence"] > int(cut_seq)]
                if cut_seq is not None
                else []
            )
            messages = [
                ModelMessage(role="user", content=str(latest_compaction["summary"])),
                *[deserialize_from_storage(m) for m in tail_rows],
            ]
        else:
            messages = [deserialize_from_storage(m) for m in raw_messages]

        messages, repaired = validate_and_repair_history(messages, strict=False)
        if repaired > 0:
            self.app_context.event_store.record_event(
                event_type="history_repaired",
                payload={"repaired_entries": repaired},
                session_id=session_id,
            )

        state = AgentState(
            session_id=session_id,
            workspace_root=Path(session_data["workspace"]),
            provider_name=session_data["provider"],
            model_name=session_data["model"],
            messages=messages,
            turn_count=len([m for m in raw_messages if m.get("role") == "user"]),
            todos=todos,
            git_safety_ref=git_safety_ref,
            subagent_prompt_tokens_used=subagent_prompt_tokens,
            subagent_completion_tokens_used=subagent_completion_tokens,
            subagent_total_tokens_used=subagent_total_tokens,
            subagent_runs_count=subagent_runs_count,
            last_permission_decision=last_permission_decision,
        )
        return state

    async def run_turn(
        self,
        state: AgentState,
        user_input: str,
    ) -> AsyncIterator[AgentEvent]:
        """Run an execution turn on the given session state."""
        p_cfg = self.config.providers.get(state.provider_name)
        provider = create_provider(
            name=state.provider_name,
            config=p_cfg,
            capability_overrides=self.config.capabilities,
        )

        loop = AgentLoop(
            provider=provider,
            tool_registry=self.tool_registry,
            context_builder=self.context_builder,
            session_store=self.app_context.session_store,
            event_store=self.app_context.event_store,
            config=self.config,
            base_system_prompt=self.base_system_prompt,
            background_manager=self.background_manager,
            hook_dispatcher=self.hook_dispatcher,
        )

        try:
            async for event in loop.run_turn(state=state, user_input=user_input):
                yield event
        finally:
            if hasattr(provider, "aclose"):
                await provider.aclose()

    def cancel(self, state: AgentState) -> None:
        """Signal cancellation for an active state and stop any running background processes."""
        state.is_cancelled = True
        self.background_manager.stop_all()

    def shutdown(self) -> None:
        """Clean up session background processes and MCP child processes."""
        self.background_manager.stop_all()
        self.mcp_manager.shutdown()

    def get_diff(self) -> str:
        """Produce working tree unified diff via git."""
        try:
            res = subprocess.run(
                ["git", "diff"],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            return res.stdout.strip()
        except Exception:
            return ""

    def _plan_and_apply_undo(
        self,
        session_id: str,
        min_turn: Optional[int] = None,
        force: bool = False,
        apply: bool = True,
    ) -> UndoReport:
        """Preview or revert file changes for either the latest active turn or turns >= min_turn."""
        changes = self.app_context.session_store.get_file_changes(session_id, include_undone=False)
        if not changes:
            return UndoReport(ok=False, message="No active file changes recorded in this session to undo.")

        if min_turn is None:
            target_turn = max(int(c.get("turn", 0)) for c in changes)
            selected = [c for c in changes if int(c.get("turn", 0)) == target_turn]
        else:
            target_turn = int(min_turn)
            selected = [c for c in changes if int(c.get("turn", 0)) >= target_turn]
            if not selected:
                return UndoReport(
                    ok=True,
                    target_turn=target_turn,
                    message=f"No file changes recorded from turn {target_turn} onward.",
                )

        # Group changes per path in chronological order to get initial before_hash & latest after_hash
        by_path: Dict[str, List[Dict[str, Any]]] = {}
        for rec in selected:
            by_path.setdefault(rec["path"], []).append(rec)

        ws = self.workspace_root.resolve()
        conflicts: List[Dict[str, str]] = []
        diffs: Dict[str, str] = {}
        planned_actions: List[tuple[str, Path, Optional[str]]] = []

        for rel_path, group in by_path.items():
            abs_path = (ws / rel_path).resolve()
            if abs_path != ws and not abs_path.is_relative_to(ws):
                conflicts.append({"path": rel_path, "reason": "Path escapes workspace root", "diff": ""})
                continue

            before_hash = group[0].get("before_hash")
            after_hash = group[-1].get("after_hash")
            current_hash = SnapshotManager.file_sha256(abs_path)

            before_bytes = self.snapshots.load_blob(before_hash) if before_hash else None
            if before_hash and before_bytes is None:
                conflicts.append({"path": rel_path, "reason": "Snapshot blob missing from .relay/snapshots", "diff": ""})
                continue

            current_text = abs_path.read_bytes().decode("utf-8", errors="replace") if abs_path.is_file() else ""
            before_text = before_bytes.decode("utf-8", errors="replace") if before_bytes is not None else ""
            diffs[rel_path] = SnapshotManager.create_diff(current_text, before_text, rel_path)

            if current_hash != after_hash and not force:
                after_bytes = self.snapshots.load_blob(after_hash) if after_hash else None
                expected_after = after_bytes.decode("utf-8", errors="replace") if after_bytes is not None else ""
                conflict_diff = SnapshotManager.create_diff(expected_after, current_text, rel_path)
                conflicts.append(
                    {
                        "path": rel_path,
                        "reason": "File was modified externally since Relay wrote it.",
                        "diff": conflict_diff,
                    }
                )
                continue

            planned_actions.append((rel_path, abs_path, before_hash))

        if conflicts and not force:
            return UndoReport(
                ok=False,
                conflicts=conflicts,
                diffs=diffs,
                target_turn=target_turn,
                message="Undo blocked due to external modifications; pass --force to overwrite.",
            )

        if not apply:
            return UndoReport(
                ok=True,
                diffs=diffs,
                target_turn=target_turn,
                message=f"Ready to revert {len(planned_actions)} file(s) from turn {target_turn}.",
            )

        reverted: List[str] = []
        deleted: List[str] = []
        for rel_path, abs_path, before_hash in planned_actions:
            if before_hash is None:
                if abs_path.exists():
                    abs_path.unlink()
                deleted.append(rel_path)
            else:
                raw = self.snapshots.load_blob(before_hash)
                if raw is None:
                    continue
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                abs_path.write_bytes(raw)
                reverted.append(rel_path)

        self.app_context.session_store.mark_file_changes_undone([c["id"] for c in selected])
        self.app_context.event_store.record_event(
            event_type="undo",
            payload={
                "target_turn": target_turn,
                "reverted_files": reverted,
                "deleted_files": deleted,
                "force": force,
            },
            session_id=session_id,
        )
        return UndoReport(
            ok=True,
            reverted_files=reverted,
            deleted_files=deleted,
            diffs=diffs,
            target_turn=target_turn,
            message=f"Reverted {len(reverted)} file(s) and deleted {len(deleted)} newly created file(s).",
        )

    def preview_undo(self, session_id: str, target_turn: Optional[int] = None) -> UndoReport:
        """Compute diff preview and external-modification check without modifying files."""
        return self._plan_and_apply_undo(session_id, min_turn=target_turn, force=False, apply=False)

    def undo_last_turn(self, session_id: str, force: bool = False) -> UndoReport:
        """Revert all file changes from the most recent active turn in the session."""
        return self._plan_and_apply_undo(session_id, min_turn=None, force=force, apply=True)

    def rewind_to_turn(
        self,
        session_id: str,
        target_turn: int,
        state: Optional[AgentState] = None,
        force: bool = False,
    ) -> UndoReport:
        """Revert file changes from turn `target_turn` onward and flag abandoned tail rewound in SQLite."""
        if target_turn < 1:
            return UndoReport(ok=False, message="Turn number for /rewind must be >= 1.")

        report = self._plan_and_apply_undo(session_id, min_turn=target_turn, force=force, apply=True)
        if not report.ok:
            return report

        rewound_rows = self.app_context.session_store.mark_messages_rewound_from_turn(session_id, target_turn)
        report.rewound_messages = rewound_rows
        self.app_context.event_store.record_event(
            event_type="rewind",
            payload={"target_turn": target_turn, "rewound_messages": rewound_rows},
            session_id=session_id,
        )
        if state is not None:
            resumed = self.resume_session(session_id)
            state.messages = resumed.messages
            state.turn_count = resumed.turn_count
            state.last_compaction_iteration = None
        report.message = (
            f"Rewound to before turn {target_turn} ({report.rewound_messages} message(s) archived as rewound; "
            f"{len(report.reverted_files)} reverted, {len(report.deleted_files)} deleted)."
        )
        return report

    def summarize_changes(self, state: AgentState) -> Dict[str, Any]:
        """Summarize modifications, commands, denials, safety ref, and resource usage for a completed task."""
        return {
            "session_id": state.session_id,
            "turns": state.turn_count,
            "iterations": state.iteration_count,
            "changed_files": list(state.changed_files),
            "commands_run": list(state.commands_run),
            "denied_actions": [dict(d) for d in state.denied_actions],
            "git_safety_ref": state.git_safety_ref,
            "tokens": {
                "prompt": state.prompt_tokens_used,
                "completion": state.completion_tokens_used,
                "total": state.total_tokens_used,
                "cached": state.cached_tokens_used,
                "context": state.context_tokens,
                "turn_spend": state.turn_spend_tokens,
                "subagent_total": state.subagent_total_tokens_used,
            },
            "finish_reason": state.finish_reason,
            "diff": self.get_diff(),
        }
