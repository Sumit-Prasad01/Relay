"""Core agent execution loop with streaming, tool dispatch, and eventing (Section 7.2)."""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from Relay.agent.events import AgentEvent
from Relay.agent.messages import (
    assistant_message,
    serialize_for_storage,
    tool_result_message,
    user_message,
    validate_and_repair_history,
)
from Relay.agent.retries import RetryPolicy, is_transient_error
from Relay.agent.state import AgentState
from Relay.agent.stop_conditions import StopConditionEvaluator
from Relay.config.schemas import ElisionConfig, RootConfig, ToolLimitsConfig
from Relay.context.builder import ContextBuilder
from Relay.context.compaction import CompactionResult, ContextCompactor
from Relay.context.elision import ElisionState
from Relay.context.project import ProjectDiscovery
from Relay.context.tokenizer import TokenEstimator
from Relay.providers.base import LLMProvider, ModelRequest, ToolCall, UsageInfo
from Relay.providers.factory import create_provider
from Relay.security.command_policy import CommandPolicy, CommandRisk
from Relay.security.injection import detect_prompt_injection, is_untrusted_source
from Relay.security.permissions import PermissionAction
from Relay.security.snapshots import SnapshotManager
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.output_limits import looks_like_test_command
from Relay.tools.registry import ToolRegistry
from Relay.utils.errors import ContextOverflowError
from Relay.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolExecutionContext:
    """Runtime context passed into tool execution."""

    workspace_root: Path
    session_id: str
    session_store: SessionStore
    snapshots: SnapshotManager
    tool_limits: Optional[ToolLimitsConfig] = None
    tainted: bool = False
    strict_argument_validation: bool = True
    read_file_hashes: Optional[Dict[str, str]] = None
    read_before_edit_guard: str = "off"
    post_edit_syntax_check: bool = True
    permission_mode: str = "ask"
    todos: Optional[List[Dict[str, str]]] = None
    turn_number: int = 0
    event_store: Optional[EventStore] = None
    deny_paths: Optional[List[str]] = None
    redact_tool_secrets: bool = True
    model_name: Optional[str] = None
    delegation_depth: int = 0
    subagent_role: Optional[str] = None
    correlation_id: Optional[str] = None
    parent_correlation_id: Optional[str] = None
    last_permission_decision: Optional[Dict[str, Any]] = None
    background_manager: Optional[Any] = None
    sandbox: Optional[Any] = None
    default_command_timeout_seconds: int = 120
    max_command_timeout_seconds: int = 600
    hook_dispatcher: Optional[Any] = None


class AgentLoop:
    """Orchestrates an agent turn by cycling between model generation and tool execution."""

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry,
        context_builder: ContextBuilder,
        session_store: SessionStore,
        event_store: EventStore,
        config: RootConfig,
        base_system_prompt: str,
        retry_policy: Optional[RetryPolicy] = None,
        delegation_depth: int = 0,
        subagent_role: Optional[str] = None,
        background_manager: Optional[Any] = None,
        parent_correlation_id: Optional[str] = None,
        hook_dispatcher: Optional[Any] = None,
    ):
        self.provider = provider
        self.tool_registry = tool_registry
        self.context_builder = context_builder
        self.session_store = session_store
        self.event_store = event_store
        self.config = config
        self.base_system_prompt = base_system_prompt
        self.retry_policy = retry_policy or RetryPolicy()
        self.delegation_depth = delegation_depth
        self.subagent_role = subagent_role
        self.background_manager = background_manager
        self.parent_correlation_id = parent_correlation_id
        self.hook_dispatcher = hook_dispatcher

    async def run_turn(
        self,
        state: AgentState,
        user_input: str,
    ) -> AsyncIterator[AgentEvent]:
        """Execute a full turn for user input, streaming events as progress occurs."""
        state.turn_count += 1
        state.reset_turn_spend()
        state.clear_taint()
        turn_start_time = time.time()
        turn_tool_calls = 0
        turn_correlation_id = f"turn_{state.turn_count}_{uuid.uuid4().hex[:8]}"
        turn_prompt_tokens = 0
        turn_completion_tokens = 0
        turn_cached_tokens = 0
        turn_commands_run: List[str] = []
        turn_denied_start = len(state.denied_actions)
        stop_reason = "completed"
        stop_message = "Turn completed cleanly."

        def _record_trace(event_type: str, payload: Dict[str, Any]) -> None:
            self.event_store.record_event(
                event_type=event_type,
                payload=payload,
                session_id=state.session_id,
                correlation_id=turn_correlation_id,
                parent_correlation_id=self.parent_correlation_id,
            )

        # 1. Record and append user message
        u_msg = user_message(user_input)
        state.messages.append(u_msg)
        stored_dict = serialize_for_storage(u_msg)
        self.session_store.append_message(
            session_id=state.session_id,
            role=stored_dict["role"],
            content=stored_dict["content"],
            raw_payload=stored_dict["raw_payload"],
        )

        yield AgentEvent(
            event_type="turn_started",
            session_id=state.session_id,
            turn=state.turn_count,
            message=f"Turn {state.turn_count} started",
        )

        perm_mode = (
            self.tool_registry.permission_manager.mode
            if self.tool_registry.permission_manager is not None
            else self.config.permission_mode
        )
        from Relay.integrations.hooks import HookDispatcher, HookType

        active_hooks = self.hook_dispatcher or HookDispatcher.from_workspace(
            state.workspace_root,
            config=self.config,
        )
        prompt_hook_out = active_hooks.dispatch(
            HookType.USER_PROMPT_SUBMIT,
            context={"session_id": state.session_id, "turn": state.turn_count},
            payload={"prompt": user_input},
        )
        if prompt_hook_out.blocked:
            block_msg = prompt_hook_out.reason or "Prompt blocked by user_prompt_submit hook."
            _record_trace("stop", {"reason": "hook_blocked", "message": block_msg, "turn": state.turn_count})
            yield AgentEvent(
                event_type="error",
                session_id=state.session_id,
                turn=state.turn_count,
                error=block_msg,
            )
            return
        prompt_hook_context: Optional[str] = prompt_hook_out.additional_context
        if prompt_hook_out.tainted and self.config.security.prompt_injection_hardening and self.config.security.taint_gating:
            state.set_taint(
                reason="user_prompt_submit hook output",
                source="hook:user_prompt_submit",
                ttl_iterations=self.config.security.taint_ttl_iterations,
            )

        from Relay.security.sandbox import SandboxRunner

        sandbox_runner = SandboxRunner(
            workspace_root=state.workspace_root,
            timeout_seconds=self.config.terminal.timeout_seconds,
            max_timeout_seconds=self.config.terminal.max_command_timeout_seconds,
            max_output_bytes=self.config.terminal.max_output_bytes,
        )
        tool_exec_context = ToolExecutionContext(
            workspace_root=state.workspace_root,
            session_id=state.session_id,
            session_store=self.session_store,
            snapshots=SnapshotManager(state.workspace_root),
            tool_limits=self.config.tools.limits,
            tainted=state.tainted,
            strict_argument_validation=self.config.tools.strict_argument_validation,
            read_file_hashes=state.read_file_hashes,
            read_before_edit_guard=self.config.tools.read_before_edit_guard,
            post_edit_syntax_check=self.config.tools.post_edit_syntax_check,
            permission_mode=perm_mode,
            todos=state.todos,
            turn_number=state.turn_count,
            event_store=self.event_store,
            deny_paths=self.config.security.effective_deny_paths(),
            redact_tool_secrets=self.config.security.redact_tool_secrets,
            model_name=state.model_name,
            delegation_depth=self.delegation_depth,
            subagent_role=self.subagent_role,
            correlation_id=turn_correlation_id,
            parent_correlation_id=self.parent_correlation_id,
            last_permission_decision=state.last_permission_decision,
            background_manager=self.background_manager,
            sandbox=sandbox_runner,
            default_command_timeout_seconds=self.config.terminal.timeout_seconds,
            max_command_timeout_seconds=self.config.terminal.max_command_timeout_seconds,
            hook_dispatcher=active_hooks,
        )

        # 2. Agent cycle
        tool_validation_retries = 0
        overflow_retries = 0
        truncation_retries = 0
        active_correction_idx: Optional[int] = None
        output_tokens_override: Optional[int] = None
        active_provider: LLMProvider = self.provider
        failover_provider: Optional[LLMProvider] = None
        failover_used = False
        read_only_tools = {
            "list_files",
            "find_files",
            "read_file",
            "search_code",
            "git_status",
            "git_diff",
            "git_log",
            "diagnose_project",
            "get_diagnostics",
            "get_environment",
        }
        mutating_tools = {"write_file", "edit_file", "multi_edit", "apply_patch", "run_command", "git_commit", "git_branch", "run_tests"}
        read_cache: Dict[Tuple[str, str], str] = {}
        workspace_aggregate_tools = {
            "list_files",
            "find_files",
            "search_code",
            "git_status",
            "git_diff",
            "diagnose_project",
            "get_diagnostics",
        }

        def _norm_path(raw_path: Any) -> Optional[Path]:
            if not raw_path or not isinstance(raw_path, str):
                return None
            try:
                p = Path(raw_path.strip())
                return (p if p.is_absolute() else (state.workspace_root / p)).resolve()
            except Exception:
                return None

        def _invalidate_read_cache_for_paths(paths: set[Path]) -> None:
            for key in list(read_cache.keys()):
                t_name, canon_args = key
                if t_name in workspace_aggregate_tools:
                    del read_cache[key]
                    continue
                if t_name == "read_file":
                    if not paths:
                        del read_cache[key]
                        continue
                    try:
                        cached_p = _norm_path(json.loads(canon_args).get("path"))
                    except Exception:
                        cached_p = None
                    if cached_p is None or cached_p in paths:
                        del read_cache[key]

        def _extract_affected_paths(tool_name: str, tool_args: Dict[str, Any]) -> Optional[set[Path]]:
            if tool_name in ("write_file", "edit_file"):
                np = _norm_path(tool_args.get("path") or tool_args.get("file"))
                return {np} if np is not None else None
            if tool_name == "multi_edit":
                found: set[Path] = set()
                for item in tool_args.get("edits") or []:
                    if isinstance(item, dict):
                        np = _norm_path(item.get("path") or item.get("file"))
                        if np is not None:
                            found.add(np)
                return found or None
            if tool_name == "apply_patch":
                found = set()
                direct = _norm_path(tool_args.get("path") or tool_args.get("file"))
                if direct is not None:
                    found.add(direct)
                patch_txt = str(tool_args.get("patch") or tool_args.get("diff") or "")
                for line in patch_txt.splitlines():
                    if line.startswith(("+++ ", "--- ")):
                        cand = line[4:].strip().split("\t", 1)[0]
                        if cand.startswith(("a/", "b/")):
                            cand = cand[2:]
                        if cand and cand != "/dev/null":
                            np = _norm_path(cand)
                            if np is not None:
                                found.add(np)
                return found or None
            return None
        failed_calls: set[Tuple[str, str]] = set()
        seen_unique_calls: set[Tuple[str, str]] = set()
        elision_state = ElisionState()
        consecutive_all_duplicate_iters = 0
        consecutive_no_progress_iters = 0
        consecutive_zero_cache_iters = 0
        turn_iter = 0
        turn_changed_files: List[str] = []
        tests_run_since_last_edit = False
        nudged_this_turn = False
        wrap_up_nudged = False
        is_replay = bool(getattr(self.provider, "is_replay", False))

        def _build_stop_summary(reason: str, reason_msg: str) -> Dict[str, object]:
            open_todos = [t for t in state.todos if t.get("status") != "completed"]
            changed_str = ", ".join(state.changed_files) if state.changed_files else "none"
            todo_str = (
                "; ".join(f"[{t.get('status')}] {t.get('content')}" for t in open_todos[:5])
                if open_todos
                else "none"
            )
            text = (
                f"{reason_msg} | iterations={state.iteration_count}, tool_calls={turn_tool_calls}, "
                f"files_changed=[{changed_str}], open_todos=[{todo_str}]. "
                f"Resume via `relay --resume {state.session_id}`."
            )
            return {
                "reason": reason,
                "iterations": state.iteration_count,
                "tool_calls": turn_tool_calls,
                "changed_files": list(state.changed_files),
                "open_todos": open_todos,
                "resume_command": f"relay --resume {state.session_id}",
                "summary_text": text,
            }

        def _is_context_length_error(err: Exception, err_lower: str) -> bool:
            if isinstance(err, ContextOverflowError):
                return True
            markers = (
                "context_length_exceeded",
                "maximum context length",
                "prompt is too long",
                "context window",
                "too many tokens",
                "reduce the length",
                "request too large",
                "tokens exceed",
            )
            return any(m in err_lower for m in markers)

        def _find_compacted_up_to_sequence(recent_kept: List[object]) -> Optional[int]:
            raw_rows = self.session_store.get_messages(state.session_id)
            if not raw_rows:
                return None
            row_idx = len(raw_rows) - 1
            for msg in reversed(recent_kept):
                content = getattr(msg, "content", "") or ""
                if content.startswith(
                    ("Your previous tool call failed JSON argument parsing", "Tool selection error:")
                ):
                    continue
                if row_idx >= 0 and getattr(msg, "role", None) == raw_rows[row_idx]["role"]:
                    row_idx -= 1
            if row_idx >= 0:
                return int(raw_rows[row_idx]["sequence"])
            return None

        async def _perform_compaction(emergency: bool = False) -> Optional[AgentEvent]:
            nonlocal elision_state
            active_hooks.dispatch(
                HookType.PRE_COMPACT,
                context={"session_id": state.session_id, "turn": state.turn_count, "emergency": emergency},
                payload={"iteration": state.iteration_count, "messages": len(state.messages)},
            )
            comp_cfg = self.config.context.compaction
            max_ctx = self.config.agent.max_context_tokens
            before_len = len(state.messages)
            before_tokens = TokenEstimator.estimate_messages(state.messages)

            if emergency:
                target_budget = min(
                    max(400, int(max_ctx * comp_cfg.hard_threshold)),
                    max(400, before_tokens // 2),
                )
                comp_res: CompactionResult = ContextCompactor.aggressive_truncate(
                    state.messages,
                    max_tokens=target_budget,
                    keep_recent_messages=comp_cfg.keep_recent_messages,
                    todos=state.todos,
                    changed_files=state.changed_files,
                )
            else:
                comp_provider: Optional[LLMProvider] = None
                comp_model: Optional[str] = None
                created_ephemeral_provider = False
                try:
                    target_provider_name = comp_cfg.provider or state.provider_name
                    p_cfg = self.config.providers.get(target_provider_name)
                    if comp_cfg.model:
                        comp_model = comp_cfg.model
                    elif comp_cfg.provider and p_cfg and p_cfg.model:
                        comp_model = p_cfg.model
                    else:
                        comp_model = state.model_name

                    if comp_cfg.provider and comp_cfg.provider != state.provider_name:
                        comp_provider = create_provider(name=comp_cfg.provider, config=p_cfg)
                        created_ephemeral_provider = True
                    elif not is_replay and (
                        getattr(self.provider, "name", "") != "fake" or comp_cfg.provider or comp_cfg.model
                    ):
                        comp_provider = self.provider

                    comp_res = await ContextCompactor.compact_with_model(
                        state.messages,
                        provider=comp_provider,
                        model=comp_model,
                        compaction_config=comp_cfg,
                        elision_config=self.config.context.elision,
                        todos=state.todos,
                        changed_files=state.changed_files,
                        max_context_tokens=max_ctx,
                    )
                finally:
                    if created_ephemeral_provider and comp_provider is not None and hasattr(comp_provider, "aclose"):
                        await comp_provider.aclose()

            if comp_res.mode == "noop" or len(comp_res.messages) > before_len:
                return None

            after_tokens = TokenEstimator.estimate_messages(comp_res.messages)
            if comp_res.messages == state.messages and after_tokens >= before_tokens:
                return None

            state.messages = comp_res.messages
            state.last_compaction_iteration = state.iteration_count
            state.context_tokens = after_tokens
            elision_state = ElisionState()

            recent_kept = (
                comp_res.messages[-comp_res.kept_recent_count:]
                if comp_res.kept_recent_count > 0
                else []
            )
            compacted_seq = _find_compacted_up_to_sequence(recent_kept)
            payload = {
                "mode": comp_res.mode,
                "summary": comp_res.summary_text,
                "first_user_goal": comp_res.first_user_goal,
                "compacted_up_to_sequence": compacted_seq,
                "kept_recent_count": comp_res.kept_recent_count,
                "messages_before": before_len,
                "messages_after": len(comp_res.messages),
                "estimated_tokens_before": before_tokens,
                "estimated_tokens_after": after_tokens,
                "iteration": state.iteration_count,
                "emergency": emergency,
                "error": comp_res.error,
            }
            _record_trace("compaction", payload)
            return AgentEvent(
                event_type="compaction",
                session_id=state.session_id,
                turn=state.turn_count,
                message=(
                    f"Compacted conversation ({before_len} -> {len(comp_res.messages)} messages, "
                    f"mode={comp_res.mode})"
                ),
                metadata=payload,
            )

        def _effective_max_context() -> int:
            configured = self.config.agent.max_context_tokens
            caps_fn = getattr(active_provider, "get_capabilities", None)
            if callable(caps_fn):
                try:
                    caps = caps_fn(state.model_name)
                    m_ctx = getattr(caps, "max_context_tokens", None)
                    if isinstance(m_ctx, int) and m_ctx > 0:
                        return min(configured, m_ctx)
                except Exception:
                    pass
            return configured

        def _set_correction_message(text: str) -> None:
            nonlocal active_correction_idx
            if (
                active_correction_idx is not None
                and 0 <= active_correction_idx < len(state.messages)
                and state.messages[active_correction_idx].role == "user"
            ):
                state.messages[active_correction_idx] = user_message(text)
            else:
                active_correction_idx = len(state.messages)
                state.messages.append(user_message(text))

        try:
         while True:
            comp_cfg = self.config.context.compaction
            max_ctx = _effective_max_context()
            current_ctx_tokens = ContextCompactor.effective_context_tokens(
                state.context_tokens, state.messages
            )
            pressure_tier = ContextCompactor.threshold_tier(current_ctx_tokens, max_ctx, comp_cfg)

            if (
                pressure_tier == "hard"
                and not is_replay
                and ContextCompactor.can_compact(
                    state.iteration_count,
                    state.last_compaction_iteration,
                    comp_cfg,
                )
            ):
                comp_event = await _perform_compaction(emergency=False)
                if comp_event is not None:
                    yield comp_event
                    current_ctx_tokens = ContextCompactor.effective_context_tokens(
                        state.context_tokens, state.messages
                    )
                    pressure_tier = ContextCompactor.threshold_tier(
                        current_ctx_tokens, max_ctx, comp_cfg
                    )

            elapsed = time.time() - turn_start_time
            stop_check = StopConditionEvaluator.evaluate(
                state=state,
                turn_tool_calls=turn_tool_calls,
                elapsed_seconds=elapsed,
                config=self.config.agent,
                max_context_tokens_override=max_ctx,
            )
            if stop_check:
                reason, reason_msg = stop_check
                stop_reason = reason
                stop_message = reason_msg
                if reason == "cancelled" and self.background_manager is not None and self.delegation_depth == 0:
                    self.background_manager.stop_all()
                state.is_finished = True
                state.finish_reason = reason
                stop_summary = _build_stop_summary(reason, reason_msg)
                _record_trace(
                    "stop",
                    {
                        "reason": reason,
                        "message": reason_msg,
                        "turn": state.turn_count,
                        "iterations": state.iteration_count,
                        "tool_calls": turn_tool_calls,
                    },
                )
                yield AgentEvent(
                    event_type="stop_condition_met",
                    session_id=state.session_id,
                    turn=state.turn_count,
                    message=str(stop_summary["summary_text"]),
                    metadata={"reason": reason, "summary": stop_summary},
                )
                break

            # Build stable system prompt (positions 1-3) + trailing volatile context (position 5)
            system_prompt = self.context_builder.build_system_prompt(self.base_system_prompt)
            auto_ret = self.config.context.auto_retrieval
            retrieved_block: Optional[str] = None
            if (auto_ret == "every_iteration" or (auto_ret == "first_iteration" and turn_iter == 0)) and hasattr(
                self.context_builder, "build_retrieved_context"
            ):
                retrieved_block = self.context_builder.build_retrieved_context(
                    user_input,
                    recent_files=state.changed_files,
                )
            extra_blocks: List[str] = []
            if retrieved_block:
                extra_blocks.append(retrieved_block)
            if turn_iter == 0:
                if prompt_hook_context:
                    extra_blocks.append(prompt_hook_context)
                skill_mgr = getattr(self.context_builder, "skill_manager", None)
                if skill_mgr is not None:
                    for mentioned_skill in skill_mgr.detect_explicit_mentions(user_input):
                        checked_skill, skill_err = skill_mgr.load_skill_checked(
                            mentioned_skill.name,
                            permission_mode=perm_mode,
                            tool_registry=self.tool_registry,
                            require_trust=True,
                        )
                        if checked_skill is not None and skill_err is None:
                            extra_blocks.append(skill_mgr.format_skill_body(checked_skill))
                        elif skill_err:
                            _record_trace(
                                "skill_rejected",
                                {"skill": mentioned_skill.name, "reason": skill_err, "mode": perm_mode},
                            )
            volatile_context = self.context_builder.build_volatile_context(
                changed_files=state.changed_files,
                extra_blocks=extra_blocks or None,
            )
            soft_elision_cfg: Optional[ElisionConfig] = None
            force_soft_elision = False
            if pressure_tier in ("soft", "hard") and self.config.context.elision.enabled:
                soft_elision_cfg = ElisionConfig(
                    enabled=True,
                    keep_recent_messages=min(
                        self.config.context.elision.keep_recent_messages,
                        comp_cfg.soft_keep_recent_messages,
                    ),
                    elide_min_chars=min(
                        self.config.context.elision.elide_min_chars,
                        comp_cfg.soft_elide_min_chars,
                    ),
                    elide_batch_size=1,
                )
                force_soft_elision = True
            fitted_messages = self.context_builder.fit_messages(
                system_prompt,
                state.messages,
                elision_state=elision_state,
                force_elision=force_soft_elision,
                volatile_context=volatile_context,
                elision_config=soft_elision_cfg,
            )
            fitted_messages, _ = validate_and_repair_history(fitted_messages, strict=False)
            elided_count = getattr(self.context_builder, "last_elided_count", 0)
            tool_schemas = self.tool_registry.get_schemas(
                exclude_tools={"delegate"} if self.delegation_depth >= 1 else None,
            )

            reserve_15pct = max(1024, int(max_ctx * 0.15))
            model_caps = None
            caps_fn = getattr(active_provider, "get_capabilities", None)
            if callable(caps_fn):
                try:
                    model_caps = caps_fn(state.model_name)
                except Exception:
                    model_caps = None
            model_out_cap = getattr(model_caps, "max_output_tokens", None) if model_caps is not None else None

            if output_tokens_override is not None:
                req_max_output: Optional[int] = output_tokens_override
            elif self.config.agent.max_output_tokens is not None:
                req_max_output = self.config.agent.max_output_tokens
            elif tool_schemas:
                tool_cap = self.config.agent.tool_turn_max_output_tokens or 4096
                cap_candidates = [reserve_15pct, tool_cap]
                if isinstance(model_out_cap, int) and model_out_cap > 0:
                    cap_candidates.append(model_out_cap)
                if self.delegation_depth >= 1:
                    cap_candidates.append(max(1024, self.config.agent.subagent_summary_max_tokens * 2))
                req_max_output = min(cap_candidates)
            else:
                req_max_output = None

            req = ModelRequest(
                model=state.model_name,
                messages=fitted_messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=0.2,
                max_output_tokens=req_max_output,
                timeout=float(self.config.terminal.timeout_seconds),
                provider_options={"session_id": state.session_id},
            )
            breakdown = TokenEstimator.estimate_request_breakdown(
                req,
                base_system_prompt=self.base_system_prompt,
            )
            if elided_count > 0:
                _record_trace(
                    "elision",
                    {
                        "turn": state.turn_count,
                        "iteration": state.iteration_count,
                        "elided_count": elided_count,
                    },
                )
            _record_trace(
                "model_request",
                {
                    "turn": state.turn_count,
                    "iteration": state.iteration_count,
                    "provider": state.provider_name,
                    "model": state.model_name,
                    "estimated_prompt_tokens": breakdown.total_estimated_prompt_tokens,
                    "breakdown": breakdown.to_dict(),
                    "tools_count": len(tool_schemas) if tool_schemas else 0,
                    "elided_count": elided_count,
                },
            )

            yield AgentEvent(
                event_type="model_request_started",
                session_id=state.session_id,
                turn=state.turn_count,
                message=f"Requesting completion from {state.provider_name}/{state.model_name}",
            )

            # Stream or generate with transient retry, stream-drop safety, and optional failover
            assistant_content_parts: List[str] = []
            collected_tool_calls: List[ToolCall] = []
            iter_usage: UsageInfo | None = None
            completion_finish_reason = "stop"
            transient_attempt = 0
            terminal_error: Optional[Exception] = None

            while True:
                assistant_content_parts = []
                collected_tool_calls = []
                pending_tool_calls: List[ToolCall] = []
                iter_usage = None
                completion_finish_reason = "stop"
                try:
                    if self.config.agent.stream:
                        async for event in active_provider.stream(req):
                            if event.event_type == "text_delta" and event.text_delta:
                                assistant_content_parts.append(event.text_delta)
                                yield AgentEvent(
                                    event_type="text_delta",
                                    session_id=state.session_id,
                                    turn=state.turn_count,
                                    text_delta=event.text_delta,
                                )
                            elif event.event_type == "tool_call_delta" and event.tool_call:
                                # Buffer tool calls until stream completes cleanly so mid-stream drops never leak partial calls
                                pending_tool_calls.append(event.tool_call)
                            elif event.event_type == "usage" and event.usage:
                                iter_usage = event.usage
                            elif event.event_type == "completion":
                                if event.finish_reason:
                                    completion_finish_reason = event.finish_reason
                                if event.usage and iter_usage is None:
                                    iter_usage = event.usage
                        collected_tool_calls.extend(pending_tool_calls)
                        for tc_ev in collected_tool_calls:
                            yield AgentEvent(
                                event_type="tool_call_delta",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                tool_call=tc_ev,
                            )
                    else:
                        res = await active_provider.generate(req)
                        if res.finish_reason:
                            completion_finish_reason = res.finish_reason
                        if res.content:
                            assistant_content_parts.append(res.content)
                            yield AgentEvent(
                                event_type="text_delta",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                text_delta=res.content,
                            )
                        if res.tool_calls:
                            collected_tool_calls.extend(res.tool_calls)
                        if res.usage:
                            iter_usage = res.usage
                    break
                except Exception as exc:
                    # Discard partial tool calls on any mid-stream drop
                    pending_tool_calls.clear()
                    if not is_replay and is_transient_error(exc):
                        if transient_attempt < self.retry_policy.max_retries:
                            delay = self.retry_policy.get_delay(transient_attempt, error=exc)
                            transient_attempt += 1
                            retry_payload = {
                                "turn": state.turn_count,
                                "iteration": state.iteration_count,
                                "attempt": transient_attempt,
                                "delay_s": delay,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                            _record_trace("retry", retry_payload)
                            _record_trace("retry_attempt", retry_payload)
                            from Relay.utils.logging import redact_secrets

                            safe_exc = redact_secrets(str(exc))
                            yield AgentEvent(
                                event_type="retry_attempt",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                message=f"Transient provider error ({safe_exc}); retrying in {delay}s ({transient_attempt}/{self.retry_policy.max_retries})",
                            )
                            if delay > 0:
                                await asyncio.sleep(delay)
                            continue

                        fb_provider = self.config.agent.fallback_provider
                        fb_model = self.config.agent.fallback_model
                        if (fb_provider or fb_model) and not failover_used:
                            failover_used = True
                            prev_ref = f"{state.provider_name}/{state.model_name}"
                            target_p = fb_provider or state.provider_name
                            fb_cfg = self.config.providers.get(target_p)
                            target_m = fb_model or (fb_cfg.model if fb_cfg and fb_cfg.model else state.model_name)
                            if target_p != state.provider_name:
                                failover_provider = create_provider(
                                    name=target_p,
                                    config=fb_cfg,
                                    capability_overrides=self.config.capabilities,
                                )
                                active_provider = failover_provider
                            state.provider_name = target_p
                            state.model_name = target_m
                            req = req.model_copy(update={"model": target_m})
                            transient_attempt = 0
                            _record_trace(
                                "provider_failover",
                                {"from": prev_ref, "to": f"{target_p}/{target_m}", "error": str(exc)},
                            )
                            _record_trace(
                                "retry",
                                {
                                    "turn": state.turn_count,
                                    "iteration": state.iteration_count,
                                    "attempt": transient_attempt,
                                    "failover_to": f"{target_p}/{target_m}",
                                    "error_type": type(exc).__name__,
                                },
                            )
                            yield AgentEvent(
                                event_type="retry_attempt",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                message=f"Failed over from {prev_ref} to {target_p}/{target_m}",
                            )
                            continue
                    terminal_error = exc
                    break

            if terminal_error is not None:
                e = terminal_error
                err_str = str(e)
                err_lower = err_str.lower()
                is_tool_parse_err = (
                    "failed to parse tool call arguments as json" in err_lower
                    or "tool_use_failed" in err_lower
                    or "failed_generation" in err_lower
                )
                is_tool_name_err = (
                    "not in request.tools" in err_lower
                    or "tool call validation failed" in err_lower
                )
                if (is_tool_parse_err or is_tool_name_err) and tool_schemas and tool_validation_retries < 3:
                    tool_validation_retries += 1
                    allowed = ", ".join(t.name for t in tool_schemas)
                    if is_tool_parse_err:
                        correction_text = (
                            f"Your previous tool call failed JSON argument parsing on the provider ({err_str}). "
                            "Make sure all newlines (\\n), quotes (\\\"), and backslashes (\\\\) inside string values are properly JSON-escaped, "
                            f"or break large file edits into smaller steps. Available tools: {allowed}. Please retry cleanly."
                        )
                        retry_msg = f"Provider could not parse tool-call JSON; retrying ({tool_validation_retries}/3)"
                    else:
                        correction_text = (
                            f"Tool selection error: {err_str}. "
                            f"Only call tools from this exact list: {allowed}. Please retry using valid tool names."
                        )
                        retry_msg = f"Model called undeclared tool; prompting correction ({tool_validation_retries}/3)"

                    _set_correction_message(correction_text)
                    _record_trace(
                        "self_correction",
                        {
                            "turn": state.turn_count,
                            "iteration": state.iteration_count,
                            "reason": "tool_parse_error" if is_tool_parse_err else "undeclared_tool",
                            "attempt": tool_validation_retries,
                            "error": err_str,
                        },
                    )
                    yield AgentEvent(
                        event_type="retry_attempt",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        message=retry_msg,
                    )
                    state.iteration_count += 1
                    continue

                if _is_context_length_error(e, err_lower) and overflow_retries < 2:
                    overflow_retries += 1
                    comp_event = await _perform_compaction(emergency=True)
                    if comp_event is not None:
                        yield comp_event
                    yield AgentEvent(
                        event_type="retry_attempt",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        message=f"Context length exceeded; ran emergency truncation and retrying ({overflow_retries}/2)",
                    )
                    state.iteration_count += 1
                    continue

                from Relay.utils.logging import redact_secrets

                safe_err = redact_secrets(err_str)
                stop_reason = "error"
                stop_message = safe_err
                _record_trace(
                    "stop",
                    {"reason": "error", "message": safe_err, "turn": state.turn_count, "iteration": state.iteration_count},
                )
                yield AgentEvent(
                    event_type="error",
                    session_id=state.session_id,
                    turn=state.turn_count,
                    error=safe_err,
                )
                state.last_error = safe_err
                break

            # Detect max_tokens cutoff leaving unterminated tool-call JSON -> never execute truncated calls
            if completion_finish_reason in ("length", "max_tokens") and collected_tool_calls:
                has_unterminated = False
                for tc_chk in collected_tool_calls:
                    try:
                        tc_chk.parse_arguments_strict()
                    except ValueError:
                        has_unterminated = True
                        break
                if has_unterminated and truncation_retries < 2:
                    truncation_retries += 1
                    if self.config.agent.max_output_tokens_bump is not None:
                        output_tokens_override = self.config.agent.max_output_tokens_bump
                    _record_trace(
                        "tool_call_truncated",
                        {
                            "finish_reason": completion_finish_reason,
                            "tools": [tc_chk.name for tc_chk in collected_tool_calls],
                            "iteration": state.iteration_count,
                        },
                    )
                    _set_correction_message(
                        "Your previous response was cut off by max_tokens (finish_reason=length) with an incomplete tool-call JSON payload. "
                        "Do not repeat a huge write; emit a smaller targeted edit or split the change into smaller steps."
                    )
                    yield AgentEvent(
                        event_type="retry_attempt",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        message=f"Output truncated at max_tokens with incomplete tool JSON; retrying with smaller-edit guidance ({truncation_retries}/2)",
                    )
                    state.iteration_count += 1
                    continue

            full_content = "".join(assistant_content_parts)
            if (
                active_correction_idx is not None
                and active_correction_idx == len(state.messages) - 1
                and state.messages[active_correction_idx].role == "user"
            ):
                # Drop transient self-correction prompt once provider succeeds cleanly (Section 7.4)
                state.messages.pop(active_correction_idx)
            active_correction_idx = None

            if iter_usage is None:
                est_completion = TokenEstimator.estimate_text(
                    full_content + "".join(tc.name + tc.arguments for tc in collected_tool_calls)
                )
                iter_usage = UsageInfo(
                    prompt_tokens=breakdown.total_estimated_prompt_tokens,
                    completion_tokens=est_completion,
                    total_tokens=breakdown.total_estimated_prompt_tokens + est_completion,
                    estimated=True,
                )

            state.update_usage(
                iter_usage.prompt_tokens,
                iter_usage.completion_tokens,
                iter_usage.cached_tokens,
            )
            turn_prompt_tokens += iter_usage.prompt_tokens
            turn_completion_tokens += iter_usage.completion_tokens
            turn_cached_tokens += iter_usage.cached_tokens
            _record_trace(
                "model_response",
                {
                    "turn": state.turn_count,
                    "iteration": state.iteration_count,
                    "provider": state.provider_name,
                    "model": state.model_name,
                    "finish_reason": completion_finish_reason,
                    "prompt_tokens": iter_usage.prompt_tokens,
                    "completion_tokens": iter_usage.completion_tokens,
                    "cached_tokens": iter_usage.cached_tokens,
                    "estimated_usage": iter_usage.estimated,
                    "tool_calls_count": len(collected_tool_calls),
                    "content_chars": len(full_content),
                },
            )
            if turn_iter > 0 and not iter_usage.estimated:
                caps_fn = getattr(self.provider, "get_capabilities", None)
                supports_cache = False
                if callable(caps_fn):
                    try:
                        caps = caps_fn(state.model_name)
                        supports_cache = bool(caps and caps.is_supported("supports_prompt_caching"))
                    except Exception:
                        supports_cache = False
                if supports_cache and iter_usage.cached_tokens == 0:
                    consecutive_zero_cache_iters += 1
                    if consecutive_zero_cache_iters >= 2:
                        logger.warning(
                            "Prompt cache hit ratio was 0%% for %d consecutive iterations on %s/%s; check prefix stability.",
                            consecutive_zero_cache_iters,
                            state.provider_name,
                            state.model_name,
                        )
                else:
                    consecutive_zero_cache_iters = 0
            turn_iter += 1
            yield AgentEvent(
                event_type="usage_update",
                session_id=state.session_id,
                turn=state.turn_count,
                usage=iter_usage,
            )

            token_payload = {
                "turn": state.turn_count,
                "iteration": state.iteration_count,
                "elided_count": elided_count,
                "estimated": breakdown.to_dict(),
                "reported": iter_usage.model_dump(),
            }
            logger.debug(
                "Iteration token breakdown (turn=%s iter=%s): est_prompt=%s reported_prompt=%s completion=%s cached=%s estimated_usage=%s breakdown=%s",
                state.turn_count,
                state.iteration_count,
                breakdown.total_estimated_prompt_tokens,
                iter_usage.prompt_tokens,
                iter_usage.completion_tokens,
                iter_usage.cached_tokens,
                iter_usage.estimated,
                breakdown.to_dict(),
            )
            _record_trace("token_breakdown", token_payload)

            # Deduplicate identical tool calls within a single response (ignoring distinct IDs)
            def _canonical_args(raw: str) -> str:
                try:
                    return json.dumps(json.loads(raw), sort_keys=True)
                except Exception:
                    return raw.strip()

            unique_tool_calls: List[ToolCall] = []
            seen_batch_calls: set[Tuple[str, str]] = set()
            for idx, tc in enumerate(collected_tool_calls):
                canonical = _canonical_args(tc.arguments)
                batch_key = (tc.name, canonical)
                if batch_key not in seen_batch_calls:
                    seen_batch_calls.add(batch_key)
                    if not tc.id:
                        tc.id = f"call_{state.iteration_count}_{idx}"
                    unique_tool_calls.append(tc)

            # Record assistant message
            ast_msg = assistant_message(
                content=full_content,
                tool_calls=unique_tool_calls if unique_tool_calls else None,
            )
            state.messages.append(ast_msg)
            stored_ast = serialize_for_storage(ast_msg)
            self.session_store.append_message(
                session_id=state.session_id,
                role=stored_ast["role"],
                content=stored_ast["content"],
                raw_payload=stored_ast["raw_payload"],
            )

            # If no tool calls were requested, run verify-before-finish or complete turn
            if not unique_tool_calls:
                active_perm_mode = (
                    self.tool_registry.permission_manager.mode
                    if self.tool_registry.permission_manager is not None
                    else perm_mode
                )
                if (
                    not nudged_this_turn
                    and not is_replay
                    and self.config.agent.verify_before_finish
                    and active_perm_mode in ("auto-edit", "full-auto")
                    and (state.iteration_count + 1) < self.config.agent.max_iterations
                ):
                    nudge_parts: List[str] = []
                    if turn_changed_files and not tests_run_since_last_edit:
                        disc = ProjectDiscovery(state.workspace_root).discover()
                        if disc.test_commands:
                            nudge_parts.append(
                                "You modified files in this turn but have not run tests since the last modification. "
                                "Run the project tests or explain why not."
                            )
                    if any(t.get("status") in ("pending", "in_progress") for t in state.todos):
                        nudge_parts.append(
                            "You still have pending or in-progress todo items. "
                            "Complete them, update todo_write, or explain why they remain incomplete."
                        )
                    if nudge_parts:
                        nudged_this_turn = True
                        nudge_text = " ".join(nudge_parts)
                        n_msg = user_message(f"[Verification Check] {nudge_text}")
                        state.messages.append(n_msg)
                        stored_n = serialize_for_storage(n_msg)
                        self.session_store.append_message(
                            session_id=state.session_id,
                            role=stored_n["role"],
                            content=stored_n["content"],
                            raw_payload=stored_n["raw_payload"],
                        )
                        _record_trace(
                            "nudge",
                            {
                                "turn": state.turn_count,
                                "iteration": state.iteration_count,
                                "reason": "verify_before_finish",
                                "message": nudge_text,
                            },
                        )
                        yield AgentEvent(
                            event_type="nudge",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            message=nudge_text,
                            metadata={"reason": "verify_before_finish"},
                        )
                        state.iteration_count += 1
                        continue

                if active_perm_mode == "plan" and full_content.strip():
                    plans_dir = state.workspace_root / ".relay" / "plans"
                    plans_dir.mkdir(parents=True, exist_ok=True)
                    plan_file = plans_dir / f"{state.session_id}.md"
                    plan_doc = (
                        f"# Relay Execution Plan\n\n"
                        f"- Session: `{state.session_id}`\n"
                        f"- Workspace: `{state.workspace_root}`\n\n"
                        f"{full_content.strip()}\n"
                    )
                    plan_file.write_text(plan_doc, encoding="utf-8")
                    rel_plan = f".relay/plans/{state.session_id}.md"
                    _record_trace("plan_saved", {"path": rel_plan})
                    yield AgentEvent(
                        event_type="plan_saved",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        file_path=rel_plan,
                        message=f"Saved plan artifact to {rel_plan}",
                    )

                elapsed_ms = int((time.time() - turn_start_time) * 1000)
                turn_total_tokens = turn_prompt_tokens + turn_completion_tokens
                cache_ratio = round(
                    (turn_cached_tokens / turn_prompt_tokens) * 100.0, 1
                ) if turn_prompt_tokens > 0 else 0.0
                turn_summary = {
                    "turn": state.turn_count,
                    "iterations": turn_iter,
                    "tool_calls": turn_tool_calls,
                    "files_changed": list(turn_changed_files),
                    "commands_run": list(turn_commands_run),
                    "denied_actions": state.denied_actions[turn_denied_start:],
                    "prompt_tokens": turn_prompt_tokens,
                    "completion_tokens": turn_completion_tokens,
                    "cached_tokens": turn_cached_tokens,
                    "total_tokens": turn_total_tokens,
                    "cache_ratio": cache_ratio,
                    "elapsed_ms": elapsed_ms,
                    "subagent_tokens": state.subagent_total_tokens_used,
                }
                _record_trace(
                    "stop",
                    {
                        "reason": stop_reason,
                        "message": stop_message,
                        "turn": state.turn_count,
                        "iterations": turn_iter,
                        "tool_calls": turn_tool_calls,
                    },
                )
                active_hooks.dispatch(
                    HookType.STOP,
                    context={"session_id": state.session_id, "turn": state.turn_count, "reason": stop_reason},
                    payload={"stop_reason": stop_reason, "summary": turn_summary},
                )
                _record_trace("turn_completed", turn_summary)
                yield AgentEvent(
                    event_type="turn_completed",
                    session_id=state.session_id,
                    turn=state.turn_count,
                    message="Turn completed with final answer.",
                    metadata={"summary": turn_summary},
                )
                break

            # Execute tool calls (batch independent read-only calls concurrently via asyncio.gather)
            sec_cfg = self.config.security
            wrap_untrusted = sec_cfg.prompt_injection_hardening and sec_cfg.wrap_tool_outputs
            taint_enabled = sec_cfg.prompt_injection_hardening and sec_cfg.taint_gating
            tainted_in_iter = False
            executed_fresh_call = False
            had_file_change_in_iter = False
            had_new_unique_call_in_iter = False
            pm = self.tool_registry.permission_manager

            from Relay.tools.delegate import DelegateTool
            from Relay.workflows.subagents import SubagentFactory

            def _batch_kind(tool_call: ToolCall, parsed_args: dict) -> Optional[str]:
                if tool_call.name == "delegate":
                    role_val = str(parsed_args.get("role", "")).strip()
                    if self.delegation_depth == 0 and SubagentFactory.is_read_only_role(role_val):
                        return "delegate_ro"
                    return None
                if tool_call.name not in read_only_tools:
                    return None
                if pm is None:
                    return "readonly"
                tool_obj = self.tool_registry.get_tool(tool_call.name)
                if tool_obj is None:
                    return None
                act, _ = pm.evaluate_tool(
                    tool_name=tool_call.name,
                    category=tool_obj.category,
                    arguments=parsed_args,
                    tainted=state.tainted,
                )
                return "readonly" if act == PermissionAction.ALLOW else None

            # Pre-resolve non-cached, valid calls so contiguous read-only runs can run concurrently
            call_entries: List[dict] = []
            for tc in unique_tool_calls:
                turn_tool_calls += 1
                call_id = tc.id or f"call_{turn_tool_calls}"
                canonical_key = (tc.name, _canonical_args(tc.arguments))
                tool_exec_context.tainted = state.tainted

                if tc.name in read_only_tools and canonical_key in read_cache:
                    from Relay.tools.base import ToolResult

                    cached_msg = (
                        f"Already executed '{tc.name}' with identical arguments earlier in this turn and no files changed since. "
                        f"Do not repeat this call; proceed to the next step using the earlier output:\n{read_cache[canonical_key]}"
                    )
                    cached_res = ToolResult(content=cached_msg, success=True)
                    t_msg = tool_result_message(
                        call_id,
                        cached_res,
                        tool_name=tc.name,
                        wrap_untrusted=wrap_untrusted,
                    )
                    state.messages.append(t_msg)
                    stored_tool = serialize_for_storage(t_msg)
                    self.session_store.append_message(
                        session_id=state.session_id,
                        role=stored_tool["role"],
                        content=stored_tool["content"],
                        raw_payload=stored_tool["raw_payload"],
                    )
                    continue

                if tc.name not in read_only_tools and canonical_key in failed_calls:
                    from Relay.tools.base import ToolResult

                    dup_err = (
                        f"Skipped repeated call to '{tc.name}' with identical arguments after earlier failure or rejection. "
                        "Use a different approach or summarize status to the user."
                    )
                    dup_res = ToolResult(content=dup_err, success=False, error="duplicate_call_skipped")
                    t_msg = tool_result_message(call_id, dup_res)
                    state.messages.append(t_msg)
                    stored_tool = serialize_for_storage(t_msg)
                    self.session_store.append_message(
                        session_id=state.session_id,
                        role=stored_tool["role"],
                        content=stored_tool["content"],
                        raw_payload=stored_tool["raw_payload"],
                    )
                    continue

                executed_fresh_call = True
                if canonical_key not in seen_unique_calls:
                    seen_unique_calls.add(canonical_key)
                    had_new_unique_call_in_iter = True
                yield AgentEvent(
                    event_type="tool_call_requested",
                    session_id=state.session_id,
                    turn=state.turn_count,
                    tool_call=tc,
                )

                try:
                    args, repaired_steps = tc.parse_arguments_with_repair()
                    if repaired_steps:
                        tc.arguments = json.dumps(args)
                        _record_trace(
                            "json_repaired",
                            {
                                "call_id": call_id,
                                "tool": tc.name,
                                "repairs": repaired_steps,
                            },
                        )
                except ValueError as parse_err:
                    from Relay.tools.base import ToolResult

                    err_msg = f"Invalid tool arguments for '{tc.name}': {parse_err}"
                    self.session_store.record_tool_call(
                        session_id=state.session_id,
                        call_id=call_id,
                        tool_name=tc.name,
                        arguments={"_raw_arguments": tc.arguments},
                        status="failed",
                    )
                    bad_result = ToolResult(
                        content=err_msg,
                        success=False,
                        error="invalid_arguments",
                    )
                    self.session_store.record_tool_result(
                        call_id=call_id,
                        output=bad_result.content,
                        exit_code=None,
                    )
                    _record_trace(
                        "self_correction",
                        {
                            "turn": state.turn_count,
                            "iteration": state.iteration_count,
                            "reason": "invalid_arguments",
                            "tool": tc.name,
                            "error": str(parse_err),
                        },
                    )
                    yield AgentEvent(
                        event_type="tool_call_failed",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        tool_call=tc,
                        tool_result=bad_result,
                        error=err_msg,
                    )
                    t_msg = tool_result_message(call_id, bad_result)
                    elision_state.invalid_call_ids.add(call_id)
                    state.messages.append(t_msg)
                    stored_tool = serialize_for_storage(t_msg)
                    self.session_store.append_message(
                        session_id=state.session_id,
                        role=stored_tool["role"],
                        content=stored_tool["content"],
                        raw_payload=stored_tool["raw_payload"],
                    )
                    continue

                pre_out = active_hooks.dispatch(
                    HookType.PRE_TOOL_USE,
                    context={"session_id": state.session_id, "turn": state.turn_count, "tool": tc.name},
                    payload={"tool": tc.name, "arguments": args},
                )
                if pre_out.blocked:
                    from Relay.tools.base import ToolResult

                    hook_err = pre_out.reason or f"Blocked '{tc.name}' via pre_tool_use hook."
                    self.session_store.record_tool_call(
                        session_id=state.session_id,
                        call_id=call_id,
                        tool_name=tc.name,
                        arguments=args,
                        status="denied",
                    )
                    blocked_res = ToolResult.failure(
                        code="permission_denied",
                        message=hook_err,
                        content=hook_err,
                    )
                    self.session_store.record_tool_result(
                        call_id=call_id,
                        output=blocked_res.content,
                        exit_code=None,
                    )
                    yield AgentEvent(
                        event_type="tool_call_failed",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        tool_call=tc,
                        tool_result=blocked_res,
                        error=hook_err,
                    )
                    t_msg = tool_result_message(call_id, blocked_res)
                    elision_state.denied_call_ids.add(call_id)
                    state.denied_actions.append(
                        {"tool": tc.name, "error": "hook_blocked", "target": str(args.get("command") or args.get("path") or ""), "reason": hook_err}
                    )
                    state.messages.append(t_msg)
                    stored_tool = serialize_for_storage(t_msg)
                    self.session_store.append_message(
                        session_id=state.session_id,
                        role=stored_tool["role"],
                        content=stored_tool["content"],
                        raw_payload=stored_tool["raw_payload"],
                    )
                    continue
                if pre_out.updated_arguments is not None:
                    args = dict(pre_out.updated_arguments)
                    tc.arguments = json.dumps(args)
                    canonical_key = (tc.name, json.dumps(args, sort_keys=True))

                call_entries.append(
                    {
                        "tc": tc,
                        "call_id": call_id,
                        "args": args,
                        "canonical_key": canonical_key,
                        "batch_kind": _batch_kind(tc, args),
                    }
                )

            # Group contiguous concurrent-safe read-only or read-only-delegate calls into parallel batches
            entry_idx = 0
            while entry_idx < len(call_entries):
                entry = call_entries[entry_idx]
                kind = entry["batch_kind"]
                if kind is not None:
                    batch = [entry]
                    j = entry_idx + 1
                    while j < len(call_entries) and call_entries[j]["batch_kind"] == kind:
                        batch.append(call_entries[j])
                        j += 1
                    entry_idx = j
                else:
                    batch = [entry]
                    entry_idx += 1

                for item in batch:
                    self.session_store.record_tool_call(
                        session_id=state.session_id,
                        call_id=item["call_id"],
                        tool_name=item["tc"].name,
                        arguments=item["args"],
                        status="executing",
                    )
                    _record_trace(
                        "tool_requested",
                        {
                            "turn": state.turn_count,
                            "iteration": state.iteration_count,
                            "call_id": item["call_id"],
                            "tool": item["tc"].name,
                            "arguments": item["args"],
                        },
                    )
                    yield AgentEvent(
                        event_type="tool_call_started",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        tool_call=item["tc"],
                    )
                    if item["tc"].name == "delegate":
                        raw_r = str(item["args"].get("role", "subagent")).strip()
                        try:
                            disp = SubagentFactory.get_spec(raw_r).display_name
                        except ValueError:
                            disp = raw_r or "Subagent"
                        task_preview = str(item["args"].get("task", "")).strip().splitlines()[0][:80]
                        yield AgentEvent(
                            event_type="subagent_started",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            message=f"{disp}: {task_preview}",
                            metadata={"role": raw_r, "display_name": disp, "task": task_preview},
                        )

                is_delegate_batch = any(it["tc"].name == "delegate" for it in batch)
                if is_delegate_batch:
                    sub_sem = asyncio.Semaphore(max(1, self.config.agent.max_parallel_subagents))

                    async def _run_delegate_item(item_dict: dict) -> object:
                        from dataclasses import replace as dc_replace
                        from Relay.tools.registry import validate_tool_arguments

                        d_tool = self.tool_registry.get_tool("delegate")
                        if not isinstance(d_tool, DelegateTool):
                            return self.tool_registry.execute(
                                name=item_dict["tc"].name,
                                arguments=item_dict["args"],
                                context=tool_exec_context,
                            )
                        if self.config.tools.strict_argument_validation:
                            arg_err = validate_tool_arguments(d_tool.parameters, item_dict["args"])
                            if arg_err:
                                from Relay.tools.base import ToolResult

                                return ToolResult.failure(
                                    code="invalid_arguments",
                                    message=f"Invalid tool arguments for 'delegate': {arg_err}",
                                    hint="Check the JSON schema for 'delegate' and pass valid parameters.",
                                )
                        pm = self.tool_registry.permission_manager
                        if pm is not None:
                            eval_info = pm.evaluate_tool_with_details(
                                tool_name="delegate",
                                category=d_tool.category,
                                arguments=item_dict["args"],
                                tainted=bool(tool_exec_context.tainted),
                            )
                            act = eval_info["action"]
                            perm_rec = {
                                "tool": "delegate",
                                "action": act.value,
                                "decision": "policy_deny" if act == PermissionAction.DENY else "auto_allow",
                                "mode": eval_info["mode"],
                                "risk": eval_info["risk"],
                                "rule": eval_info["rule"],
                                "target": eval_info["target"],
                                "reason": eval_info["reason"] or eval_info["explanation"],
                                "explanation": eval_info["explanation"],
                            }
                            tool_exec_context.last_permission_decision = perm_rec
                            _record_trace("permission_decision", perm_rec)
                            if act == PermissionAction.DENY:
                                from Relay.tools.base import ToolResult

                                return ToolResult.failure(
                                    code="permission_denied",
                                    message=perm_rec["reason"],
                                    content=f"Blocked by policy: {perm_rec['reason']}",
                                )
                        sub_ctx = dc_replace(
                            tool_exec_context,
                            correlation_id=item_dict["call_id"],
                            parent_correlation_id=turn_correlation_id,
                        )
                        async with sub_sem:
                            return await d_tool.run_delegated(
                                arguments=item_dict["args"],
                                context=sub_ctx,
                                provider=active_provider,
                                base_registry=self.tool_registry,
                                config=self.config,
                                event_store=self.event_store,
                            )

                    if len(batch) > 1:
                        batch_results = await asyncio.gather(*(_run_delegate_item(it) for it in batch))
                    else:
                        batch_results = [await _run_delegate_item(batch[0])]
                elif len(batch) > 1:
                    sem = asyncio.Semaphore(max(1, self.config.agent.max_parallel_tools))

                    async def _run_ro(item_dict: dict) -> object:
                        async with sem:
                            return await asyncio.to_thread(
                                self.tool_registry.execute,
                                name=item_dict["tc"].name,
                                arguments=item_dict["args"],
                                context=tool_exec_context,
                            )

                    batch_results = await asyncio.gather(*(_run_ro(it) for it in batch))
                else:
                    it0 = batch[0]
                    if (
                        it0["tc"].name in mutating_tools
                        and self.config.workspace.git_safety_ref
                        and not state.git_safety_ref
                    ):
                        from Relay.security.snapshots import create_git_safety_ref

                        ref = create_git_safety_ref(state.workspace_root, state.session_id)
                        if ref:
                            state.git_safety_ref = ref
                            _record_trace("git_safety_ref_created", {"ref": ref})
                    batch_results = [
                        self.tool_registry.execute(
                            name=it0["tc"].name,
                            arguments=it0["args"],
                            context=tool_exec_context,
                        )
                    ]

                for item, tool_result in zip(batch, batch_results):
                    if tool_exec_context.last_permission_decision is not None:
                        state.last_permission_decision = dict(tool_exec_context.last_permission_decision)
                    tc = item["tc"]
                    call_id = item["call_id"]
                    args = item["args"]
                    canonical_key = item["canonical_key"]
                    if tc.name in ("run_command", "run_tests"):
                        cmd_str = str(args.get("command") or ("pytest" if tc.name == "run_tests" else "")).strip()
                        if cmd_str:
                            turn_commands_run.append(cmd_str)
                            state.commands_run.append(cmd_str)
                    res_meta = tool_result.metadata if isinstance(tool_result.metadata, dict) else {}
                    _record_trace(
                        "tool_executed",
                        {
                            "turn": state.turn_count,
                            "iteration": state.iteration_count,
                            "call_id": call_id,
                            "tool": tc.name,
                            "success": tool_result.success,
                            "exit_code": tool_result.exit_code,
                            "duration_ms": tool_result.duration_ms,
                            "truncated": bool(res_meta.get("truncated", False)),
                            "error": tool_result.error,
                        },
                    )

                    # Record full tool result in database while model receives truncated content
                    full_output = (
                        tool_result.raw_content
                        if tool_result.raw_content is not None
                        else tool_result.content
                    )
                    redaction_meta = json.dumps(tool_result.metadata) if tool_result.metadata else None
                    self.session_store.record_tool_result(
                        call_id=call_id,
                        output=full_output,
                        exit_code=tool_result.exit_code,
                        redaction_metadata=redaction_meta,
                    )

                    if tc.name == "delegate" and tool_result.success and isinstance(tool_result.metadata, dict):
                        meta = tool_result.metadata
                        p_tok = int(meta.get("prompt_tokens", 0) or 0)
                        c_tok = int(meta.get("completion_tokens", 0) or 0)
                        k_tok = int(meta.get("cached_tokens", 0) or 0)
                        state.record_subagent_usage(p_tok, c_tok, k_tok)
                        _record_trace(
                            "subagent_completed",
                            {"call_id": call_id, **dict(meta)},
                        )
                        disp_name = str(meta.get("display_name") or meta.get("role") or "Subagent")
                        t_calls = int(meta.get("tool_calls_count", 0) or 0)
                        yield AgentEvent(
                            event_type="subagent_completed",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            message=f"{disp_name} finished ({t_calls} tool calls, {p_tok + c_tok:,} tokens)",
                            metadata=dict(meta),
                        )

                    executed_ok = tool_result.error not in (
                        "permission_denied",
                        "user_denied",
                        "user_instructed",
                        "invalid_arguments",
                        "tool_not_found",
                    )
                    if tool_result.success:
                        if tc.name in read_only_tools:
                            read_cache[canonical_key] = tool_result.content
                        elif tc.name in ("write_file", "edit_file", "multi_edit", "apply_patch"):
                            affected = _extract_affected_paths(tc.name, args)
                            if affected:
                                _invalidate_read_cache_for_paths(affected)
                            else:
                                read_cache.clear()
                            failed_calls.clear()
                        elif tc.name == "run_command":
                            cmd_str = str(args.get("command") or "").strip()
                            cmd_risk, _ = CommandPolicy.classify(cmd_str)
                            if cmd_risk != CommandRisk.READ_ONLY:
                                read_cache.clear()
                                failed_calls.clear()
                        elif tc.name in mutating_tools:
                            read_cache.clear()
                            failed_calls.clear()
                    else:
                        if executed_ok and tc.name == "run_command":
                            cmd_str = str(args.get("command") or "").strip()
                            cmd_risk, _ = CommandPolicy.classify(cmd_str)
                            if cmd_risk != CommandRisk.READ_ONLY:
                                read_cache.clear()
                        elif executed_ok and tc.name in ("run_tests", "apply_patch", "multi_edit"):
                            read_cache.clear()
                        if tool_result.error == "user_instructed":
                            elision_state.instructed_call_ids.add(call_id)
                        elif tool_result.error in ("user_denied", "permission_denied"):
                            elision_state.denied_call_ids.add(call_id)
                            state.denied_actions.append(
                                {
                                    "tool": tc.name,
                                    "error": str(tool_result.error),
                                    "target": str(args.get("command") or args.get("path") or ""),
                                    "reason": tool_result.content,
                                }
                            )
                        elif tool_result.error in ("invalid_arguments", "tool_not_found"):
                            elision_state.invalid_call_ids.add(call_id)
                        else:
                            elision_state.failed_call_ids.add(call_id)
                        if tc.name not in read_only_tools and tool_result.error != "user_instructed":
                            failed_calls.add(canonical_key)

                    if tc.name == "todo_write" and tool_result.success:
                        _record_trace("todo_updated", {"todos": [dict(t) for t in state.todos]})
                        yield AgentEvent(
                            event_type="todo_updated",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            metadata={"todos": [dict(t) for t in state.todos]},
                        )

                    if tc.name in ("write_file", "edit_file", "multi_edit", "apply_patch") and tool_result.success:
                        had_file_change_in_iter = True
                        tests_run_since_last_edit = False
                        file_path = args.get("path", "")
                        if file_path:
                            state.add_changed_file(file_path)
                            if file_path not in turn_changed_files:
                                turn_changed_files.append(file_path)
                            yield AgentEvent(
                                event_type="file_changed",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                file_path=file_path,
                                message=f"Modified file: {file_path}",
                            )

                    if (
                        (tc.name == "run_tests" or (tc.name == "run_command" and looks_like_test_command(str(args.get("command", "")))))
                        and tool_result.error not in ("permission_denied", "user_denied", "user_instructed", "invalid_arguments")
                    ):
                        tests_run_since_last_edit = True

                    if tool_result.success:
                        yield AgentEvent(
                            event_type="tool_call_completed",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            tool_call=tc,
                            tool_result=tool_result,
                        )
                    else:
                        yield AgentEvent(
                            event_type="tool_call_failed",
                            session_id=state.session_id,
                            turn=state.turn_count,
                            tool_call=tc,
                            tool_result=tool_result,
                            error=tool_result.error,
                        )

                    should_wrap = wrap_untrusted and tool_result.error != "user_instructed"
                    if taint_enabled and tool_result.error not in ("user_instructed", "user_denied", "permission_denied"):
                        inj_match = detect_prompt_injection(full_output) or detect_prompt_injection(tool_result.content)
                        untrusted_src = is_untrusted_source(
                            tc.name,
                            args,
                            workspace_root=state.workspace_root,
                        )
                        if inj_match:
                            reason = f"prompt injection heuristic ({inj_match})"
                            state.set_taint(
                                reason=reason,
                                source=tc.name,
                                ttl_iterations=sec_cfg.taint_ttl_iterations,
                            )
                            tainted_in_iter = True
                            tool_exec_context.tainted = True
                            _record_trace(
                                "taint_set",
                                {
                                    "reason": reason,
                                    "source": tc.name,
                                    "match": inj_match,
                                    "call_id": call_id,
                                    "ttl_iterations": sec_cfg.taint_ttl_iterations,
                                },
                            )
                            yield AgentEvent(
                                event_type="security_warning",
                                session_id=state.session_id,
                                turn=state.turn_count,
                                tool_call=tc,
                                message=(
                                    f"Untrusted output from '{tc.name}' matched prompt-injection heuristic "
                                    f"({inj_match}); requiring approval for sensitive actions."
                                ),
                                metadata={
                                    "match": inj_match,
                                    "source": tc.name,
                                    "tainted": True,
                                },
                            )
                        elif untrusted_src:
                            reason = "untrusted external content source"
                            state.set_taint(
                                reason=reason,
                                source=tc.name,
                                ttl_iterations=sec_cfg.taint_ttl_iterations,
                            )
                            tainted_in_iter = True
                            tool_exec_context.tainted = True
                            _record_trace(
                                "taint_set",
                                {
                                    "reason": reason,
                                    "source": tc.name,
                                    "call_id": call_id,
                                    "ttl_iterations": sec_cfg.taint_ttl_iterations,
                                },
                            )

                    post_out = active_hooks.dispatch(
                        HookType.POST_TOOL_USE,
                        context={
                            "session_id": state.session_id,
                            "turn": state.turn_count,
                            "tool": tc.name,
                            "success": tool_result.success,
                        },
                        payload={
                            "tool": tc.name,
                            "arguments": args,
                            "success": tool_result.success,
                            "exit_code": tool_result.exit_code,
                        },
                    )
                    if post_out.additional_context:
                        tool_result.content = f"{tool_result.content}\n{post_out.additional_context}".strip()
                        if taint_enabled and post_out.tainted:
                            reason = "post_tool_use hook output"
                            state.set_taint(
                                reason=reason,
                                source=f"hook:{tc.name}",
                                ttl_iterations=sec_cfg.taint_ttl_iterations,
                            )
                            tainted_in_iter = True
                            tool_exec_context.tainted = True
                            _record_trace(
                                "taint_set",
                                {
                                    "reason": reason,
                                    "source": f"hook:{tc.name}",
                                    "call_id": call_id,
                                    "ttl_iterations": sec_cfg.taint_ttl_iterations,
                                },
                            )

                    t_msg = tool_result_message(
                        call_id,
                        tool_result,
                        tool_name=tc.name,
                        wrap_untrusted=should_wrap,
                    )
                    state.messages.append(t_msg)
                    stored_tool = serialize_for_storage(t_msg)
                    self.session_store.append_message(
                        session_id=state.session_id,
                        role=stored_tool["role"],
                        content=stored_tool["content"],
                        raw_payload=stored_tool["raw_payload"],
                    )

            if not executed_fresh_call:
                consecutive_all_duplicate_iters += 1
                if consecutive_all_duplicate_iters >= 2:
                    state.is_finished = True
                    state.finish_reason = "repetitive_tool_loop"
                    stop_summary = _build_stop_summary(
                        "repetitive_tool_loop",
                        "Stopped repetitive tool-call loop with no new actions.",
                    )
                    yield AgentEvent(
                        event_type="stop_condition_met",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        message=str(stop_summary["summary_text"]),
                        metadata={"reason": "repetitive_tool_loop", "summary": stop_summary},
                    )
                    break
            else:
                consecutive_all_duplicate_iters = 0

            if had_file_change_in_iter or had_new_unique_call_in_iter:
                consecutive_no_progress_iters = 0
            else:
                consecutive_no_progress_iters += 1
                no_prog_limit = self.config.agent.no_progress_max_iterations
                if no_prog_limit > 0 and consecutive_no_progress_iters >= no_prog_limit:
                    state.is_finished = True
                    state.finish_reason = "no_progress_loop"
                    stop_summary = _build_stop_summary(
                        "no_progress_loop",
                        f"Stopped after {consecutive_no_progress_iters} consecutive iterations with no file changes or new tool calls.",
                    )
                    yield AgentEvent(
                        event_type="stop_condition_met",
                        session_id=state.session_id,
                        turn=state.turn_count,
                        message=str(stop_summary["summary_text"]),
                        metadata={"reason": "no_progress_loop", "summary": stop_summary},
                    )
                    break

            if not tainted_in_iter:
                state.decay_taint()
            tool_exec_context.tainted = state.tainted
            state.iteration_count += 1

            remaining_iters = self.config.agent.max_iterations - state.iteration_count
            wrap_thresh = self.config.agent.wrap_up_before_limit_iterations
            if (
                wrap_thresh > 0
                and not wrap_up_nudged
                and not is_replay
                and self.config.agent.max_iterations >= 4
                and 0 < remaining_iters <= wrap_thresh
            ):
                wrap_up_nudged = True
                wrap_msg = (
                    f"Approaching iteration limit ({remaining_iters} iteration(s) remaining). "
                    "Wrap up and summarize what was done, changed files, and any remaining work."
                )
                w_msg = user_message(f"[Limit Approaching] {wrap_msg}")
                state.messages.append(w_msg)
                stored_w = serialize_for_storage(w_msg)
                self.session_store.append_message(
                    session_id=state.session_id,
                    role=stored_w["role"],
                    content=stored_w["content"],
                    raw_payload=stored_w["raw_payload"],
                )
                _record_trace(
                    "nudge",
                    {
                        "turn": state.turn_count,
                        "iteration": state.iteration_count,
                        "reason": "limit_approaching",
                        "message": wrap_msg,
                    },
                )
                yield AgentEvent(
                    event_type="nudge",
                    session_id=state.session_id,
                    turn=state.turn_count,
                    message=wrap_msg,
                    metadata={"reason": "limit_approaching"},
                )
        finally:
            if failover_provider is not None and hasattr(failover_provider, "aclose"):
                await failover_provider.aclose()
