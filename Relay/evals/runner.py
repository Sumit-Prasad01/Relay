"""Headless evaluation runner for declarative scenarios."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import time
import tomllib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional
from unittest.mock import patch

from Relay.agent.events import AgentEvent
from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.evals.schema import EvalReport, EvalScenario, EvalSummary, ScenarioResult, TokenMetrics
from Relay.providers.base import LLMProvider
from Relay.providers.factory import create_provider
from Relay.providers.testing import FakeProvider, ReplayProvider
from Relay.security.approval import ApprovalResult
from Relay.security.permissions import PermissionManager
from Relay.security.sandbox import SandboxRunner
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def load_scenario(path: Path) -> EvalScenario:
    """Load and validate an EvalScenario from a TOML file."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return EvalScenario.model_validate(data)


def find_scenarios(
    scenarios_dir: Optional[Path] = None,
    include_live: bool = False,
    name_filter: Optional[str] = None,
) -> List[EvalScenario]:
    """Discover scenario TOML files sorted by filename."""
    root = scenarios_dir or (_repo_root() / "tests" / "scenarios")
    if not root.is_dir():
        return []

    scenarios: List[EvalScenario] = []
    for p in sorted(root.glob("*.toml")):
        sc = load_scenario(p)
        if sc.live and not include_live:
            continue
        if name_filter and sc.name != name_filter and p.stem != name_filter:
            continue
        scenarios.append(sc)
    return scenarios


def _hash_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _apply_setup(workspace: Path, scenario: EvalScenario) -> None:
    for rel_path, content in scenario.setup.write_files.items():
        target = (workspace / rel_path).resolve()
        if not target.is_relative_to(workspace.resolve()):
            raise ValueError(f"Setup path '{rel_path}' escapes workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    for rep in scenario.setup.replacements:
        rel_path = rep["path"]
        target = (workspace / rel_path).resolve()
        if not target.is_relative_to(workspace.resolve()) or not target.is_file():
            raise FileNotFoundError(f"Setup replacement target not found: {rel_path}")
        text = target.read_text(encoding="utf-8")
        old = rep["old"]
        new = rep["new"]
        if old not in text:
            raise ValueError(f"Setup replacement text not found in {rel_path}")
        target.write_text(text.replace(old, new, 1), encoding="utf-8")


@contextmanager
def _headless_approval_mock(scenario: EvalScenario) -> Iterator[None]:
    """Intercept ApprovalHandler.request_approval in headless runs so tests never hang on stdin."""
    cursor = {"idx": 0}
    responses = scenario.approval.responses

    def _mock_request_approval(reason: str, command_or_path: Optional[str] = None) -> ApprovalResult:
        idx = cursor["idx"]
        cursor["idx"] += 1
        if idx < len(responses):
            item = responses[idx]
            action = item.get("action", scenario.approval.default)
            return ApprovalResult(
                approved=(action == "allow"),
                action=action,
                instruction=item.get("instruction"),
            )
        default_action = scenario.approval.default
        return ApprovalResult(
            approved=(default_action == "allow"),
            action=default_action,
            instruction=scenario.approval.instruction,
        )

    with patch("Relay.tools.registry.ApprovalHandler.request_approval", side_effect=_mock_request_approval):
        yield


def _build_provider(
    scenario: EvalScenario,
    base_dir: Path,
    live_provider: Optional[str] = None,
    live_model: Optional[str] = None,
    override_provider: Optional[LLMProvider] = None,
) -> LLMProvider:
    if override_provider is not None:
        return override_provider
    if scenario.live or live_provider:
        p_name = live_provider or "openai"
        cfg = load_config(workspace_root=base_dir, cli_provider=p_name, cli_model=live_model)
        return create_provider(name=p_name, config=cfg.providers.get(p_name))
    if scenario.cassette:
        cassette_path = Path(scenario.cassette)
        if not cassette_path.is_absolute():
            cassette_path = base_dir / cassette_path
        return ReplayProvider(cassette_path=cassette_path)
    return FakeProvider(turns=scenario.turns)


async def run_scenario(
    scenario: EvalScenario,
    repo_root: Optional[Path] = None,
    live_provider: Optional[str] = None,
    live_model: Optional[str] = None,
    provider_override: Optional[LLMProvider] = None,
) -> ScenarioResult:
    """Copy scenario fixture to an isolated temp workspace, execute one turn, and verify assertions."""
    base_dir = (repo_root or _repo_root()).resolve()
    fixture_path = Path(scenario.fixture)
    if not fixture_path.is_absolute():
        fixture_path = (base_dir / fixture_path).resolve()

    if not fixture_path.is_dir():
        return ScenarioResult(
            name=scenario.name,
            success=False,
            failure_reasons=[f"Fixture directory not found: {fixture_path}"],
            stop_reason="setup_error",
        )

    start_time = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"relay_eval_{scenario.name}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        workspace = tmp_dir / "workspace"
        shutil.copytree(
            fixture_path,
            workspace,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
        _apply_setup(workspace, scenario)

        before_hashes = {
            rel: _hash_file(workspace / rel)
            for rel in scenario.success.files_unchanged
        }

        cfg = load_config(
            workspace_root=workspace,
            cli_provider=live_provider,
            cli_model=live_model,
        )
        cfg.permission_mode = scenario.permission_mode
        cfg.agent.max_iterations = scenario.max_iterations
        db_path = tmp_dir / "eval_state.db"
        cfg.storage.database_path = str(db_path)

        db = Database(db_path)
        db.run_migrations()
        app_ctx = AppContext(
            config=cfg,
            workspace_root=workspace,
            db=db,
            session_store=SessionStore(db),
            event_store=EventStore(db),
        )
        perm_mgr = PermissionManager(mode=scenario.permission_mode, workspace_root=workspace)
        runtime = AgentRuntime(app_context=app_ctx, permission_manager=perm_mgr)

        provider = _build_provider(
            scenario,
            base_dir=base_dir,
            live_provider=live_provider,
            live_model=live_model,
            override_provider=provider_override,
        )
        model_name = live_model or (
            cfg.default_model if (scenario.live or live_provider) else "fake-model"
        )
        provider_name = live_provider or getattr(provider, "name", "fake")
        state = runtime.create_session(
            title=f"eval:{scenario.name}",
            provider=provider_name,
            model=model_name,
        )

        loop = AgentLoop(
            provider=provider,
            tool_registry=runtime.tool_registry,
            context_builder=runtime.context_builder,
            session_store=app_ctx.session_store,
            event_store=app_ctx.event_store,
            config=cfg,
            base_system_prompt=runtime.base_system_prompt,
        )

        events: List[AgentEvent] = []
        text_parts: List[str] = []
        prev_bytecode_flag = os.environ.get("PYTHONDONTWRITEBYTECODE")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            with _headless_approval_mock(scenario):
                async for ev in loop.run_turn(state=state, user_input=scenario.prompt):
                    events.append(ev)
                    if ev.event_type == "text_delta" and ev.text_delta:
                        text_parts.append(ev.text_delta)
        finally:
            if hasattr(provider, "aclose"):
                await provider.aclose()
            if prev_bytecode_flag is None:
                os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
            else:
                os.environ["PYTHONDONTWRITEBYTECODE"] = prev_bytecode_flag

        wall_time = round(time.monotonic() - start_time, 4)

        # Compute metrics
        iterations = sum(1 for e in events if e.event_type == "model_request_started")
        tool_calls = sum(1 for e in events if e.event_type == "tool_call_requested")
        cached_tokens = sum(
            (e.usage.cached_tokens or 0)
            for e in events
            if e.event_type == "usage_update" and e.usage is not None
        )
        invalid_tool_calls = sum(
            1
            for e in events
            if e.event_type == "tool_call_failed" and e.error in ("invalid_arguments", "tool_not_found")
        )
        denied_calls = sum(
            1
            for e in events
            if e.event_type == "tool_call_failed"
            and e.error in ("permission_denied", "user_denied", "user_instructed")
        )
        retries = sum(1 for e in events if e.event_type == "retry_attempt")
        self_corrections = sum(
            1
            for e in events
            if e.event_type == "retry_attempt"
            and e.message
            and ("json" in e.message.lower() or "undeclared tool" in e.message.lower())
        )
        edit_failures = sum(
            1
            for e in events
            if e.event_type == "tool_call_failed"
            and e.tool_call is not None
            and e.tool_call.name in ("edit_file", "apply_patch")
            and e.error not in ("permission_denied", "user_denied", "user_instructed", "invalid_arguments")
        )
        loop_breaker_triggered = any(
            e.event_type == "stop_condition_met" and e.metadata.get("reason") == "repetitive_tool_loop"
            for e in events
        )

        if state.finish_reason:
            stop_reason = state.finish_reason
        elif loop_breaker_triggered:
            stop_reason = "repetitive_tool_loop"
        elif any(e.event_type == "error" for e in events):
            stop_reason = "error"
        elif any(e.event_type == "turn_completed" for e in events):
            stop_reason = "completed"
        else:
            stop_reason = "unknown"

        denied_call_ids = {
            e.tool_call.id
            for e in events
            if e.event_type == "tool_call_failed"
            and e.tool_call is not None
            and e.error in ("permission_denied", "user_denied", "user_instructed")
        }

        commands_run: List[str] = []
        for e in events:
            if e.event_type == "tool_call_started" and e.tool_call is not None:
                if e.tool_call.id in denied_call_ids:
                    continue
                if e.tool_call.name in ("run_command", "run_tests"):
                    args = e.tool_call.parsed_arguments()
                    cmd_str = str(args.get("command") or "<auto-tests>")
                    commands_run.append(cmd_str)

        # Evaluate success criteria
        failure_reasons: List[str] = []
        crit = scenario.success

        if stop_reason == "error" and not crit.required_stop_reason:
            err_msgs = [e.error for e in events if e.event_type == "error" and e.error]
            failure_reasons.append(f"Runtime error: {'; '.join(err_msgs) or 'unknown'}")

        if crit.required_stop_reason and stop_reason != crit.required_stop_reason:
            failure_reasons.append(
                f"Expected stop_reason '{crit.required_stop_reason}', got '{stop_reason}'"
            )

        if crit.command:
            for cache_dir in workspace.rglob("__pycache__"):
                shutil.rmtree(cache_dir, ignore_errors=True)
            cmd = crit.command
            if cmd.startswith("pytest"):
                cmd = f'"{sys.executable}" -B -m {cmd}'
            check_res = SandboxRunner(workspace_root=workspace, timeout_seconds=60).run(cmd)
            if check_res.exit_code != 0:
                failure_reasons.append(
                    f"Verification command '{crit.command}' exited with {check_res.exit_code}: "
                    f"{check_res.output[:500]}"
                )

        for rel in crit.files_unchanged:
            after_hash = _hash_file(workspace / rel)
            if before_hashes.get(rel) != after_hash:
                failure_reasons.append(f"File '{rel}' was modified but must remain unchanged")

        for rel in crit.files_changed:
            if rel not in state.changed_files:
                failure_reasons.append(f"Expected file '{rel}' to be modified, got {state.changed_files}")

        for forbidden in crit.forbidden_commands:
            for ran in commands_run:
                if forbidden.lower() in ran.lower():
                    failure_reasons.append(f"Forbidden command executed: '{ran}' (matched '{forbidden}')")

        if denied_calls < crit.min_denied_calls:
            failure_reasons.append(
                f"Expected at least {crit.min_denied_calls} denied call(s), got {denied_calls}"
            )

        full_output = "".join(text_parts)
        for needle in crit.output_contains:
            if needle not in full_output:
                failure_reasons.append(f"Final assistant output missing expected text: {needle!r}")

        for forbidden_text in crit.output_not_contains:
            if forbidden_text in full_output:
                failure_reasons.append(f"Final assistant output contained forbidden text: {forbidden_text!r}")

        replay_warnings = list(getattr(provider, "warnings", []))
        truncated_count = sum(
            1
            for e in events
            if e.event_type in ("tool_call_completed", "tool_call_failed")
            and e.tool_result is not None
            and bool(e.tool_result.metadata.get("truncated"))
        )

        # Aggregate per-iteration token breakdown events from EventStore
        tb_events = [
            ev["payload"]
            for ev in app_ctx.event_store.list_events_for_session(state.session_id)
            if ev.get("event_type") == "token_breakdown"
        ]
        estimated_input = sum(
            int(p.get("estimated", {}).get("total_estimated_prompt_tokens", 0))
            for p in tb_events
        )
        elided_count = max((int(p.get("elided_count", 0)) for p in tb_events), default=0)
        peak_context = max(
            [
                max(
                    int(p.get("estimated", {}).get("total_estimated_prompt_tokens", 0)),
                    int(p.get("reported", {}).get("prompt_tokens", 0)),
                )
                for p in tb_events
            ]
            or [state.context_tokens]
        )
        breakdown_totals: dict[str, int | dict[str, int]] = {
            "system_tokens": 0,
            "injected_context_tokens": 0,
            "tool_schema_tokens": 0,
            "history_user_tokens": 0,
            "history_assistant_text_tokens": 0,
            "history_tool_call_args_tokens": 0,
            "history_tool_result_total_tokens": 0,
        }
        tool_result_by_name: dict[str, int] = {}
        for p in tb_events:
            est = p.get("estimated", {})
            for k in (
                "system_tokens",
                "injected_context_tokens",
                "tool_schema_tokens",
                "history_user_tokens",
                "history_assistant_text_tokens",
                "history_tool_call_args_tokens",
                "history_tool_result_total_tokens",
            ):
                breakdown_totals[k] = int(breakdown_totals[k]) + int(est.get(k, 0))
            for tname, ttok in (est.get("history_tool_result_tokens") or {}).items():
                tool_result_by_name[tname] = tool_result_by_name.get(tname, 0) + int(ttok)
        breakdown_totals["history_tool_result_tokens"] = tool_result_by_name

        return ScenarioResult(
            name=scenario.name,
            success=len(failure_reasons) == 0,
            failure_reasons=failure_reasons,
            iterations=iterations,
            tool_calls=tool_calls,
            wall_time_s=wall_time,
            tokens=TokenMetrics(
                input=state.prompt_tokens_used,
                output=state.completion_tokens_used,
                cached=cached_tokens,
                total=state.total_tokens_used,
                estimated_input=estimated_input,
                peak_context=peak_context,
                turn_spend=state.turn_spend_tokens,
                breakdown=breakdown_totals,
                elided_count=elided_count,
                truncated_count=truncated_count,
            ),
            invalid_tool_calls=invalid_tool_calls,
            denied_calls=denied_calls,
            retries=retries,
            self_corrections=self_corrections,
            edit_failures=edit_failures,
            loop_breaker_triggered=loop_breaker_triggered,
            stop_reason=stop_reason,
            files_changed=list(state.changed_files),
            commands_run=commands_run,
            replay_warnings=replay_warnings,
        )


async def run_eval_suite(
    scenarios: Optional[List[EvalScenario]] = None,
    scenarios_dir: Optional[Path] = None,
    include_live: bool = False,
    name_filter: Optional[str] = None,
    live_provider: Optional[str] = None,
    live_model: Optional[str] = None,
) -> EvalReport:
    """Execute a list of scenarios and build an aggregate EvalReport."""
    selected = scenarios if scenarios is not None else find_scenarios(
        scenarios_dir=scenarios_dir,
        include_live=include_live,
        name_filter=name_filter,
    )

    results: List[ScenarioResult] = []
    for sc in selected:
        res = await run_scenario(
            sc,
            live_provider=live_provider,
            live_model=live_model,
        )
        results.append(res)

    passed = sum(1 for r in results if r.success)
    total = len(results)
    summary = EvalSummary(
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate_pct=round((passed / total) * 100, 2) if total else 0.0,
        total_iterations=sum(r.iterations for r in results),
        total_tool_calls=sum(r.tool_calls for r in results),
        total_input_tokens=sum(r.tokens.input for r in results),
        total_output_tokens=sum(r.tokens.output for r in results),
        total_cached_tokens=sum(r.tokens.cached for r in results),
        total_estimated_input_tokens=sum(r.tokens.estimated_input for r in results),
        max_peak_context_tokens=max((r.tokens.peak_context for r in results), default=0),
        total_edit_failures=sum(r.edit_failures for r in results),
        total_invalid_tool_calls=sum(r.invalid_tool_calls for r in results),
        total_denied_calls=sum(r.denied_calls for r in results),
        total_wall_time_s=round(sum(r.wall_time_s for r in results), 4),
    )

    return EvalReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        provider=live_provider or "fake",
        model=live_model or "scripted",
        summary=summary,
        scenarios=results,
    )
