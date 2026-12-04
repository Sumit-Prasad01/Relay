"""Trace inspection, permission explanation, and cost formatting utilities (Harness Phase 9)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from rich import box
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from Relay.cli.display import ACCENT, ACCENT_ALT, BORDER, DIM, MUTED, SUCCESS, WARNING, console


def _summarize_trace_event(event: Dict[str, Any]) -> str:
    ev_type = event.get("event_type", "")
    p = event.get("payload") or {}
    if ev_type == "model_request":
        return f"{p.get('provider', '')}/{p.get('model', '')} est_in={p.get('estimated_prompt_tokens', 0)} tools={p.get('tools_count', 0)}"
    if ev_type == "model_response":
        return (
            f"finish={p.get('finish_reason', '')} "
            f"in={p.get('prompt_tokens', 0)} out={p.get('completion_tokens', 0)} cached={p.get('cached_tokens', 0)} "
            f"calls={p.get('tool_calls_count', 0)}"
        )
    if ev_type == "tool_requested":
        return f"{p.get('tool', '')} (call={p.get('call_id', '')})"
    if ev_type == "permission_decision":
        return (
            f"{p.get('tool', '')} -> {p.get('decision', p.get('action', ''))} "
            f"[mode={p.get('mode', '')}, risk={p.get('risk', '')}, rule={p.get('rule', '')}]"
        )
    if ev_type == "tool_executed":
        status = "ok" if p.get("success") else f"err={p.get('error') or p.get('exit_code')}"
        trunc = " truncated" if p.get("truncated") else ""
        return f"{p.get('tool', '')} {status} ({p.get('duration_ms', 0)}ms{trunc})"
    if ev_type in ("retry", "retry_attempt"):
        return f"attempt={p.get('attempt', '?')} delay={p.get('delay_s', 0)}s {p.get('error_type', '')}"
    if ev_type == "self_correction":
        return f"attempt={p.get('attempt', '?')} reason={p.get('reason', '')}"
    if ev_type == "elision":
        return f"elided={p.get('elided_count', 0)} stale tool outputs"
    if ev_type == "compaction":
        return f"{p.get('messages_before', 0)}->{p.get('messages_after', 0)} msgs ({p.get('estimated_tokens_after', 0)} tok)"
    if ev_type == "stop":
        return f"reason={p.get('reason', '')} ({p.get('message', '')[:80]})"
    if ev_type == "nudge":
        return str(p.get("reason") or p.get("message") or "")[:90]
    if ev_type == "taint_set":
        return f"source={p.get('source', '')} ({p.get('reason', '')})"
    return ", ".join(f"{k}={v}" for k, v in list(p.items())[:4])


def build_trace_report(
    session_data: Dict[str, Any],
    events: List[Dict[str, Any]],
    estimate_cost_fn: Optional[Callable[[str, int, int, int], Optional[float]]] = None,
) -> Dict[str, Any]:
    """Build a normalized JSON-serializable trace report from persisted session events."""
    timeline: List[Dict[str, Any]] = []
    model_reqs = 0
    tool_execs = 0
    perm_decisions = 0
    retries = 0
    compactions = 0
    elisions = 0
    prompt_toks = 0
    comp_toks = 0
    cached_toks = 0
    stop_reason: Optional[str] = None
    last_perm: Optional[Dict[str, Any]] = None
    turns_seen = set()

    for idx, ev in enumerate(events, start=1):
        ev_type = ev.get("event_type", "")
        payload = ev.get("payload") or {}
        if isinstance(payload.get("turn"), int):
            turns_seen.add(payload["turn"])

        if ev_type == "model_request":
            model_reqs += 1
        elif ev_type == "model_response":
            prompt_toks += int(payload.get("prompt_tokens", 0) or 0)
            comp_toks += int(payload.get("completion_tokens", 0) or 0)
            cached_toks += int(payload.get("cached_tokens", 0) or 0)
        elif ev_type == "tool_executed":
            tool_execs += 1
        elif ev_type == "permission_decision":
            perm_decisions += 1
            last_perm = dict(payload)
        elif ev_type == "retry":
            retries += 1
        elif ev_type == "compaction":
            compactions += 1
        elif ev_type == "elision":
            elisions += 1
        elif ev_type == "stop":
            stop_reason = str(payload.get("reason") or "")

        timeline.append(
            {
                "seq": int(ev.get("seq") or idx),
                "timestamp": ev.get("created_at", ""),
                "correlation_id": ev.get("correlation_id"),
                "parent_correlation_id": ev.get("parent_correlation_id"),
                "event_type": ev_type,
                "turn": payload.get("turn"),
                "iteration": payload.get("iteration"),
                "summary": _summarize_trace_event(ev),
                "payload": payload,
            }
        )

    model_id = str(session_data.get("model") or "")
    est_cost = (
        estimate_cost_fn(model_id, prompt_toks, comp_toks, cached_toks)
        if estimate_cost_fn is not None and model_id
        else None
    )

    return {
        "session_id": session_data.get("id", ""),
        "provider": session_data.get("provider", ""),
        "model": model_id,
        "turns": len(turns_seen),
        "timeline": timeline,
        "summary": {
            "model_requests": model_reqs,
            "tool_calls": tool_execs,
            "permission_decisions": perm_decisions,
            "retries": retries,
            "compactions": compactions,
            "elisions": elisions,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "cached_tokens": cached_toks,
            "total_tokens": prompt_toks + comp_toks,
            "estimated_cost_usd": est_cost,
            "stop_reason": stop_reason or "completed",
            "last_permission_decision": last_perm,
        },
    }


def render_trace_timeline(report: Dict[str, Any], target_console: Optional[Any] = None) -> None:
    """Render compact session timeline trace in terminal."""
    out = target_console or console
    sid = str(report.get("session_id", ""))
    timeline = report.get("timeline") or []
    if not timeline:
        out.print(f"[{DIM}]No trace events recorded for session '{escape(sid)}'.[/{DIM}]")
        return

    table = Table(
        title=f"Execution Trace — {sid[:12]} ({report.get('provider')}/{report.get('model')})",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Seq", style=DIM, justify="right", no_wrap=True)
    table.add_column("Iter", style=MUTED, justify="right", no_wrap=True)
    table.add_column("Event", style=ACCENT_ALT, no_wrap=True)
    table.add_column("Details", style="#f8fafc")

    for row in timeline:
        it_val = row.get("iteration")
        it_str = str(it_val) if it_val is not None else "-"
        sub_prefix = "↳ " if row.get("parent_correlation_id") else ""
        table.add_row(
            str(row.get("seq", "")),
            it_str,
            f"{sub_prefix}{escape(str(row.get('event_type', '')))}",
            escape(str(row.get("summary", ""))),
        )

    out.print(table)
    s = report.get("summary") or {}
    cost_str = f" · est_cost=${s['estimated_cost_usd']:.4f}" if s.get("estimated_cost_usd") is not None else ""
    out.print(
        f"[{DIM}]Summary:[/{DIM}] model_reqs={s.get('model_requests', 0)} · tools={s.get('tool_calls', 0)} · "
        f"perms={s.get('permission_decisions', 0)} · retries={s.get('retries', 0)} · "
        f"tokens={s.get('total_tokens', 0):,} (in={s.get('prompt_tokens', 0):,}, out={s.get('completion_tokens', 0):,}, cached={s.get('cached_tokens', 0):,})"
        f"{cost_str} · stop={s.get('stop_reason', 'completed')}"
    )


def render_permission_explanation(decision: Optional[Dict[str, Any]], target_console: Optional[Any] = None) -> None:
    """Render explanation for the most recent permission evaluation."""
    out = target_console or console
    if not decision:
        out.print(f"[{DIM}]No permission decisions recorded yet in this session.[/{DIM}]")
        return

    body = (
        f"[{DIM}]Tool:[/{DIM}]        [bold #f8fafc]{escape(str(decision.get('tool', '')))}[/bold #f8fafc]\n"
        f"[{DIM}]Outcome:[/{DIM}]     [{ACCENT}]{escape(str(decision.get('decision', decision.get('action', ''))))}[/{ACCENT}]\n"
        f"[{DIM}]Mode:[/{DIM}]        [{WARNING}]{escape(str(decision.get('mode', '')))}[/{WARNING}]\n"
        f"[{DIM}]Risk Tier:[/{DIM}]   {escape(str(decision.get('risk', '')))}\n"
        f"[{DIM}]Rule:[/{DIM}]        {escape(str(decision.get('rule', 'none')))}\n"
        f"[{DIM}]Target:[/{DIM}]      {escape(str(decision.get('target', '')))}\n"
        f"[{DIM}]Explanation:[/{DIM}] [{SUCCESS}]{escape(str(decision.get('explanation', decision.get('reason', ''))))}[/{SUCCESS}]"
    )
    out.print(Panel(body, title="Last Permission Decision (/why)", box=box.ROUNDED, border_style=BORDER, expand=False))
