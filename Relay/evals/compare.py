"""Comparison and regression detection across EvalReport JSON snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from Relay.evals.schema import EvalReport, ScenarioResult


@dataclass
class ScenarioDelta:
    name: str
    baseline_success: bool
    current_success: bool
    regressed: bool
    improved: bool
    iterations_delta: int
    tool_calls_delta: int
    input_tokens_delta: int
    output_tokens_delta: int
    edit_failures_delta: int


@dataclass
class CompareResult:
    deltas: List[ScenarioDelta] = field(default_factory=list)
    missing_in_current: List[str] = field(default_factory=list)
    added_in_current: List[str] = field(default_factory=list)
    has_regressions: bool = False


def load_report(path: Path) -> EvalReport:
    return EvalReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


def compare_reports(baseline: EvalReport, current: EvalReport) -> CompareResult:
    """Compare two evaluation reports and flag any success regressions."""
    base_map: Dict[str, ScenarioResult] = {s.name: s for s in baseline.scenarios}
    curr_map: Dict[str, ScenarioResult] = {s.name: s for s in current.scenarios}

    deltas: List[ScenarioDelta] = []
    missing_in_current: List[str] = []
    added_in_current: List[str] = []
    has_regressions = False

    for name, base_sc in base_map.items():
        if name not in curr_map:
            missing_in_current.append(name)
            has_regressions = True
            continue
        curr_sc = curr_map[name]
        regressed = base_sc.success and not curr_sc.success
        improved = not base_sc.success and curr_sc.success
        if regressed:
            has_regressions = True
        deltas.append(
            ScenarioDelta(
                name=name,
                baseline_success=base_sc.success,
                current_success=curr_sc.success,
                regressed=regressed,
                improved=improved,
                iterations_delta=curr_sc.iterations - base_sc.iterations,
                tool_calls_delta=curr_sc.tool_calls - base_sc.tool_calls,
                input_tokens_delta=curr_sc.tokens.input - base_sc.tokens.input,
                output_tokens_delta=curr_sc.tokens.output - base_sc.tokens.output,
                edit_failures_delta=curr_sc.edit_failures - base_sc.edit_failures,
            )
        )

    for name in curr_map:
        if name not in base_map:
            added_in_current.append(name)

    return CompareResult(
        deltas=deltas,
        missing_in_current=missing_in_current,
        added_in_current=added_in_current,
        has_regressions=has_regressions,
    )


def format_comparison(cmp: CompareResult) -> str:
    """Format a human-readable comparison table."""
    lines = [
        f"{'Scenario':<34} {'Status':<12} {'Iter Δ':>7} {'Tools Δ':>8} {'InTok Δ':>9} {'OutTok Δ':>9} {'EditFail Δ':>11}",
        "-" * 96,
    ]
    for d in cmp.deltas:
        if d.regressed:
            status = "REGRESSION"
        elif d.improved:
            status = "IMPROVED"
        elif d.current_success:
            status = "PASS"
        else:
            status = "FAIL"
        lines.append(
            f"{d.name:<34} {status:<12} {d.iterations_delta:>+7d} {d.tool_calls_delta:>+8d} "
            f"{d.input_tokens_delta:>+9d} {d.output_tokens_delta:>+9d} {d.edit_failures_delta:>+11d}"
        )

    if cmp.missing_in_current:
        lines.append(f"\nMissing scenarios in current report: {', '.join(cmp.missing_in_current)}")
    if cmp.added_in_current:
        lines.append(f"\nNew scenarios added: {', '.join(cmp.added_in_current)}")
    if cmp.has_regressions:
        lines.append("\nRESULT: REGRESSION DETECTED")
    else:
        lines.append("\nRESULT: NO REGRESSIONS")
    return "\n".join(lines)
