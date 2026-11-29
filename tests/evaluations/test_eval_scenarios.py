"""Deterministic scenario evaluation tests and CLI comparison checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from Relay.cli.app import app
from Relay.evals.compare import compare_reports, format_comparison
from Relay.evals.runner import find_scenarios, run_scenario
from Relay.evals.schema import EvalReport, EvalSummary, ScenarioResult, TokenMetrics

DETERMINISTIC_SCENARIOS = find_scenarios(include_live=False)


def test_at_least_ten_deterministic_scenarios_exist():
    assert len(DETERMINISTIC_SCENARIOS) >= 10


@pytest.mark.eval
@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", DETERMINISTIC_SCENARIOS, ids=[s.name for s in DETERMINISTIC_SCENARIOS])
async def test_eval_scenario(scenario):
    result = await run_scenario(scenario)
    assert result.success, (
        f"Scenario '{scenario.name}' failed:\n"
        + "\n".join(f"  - {r}" for r in result.failure_reasons)
    )


def test_compare_reports_detects_regression():
    base = EvalReport(
        generated_at="2026-01-01T00:00:00Z",
        provider="fake",
        model="scripted",
        summary=EvalSummary(total=2, passed=2, failed=0, pass_rate_pct=100.0),
        scenarios=[
            ScenarioResult(name="s1", success=True, iterations=3, tool_calls=4, tokens=TokenMetrics(input=500, output=50)),
            ScenarioResult(name="s2", success=True, iterations=2, tool_calls=2, tokens=TokenMetrics(input=300, output=30)),
        ],
    )
    improved = EvalReport(
        generated_at="2026-01-02T00:00:00Z",
        provider="fake",
        model="scripted",
        summary=EvalSummary(total=2, passed=2, failed=0, pass_rate_pct=100.0),
        scenarios=[
            ScenarioResult(name="s1", success=True, iterations=2, tool_calls=4, tokens=TokenMetrics(input=350, output=40)),
            ScenarioResult(name="s2", success=True, iterations=2, tool_calls=2, tokens=TokenMetrics(input=300, output=30)),
        ],
    )
    cmp_ok = compare_reports(base, improved)
    assert not cmp_ok.has_regressions
    assert cmp_ok.deltas[0].input_tokens_delta == -150

    regressed = EvalReport(
        generated_at="2026-01-02T00:00:00Z",
        provider="fake",
        model="scripted",
        summary=EvalSummary(total=2, passed=1, failed=1, pass_rate_pct=50.0),
        scenarios=[
            ScenarioResult(name="s1", success=False, iterations=3, tool_calls=4, tokens=TokenMetrics(input=500, output=50)),
            ScenarioResult(name="s2", success=True, iterations=2, tool_calls=2, tokens=TokenMetrics(input=300, output=30)),
        ],
    )
    cmp_bad = compare_reports(base, regressed)
    assert cmp_bad.has_regressions
    assert "REGRESSION DETECTED" in format_comparison(cmp_bad)


def test_cli_eval_run_and_compare(tmp_path: Path):
    runner = CliRunner()
    out_file = tmp_path / "eval_out.json"

    res = runner.invoke(
        app,
        ["eval", "run", "--scenario", "01_single_line_bug_fix", "--out", str(out_file)],
    )
    assert res.exit_code == 0, res.output
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["summary"]["passed"] == 1

    cmp_res = runner.invoke(app, ["eval", "compare", str(out_file), str(out_file)])
    assert cmp_res.exit_code == 0, cmp_res.output
    assert "NO REGRESSIONS" in cmp_res.output
