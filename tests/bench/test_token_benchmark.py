"""Tests for the token optimization benchmark suite."""

from __future__ import annotations

import pytest

from scripts.bench_tokens import run_token_benchmarks


@pytest.mark.eval
@pytest.mark.asyncio
async def test_token_benchmarks_pass_and_collect_breakdown():
    report = await run_token_benchmarks()
    assert report["summary"]["total"] == 4
    assert report["summary"]["passed"] == 4
    assert report["summary"]["total_input_tokens_estimated"] > 0
    assert report["summary"]["max_peak_context_tokens"] > 0

    for sc in report["scenarios"]:
        assert sc["success"], f"Benchmark scenario '{sc['name']}' failed: {sc['failure_reasons']}"
        assert sc["total_input_tokens_estimated"] > 0
        assert sc["peak_context_tokens"] > 0
        bd = sc["breakdown"]
        assert bd["system_tokens"] > 0
        assert bd["tool_schema_tokens"] > 0
