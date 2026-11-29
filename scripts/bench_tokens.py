"""Token optimization benchmark runner (Token Plan Phase 1.4)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Relay.evals.runner import load_scenario, run_scenario  # noqa: E402

BENCHMARK_SCENARIO_PATHS = [
    REPO_ROOT / "tests" / "scenarios" / "01_single_line_bug_fix.toml",
    REPO_ROOT / "tests" / "bench" / "scenarios" / "search_heavy_exploration.toml",
    REPO_ROOT / "tests" / "scenarios" / "05_feature_three_files_readme.toml",
    REPO_ROOT / "tests" / "scenarios" / "10_large_output_test_run.toml",
]


async def run_token_benchmarks() -> Dict[str, Any]:
    """Run the 4 token-benchmark scenarios and return structured metrics."""
    rows: List[Dict[str, Any]] = []
    for path in BENCHMARK_SCENARIO_PATHS:
        sc = load_scenario(path)
        res = await run_scenario(sc, repo_root=REPO_ROOT)
        rows.append(
            {
                "name": res.name,
                "success": res.success,
                "failure_reasons": res.failure_reasons,
                "iterations": res.iterations,
                "tool_calls": res.tool_calls,
                "total_input_tokens_estimated": res.tokens.estimated_input,
                "peak_context_tokens": res.tokens.peak_context,
                "reported_input_tokens": res.tokens.input,
                "reported_output_tokens": res.tokens.output,
                "cached_tokens": res.tokens.cached,
                "elided_count": res.tokens.elided_count,
                "truncated_count": res.tokens.truncated_count,
                "breakdown": res.tokens.breakdown,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": len(rows),
            "passed": sum(1 for r in rows if r["success"]),
            "total_iterations": sum(r["iterations"] for r in rows),
            "total_input_tokens_estimated": sum(r["total_input_tokens_estimated"] for r in rows),
            "max_peak_context_tokens": max((r["peak_context_tokens"] for r in rows), default=0),
            "total_elided_count": sum(r["elided_count"] for r in rows),
            "total_truncated_count": sum(r["truncated_count"] for r in rows),
        },
        "scenarios": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Relay token optimization benchmarks.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "bench" / "baseline.json")
    args = parser.parse_args()

    report = asyncio.run(run_token_benchmarks())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote token benchmark report to {args.out}")
    for sc in report["scenarios"]:
        status = "PASS" if sc["success"] else "FAIL"
        print(
            f"  [{status}] {sc['name']:<32} iter={sc['iterations']} "
            f"est_in={sc['total_input_tokens_estimated']} peak_ctx={sc['peak_context_tokens']} "
            f"elided={sc['elided_count']} truncated={sc['truncated_count']}"
        )
    return 0 if report["summary"]["passed"] == report["summary"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
