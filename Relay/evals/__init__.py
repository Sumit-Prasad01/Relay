"""Evaluation harness for deterministic agent benchmarking and regression gating."""

from Relay.evals.compare import CompareResult, ScenarioDelta, compare_reports, format_comparison
from Relay.evals.runner import find_scenarios, load_scenario, run_eval_suite, run_scenario
from Relay.evals.schema import EvalReport, EvalScenario, ScenarioResult

__all__ = [
    "CompareResult",
    "EvalReport",
    "EvalScenario",
    "ScenarioDelta",
    "ScenarioResult",
    "compare_reports",
    "find_scenarios",
    "format_comparison",
    "load_scenario",
    "run_eval_suite",
    "run_scenario",
]
