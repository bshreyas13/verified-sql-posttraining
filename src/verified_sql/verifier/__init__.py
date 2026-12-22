"""Deterministic, read-only SQLite execution verifier and reward evaluation."""

from verified_sql.verifier.compare import CompareResult, ResultContract, compare_results
from verified_sql.verifier.evaluator import (
    EvalResult,
    FixtureOutcome,
    FixtureSpec,
    GoldCache,
    evaluate_sql,
)
from verified_sql.verifier.executor import ExecutionResult, SandboxedExecutor
from verified_sql.verifier.parser import ParseResult, extract_sql_candidate, parse_and_validate_sql

__all__ = [
    "CompareResult",
    "EvalResult",
    "ExecutionResult",
    "FixtureOutcome",
    "FixtureSpec",
    "GoldCache",
    "ParseResult",
    "ResultContract",
    "SandboxedExecutor",
    "compare_results",
    "evaluate_sql",
    "extract_sql_candidate",
    "parse_and_validate_sql",
]
