"""Top-level SQL evaluation entrypoint and deterministic gold result cache."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verified_sql.verifier.compare import ResultContract, compare_results
from verified_sql.verifier.executor import ExecutionResult, SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql


@dataclass(frozen=True)
class FixtureSpec:
    fixture_id: str
    db_path: Path


@dataclass(frozen=True)
class FixtureOutcome:
    fixture_id: str
    executed: bool
    matched: bool
    elapsed_sec: float
    reason_code: str
    row_count: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class EvalResult:
    parse_valid: bool
    exec_valid: bool
    per_fixture: list[FixtureOutcome]
    elapsed_sec: float
    reason_code: str
    reward: float
    fixtures_checked: int
    extracted_sql: str | None = None


class GoldCache:
    """In-memory cache of gold SQL execution outputs keyed by fixture file signature and SQL hash."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, int, int, str], tuple[tuple[str, ...], list[tuple[Any, ...]]]] = {}
        self.hits = 0
        self.misses = 0

    def _make_key(self, fixture: FixtureSpec, gold_sql: str) -> tuple[str, str, int, int, str]:
        resolved = Path(fixture.db_path).resolve()
        st = resolved.stat()
        sql_hash = hashlib.sha256(gold_sql.strip().encode("utf-8")).hexdigest()
        return (fixture.fixture_id, str(resolved), st.st_mtime_ns, st.st_size, sql_hash)

    def get_or_compute(
        self,
        fixture: FixtureSpec,
        gold_sql: str,
        executor: SandboxedExecutor,
        *,
        timeout_sec: float = 5.0,
        max_rows: int = 10_000,
    ) -> tuple[tuple[str, ...], list[tuple[Any, ...]]]:
        key = self._make_key(fixture, gold_sql)
        if key in self._store:
            self.hits += 1
            return self._store[key]

        self.misses += 1
        res: ExecutionResult = executor.execute(
            fixture.db_path,
            gold_sql,
            timeout_sec=timeout_sec,
            max_rows=max_rows,
        )
        if not res.ok:
            raise RuntimeError(
                f"Gold SQL failed on fixture '{fixture.fixture_id}' ({res.reason_code}): {res.detail}"
            )
        payload = (res.columns, res.rows)
        self._store[key] = payload
        return payload

    def verify_repeatability(
        self,
        gold_sql: str,
        fixtures: Sequence[FixtureSpec],
        executor: SandboxedExecutor,
        contract: ResultContract | None = None,
        *,
        timeout_sec: float = 5.0,
        max_rows: int = 10_000,
    ) -> bool:
        for fix in fixtures:
            r1 = executor.execute(fix.db_path, gold_sql, timeout_sec=timeout_sec, max_rows=max_rows)
            r2 = executor.execute(fix.db_path, gold_sql, timeout_sec=timeout_sec, max_rows=max_rows)
            if not r1.ok or not r2.ok:
                raise RuntimeError(
                    f"Gold repeatability check failed execution on '{fix.fixture_id}': "
                    f"r1={r1.reason_code}, r2={r2.reason_code}"
                )
            cmp = compare_results(r1.columns, r1.rows, r2.columns, r2.rows, contract)
            if not cmp.matched:
                raise RuntimeError(
                    f"Gold SQL is nondeterministic on '{fix.fixture_id}': {cmp.reason_code} ({cmp.detail})"
                )
        return True


def evaluate_sql(
    candidate: str,
    task: dict[str, Any],
    fixtures: Sequence[FixtureSpec],
    *,
    reward_mode: str = "suite",
    fail_fast: bool = False,
    executor: SandboxedExecutor | None = None,
    gold_cache: GoldCache | None = None,
    allow_fence: bool = True,
    timeout_sec: float = 2.0,
    max_rows: int = 10_000,
) -> EvalResult:
    if reward_mode not in ("single", "suite", "dense"):
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    if not fixtures:
        raise ValueError("fixtures must be non-empty")

    t0 = time.perf_counter()
    parsed = parse_and_validate_sql(candidate, allow_fence=allow_fence)
    if not parsed.valid or parsed.sql is None:
        return EvalResult(
            parse_valid=False,
            exec_valid=False,
            per_fixture=[],
            elapsed_sec=time.perf_counter() - t0,
            reason_code=parsed.reason_code,
            reward=0.0,
            fixtures_checked=0,
            extracted_sql=None,
        )

    gold_sql = str(task["gold_sql"]).strip()
    contract = ResultContract.from_dict(task.get("result_contract"))
    target_fixtures = [fixtures[0]] if reward_mode == "single" else list(fixtures)

    owns_executor = executor is None
    ex = executor if executor is not None else SandboxedExecutor()
    cache = gold_cache if gold_cache is not None else GoldCache()

    outcomes: list[FixtureOutcome] = []
    try:
        for fix in target_fixtures:
            gold_cols, gold_rows = cache.get_or_compute(
                fix,
                gold_sql,
                ex,
                timeout_sec=max(timeout_sec, 5.0),
                max_rows=max_rows,
            )
            cand_res = ex.execute(
                fix.db_path,
                parsed.sql,
                timeout_sec=timeout_sec,
                max_rows=max_rows,
            )
            if not cand_res.ok:
                outcomes.append(
                    FixtureOutcome(
                        fixture_id=fix.fixture_id,
                        executed=False,
                        matched=False,
                        elapsed_sec=cand_res.elapsed_sec,
                        reason_code=cand_res.reason_code,
                        row_count=None,
                        detail=cand_res.detail,
                    )
                )
            else:
                cmp = compare_results(
                    cand_res.columns,
                    cand_res.rows,
                    gold_cols,
                    gold_rows,
                    contract,
                )
                outcomes.append(
                    FixtureOutcome(
                        fixture_id=fix.fixture_id,
                        executed=True,
                        matched=cmp.matched,
                        elapsed_sec=cand_res.elapsed_sec,
                        reason_code=cmp.reason_code,
                        row_count=len(cand_res.rows),
                        detail=cmp.detail,
                    )
                )

            if reward_mode == "suite" and fail_fast and not outcomes[-1].matched:
                break
    finally:
        if owns_executor:
            ex.close()

    if reward_mode == "single":
        reward = 1.0 if outcomes[0].matched else 0.0
    elif reward_mode == "suite":
        reward = 1.0 if (len(outcomes) == len(target_fixtures) and all(o.matched for o in outcomes)) else 0.0
    else:  # dense
        reward = sum(1.0 for o in outcomes if o.matched) / len(target_fixtures)

    exec_valid = bool(outcomes) and all(o.executed for o in outcomes)
    if all(o.matched for o in outcomes) and len(outcomes) == len(target_fixtures):
        reason = "ok"
    else:
        reason = next((o.reason_code for o in outcomes if not o.matched), "mismatch")

    return EvalResult(
        parse_valid=True,
        exec_valid=exec_valid,
        per_fixture=outcomes,
        elapsed_sec=time.perf_counter() - t0,
        reason_code=reason,
        reward=reward,
        fixtures_checked=len(outcomes),
        extracted_sql=parsed.sql,
    )
