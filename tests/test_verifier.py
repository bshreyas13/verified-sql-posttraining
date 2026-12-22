"""Regression tests for parser, sandboxed executor, result comparator, evaluator, and rewards."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from verified_sql.rewards import RewardBatchStats, make_grpo_reward_fn
from verified_sql.verifier import (
    FixtureSpec,
    GoldCache,
    ResultContract,
    SandboxedExecutor,
    compare_results,
    evaluate_sql,
    parse_and_validate_sql,
)

FLEET_DDL = """
CREATE TABLE segments (
    segment_id INTEGER PRIMARY KEY,
    road_class TEXT NOT NULL
);
CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    severity TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);
CREATE TABLE exposure (
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    year INTEGER NOT NULL,
    vehicle_miles REAL NOT NULL,
    PRIMARY KEY(segment_id, year)
);
"""


def _make_fleet_db(
    path: Path,
    segments: list[tuple[int, str]],
    incidents: list[tuple[int, int, str, str]],
    exposure: list[tuple[int, int, float]] | None = None,
) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(FLEET_DDL)
    conn.executemany("INSERT INTO segments VALUES (?, ?)", segments)
    conn.executemany("INSERT INTO incidents VALUES (?, ?, ?, ?)", incidents)
    if exposure:
        conn.executemany("INSERT INTO exposure VALUES (?, ?, ?)", exposure)
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="module")
def shared_executor():
    with SandboxedExecutor(grace_sec=0.5) as ex:
        yield ex


@pytest.fixture
def fleet_pair(tmp_path: Path) -> list[FixtureSpec]:
    snap_a = _make_fleet_db(
        tmp_path / "fleet_a.sqlite",
        segments=[(1, "arterial"), (2, "arterial"), (3, "local")],
        incidents=[
            (10, 1, "severe", "2025-02-01"),
            (11, 1, "severe", "2025-04-01"),
            (12, 2, "severe", "2025-05-01"),
            (13, 3, "severe", "2025-06-01"),
        ],
        exposure=[(1, 2025, 100.0), (2, 2025, 100.0), (3, 2025, 50.0)],
    )
    snap_b = _make_fleet_db(
        tmp_path / "fleet_b.sqlite",
        segments=[(1, "arterial"), (2, "arterial"), (3, "local"), (4, "arterial")],
        incidents=[
            (10, 1, "severe", "2025-02-01"),
            (11, 1, "severe", "2025-04-01"),
            (12, 2, "severe", "2025-05-01"),
            (13, 3, "severe", "2025-06-01"),
            (14, 4, "minor", "2025-07-01"),
            (15, 2, "severe", "2024-12-31"),
        ],
        exposure=[(1, 2025, 100.0), (2, 2025, 200.0), (3, 2025, 50.0), (4, 2025, 300.0)],
    )
    return [FixtureSpec("snap_a", snap_a), FixtureSpec("snap_b", snap_b)]


# ---------------------------------------------------------------------------
# 1. Motivating counterexample & semantic error families
# ---------------------------------------------------------------------------


def test_motivating_left_vs_inner_join_counterexample(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = (
        "SELECT s.segment_id, COUNT(i.incident_id) AS cnt "
        "FROM segments s LEFT JOIN incidents i "
        "ON i.segment_id = s.segment_id AND i.severity = 'severe' AND i.occurred_at LIKE '2025%' "
        "WHERE s.road_class = 'arterial' GROUP BY s.segment_id"
    )
    wrong_inner = gold.replace("LEFT JOIN", "INNER JOIN")
    task = {"gold_sql": gold, "result_contract": {"ordered": False, "numeric_tolerance": 1e-6}}
    cache = GoldCache()

    r1 = evaluate_sql(wrong_inner, task, fleet_pair, reward_mode="single", executor=shared_executor, gold_cache=cache)
    r2 = evaluate_sql(wrong_inner, task, fleet_pair, reward_mode="suite", fail_fast=False, executor=shared_executor, gold_cache=cache)

    assert r1.reward == 1.0  # accidental match on snapshot A
    assert r2.reward == 0.0  # caught by snapshot B
    assert r2.per_fixture[0].matched is True
    assert r2.per_fixture[1].matched is False


def test_equivalent_sql_phrasing_cte_and_aliases(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = (
        "SELECT s.segment_id, COUNT(i.incident_id) "
        "FROM segments s LEFT JOIN incidents i "
        "ON i.segment_id = s.segment_id AND i.severity = 'severe' AND i.occurred_at LIKE '2025%' "
        "WHERE s.road_class = 'arterial' GROUP BY s.segment_id"
    )
    equivalent_cte = (
        "WITH sev_2025 AS ("
        "  SELECT incident_id, segment_id FROM incidents "
        "  WHERE occurred_at >= '2025-01-01' AND occurred_at < '2026-01-01' AND severity = 'severe'"
        ") "
        "SELECT seg.segment_id AS id, COUNT(ev.incident_id) AS n "
        "FROM segments AS seg LEFT JOIN sev_2025 AS ev ON ev.segment_id = seg.segment_id "
        "WHERE seg.road_class = 'arterial' GROUP BY seg.segment_id"
    )
    task = {"gold_sql": gold}
    res = evaluate_sql(equivalent_cte, task, fleet_pair, reward_mode="suite", executor=shared_executor)
    assert res.reward == 1.0
    assert res.reason_code == "ok"


def test_dropped_predicate_caught_on_second_snapshot(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = (
        "SELECT segment_id, COUNT(*) FROM incidents "
        "WHERE severity = 'severe' AND occurred_at LIKE '2025%' GROUP BY segment_id"
    )
    dropped_year = (
        "SELECT segment_id, COUNT(*) FROM incidents "
        "WHERE severity = 'severe' GROUP BY segment_id"
    )
    task = {"gold_sql": gold}
    r1 = evaluate_sql(dropped_year, task, fleet_pair, reward_mode="single", executor=shared_executor)
    r2 = evaluate_sql(dropped_year, task, fleet_pair, reward_mode="suite", executor=shared_executor)
    assert r1.reward == 1.0
    assert r2.reward == 0.0


def test_count_star_vs_count_col_on_left_join(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = (
        "SELECT s.segment_id, COUNT(i.incident_id) "
        "FROM segments s LEFT JOIN incidents i "
        "ON i.segment_id = s.segment_id AND i.severity = 'severe' AND i.occurred_at LIKE '2025%' "
        "WHERE s.road_class = 'arterial' GROUP BY s.segment_id"
    )
    wrong_star = gold.replace("COUNT(i.incident_id)", "COUNT(*)")
    task = {"gold_sql": gold}
    assert evaluate_sql(wrong_star, task, fleet_pair, reward_mode="single", executor=shared_executor).reward == 1.0
    assert evaluate_sql(wrong_star, task, fleet_pair, reward_mode="suite", executor=shared_executor).reward == 0.0


def test_join_grain_sum_inflation(tmp_path: Path, shared_executor: SandboxedExecutor) -> None:
    # Snapshot A: every segment has exactly 1 incident -> fanout doesn't inflate SUM!
    a = _make_fleet_db(
        tmp_path / "g_a.sqlite",
        [(1, "arterial"), (2, "arterial")],
        [(1, 1, "severe", "2025-01-01"), (2, 2, "severe", "2025-01-02")],
        [(1, 2025, 100.0), (2, 2025, 200.0)],
    )
    # Snapshot B: segment 1 has 2 incidents -> naive join doubles its exposure!
    b = _make_fleet_db(
        tmp_path / "g_b.sqlite",
        [(1, "arterial"), (2, "arterial")],
        [(1, 1, "severe", "2025-01-01"), (2, 1, "severe", "2025-01-02"), (3, 2, "severe", "2025-01-03")],
        [(1, 2025, 100.0), (2, 2025, 200.0)],
    )
    fixtures = [FixtureSpec("a", a), FixtureSpec("b", b)]
    gold = "SELECT SUM(vehicle_miles) FROM exposure WHERE year = 2025"
    inflated = "SELECT SUM(e.vehicle_miles) FROM exposure e JOIN incidents i ON i.segment_id = e.segment_id WHERE e.year = 2025"
    task = {"gold_sql": gold}
    assert evaluate_sql(inflated, task, fixtures, reward_mode="single", executor=shared_executor).reward == 1.0
    assert evaluate_sql(inflated, task, fixtures, reward_mode="suite", executor=shared_executor).reward == 0.0


def test_ratio_of_sums_vs_avg_of_ratios(tmp_path: Path, shared_executor: SandboxedExecutor) -> None:
    # Snapshot A: equal denominators (100, 100) -> SUM/SUM == AVG(num/den)
    a = _make_fleet_db(
        tmp_path / "r_a.sqlite",
        [(1, "arterial"), (2, "arterial")],
        [(1, 1, "severe", "2025-01-01"), (2, 1, "severe", "2025-01-02"), (3, 2, "severe", "2025-01-03")],
        [(1, 2025, 100.0), (2, 2025, 100.0)],
    )
    # Snapshot B: unequal denominators (100, 300) -> SUM/SUM != AVG(num/den)
    b = _make_fleet_db(
        tmp_path / "r_b.sqlite",
        [(1, "arterial"), (2, "arterial")],
        [(1, 1, "severe", "2025-01-01"), (2, 1, "severe", "2025-01-02"), (3, 2, "severe", "2025-01-03")],
        [(1, 2025, 100.0), (2, 2025, 300.0)],
    )
    fixtures = [FixtureSpec("a", a), FixtureSpec("b", b)]
    gold = (
        "WITH c AS (SELECT segment_id, COUNT(*) AS cnt FROM incidents GROUP BY segment_id) "
        "SELECT 1.0 * SUM(c.cnt) / SUM(e.vehicle_miles) FROM c JOIN exposure e ON e.segment_id = c.segment_id"
    )
    avg_of_ratios = (
        "WITH c AS (SELECT segment_id, COUNT(*) AS cnt FROM incidents GROUP BY segment_id) "
        "SELECT AVG(1.0 * c.cnt / e.vehicle_miles) FROM c JOIN exposure e ON e.segment_id = c.segment_id"
    )
    task = {"gold_sql": gold}
    assert evaluate_sql(avg_of_ratios, task, fixtures, reward_mode="single", executor=shared_executor).reward == 1.0
    assert evaluate_sql(avg_of_ratios, task, fixtures, reward_mode="suite", executor=shared_executor).reward == 0.0


def test_hardcoded_constant_accidental_match(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = "SELECT COUNT(*) FROM segments WHERE road_class = 'arterial'"
    constant = "SELECT 2"
    task = {"gold_sql": gold}
    assert evaluate_sql(constant, task, fleet_pair, reward_mode="single", executor=shared_executor).reward == 1.0
    assert evaluate_sql(constant, task, fleet_pair, reward_mode="suite", executor=shared_executor).reward == 0.0


def test_empty_result_accidental_match_and_shape_check(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = "SELECT segment_id FROM incidents WHERE severity = 'minor'"
    always_empty = "SELECT segment_id FROM incidents WHERE 1 = 0"
    wrong_cols_empty = "SELECT segment_id, severity FROM incidents WHERE 1 = 0"
    task = {"gold_sql": gold}
    # Snap A has 0 minor incidents; Snap B has 1 minor incident.
    assert evaluate_sql(always_empty, task, fleet_pair, reward_mode="single", executor=shared_executor).reward == 1.0
    assert evaluate_sql(always_empty, task, fleet_pair, reward_mode="suite", executor=shared_executor).reward == 0.0
    # Even when both return 0 rows, wrong column count must fail.
    r_cols = evaluate_sql(wrong_cols_empty, task, fleet_pair, reward_mode="single", executor=shared_executor)
    assert r_cols.reward == 0.0
    assert r_cols.reason_code == "shape_mismatch"


def test_top_k_with_explicit_ties(tmp_path: Path, shared_executor: SandboxedExecutor) -> None:
    db = _make_fleet_db(
        tmp_path / "topk.sqlite",
        [(1, "a"), (2, "a"), (3, "a")],
        [],
        [(1, 2025, 100.0), (2, 2025, 100.0), (3, 2025, 50.0)],
    )
    fixtures = [FixtureSpec("d0", db)]
    gold = "SELECT segment_id, vehicle_miles FROM exposure ORDER BY vehicle_miles DESC, segment_id ASC LIMIT 2"
    wrong_tie = "SELECT segment_id, vehicle_miles FROM exposure ORDER BY vehicle_miles DESC, segment_id DESC LIMIT 2"
    task = {"gold_sql": gold, "result_contract": {"ordered": True}}
    assert evaluate_sql(gold, task, fixtures, executor=shared_executor).reward == 1.0
    assert evaluate_sql(wrong_tie, task, fixtures, executor=shared_executor).reward == 0.0


# ---------------------------------------------------------------------------
# 2. Comparator edge cases (multiplicity, NULL, ordering, floats)
# ---------------------------------------------------------------------------


def test_compare_duplicate_multiplicity() -> None:
    res = compare_results(("x",), [(1,), (1,), (2,)], ("x",), [(1,), (2,)], ResultContract(ordered=False))
    assert res.matched is False
    assert res.reason_code == "shape_mismatch"
    res2 = compare_results(("x",), [(1,), (1,), (2,)], ("x",), [(1,), (2,), (2,)], ResultContract(ordered=False))
    assert res2.matched is False
    assert res2.reason_code == "value_mismatch"


def test_compare_unordered_vs_ordered() -> None:
    rows_a = [(1,), (2,)]
    rows_b = [(2,), (1,)]
    assert compare_results(("x",), rows_a, ("x",), rows_b, ResultContract(ordered=False)).matched is True
    assert compare_results(("x",), rows_a, ("x",), rows_b, ResultContract(ordered=True)).matched is False


def test_compare_null_semantics() -> None:
    assert compare_results(("x",), [(None,)], ("x",), [(None,)]).matched is True
    assert compare_results(("x",), [(None,)], ("x",), [(0,)]).matched is False
    assert compare_results(("x",), [(None,)], ("x",), [("",)]).matched is False


def test_compare_float_tolerance_and_int_equivalence() -> None:
    c = ResultContract(ordered=False, abs_tol=1e-6, rel_tol=1e-6)
    assert compare_results(("x",), [(1,)], ("x",), [(1.0,)], c).matched is True
    assert compare_results(("x",), [(1.0000001,)], ("x",), [(1.0,)], c).matched is True
    assert compare_results(("x",), [(1.01,)], ("x",), [(1.0,)], c).matched is False
    assert compare_results(("x",), [("1",)], ("x",), [(1,)], c).matched is False
    assert compare_results(("x",), [(float("nan"),)], ("x",), [(float("nan"),)], c).matched is False
    # Unordered multiset matching with tolerance across rounding boundary
    assert compare_results(("x",), [(1.0000002,), (2.0,)], ("x",), [(2.0,), (1.0,)], c).matched is True


def test_compare_column_names_flag() -> None:
    c_ignore = ResultContract(check_column_names=False)
    c_check = ResultContract(check_column_names=True)
    assert compare_results(("a",), [(1,)], ("b",), [(1,)], c_ignore).matched is True
    res = compare_results(("a",), [(1,)], ("b",), [(1,)], c_check)
    assert res.matched is False
    assert res.reason_code == "column_name_mismatch"


# ---------------------------------------------------------------------------
# 3. Parser, fence extraction, SQL injection & defense-in-depth authorizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,allow_fence,expected_ok,expected_reason",
    [
        ("SELECT 1", True, True, "ok"),
        ("```sql\nSELECT 1\n```", True, True, "ok"),
        ("```\nSELECT 1\n```", True, True, "ok"),
        ("```sql\nSELECT 1\n```", False, False, "wrapper_invalid"),
        ("Here is SQL:\n```sql\nSELECT 1\n```", True, False, "wrapper_invalid"),
        ("```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```", True, False, "wrapper_invalid"),
        ("SELECT 1; DROP TABLE segments;", True, False, "multi_statement"),
        ("DROP TABLE segments", True, False, "non_select"),
        ("REPLACE INTO segments VALUES (9, 'x')", True, False, "non_select"),
        ("SELECT REPLACE('abc', 'a', 'b')", True, True, "ok"),
        ("SELECT load_extension('evil.so')", True, False, "forbidden_function"),
        ("   ", True, False, "empty_candidate"),
    ],
)
def test_parser_wrappers_and_safety(
    raw: str, allow_fence: bool, expected_ok: bool, expected_reason: str
) -> None:
    parsed = parse_and_validate_sql(raw, allow_fence=allow_fence)
    assert parsed.valid is expected_ok
    assert parsed.reason_code == expected_reason


@pytest.mark.parametrize(
    "dangerous_sql",
    [
        "INSERT INTO segments VALUES (99, 'bad')",
        "UPDATE segments SET road_class = 'bad'",
        "DELETE FROM segments",
        "DROP TABLE segments",
        "CREATE TABLE evil (id INTEGER)",
        "PRAGMA table_info(segments)",
        "ATTACH DATABASE ':memory:' AS extra",
        "SELECT load_extension('nonexistent')",
    ],
)
def test_executor_authorizer_blocks_bypass(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor, dangerous_sql: str
) -> None:
    # Call executor directly, bypassing the AST parser, to verify defense-in-depth!
    res = shared_executor.execute(fleet_pair[0].db_path, dangerous_sql, timeout_sec=2.0)
    assert res.ok is False
    assert res.reason_code == "auth_denied"


def test_executor_timeout_and_recovery(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    infinite_cte = (
        "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
        "SELECT COUNT(*) FROM inf"
    )
    res = shared_executor.execute(fleet_pair[0].db_path, infinite_cte, timeout_sec=0.3)
    assert res.ok is False
    assert res.reason_code == "timeout"

    # Next valid query must succeed cleanly on the same SandboxedExecutor instance!
    ok_res = shared_executor.execute(fleet_pair[0].db_path, "SELECT COUNT(*) FROM segments", timeout_sec=2.0)
    assert ok_res.ok is True
    assert ok_res.rows == [(3,)]


def test_executor_row_limit_exceeded(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gen_20 = (
        "WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM seq WHERE x < 20) "
        "SELECT x FROM seq"
    )
    res = shared_executor.execute(fleet_pair[0].db_path, gen_20, max_rows=5)
    assert res.ok is False
    assert res.reason_code == "row_limit_exceeded"


# ---------------------------------------------------------------------------
# 4. GoldCache, reward modes, fail-fast & TRL reward adapter
# ---------------------------------------------------------------------------


def test_gold_cache_repeatability_and_hits(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = "SELECT segment_id FROM segments WHERE road_class = 'arterial'"
    cache = GoldCache()
    assert cache.verify_repeatability(gold, fleet_pair, shared_executor) is True
    task = {"gold_sql": gold}
    evaluate_sql(gold, task, fleet_pair, reward_mode="suite", executor=shared_executor, gold_cache=cache)
    assert cache.misses == 2
    assert cache.hits == 0
    evaluate_sql(gold, task, fleet_pair, reward_mode="suite", executor=shared_executor, gold_cache=cache)
    assert cache.hits == 2


def test_reward_modes_single_suite_failfast_and_dense(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = "SELECT COUNT(*) FROM segments WHERE road_class = 'arterial'"
    task = {"gold_sql": gold}

    # Matches snap_a (2), fails snap_b (3)
    const_2 = "SELECT 2"
    r_single = evaluate_sql(const_2, task, fleet_pair, reward_mode="single", executor=shared_executor)
    r_suite = evaluate_sql(const_2, task, fleet_pair, reward_mode="suite", fail_fast=False, executor=shared_executor)
    r_dense = evaluate_sql(const_2, task, fleet_pair, reward_mode="dense", executor=shared_executor)
    assert r_single.reward == 1.0 and r_single.fixtures_checked == 1
    assert r_suite.reward == 0.0 and r_suite.fixtures_checked == 2
    assert r_dense.reward == pytest.approx(0.5)

    # Fails snap_a (99), verify suite fail_fast stops after 1 check
    wrong_all = "SELECT 99"
    r_ff = evaluate_sql(wrong_all, task, fleet_pair, reward_mode="suite", fail_fast=True, executor=shared_executor)
    assert r_ff.reward == 0.0 and r_ff.fixtures_checked == 1


def test_make_grpo_reward_fn_string_and_chat_formats(
    fleet_pair: list[FixtureSpec], shared_executor: SandboxedExecutor
) -> None:
    gold = "SELECT COUNT(*) FROM segments WHERE road_class = 'arterial'"
    tasks = {"t1": {"task_id": "t1", "gold_sql": gold}}
    fixtures_map = {"t1": fleet_pair}
    stats: list[RewardBatchStats] = []
    cache = GoldCache()

    reward_fn = make_grpo_reward_fn(
        task_lookup=lambda tid: tasks[tid],
        fixture_lookup=lambda tid: fixtures_map[tid],
        reward_mode="suite",
        fail_fast=True,
        executor=shared_executor,
        gold_cache=cache,
        stats_history=stats,
    )

    completions = [
        gold,
        [{"role": "assistant", "content": "```sql\nSELECT 2\n```"}],
        "DROP TABLE segments",
        "SELECT COUNT(*) FROM missing_table",
    ]
    rewards = reward_fn(completions=completions, task_id=["t1", "t1", "t1", "t1"])
    assert rewards == [1.0, 0.0, 0.0, 0.0]
    assert len(stats) == 1
    assert stats[0].count == 4
    assert stats[0].mean_reward == pytest.approx(0.25)
    assert stats[0].parse_valid_rate == pytest.approx(0.75)
    assert stats[0].exec_valid_rate == pytest.approx(0.50)
