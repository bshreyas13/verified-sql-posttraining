"""CPU-only unit tests for Day 3 components: mutation audit, locked-test guard, and SFT formatting."""

from __future__ import annotations

from pathlib import Path

import pytest

from verified_sql.data.audit_verifier import generate_mutants
from verified_sql.evaluation.evaluate import _check_locked_guard
from verified_sql.training.preflight import build_prompt_completion_rows


def test_locked_test_guard_blocks_without_flag() -> None:
    for locked in (
        Path("data/processed/bird/bird_minidev_test_subset.jsonl"),
        Path("data/processed/bird/bird_minidev_compatible.jsonl"),
        Path("data/processed/controlled/controlled_test_b.jsonl"),
    ):
        with pytest.raises(PermissionError):
            _check_locked_guard(locked, allow_locked_test=False)
        # Explicit opt-in succeeds
        _check_locked_guard(locked, allow_locked_test=True)

    # Validation splits are always allowed
    _check_locked_guard(Path("data/processed/bird/bird_val.jsonl"), allow_locked_test=False)
    _check_locked_guard(Path("data/processed/controlled/controlled_val.jsonl"), allow_locked_test=False)


def test_generate_mutants_produces_valid_targeted_mutations() -> None:
    task = {
        "schema_family": "fleet",
        "template_family": "left_join_zero_count",
        "gold_sql": (
            "SELECT s.segment_id, COUNT(i.incident_id) AS incident_count "
            "FROM segments AS s "
            "LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
            "AND i.severity = 'severe' AND i.occurred_at LIKE '2025%' "
            "WHERE s.road_class = 'arterial' GROUP BY s.segment_id"
        ),
    }
    mutants = generate_mutants(task)
    mtypes = {m.mutation_type for m in mutants}
    assert "left_to_inner_join" in mtypes
    assert "count_col_to_count_star" in mtypes
    assert "move_on_predicate_to_where" in mtypes
    assert "drop_year_filter" in mtypes


def test_build_prompt_completion_rows_appends_eos() -> None:
    class _FakeTokenizer:
        eos_token = "<|im_end|>"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    rows = build_prompt_completion_rows(
        [
            {
                "task_id": "t1",
                "question": "Count rows",
                "schema_text": "CREATE TABLE t (id INT);",
                "evidence": "",
                "gold_sql": "SELECT COUNT(*) FROM t",
                "prompt_tokens": 50,
                "completion_tokens": 10,
            }
        ],
        _FakeTokenizer(),
    )
    assert len(rows) == 1
    assert rows[0]["completion"] == "SELECT COUNT(*) FROM t<|im_end|>"
    assert rows[0]["total_tokens"] == 60
