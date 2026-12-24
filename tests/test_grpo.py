"""CPU-only unit tests for GRPO dataset ordering, grouping assertions, budget math, and curve plotting."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from verified_sql.training.grpo import (
    compute_recalibrated_step_budget,
    make_instrumented_grpo_reward_fn,
    plot_grpo_curves,
    prepare_grpo_dataset,
    summarize_step_times,
)
from verified_sql.verifier.evaluator import FixtureSpec, GoldCache
from verified_sql.verifier.executor import SandboxedExecutor


class _DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + "\nassistant:"


def test_prepare_grpo_dataset_preserves_exact_order(tmp_path: Path) -> None:
    ds_path = tmp_path / "rl.jsonl"
    rows = [
        {
            "task_id": f"task_{i:03d}",
            "schema_family": "fleet",
            "template_family": "left_join_zero_count",
            "question": f"Q {i}",
            "schema_text": "CREATE TABLE t (id INT);",
            "evidence": "",
            "gold_sql": "SELECT 1",
            "fixture_ids": [f"f_{i}"],
            "fixture_paths": [str(tmp_path / f"f_{i}.sqlite")],
            "result_contract": {"ordered": False, "numeric_tolerance": 1e-6},
            "prompt_tokens": 120,
        }
        for i in (7, 2, 9, 1)
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    hf_ds, _, _, _ = prepare_grpo_dataset(ds_path, _DummyTokenizer(), prompt_cap=1024)
    assert [hf_ds[i]["task_id"] for i in range(len(hf_ds))] == ["task_007", "task_002", "task_009", "task_001"]


def test_instrumented_reward_fn_enforces_single_prompt_grouping(tmp_path: Path) -> None:
    db_path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY);")
    conn.execute("INSERT INTO t VALUES (1), (2);")
    conn.commit()
    conn.close()

    task_map = {
        "t1": {"task_id": "t1", "gold_sql": "SELECT COUNT(*) FROM t", "result_contract": {"ordered": False}},
        "t2": {"task_id": "t2", "gold_sql": "SELECT COUNT(*) FROM t", "result_contract": {"ordered": False}},
    }
    fix_map = {
        "t1": [FixtureSpec("f1", db_path)],
        "t2": [FixtureSpec("f2", db_path)],
    }

    with SandboxedExecutor() as ex:
        group_log: list[dict] = []
        stats_hist = []
        fn = make_instrumented_grpo_reward_fn(
            task_map=task_map,
            fixture_map=fix_map,
            reward_mode="single",
            fail_fast=True,
            executor=ex,
            gold_cache=GoldCache(),
            expected_group_size=4,
            group_log=group_log,
            stats_history=stats_hist,
        )

        # Valid group of 4 completions for the SAME prompt
        rewards = fn(
            completions=["SELECT COUNT(*) FROM t", "SELECT 99", "SELECT COUNT(*) FROM t", "DROP TABLE t"],
            task_id=["t1", "t1", "t1", "t1"],
        )
        assert rewards == [1.0, 0.0, 1.0, 0.0]
        assert len(group_log) == 1
        assert group_log[0]["is_mixed"] is True
        assert group_log[0]["reward_mean"] == 0.5

        # Broken grouping (different task_ids inside one G=4 group) MUST fail loudly
        with pytest.raises(AssertionError, match="GRPO grouping violated"):
            fn(
                completions=["SELECT 1"] * 4,
                task_id=["t1", "t1", "t2", "t2"],
            )


def test_step_time_summary_and_budget_recalibration() -> None:
    summary = summarize_step_times([40.0, 10.0, 12.0, 14.0, 16.0, 18.0])
    assert summary["warmup_step_sec"] == 40.0
    assert summary["median_sec"] == 14.0
    assert summary["p95_sec"] == 18.0

    # At 14s median and 4h per arm: floor(14400 / (1.25 * 14)) = 822 -> capped at 120
    assert compute_recalibrated_step_budget(12.0, 14.0, per_arm_hours=4.0) == 120
    # At 150s median and 4h per arm: floor(14400 / (1.25 * 150)) = 76
    assert compute_recalibrated_step_budget(140.0, 150.0, per_arm_hours=4.0) == 76


def test_plot_grpo_curves_writes_png(tmp_path: Path) -> None:
    out_png = tmp_path / "grpo.png"
    logs = [
        {"step": 1, "loss": 0.02, "grad_norm": 0.4, "completions/mean_length": 78.0},
        {"step": 2, "loss": -0.01, "grad_norm": 0.35, "completions/mean_length": 82.0},
    ]
    groups = [
        {"group_idx": 1, "reward_mean": 0.5, "reward_std": 0.5},
        {"group_idx": 2, "reward_mean": 0.75, "reward_std": 0.433},
    ]
    plot_grpo_curves(logs, groups, out_png, run_name="pilot_test", reward_mode="suite")
    assert out_png.is_file() and out_png.stat().st_size > 5_000
