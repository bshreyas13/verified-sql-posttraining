"""CPU-only unit tests for Day 9 paired bootstrap metrics, McNemar test, and Section 9 plots."""

from __future__ import annotations

import json
from pathlib import Path

from verified_sql.analysis.plots import (
    plot_fig1_main_accuracy,
    plot_fig2_single_vs_suite,
    plot_fig3_grpo_e2_vs_e3,
    plot_fig4_template_schema_heatmap,
    plot_fig5_cost_quality,
)
from verified_sql.evaluation.metrics import (
    compute_accidental_match_rate,
    mcnemar_exact_p,
    paired_bootstrap_diff,
)


def test_paired_bootstrap_and_mcnemar() -> None:
    # A wins 15 tasks where B fails; B wins 2 tasks where A fails
    a = [1] * 25 + [1] * 15 + [0] * 2 + [0] * 18
    b = [1] * 25 + [0] * 15 + [1] * 2 + [0] * 18
    res = paired_bootstrap_diff(a, b, n_bootstrap=2000, seed=42)
    assert res["n"] == 60
    assert res["a_only_wins"] == 15
    assert res["b_only_wins"] == 2
    assert res["delta"] > 0.2
    assert res["ci_low"] > 0.0
    assert res["ci_high"] > res["delta"]
    assert res["mcnemar_exact_p"] < 0.005

    # Exact symmetry when discordant counts are equal
    assert mcnemar_exact_p(5, 5) == 1.0
    assert mcnemar_exact_p(0, 0) == 1.0


def test_accidental_match_explicit_denominator_handles_zero() -> None:
    zero = compute_accidental_match_rate(0, 0)
    assert zero == {"count": 0, "denom": 0, "rate": None}
    nz = compute_accidental_match_rate(20, 5)
    assert nz["count"] == 5 and nz["denom"] == 20 and nz["rate"] == 0.25


def test_all_five_section9_plots_render_cleanly(tmp_path: Path) -> None:
    arms = ["E0", "E1", "E1b", "E2", "E3"]
    per_arm = {}
    for idx, arm in enumerate(arms):
        acc = 0.1 + 0.15 * idx
        per_arm[arm] = {
            "test_a_bird": {"n": 150, "exec_acc": acc, "exec_count": int(150 * acc)},
            "test_b_controlled": {
                "n": 180,
                "single_acc": min(0.95, acc + 0.08),
                "single_count": int(180 * min(0.95, acc + 0.08)),
                "suite_acc": acc,
                "suite_count": int(180 * acc),
                "accidental_match": {"count": 4, "denom": 40, "rate": 0.1},
                "by_axis": {
                    "heldout_schema_family": {"n": 90, "suite_acc": acc},
                    "seen_schema_unseen_template": {"n": 90, "suite_acc": max(0.05, acc - 0.05)},
                },
                "by_template": {
                    "join_grain_sum": {"n": 15, "suite_acc": acc},
                    "left_join_zero_count": {"n": 15, "suite_acc": min(1.0, acc + 0.1)},
                },
            },
            "compute": {"cumulative_train_gpu_hours": 0.05 * idx},
        }
    fake_metrics = {
        "arms": arms,
        "test_a_n": 150,
        "test_b_n": 180,
        "per_arm": per_arm,
        "paired_comparisons": {
            "E3_minus_E2": {
                "test_b_suite_r2": {"delta": 0.15, "ci_low": 0.05, "ci_high": 0.25},
            }
        },
    }
    e2_g = [{"group_idx": i + 1, "reward_mean": 0.4 + 0.002 * i, "is_mixed": i % 2 == 0, "fixtures_checked": 4} for i in range(40)]
    e3_g = [{"group_idx": i + 1, "reward_mean": 0.3 + 0.005 * i, "is_mixed": i % 2 == 1, "fixtures_checked": 8} for i in range(40)]

    paths = [
        plot_fig1_main_accuracy(fake_metrics, tmp_path / "f1.png"),
        plot_fig2_single_vs_suite(fake_metrics, tmp_path / "f2.png"),
        plot_fig3_grpo_e2_vs_e3(e2_g, e3_g, fake_metrics, tmp_path / "f3.png"),
        plot_fig4_template_schema_heatmap(fake_metrics, tmp_path / "f4.png"),
        plot_fig5_cost_quality(fake_metrics, tmp_path / "f5.png"),
    ]
    for p in paths:
        assert p.is_file() and p.stat().st_size > 10_000
