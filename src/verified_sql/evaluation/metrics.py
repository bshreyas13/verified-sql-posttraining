"""Final evaluation aggregation, paired task-level bootstrap CIs, McNemar tests, and qualitative traces.

Implements Section 9 of the research plan:
  - Separate reporting of Test A (BIRD Mini-Dev 2026, N=150) and Test B (Controlled Suite, N=180)
  - Primary metric: Controlled Test B Suite Execution Accuracy (R2, all 6 instances pass)
  - Accidental-match rate with explicit numerator and denominator (|pass R1 ∧ fail R2| / |pass R1|)
  - Paired task-level bootstrap 95% CIs (B=10,000, seed=42) and exact two-sided McNemar p-values
    for primary E3 - E2 and secondary contrasts (E1 - E0, E1b - E1, E2 - E1, E3 - E1, E3 - E1b, E2 - E1b)
  - Failure-category breakdown, shift-axis breakdown (unseen schema vs unseen templates),
    compute/efficiency summary, and real qualitative Test B divergence examples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ARMS = ("E0", "E1", "E1b", "E2", "E3")
TEST_A_KEY = "bird_minidev_test_subset"
TEST_B_KEY = "controlled_test_b"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value from discordant counts (b: A=1,B=0; c: A=0,B=1)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided binomial tail with p=0.5: 2 * sum_{i=0..k} C(n, i) * 0.5^n
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_diff(
    scores_a: list[int | float],
    scores_b: list[int | float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired task-level bootstrap for delta = mean(A) - mean(B), plus McNemar counts for binary vectors."""
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Mismatched lengths: {len(scores_a)} vs {len(scores_b)}")
    n = len(scores_a)
    if n == 0:
        raise ValueError("Cannot bootstrap empty score vectors")

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    mean_a = sum(float(x) for x in scores_a) / n
    mean_b = sum(float(x) for x in scores_b) / n
    delta = mean_a - mean_b

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_bootstrap):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boot_deltas.append(s / n)
    boot_deltas.sort()

    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_bootstrap)))
    hi_idx = min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * n_bootstrap)) - 1)
    ci_low = boot_deltas[lo_idx]
    ci_high = boot_deltas[hi_idx]

    a_only = sum(1 for a, b in zip(scores_a, scores_b) if a > b)
    b_only = sum(1 for a, b in zip(scores_a, scores_b) if b > a)
    both_pass = sum(1 for a, b in zip(scores_a, scores_b) if a == 1 and b == 1)
    both_fail = sum(1 for a, b in zip(scores_a, scores_b) if a == 0 and b == 0)

    return {
        "n": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "count_a": int(sum(1 for x in scores_a if x == 1)),
        "count_b": int(sum(1 for x in scores_b if x == 1)),
        "delta": round(delta, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_exact_p": round(mcnemar_exact_p(a_only, b_only), 6),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def compute_accidental_match_rate(r1_passes: int, fp_count: int) -> dict[str, Any]:
    """Return accidental-match rate with explicit numerator and denominator."""
    return {
        "count": fp_count,
        "denom": r1_passes,
        "rate": round(fp_count / r1_passes, 6) if r1_passes > 0 else None,
    }


def _classify_failure_category(rec: dict[str, Any]) -> str:
    """Coarse deterministic failure taxonomy from verifier reason_code + R1/R2 outcome."""
    c = rec["completions"][0]
    if c["r2_pass"]:
        return "pass_suite"
    if c["r1_pass"] and not c["r2_pass"]:
        return "accidental_match_r1_fp"
    rc = str(c.get("reason_code", "unknown"))
    if rc.startswith("parse_") or rc in ("empty_sql", "non_select", "forbidden_ast", "multi_statement", "syntax_error"):
        return "parse_or_safety_reject"
    if rc in ("timeout", "exec_timeout"):
        return "timeout"
    if rc.startswith("exec_") or rc in ("sqlite_error", "operational_error", "row_limit_exceeded"):
        return "execution_error"
    if rc in ("shape_mismatch", "column_count_mismatch"):
        return "wrong_shape_or_row_count"
    if rc in ("value_mismatch", "order_mismatch", "null_mismatch", "type_mismatch", "multiset_mismatch"):
        return "wrong_values_or_order"
    return f"other:{rc}"


def _align_predictions(
    preds_by_arm: dict[str, list[dict[str, Any]]],
    arms: tuple[str, ...],
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Verify all arms evaluated the exact same task IDs and return aligned lookup maps."""
    maps: dict[str, dict[str, dict[str, Any]]] = {}
    ref_ids: list[str] | None = None
    for arm in arms:
        rows = preds_by_arm[arm]
        ids = [r["task_id"] for r in rows]
        if ref_ids is None:
            ref_ids = ids
        elif set(ids) != set(ref_ids):
            raise ValueError(f"Task ID mismatch for arm {arm}: {len(ids)} vs {len(ref_ids)}")
        maps[arm] = {r["task_id"]: r for r in rows}
    assert ref_ids is not None
    return ref_ids, maps


def aggregate_final_metrics(
    eval_root: Path,
    train_root: Path,
    out_path: Path,
    arms: tuple[str, ...] = ARMS,
    replicate_seeds: tuple[int, ...] = (42, 43, 44),
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load all locked final eval runs + training manifests and compute Section 9 metrics."""
    summaries: dict[str, dict[str, Any]] = {}
    test_a_preds: dict[str, list[dict[str, Any]]] = {}
    test_b_preds: dict[str, list[dict[str, Any]]] = {}
    train_manifests: dict[str, dict[str, Any] | None] = {}

    for arm in arms:
        run_dir = eval_root / f"final_{arm}"
        summaries[arm] = _read_json(run_dir / "summary.json")
        test_a_preds[arm] = _read_jsonl(run_dir / f"{TEST_A_KEY}_predictions.jsonl")
        test_b_preds[arm] = _read_jsonl(run_dir / f"{TEST_B_KEY}_predictions.jsonl")
        tm_path = train_root / arm / "manifest.json"
        train_manifests[arm] = _read_json(tm_path) if tm_path.is_file() else None

    a_ids, a_maps = _align_predictions(test_a_preds, arms)
    b_ids, b_maps = _align_predictions(test_b_preds, arms)

    # Per-arm high-level table + efficiency
    e1_train_h = (train_manifests["E1"]["compute"]["gpu_hours"] if train_manifests.get("E1") else 0.0)
    per_arm: dict[str, dict[str, Any]] = {}
    for arm in arms:
        sa = summaries[arm]["datasets"][TEST_A_KEY]
        sb = summaries[arm]["datasets"][TEST_B_KEY]
        tm = train_manifests.get(arm)
        arm_train_h = float(tm["compute"]["gpu_hours"]) if tm else 0.0
        cum_train_h = (
            0.0 if arm == "E0"
            else arm_train_h if arm == "E1"
            else round(e1_train_h + arm_train_h, 4)
        )
        ver_sec = float(tm["rollout_summary"]["total_verifier_sec"]) if (tm and "rollout_summary" in tm) else 0.0
        fix_checked = int(tm["rollout_summary"]["total_fixtures_checked"]) if (tm and "rollout_summary" in tm) else 0
        eval_sec = float(sa["compute"]["elapsed_sec"]) + float(sb["compute"]["elapsed_sec"])

        # Failure taxonomy on Test B
        b_fail_counts = dict(sorted(Counter(_classify_failure_category(r) for r in test_b_preds[arm]).items()))
        a_fail_counts = dict(sorted(Counter(_classify_failure_category(r) for r in test_a_preds[arm]).items()))

        per_arm[arm] = {
            "test_a_bird": {
                "n": sa["num_tasks"],
                "exec_acc": sa["metrics"]["single_exec_acc"],
                "exec_count": sa["metrics"]["single_exec_count"],
                "parse_valid_rate": sa["metrics"]["completion_parse_valid_rate"],
                "exec_valid_rate": sa["metrics"]["completion_exec_valid_rate"],
                "by_difficulty": sa["by_template_family"],
                "reason_counts": sa["reason_counts"],
                "failure_categories": a_fail_counts,
            },
            "test_b_controlled": {
                "n": sb["num_tasks"],
                "single_acc": sb["metrics"]["single_exec_acc"],
                "single_count": sb["metrics"]["single_exec_count"],
                "suite_acc": sb["metrics"]["suite_exec_acc"],
                "suite_count": sb["metrics"]["suite_exec_count"],
                "accidental_match": compute_accidental_match_rate(
                    int(sb["metrics"]["accidental_match_task_denom"]),
                    int(sb["metrics"]["accidental_match_task_count"]),
                ),
                "parse_valid_rate": sb["metrics"]["completion_parse_valid_rate"],
                "exec_valid_rate": sb["metrics"]["completion_exec_valid_rate"],
                "by_axis": sb["by_generalization_axis"],
                "by_schema": sb["by_schema_family"],
                "by_template": sb["by_template_family"],
                "reason_counts": sb["reason_counts"],
                "failure_categories": b_fail_counts,
            },
            "compute": {
                "stage_train_gpu_hours": round(arm_train_h, 4),
                "cumulative_train_gpu_hours": round(cum_train_h, 4),
                "train_verifier_sec": round(ver_sec, 3),
                "train_fixtures_checked": fix_checked,
                "eval_elapsed_sec": round(eval_sec, 2),
                "eval_gpu_hours": round(eval_sec / 3600.0, 4),
                "eval_test_a_gen_tok_s": sa["compute"]["gen_tokens_per_sec"],
                "eval_test_b_gen_tok_s": sb["compute"]["gen_tokens_per_sec"],
            },
        }

    # Paired bootstrap comparisons (primary E3 - E2 + all secondary contrasts)
    contrasts = [
        ("E3_minus_E2", "E3", "E2"),
        ("E1_minus_E0", "E1", "E0"),
        ("E1b_minus_E1", "E1b", "E1"),
        ("E2_minus_E1", "E2", "E1"),
        ("E3_minus_E1", "E3", "E1"),
        ("E3_minus_E1b", "E3", "E1b"),
        ("E2_minus_E1b", "E2", "E1b"),
    ]

    paired: dict[str, dict[str, Any]] = {}
    for label, arm_a, arm_b in contrasts:
        a_bird_a = [1 if a_maps[arm_a][tid]["any_r1_pass"] else 0 for tid in a_ids]
        a_bird_b = [1 if a_maps[arm_b][tid]["any_r1_pass"] else 0 for tid in a_ids]

        b_r2_a = [1 if b_maps[arm_a][tid]["any_r2_pass"] else 0 for tid in b_ids]
        b_r2_b = [1 if b_maps[arm_b][tid]["any_r2_pass"] else 0 for tid in b_ids]

        b_r1_a = [1 if b_maps[arm_a][tid]["any_r1_pass"] else 0 for tid in b_ids]
        b_r1_b = [1 if b_maps[arm_b][tid]["any_r1_pass"] else 0 for tid in b_ids]

        # Shift-axis slices on Test B
        transit_ids = [tid for tid in b_ids if b_maps[arm_a][tid]["generalization_axis"] == "heldout_schema_family"]
        unseen_tpl_ids = [tid for tid in b_ids if b_maps[arm_a][tid]["generalization_axis"] == "seen_schema_unseen_template"]

        paired[label] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "test_b_suite_r2": paired_bootstrap_diff(b_r2_a, b_r2_b, n_bootstrap=n_bootstrap, seed=seed),
            "test_b_single_r1": paired_bootstrap_diff(b_r1_a, b_r1_b, n_bootstrap=n_bootstrap, seed=seed),
            "test_b_transit_r2": paired_bootstrap_diff(
                [1 if b_maps[arm_a][tid]["any_r2_pass"] else 0 for tid in transit_ids],
                [1 if b_maps[arm_b][tid]["any_r2_pass"] else 0 for tid in transit_ids],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "test_b_unseen_tpl_r2": paired_bootstrap_diff(
                [1 if b_maps[arm_a][tid]["any_r2_pass"] else 0 for tid in unseen_tpl_ids],
                [1 if b_maps[arm_b][tid]["any_r2_pass"] else 0 for tid in unseen_tpl_ids],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "test_a_bird": paired_bootstrap_diff(a_bird_a, a_bird_b, n_bootstrap=n_bootstrap, seed=seed),
        }

    # Qualitative Test B divergence examples between E2 and E3 (and any E2 R1-FP vs E3 R2-pass)
    qual_e3_beats_e2_fp: list[dict[str, Any]] = []
    qual_e3_beats_e2_other: list[dict[str, Any]] = []
    qual_e2_beats_e3: list[dict[str, Any]] = []

    for tid in b_ids:
        r2 = b_maps["E2"][tid]
        r3 = b_maps["E3"][tid]
        c2 = r2["completions"][0]
        c3 = r3["completions"][0]
        if c3["r2_pass"] and not c2["r2_pass"]:
            entry = {
                "task_id": tid,
                "schema_family": r2["schema_family"],
                "template_family": r2["template_family"],
                "generalization_axis": r2["generalization_axis"],
                "e2_r1_pass": c2["r1_pass"],
                "e2_r2_pass": c2["r2_pass"],
                "e2_reason": c2["reason_code"],
                "e2_fixtures_matched": sum(1 for x in c2["per_fixture_matched"] if x),
                "e2_fixtures_total": len(c2["per_fixture_matched"]),
                "e2_sql": c2["extracted_sql"],
                "e3_r1_pass": c3["r1_pass"],
                "e3_r2_pass": c3["r2_pass"],
                "e3_fixtures_matched": sum(1 for x in c3["per_fixture_matched"] if x),
                "e3_fixtures_total": len(c3["per_fixture_matched"]),
                "e3_sql": c3["extracted_sql"],
            }
            if c2["r1_pass"]:
                qual_e3_beats_e2_fp.append(entry)
            else:
                qual_e3_beats_e2_other.append(entry)
        elif c2["r2_pass"] and not c3["r2_pass"]:
            qual_e2_beats_e3.append(
                {
                    "task_id": tid,
                    "schema_family": r2["schema_family"],
                    "template_family": r2["template_family"],
                    "generalization_axis": r2["generalization_axis"],
                    "e2_sql": c2["extracted_sql"],
                    "e3_r1_pass": c3["r1_pass"],
                    "e3_reason": c3["reason_code"],
                    "e3_sql": c3["extracted_sql"],
                }
            )

    # Optional multi-seed replication summary (seeds 42, 43, 44 for matched E2 & E3)
    def _seed_run_name(base_arm: str, s: int) -> str:
        return base_arm if s == 42 else f"{base_arm}_s{s}"

    available_seeds = [
        s
        for s in replicate_seeds
        if (eval_root / f"final_{_seed_run_name('E2', s)}" / "summary.json").is_file()
        and (eval_root / f"final_{_seed_run_name('E3', s)}" / "summary.json").is_file()
    ]
    multiseed: dict[str, Any] | None = None
    if len(available_seeds) >= 2:
        seed_records: dict[str, dict[str, Any]] = {}
        e2_b_r2_by_seed: list[list[int]] = []
        e3_b_r2_by_seed: list[list[int]] = []
        e2_b_r1_by_seed: list[list[int]] = []
        e3_b_r1_by_seed: list[list[int]] = []
        e2_a_by_seed: list[list[int]] = []
        e3_a_by_seed: list[list[int]] = []

        def _mean_sd(vals: list[float]) -> dict[str, float]:
            m = sum(vals) / len(vals)
            var = sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)
            return {"mean": round(m, 6), "sd": round(math.sqrt(var), 6), "min": round(min(vals), 6), "max": round(max(vals), 6)}

        e2_metrics_list: list[dict[str, float]] = []
        e3_metrics_list: list[dict[str, float]] = []
        per_seed_deltas: list[dict[str, Any]] = []

        for s in available_seeds:
            n2 = _seed_run_name("E2", s)
            n3 = _seed_run_name("E3", s)
            s2_sum = _read_json(eval_root / f"final_{n2}" / "summary.json")
            s3_sum = _read_json(eval_root / f"final_{n3}" / "summary.json")
            p2_a = {r["task_id"]: r for r in _read_jsonl(eval_root / f"final_{n2}" / f"{TEST_A_KEY}_predictions.jsonl")}
            p3_a = {r["task_id"]: r for r in _read_jsonl(eval_root / f"final_{n3}" / f"{TEST_A_KEY}_predictions.jsonl")}
            p2_b = {r["task_id"]: r for r in _read_jsonl(eval_root / f"final_{n2}" / f"{TEST_B_KEY}_predictions.jsonl")}
            p3_b = {r["task_id"]: r for r in _read_jsonl(eval_root / f"final_{n3}" / f"{TEST_B_KEY}_predictions.jsonl")}
            t2_m = _read_json(train_root / n2 / "manifest.json") if (train_root / n2 / "manifest.json").is_file() else None
            t3_m = _read_json(train_root / n3 / "manifest.json") if (train_root / n3 / "manifest.json").is_file() else None

            v2_r2 = [1 if p2_b[tid]["any_r2_pass"] else 0 for tid in b_ids]
            v3_r2 = [1 if p3_b[tid]["any_r2_pass"] else 0 for tid in b_ids]
            v2_r1 = [1 if p2_b[tid]["any_r1_pass"] else 0 for tid in b_ids]
            v3_r1 = [1 if p3_b[tid]["any_r1_pass"] else 0 for tid in b_ids]
            v2_a = [1 if p2_a[tid]["any_r1_pass"] else 0 for tid in a_ids]
            v3_a = [1 if p3_a[tid]["any_r1_pass"] else 0 for tid in a_ids]
            e2_b_r2_by_seed.append(v2_r2)
            e3_b_r2_by_seed.append(v3_r2)
            e2_b_r1_by_seed.append(v2_r1)
            e3_b_r1_by_seed.append(v3_r1)
            e2_a_by_seed.append(v2_a)
            e3_a_by_seed.append(v3_a)

            def _extract_seed_row(ss: dict[str, Any], tm: dict[str, Any] | None) -> dict[str, Any]:
                sa_s = ss["datasets"][TEST_A_KEY]
                sb_s = ss["datasets"][TEST_B_KEY]
                am_s = compute_accidental_match_rate(
                    int(sb_s["metrics"]["accidental_match_task_denom"]),
                    int(sb_s["metrics"]["accidental_match_task_count"]),
                )
                return {
                    "bird_acc": sa_s["metrics"]["single_exec_acc"],
                    "bird_count": sa_s["metrics"]["single_exec_count"],
                    "test_b_r1": sb_s["metrics"]["single_exec_acc"],
                    "test_b_r1_count": sb_s["metrics"]["single_exec_count"],
                    "test_b_r2": sb_s["metrics"]["suite_exec_acc"],
                    "test_b_r2_count": sb_s["metrics"]["suite_exec_count"],
                    "test_b_transit_r2": sb_s["by_generalization_axis"]["heldout_schema_family"]["suite_acc"],
                    "test_b_unseen_tpl_r2": sb_s["by_generalization_axis"]["seen_schema_unseen_template"]["suite_acc"],
                    "accidental_match": am_s,
                    "train_gpu_hours": float(tm["compute"]["gpu_hours"]) if tm else 0.0,
                    "train_mean_reward": float(tm["rollout_summary"]["mean_reward"]) if (tm and "rollout_summary" in tm) else None,
                    "train_mixed_frac": float(tm["rollout_summary"]["mixed_group_fraction"]) if (tm and "rollout_summary" in tm) else None,
                }

            row2 = _extract_seed_row(s2_sum, t2_m)
            row3 = _extract_seed_row(s3_sum, t3_m)
            e2_metrics_list.append(row2)
            e3_metrics_list.append(row3)

            d_r2 = paired_bootstrap_diff(v3_r2, v2_r2, n_bootstrap=n_bootstrap, seed=seed)
            d_r1 = paired_bootstrap_diff(v3_r1, v2_r1, n_bootstrap=n_bootstrap, seed=seed)
            d_a = paired_bootstrap_diff(v3_a, v2_a, n_bootstrap=n_bootstrap, seed=seed)
            seed_records[str(s)] = {
                "seed": s,
                "E2": row2,
                "E3": row3,
                "E3_minus_E2_test_b_r2": d_r2,
                "E3_minus_E2_test_b_r1": d_r1,
                "E3_minus_E2_bird": d_a,
            }
            per_seed_deltas.append({"seed": s, "test_b_r2_delta": d_r2["delta"], "bird_delta": d_a["delta"]})

        # Task-averaged across seeds (properly clustered at the task level!)
        k_seeds = len(available_seeds)
        e2_task_avg_r2 = [sum(e2_b_r2_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(b_ids))]
        e3_task_avg_r2 = [sum(e3_b_r2_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(b_ids))]
        e2_task_avg_r1 = [sum(e2_b_r1_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(b_ids))]
        e3_task_avg_r1 = [sum(e3_b_r1_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(b_ids))]
        e2_task_avg_a = [sum(e2_a_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(a_ids))]
        e3_task_avg_a = [sum(e3_a_by_seed[si][ti] for si in range(k_seeds)) / k_seeds for ti in range(len(a_ids))]

        def _agg_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
            fp_rates = [r["accidental_match"]["rate"] for r in rows if r["accidental_match"]["rate"] is not None]
            return {
                "bird_acc": _mean_sd([r["bird_acc"] for r in rows]),
                "test_b_r1": _mean_sd([r["test_b_r1"] for r in rows]),
                "test_b_r2": _mean_sd([r["test_b_r2"] for r in rows]),
                "test_b_transit_r2": _mean_sd([r["test_b_transit_r2"] for r in rows]),
                "test_b_unseen_tpl_r2": _mean_sd([r["test_b_unseen_tpl_r2"] for r in rows]),
                "accidental_match_rate": _mean_sd(fp_rates) if fp_rates else None,
            }

        multiseed = {
            "seeds": available_seeds,
            "by_seed": seed_records,
            "summary": {
                "E2": _agg_arm(e2_metrics_list),
                "E3": _agg_arm(e3_metrics_list),
                "E3_minus_E2_seed_deltas_r2": _mean_sd([d["test_b_r2_delta"] for d in per_seed_deltas]),
                "E3_minus_E2_task_pooled_test_b_r2": paired_bootstrap_diff(
                    e3_task_avg_r2, e2_task_avg_r2, n_bootstrap=n_bootstrap, seed=seed
                ),
                "E3_minus_E2_task_pooled_test_b_r1": paired_bootstrap_diff(
                    e3_task_avg_r1, e2_task_avg_r1, n_bootstrap=n_bootstrap, seed=seed
                ),
                "E3_minus_E2_task_pooled_bird": paired_bootstrap_diff(
                    e3_task_avg_a, e2_task_avg_a, n_bootstrap=n_bootstrap, seed=seed
                ),
            },
        }

    result = {
        "arms": list(arms),
        "test_a_n": len(a_ids),
        "test_b_n": len(b_ids),
        "bootstrap_resamples": n_bootstrap,
        "bootstrap_seed": seed,
        "uncertainty_note": (
            "Paired 95% confidence intervals are resampled at the task level (not the fixture level). "
            "When multi-seed replicates (42, 43, 44) are present, both per-seed intervals and task-pooled "
            "3-seed intervals plus seed mean ± SD are reported; with 4 total schema families (1 held-out), "
            "schema-level generalization claims remain scoped."
        ),
        "per_arm": per_arm,
        "paired_comparisons": paired,
        "multiseed": multiseed,
        "qualitative_e3_vs_e2": {
            "e3_pass_while_e2_r1_fp_count": len(qual_e3_beats_e2_fp),
            "e3_pass_while_e2_fail_other_count": len(qual_e3_beats_e2_other),
            "e2_pass_while_e3_fail_count": len(qual_e2_beats_e3),
            "e3_pass_while_e2_r1_fp_examples": qual_e3_beats_e2_fp[:8],
            "e3_pass_while_e2_other_examples": qual_e3_beats_e2_other[:8],
            "e2_pass_while_e3_fail_examples": qual_e2_beats_e3[:5],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate locked Day 9 metrics and paired bootstrap CIs.")
    parser.add_argument("--eval-root", default="artifacts/eval")
    parser.add_argument("--train-root", default="artifacts/train")
    parser.add_argument("--out", default="artifacts/day9/final_metrics.json")
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = aggregate_final_metrics(
        eval_root=Path(args.eval_root),
        train_root=Path(args.train_root),
        out_path=Path(args.out),
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(f"[metrics] Wrote {args.out}")
    print("\n=== FINAL LOCKED RESULTS SUMMARY ===")
    for arm in res["arms"]:
        pa = res["per_arm"][arm]
        ta = pa["test_a_bird"]
        tb = pa["test_b_controlled"]
        am = tb["accidental_match"]
        am_s = f"{100*am['rate']:.1f}% ({am['count']}/{am['denom']})" if am["rate"] is not None else "n/a"
        print(
            f"  {arm:4s} | BIRD Test A: {100*ta['exec_acc']:5.1f}% ({ta['exec_count']:3d}/{ta['n']}) "
            f"| Test B R1: {100*tb['single_acc']:5.1f}% ({tb['single_count']:3d}/{tb['n']}) "
            f"| Test B R2: {100*tb['suite_acc']:5.1f}% ({tb['suite_count']:3d}/{tb['n']}) "
            f"| FP: {am_s}"
        )
    print("\n=== PAIRED BOOTSTRAP CONTRASTS (Test B Suite R2 & BIRD Test A) ===")
    for k, v in res["paired_comparisons"].items():
        r2 = v["test_b_suite_r2"]
        ba = v["test_a_bird"]
        print(
            f"  {k:13s} | Test B R2 Δ={100*r2['delta']:+5.1f} pp "
            f"[{100*r2['ci_low']:+5.1f}, {100*r2['ci_high']:+5.1f}] "
            f"(wins {r2['a_only_wins']}:{r2['b_only_wins']}, p={r2['mcnemar_exact_p']:.4f}) "
            f"| BIRD Δ={100*ba['delta']:+5.1f} pp [{100*ba['ci_low']:+5.1f}, {100*ba['ci_high']:+5.1f}]"
        )
    print("FINAL_METRICS_OK")


if __name__ == "__main__":
    main()
