"""Generate Day 5 E0 vs E1 validation comparison and sparse-reward gate diagnostic plots."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_axis_group_variance(pred_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute All-Pass / Mixed / All-Fail group fractions overall and per generalization_axis."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pred_records:
        buckets["overall"].append(r)
        buckets[str(r.get("generalization_axis", "unknown"))].append(r)

    out: dict[str, dict[str, Any]] = {}
    for key, grp in sorted(buckets.items()):
        n = len(grp)
        k = int(grp[0].get("oracle_k", 4)) if grp else 4
        r1_all_pass = sum(1 for r in grp if r["r1_pass_count"] == k)
        r1_all_fail = sum(1 for r in grp if r["r1_pass_count"] == 0)
        r1_mixed = n - r1_all_pass - r1_all_fail

        r2_all_pass = sum(1 for r in grp if r["r2_pass_count"] == k)
        r2_all_fail = sum(1 for r in grp if r["r2_pass_count"] == 0)
        r2_mixed = n - r2_all_pass - r2_all_fail

        comps = [c for r in grp for c in r["completions"]]
        r1_comp_pass = sum(1 for c in comps if c["r1_pass"])
        r1_comp_fp = sum(1 for c in comps if c["r1_pass"] and not c["r2_pass"])

        out[key] = {
            "n_prompts": n,
            "oracle_k": k,
            "r1": {
                "all_pass": r1_all_pass,
                "mixed": r1_mixed,
                "all_fail": r1_all_fail,
                "mixed_fraction": r1_mixed / n if n else 0.0,
                "best_of_k_acc": (n - r1_all_fail) / n if n else 0.0,
            },
            "r2": {
                "all_pass": r2_all_pass,
                "mixed": r2_mixed,
                "all_fail": r2_all_fail,
                "mixed_fraction": r2_mixed / n if n else 0.0,
                "best_of_k_acc": (n - r2_all_fail) / n if n else 0.0,
            },
            "completions": {
                "total": len(comps),
                "r1_pass": r1_comp_pass,
                "r1_fp_exposed_by_r2": r1_comp_fp,
                "r1_fp_rate": (r1_comp_fp / r1_comp_pass) if r1_comp_pass else 0.0,
            },
        }
    return out


def plot_day5_comparison(
    *,
    e0_bval: dict[str, Any],
    e1_bval: dict[str, Any],
    e0_cval: dict[str, Any],
    e1_cval: dict[str, Any],
    gate_stats: dict[str, dict[str, Any]],
    out_png: Path,
) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)

    e0_b = e0_bval["datasets"]["bird_val"]["metrics"]["single_exec_acc"] * 100.0
    e1_b = e1_bval["datasets"]["bird_val"]["metrics"]["single_exec_acc"] * 100.0

    e0_c = e0_cval["datasets"]["controlled_val"]
    e1_c = e1_cval["datasets"]["controlled_val"]

    e0_r1 = e0_c["metrics"]["single_exec_acc"] * 100.0
    e1_r1 = e1_c["metrics"]["single_exec_acc"] * 100.0
    e0_r2 = e0_c["metrics"]["suite_exec_acc"] * 100.0
    e1_r2 = e1_c["metrics"]["suite_exec_acc"] * 100.0

    e0_seen = e0_c["by_generalization_axis"]["seen_schema_seen_template"]["suite_acc"] * 100.0
    e1_seen = e1_c["by_generalization_axis"]["seen_schema_seen_template"]["suite_acc"] * 100.0
    e0_unseen = e0_c["by_generalization_axis"]["seen_schema_unseen_template"]["suite_acc"] * 100.0
    e1_unseen = e1_c["by_generalization_axis"]["seen_schema_unseen_template"]["suite_acc"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Grouped bars E0 vs E1
    labels = [
        "BIRD Val\n(N=200)",
        "Ctrl Val R1\n(N=96)",
        "Ctrl Val R2\n(N=96)",
        "Seen Tpl R2\n(N=72)",
        "Unseen Tpl R2\n(N=24)",
    ]
    e0_vals = [e0_b, e0_r1, e0_r2, e0_seen, e0_unseen]
    e1_vals = [e1_b, e1_r1, e1_r2, e1_seen, e1_unseen]

    x = np.arange(len(labels))
    w = 0.36
    b0 = ax1.bar(x - w / 2, e0_vals, width=w, label="E0 (Frozen Base)", color="#94a3b8", edgecolor="#64748b", linewidth=0.7)
    b1 = ax1.bar(x + w / 2, e1_vals, width=w, label="E1 (1-Epoch LoRA SFT)", color="#2563eb", edgecolor="#1d4ed8", linewidth=0.7)

    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

    ax1.set_title("E0 vs E1 — Held-Out Validation Execution Accuracy", fontsize=11.5, fontweight="bold", pad=28)
    ax1.set_ylabel("Execution Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 102)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=9,
    )

    # Panel 2: Sparse-Reward Gate (Overall, Seen, Unseen for R1 & R2)
    gate_groups = [
        ("Overall\nR1 (N=96)", gate_stats["overall"]["r1"], gate_stats["overall"]["n_prompts"]),
        ("Overall\nR2 (N=96)", gate_stats["overall"]["r2"], gate_stats["overall"]["n_prompts"]),
        ("Seen\nR1 (N=72)", gate_stats["seen_schema_seen_template"]["r1"], gate_stats["seen_schema_seen_template"]["n_prompts"]),
        ("Seen\nR2 (N=72)", gate_stats["seen_schema_seen_template"]["r2"], gate_stats["seen_schema_seen_template"]["n_prompts"]),
        ("Unseen\nR1 (N=24)", gate_stats["seen_schema_unseen_template"]["r1"], gate_stats["seen_schema_unseen_template"]["n_prompts"]),
        ("Unseen\nR2 (N=24)", gate_stats["seen_schema_unseen_template"]["r2"], gate_stats["seen_schema_unseen_template"]["n_prompts"]),
    ]
    g_labels = [g[0] for g in gate_groups]
    all_pass_pct = [100.0 * g[1]["all_pass"] / g[2] for g in gate_groups]
    mixed_pct = [100.0 * g[1]["mixed"] / g[2] for g in gate_groups]
    all_fail_pct = [100.0 * g[1]["all_fail"] / g[2] for g in gate_groups]

    gx = np.arange(len(g_labels))
    ax2.bar(gx, all_pass_pct, width=0.58, label="All Pass (4/4)", color="#059669")
    ax2.bar(gx, mixed_pct, width=0.58, bottom=all_pass_pct, label="Mixed — Nonzero Variance (1–3/4)", color="#d97706")
    bottoms = [a + m for a, m in zip(all_pass_pct, mixed_pct)]
    ax2.bar(gx, all_fail_pct, width=0.58, bottom=bottoms, label="All Fail (0/4)", color="#cbd5e1")

    for idx, (ap, mx, af) in enumerate(zip(all_pass_pct, mixed_pct, all_fail_pct)):
        if mx >= 4.0:
            ax2.text(idx, ap + mx / 2, f"{mx:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        elif mx > 0:
            ax2.text(idx, ap + mx + 1.5, f"{mx:.1f}%", ha="center", va="bottom", color="#b45309", fontsize=8, fontweight="bold")

    overall_c = gate_stats["overall"]["completions"]
    ax2.set_title(
        f"E1 Sparse-Reward Gate (G=4) · R1 FP Exposed by R2: {overall_c['r1_fp_exposed_by_r2']}/{overall_c['r1_pass']} "
        f"({100*overall_c['r1_fp_rate']:.1f}%)",
        fontsize=11,
        fontweight="bold",
        pad=28,
    )
    ax2.set_ylabel("Share of Validation Prompts (%)")
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labels, fontsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.2,
    )

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Day 5 E0 vs E1 validation & sparse-reward gate and plot.")
    parser.add_argument("--e0-bird", default="artifacts/eval/E0_bird_val_200/summary.json")
    parser.add_argument("--e1-bird", default="artifacts/eval/E1_bird_val_200/summary.json")
    parser.add_argument("--e0-ctrl", default="artifacts/eval/E0_controlled_val/summary.json")
    parser.add_argument("--e1-ctrl", default="artifacts/eval/E1_controlled_val/summary.json")
    parser.add_argument(
        "--e1-oracle-preds",
        default="artifacts/eval/E1_controlled_val_oracle4/controlled_val_predictions.jsonl",
    )
    parser.add_argument("--out-json", default="artifacts/day5/sparse_reward_gate.json")
    parser.add_argument("--out-png", default="artifacts/plots/day5_e0_vs_e1_val.png")
    args = parser.parse_args()

    e0_bval = _read_json(Path(args.e0_bird))
    e1_bval = _read_json(Path(args.e1_bird))
    e0_cval = _read_json(Path(args.e0_ctrl))
    e1_cval = _read_json(Path(args.e1_ctrl))
    oracle_preds = _read_jsonl(Path(args.e1_oracle_preds))

    gate_stats = compute_axis_group_variance(oracle_preds)
    overall = gate_stats["overall"]
    gate_pass_r1 = overall["r1"]["mixed_fraction"] >= 0.10
    gate_pass_r2 = overall["r2"]["mixed_fraction"] >= 0.10

    report = {
        "gate_threshold_mixed_fraction": 0.10,
        "gate_passed_r1": gate_pass_r1,
        "gate_passed_r2": gate_pass_r2,
        "gate_passed_both": gate_pass_r1 and gate_pass_r2,
        "by_axis": gate_stats,
        "e0_vs_e1_deltas": {
            "bird_val_200": (
                e1_bval["datasets"]["bird_val"]["metrics"]["single_exec_acc"]
                - e0_bval["datasets"]["bird_val"]["metrics"]["single_exec_acc"]
            ),
            "controlled_val_r1": (
                e1_cval["datasets"]["controlled_val"]["metrics"]["single_exec_acc"]
                - e0_cval["datasets"]["controlled_val"]["metrics"]["single_exec_acc"]
            ),
            "controlled_val_r2": (
                e1_cval["datasets"]["controlled_val"]["metrics"]["suite_exec_acc"]
                - e0_cval["datasets"]["controlled_val"]["metrics"]["suite_exec_acc"]
            ),
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    plot_day5_comparison(
        e0_bval=e0_bval,
        e1_bval=e1_bval,
        e0_cval=e0_cval,
        e1_cval=e1_cval,
        gate_stats=gate_stats,
        out_png=Path(args.out_png),
    )

    print(json.dumps(report, indent=2))
    print(f"[day5] Wrote {out_json} and {args.out_png}")
    print("DAY5_PLOTS_DONE")


if __name__ == "__main__":
    main()
