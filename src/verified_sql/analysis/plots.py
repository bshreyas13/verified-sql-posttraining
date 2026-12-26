"""Generate all 5 Section 9 publication figures from locked Day 9 metrics and training logs.

Figures written to `artifacts/plots/`:
  1. final_fig1_main_accuracy.png          — Grouped bars: BIRD Test A (N=150) & Controlled Test B Suite R2 (N=180)
  2. final_fig2_single_vs_suite.png        — Paired Single (R1) vs Suite (R2) bars + explicit accidental-match labels
  3. final_fig3_grpo_e2_vs_e3.png          — Overlaid E2 vs E3 20-step rolling online reward & mixed-group rate
  4. final_fig4_template_schema_heatmap.png — Test B Suite (R2) accuracy heatmap by shift/template with N per cell
  5. final_fig5_cost_quality.png           — Cost-quality plot: Test B R2 vs cumulative GPU-hours & verifier checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from verified_sql.training.grpo import _rolling_mean

ARM_COLORS = {
    "E0": "#64748b",
    "E1": "#2563eb",
    "E1b": "#7c3aed",
    "E2": "#d97706",
    "E3": "#059669",
}
ARM_LABELS = {
    "E0": "E0\n(Frozen)",
    "E1": "E1\n(SFT)",
    "E1b": "E1b\n(Cont. SFT)",
    "E2": "E2\n(GRPO R1)",
    "E3": "E3\n(GRPO R2)",
}


def plot_fig1_main_accuracy(metrics: dict[str, Any], out_path: Path) -> Path:
    arms = metrics["arms"]
    x = np.arange(len(arms))
    colors = [ARM_COLORS.get(a, "#334155") for a in arms]
    ms = metrics.get("multiseed")

    bird_accs = []
    bird_labels = []
    suite_accs = []
    suite_labels = []
    bird_n = metrics["test_a_n"]
    suite_n = metrics["test_b_n"]

    for a in arms:
        if ms and a in ("E2", "E3"):
            bm = ms["summary"][a]["bird_acc"]
            sm = ms["summary"][a]["test_b_r2"]
            bird_accs.append(100.0 * bm["mean"])
            bird_labels.append(f"{100*bm['mean']:.1f}%\n±{100*bm['sd']:.1f} (3s)")
            suite_accs.append(100.0 * sm["mean"])
            suite_labels.append(f"{100*sm['mean']:.1f}%\n±{100*sm['sd']:.1f} (3s)")
        else:
            ba = 100.0 * metrics["per_arm"][a]["test_a_bird"]["exec_acc"]
            bc = metrics["per_arm"][a]["test_a_bird"]["exec_count"]
            sa = 100.0 * metrics["per_arm"][a]["test_b_controlled"]["suite_acc"]
            sc = metrics["per_arm"][a]["test_b_controlled"]["suite_count"]
            bird_accs.append(ba)
            bird_labels.append(f"{ba:.1f}%\n({bc}/{bird_n})")
            suite_accs.append(sa)
            suite_labels.append(f"{sa:.1f}%\n({sc}/{suite_n})")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)
    fig.patch.set_facecolor("white")
    title_suffix = f" ({len(ms['seeds'])}-Seed Mean ± SD for E2/E3)" if ms else ""
    fig.suptitle(f"Locked Final Evaluation — BIRD Test A vs. Controlled Suite Test B (R2){title_suffix}", fontsize=13, fontweight="bold")

    # Panel 1: BIRD Test A
    b1 = axes[0].bar(x, bird_accs, width=0.6, color=colors, edgecolor="#0f172a", linewidth=0.6)
    axes[0].set_title(f"Test A: BIRD Mini-Dev 2026 (N={bird_n}, Single DB)")
    axes[0].set_ylabel("Execution Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=9)
    axes[0].set_ylim(0, max(max(bird_accs) + 15, 50))
    axes[0].grid(axis="y", alpha=0.3)
    for idx, (bar, acc, lbl) in enumerate(zip(b1, bird_accs, bird_labels)):
        if ms and arms[idx] in ("E2", "E3"):
            pts = [100.0 * ms["by_seed"][str(s)][arms[idx]]["bird_acc"] for s in ms["seeds"]]
            axes[0].scatter([x[idx]] * len(pts), pts, color="#0f172a", s=24, zorder=5, alpha=0.85)
            top_y = max(acc, max(pts)) + 1.5
        else:
            top_y = acc + 1.2
        axes[0].text(bar.get_x() + bar.get_width() / 2, top_y, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel 2: Controlled Test B Suite R2 (Primary)
    b2 = axes[1].bar(x, suite_accs, width=0.6, color=colors, edgecolor="#0f172a", linewidth=0.6)
    if ms:
        pooled = ms["summary"]["E3_minus_E2_task_pooled_test_b_r2"]
        sub_lbl = (
            f"3-Seed Pooled E3−E2 = {100*pooled['delta']:+.1f} pp "
            f"(95% CI [{100*pooled['ci_low']:+.1f}, {100*pooled['ci_high']:+.1f}])"
        )
    else:
        e3_e2 = metrics["paired_comparisons"]["E3_minus_E2"]["test_b_suite_r2"]
        sub_lbl = (
            f"Paired E3−E2 = {100*e3_e2['delta']:+.1f} pp "
            f"(95% CI [{100*e3_e2['ci_low']:+.1f}, {100*e3_e2['ci_high']:+.1f}])"
        )
    axes[1].set_title(f"Test B: Controlled Suite R2 (N={suite_n}, 6 DBs/task)\n{sub_lbl}")
    axes[1].set_ylabel("Robust Suite Accuracy R2 (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=9)
    axes[1].set_ylim(0, max(max(suite_accs) + 18, 65))
    axes[1].grid(axis="y", alpha=0.3)
    for idx, (bar, acc, lbl) in enumerate(zip(b2, suite_accs, suite_labels)):
        if ms and arms[idx] in ("E2", "E3"):
            pts = [100.0 * ms["by_seed"][str(s)][arms[idx]]["test_b_r2"] for s in ms["seeds"]]
            axes[1].scatter([x[idx]] * len(pts), pts, color="#0f172a", s=24, zorder=5, alpha=0.85)
            top_y = max(acc, max(pts)) + 1.5
        else:
            top_y = acc + 1.2
        axes[1].text(bar.get_x() + bar.get_width() / 2, top_y, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig2_single_vs_suite(metrics: dict[str, Any], out_path: Path) -> Path:
    arms = metrics["arms"]
    x = np.arange(len(arms))
    w = 0.36

    r1_all = [100.0 * metrics["per_arm"][a]["test_b_controlled"]["single_acc"] for a in arms]
    r2_all = [100.0 * metrics["per_arm"][a]["test_b_controlled"]["suite_acc"] for a in arms]
    fps = [metrics["per_arm"][a]["test_b_controlled"]["accidental_match"] for a in arms]

    # Axis breakdown (transit vs unseen templates)
    r2_transit = [
        100.0 * metrics["per_arm"][a]["test_b_controlled"]["by_axis"]["heldout_schema_family"]["suite_acc"]
        for a in arms
    ]
    r2_unseen = [
        100.0 * metrics["per_arm"][a]["test_b_controlled"]["by_axis"]["seen_schema_unseen_template"]["suite_acc"]
        for a in arms
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle("Test B Reliability Gap: Single-Instance (R1) vs. Multi-Instance Suite (R2)", fontsize=13, fontweight="bold")

    # Panel 1: R1 vs R2 overall with FP annotations
    b_r1 = axes[0].bar(x - w / 2, r1_all, width=w, color="#f59e0b", edgecolor="#78350f", linewidth=0.6, label="Single-DB R1 (base)")
    b_r2 = axes[0].bar(x + w / 2, r2_all, width=w, color="#059669", edgecolor="#064e3b", linewidth=0.6, label="Multi-DB Suite R2 (all 6)")
    axes[0].set_title(f"Overall Test B (N={metrics['test_b_n']}) & Accidental-Match Rates")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=9)
    axes[0].set_ylim(0, max(max(r1_all) + 22, 75))
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")

    for i, (v1, v2, fp) in enumerate(zip(r1_all, r2_all, fps)):
        axes[0].text(x[i] - w / 2, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8, color="#92400e", fontweight="bold")
        axes[0].text(x[i] + w / 2, v2 + 1.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8, color="#065f46", fontweight="bold")
        if fp["rate"] is not None:
            fp_lbl = f"FP: {100*fp['rate']:.1f}%\n({fp['count']}/{fp['denom']})"
        else:
            fp_lbl = "FP: n/a\n(0/0)"
        top_y = max(v1, v2) + 7.5
        axes[0].text(
            x[i],
            top_y,
            fp_lbl,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#b45309",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor="#fde68a", lw=0.8),
        )

    # Panel 2: Suite R2 by OOD shift axis
    axes[1].bar(x - w / 2, r2_transit, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.6, label="Held-out Schema (transit, N=90)")
    axes[1].bar(x + w / 2, r2_unseen, width=w, color="#7c3aed", edgecolor="#4c1d95", linewidth=0.6, label="Unseen Templates (known schemas, N=90)")
    axes[1].set_title("Test B Suite Accuracy (R2) by OOD Generalization Axis")
    axes[1].set_ylabel("Suite Accuracy R2 (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=9)
    axes[1].set_ylim(0, max(max(r2_transit + r2_unseen) + 16, 75))
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")
    for i, (vt, vu) in enumerate(zip(r2_transit, r2_unseen)):
        axes[1].text(x[i] - w / 2, vt + 1.0, f"{vt:.1f}%", ha="center", va="bottom", fontsize=8, color="#1d4ed8", fontweight="bold")
        axes[1].text(x[i] + w / 2, vu + 1.0, f"{vu:.1f}%", ha="center", va="bottom", fontsize=8, color="#6d28d9", fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig3_grpo_e2_vs_e3(
    e2_groups: list[dict[str, Any]],
    e3_groups: list[dict[str, Any]],
    metrics: dict[str, Any],
    out_path: Path,
    rolling_window: int = 20,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle("Matched GRPO Training Progression (120 Identical Hard Prompts, G=4 Rollouts)", fontsize=13, fontweight="bold")

    steps2 = [g["group_idx"] for g in e2_groups]
    steps3 = [g["group_idx"] for g in e3_groups]
    r2_roll = _rolling_mean([float(g["reward_mean"]) for g in e2_groups], rolling_window)
    r3_roll = _rolling_mean([float(g["reward_mean"]) for g in e3_groups], rolling_window)
    m2_roll = _rolling_mean([1.0 if g.get("is_mixed", False) else 0.0 for g in e2_groups], rolling_window)
    m3_roll = _rolling_mean([1.0 if g.get("is_mixed", False) else 0.0 for g in e3_groups], rolling_window)

    # Panel 1: Overlaid 20-step rolling reward
    axes[0].plot(steps2, r2_roll, linewidth=2.5, color="#d97706", label="E2 online R1 reward (20-step avg)")
    axes[0].plot(steps3, r3_roll, linewidth=2.5, color="#059669", label="E3 online R2 reward (20-step avg)")
    axes[0].axhline(
        metrics["per_arm"]["E2"]["test_b_controlled"]["suite_acc"],
        linestyle=":",
        linewidth=1.5,
        color="#d97706",
        label=f"E2 final Test B R2 ({100*metrics['per_arm']['E2']['test_b_controlled']['suite_acc']:.1f}%)",
    )
    axes[0].axhline(
        metrics["per_arm"]["E3"]["test_b_controlled"]["suite_acc"],
        linestyle="--",
        linewidth=1.5,
        color="#059669",
        label=f"E3 final Test B R2 ({100*metrics['per_arm']['E3']['test_b_controlled']['suite_acc']:.1f}%)",
    )
    axes[0].set_title("Online Training Reward vs. Final Test B R2")
    axes[0].set_xlabel("Optimizer Step (1 prompt = 4 rollouts)")
    axes[0].set_ylabel("Pass Rate / Reward")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper left")

    # Panel 2: Mixed-group fraction + cumulative fixtures
    axes[1].plot(steps2, m2_roll, linewidth=2.2, color="#d97706", label="E2 mixed-group rate (20-step avg)")
    axes[1].plot(steps3, m3_roll, linewidth=2.2, color="#059669", label="E3 mixed-group rate (20-step avg)")
    axes[1].axhline(0.10, linestyle=":", color="#64748b", linewidth=1.2, label="10% sparse-reward gate")
    axes[1].set_title("Active Gradient Density (Mixed Groups) & Fixture Checks")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Mixed-Group Fraction")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    ax_f = axes[1].twinx()
    cum_f2 = np.cumsum([int(g["fixtures_checked"]) for g in e2_groups])
    cum_f3 = np.cumsum([int(g["fixtures_checked"]) for g in e3_groups])
    ax_f.plot(steps2, cum_f2, linestyle="--", alpha=0.75, color="#b45309", label="E2 cum. fixtures")
    ax_f.plot(steps3, cum_f3, linestyle="--", alpha=0.75, color="#047857", label="E3 cum. fixtures")
    ax_f.set_ylabel("Cumulative SQLite Fixture Checks", color="#334155")
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig4_template_schema_heatmap(metrics: dict[str, Any], out_path: Path) -> Path:
    arms = metrics["arms"]
    templates = sorted(metrics["per_arm"][arms[0]]["test_b_controlled"]["by_template"].keys())
    mat = np.zeros((len(templates), len(arms)), dtype=float)
    ns = []
    for i, tpl in enumerate(templates):
        n_cell = metrics["per_arm"][arms[0]]["test_b_controlled"]["by_template"][tpl]["n"]
        ns.append(n_cell)
        for j, arm in enumerate(arms):
            mat[i, j] = 100.0 * metrics["per_arm"][arm]["test_b_controlled"]["by_template"][tpl]["suite_acc"]

    fig, ax = plt.subplots(figsize=(10.2, 6.4), dpi=160)
    fig.patch.set_facecolor("white")
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(arms)))
    ax.set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=9.5)
    ax.set_yticks(np.arange(len(templates)))
    ax.set_yticklabels([f"{t} (N={n})" for t, n in zip(templates, ns)], fontsize=9.0)
    ax.set_title("Test B Suite Accuracy (R2, %) by Template Family & Model Arm", fontsize=12.5, fontweight="bold", pad=12)

    for i in range(len(templates)):
        for j in range(len(arms)):
            val = mat[i, j]
            cnt = round(val * ns[i] / 100.0)
            txt_color = "white" if val >= 62.0 else "#0f172a"
            ax.text(j, i, f"{val:.0f}%\n({cnt}/{ns[i]})", ha="center", va="center", color=txt_color, fontsize=8.0, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Suite Accuracy R2 (%)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig5_cost_quality(metrics: dict[str, Any], out_path: Path) -> Path:
    arms = metrics["arms"]
    ms = metrics.get("multiseed")
    r2_pct = [
        100.0 * (ms["summary"][a]["test_b_r2"]["mean"] if (ms and a in ("E2", "E3")) else metrics["per_arm"][a]["test_b_controlled"]["suite_acc"])
        for a in arms
    ]
    bird_pct = [
        100.0 * (ms["summary"][a]["bird_acc"]["mean"] if (ms and a in ("E2", "E3")) else metrics["per_arm"][a]["test_a_bird"]["exec_acc"])
        for a in arms
    ]
    gpu_h = [metrics["per_arm"][a]["compute"]["cumulative_train_gpu_hours"] for a in arms]
    fp_pct = []
    for a in arms:
        if ms and a in ("E2", "E3") and ms["summary"][a]["accidental_match_rate"] is not None:
            fp_pct.append(100.0 * ms["summary"][a]["accidental_match_rate"]["mean"])
        elif metrics["per_arm"][a]["test_b_controlled"]["accidental_match"]["rate"] is not None:
            fp_pct.append(100.0 * metrics["per_arm"][a]["test_b_controlled"]["accidental_match"]["rate"])
        else:
            fp_pct.append(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
    fig.patch.set_facecolor("white")
    subtitle = " (3-Seed Mean for E2/E3)" if ms else ""
    fig.suptitle(f"Cost–Quality & Reliability Frontier{subtitle} — Single RTX 5070 Ti", fontsize=13, fontweight="bold")

    # Panel 1: Test B Suite R2 vs Cumulative Training GPU-hours (manual non-overlapping callouts)
    p1_offsets = {
        "E0": (12, 10),
        "E1": (-56, 16),
        "E1b": (14, -22),
        "E2": (-72, 16),
        "E3": (-20, -28),
    }
    for a, gh, acc in zip(arms, gpu_h, r2_pct):
        axes[0].scatter(gh, acc, s=135, color=ARM_COLORS.get(a, "#334155"), edgecolor="#0f172a", linewidth=0.9, zorder=4)
        ox, oy = p1_offsets.get(a, (8, 8))
        axes[0].annotate(
            f"{a}: {acc:.1f}% ({gh:.3f}h)",
            (gh, acc),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=ARM_COLORS.get(a, "#0f172a"),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
        )
    axes[0].set_title("Controlled Test B Suite R2 vs. Cumulative Training GPU-Hours")
    axes[0].set_xlabel("Cumulative Training GPU-Hours (per seed, RTX 5070 Ti)")
    axes[0].set_ylabel("Test B Suite Accuracy R2 (%)")
    axes[0].set_xlim(-0.02, max(gpu_h) + 0.08)
    axes[0].set_ylim(-2, max(r2_pct) + 14)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: BIRD Test A vs Test B R2 trade-off (non-overlapping callouts)
    p2_offsets = {
        "E0": (12, 6),
        "E1": (-72, 18),
        "E1b": (14, 4),
        "E2": (-76, -16),
        "E3": (14, -26),
    }
    for a, ba, r2, fp in zip(arms, bird_pct, r2_pct, fp_pct):
        axes[1].scatter(ba, r2, s=140, color=ARM_COLORS.get(a, "#334155"), edgecolor="#0f172a", linewidth=0.9, zorder=4)
        ox, oy = p2_offsets.get(a, (8, 8))
        axes[1].annotate(
            f"{a} (FP {fp:.1f}%)",
            (ba, r2),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=ARM_COLORS.get(a, "#0f172a"),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
        )
    axes[1].set_title("Generalization Balance: BIRD Test A vs. Controlled Test B R2")
    axes[1].set_xlabel("BIRD Mini-Dev 2026 Test A Accuracy (%)")
    axes[1].set_ylabel("Controlled Test B Suite Accuracy R2 (%)")
    axes[1].set_xlim(max(-0.5, min(bird_pct) - 1.8), max(bird_pct) + 2.8)
    axes[1].set_ylim(-2, max(r2_pct) + 14)
    axes[1].grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig6_scaling_reference(
    metrics: dict[str, Any],
    qwen7b_summary: dict[str, Any],
    gemini25_summary: dict[str, Any],
    out_path: Path,
    gemini4_summary: dict[str, Any] | None = None,
) -> Path:
    """Scaling reference: 1.5B (E0, E1, E3 3s) vs 7B local vs Gemini 2.5 Flash vs Gemini 4 Argon."""
    ms = metrics.get("multiseed")
    e3_bird = 100.0 * (ms["summary"]["E3"]["bird_acc"]["mean"] if ms else metrics["per_arm"]["E3"]["test_a_bird"]["exec_acc"])
    e3_r1 = 100.0 * (ms["summary"]["E3"]["test_b_r1"]["mean"] if ms else metrics["per_arm"]["E3"]["test_b_controlled"]["single_acc"])
    e3_r2 = 100.0 * (ms["summary"]["E3"]["test_b_r2"]["mean"] if ms else metrics["per_arm"]["E3"]["test_b_controlled"]["suite_acc"])
    e3_fp = 100.0 * (ms["summary"]["E3"]["accidental_match_rate"]["mean"] if ms else (metrics["per_arm"]["E3"]["test_b_controlled"]["accidental_match"]["rate"] or 0.0))

    labels = [
        "E0\n(1.5B)",
        "E1\n(1.5B SFT)",
        "E3 (3s)\n(1.5B RL)",
        "Qwen2.5\n7B (4-bit)",
        "Gemini 2.5\nFlash",
    ]
    bird_vals = [
        100.0 * metrics["per_arm"]["E0"]["test_a_bird"]["exec_acc"],
        100.0 * metrics["per_arm"]["E1"]["test_a_bird"]["exec_acc"],
        e3_bird,
        100.0 * qwen7b_summary["datasets"]["bird_minidev_test_subset"]["metrics"]["single_exec_acc"],
        100.0 * gemini25_summary["datasets"]["bird_minidev_test_subset"]["metrics"]["single_exec_acc"],
    ]
    r1_vals = [
        100.0 * metrics["per_arm"]["E0"]["test_b_controlled"]["single_acc"],
        100.0 * metrics["per_arm"]["E1"]["test_b_controlled"]["single_acc"],
        e3_r1,
        100.0 * qwen7b_summary["datasets"]["controlled_test_b"]["metrics"]["single_exec_acc"],
        100.0 * gemini25_summary["datasets"]["controlled_test_b"]["metrics"]["single_exec_acc"],
    ]
    r2_vals = [
        100.0 * metrics["per_arm"]["E0"]["test_b_controlled"]["suite_acc"],
        100.0 * metrics["per_arm"]["E1"]["test_b_controlled"]["suite_acc"],
        e3_r2,
        100.0 * qwen7b_summary["datasets"]["controlled_test_b"]["metrics"]["suite_exec_acc"],
        100.0 * gemini25_summary["datasets"]["controlled_test_b"]["metrics"]["suite_exec_acc"],
    ]
    fp_vals = [
        100.0 * (metrics["per_arm"]["E0"]["test_b_controlled"]["accidental_match"]["rate"] or 0.0),
        100.0 * (metrics["per_arm"]["E1"]["test_b_controlled"]["accidental_match"]["rate"] or 0.0),
        e3_fp,
        100.0 * (qwen7b_summary["datasets"]["controlled_test_b"]["metrics"]["accidental_match_task_rate"] or 0.0),
        100.0 * (gemini25_summary["datasets"]["controlled_test_b"]["metrics"]["accidental_match_task_rate"] or 0.0),
    ]
    c_bird = ["#64748b", "#2563eb", "#059669", "#0891b2", "#ea580c"]

    if gemini4_summary is not None:
        labels.append("Gemini 4\nArgon")
        bird_vals.append(100.0 * gemini4_summary["datasets"]["bird_minidev_test_subset"]["metrics"]["single_exec_acc"])
        r1_vals.append(100.0 * gemini4_summary["datasets"]["controlled_test_b"]["metrics"]["single_exec_acc"])
        r2_vals.append(100.0 * gemini4_summary["datasets"]["controlled_test_b"]["metrics"]["suite_exec_acc"])
        fp_vals.append(100.0 * (gemini4_summary["datasets"]["controlled_test_b"]["metrics"]["accidental_match_task_rate"] or 0.0))
        c_bird.append("#9333ea")

    x = np.arange(len(labels))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle("Does Model Scale Solve SQL Reliability? 1.5B Local → 7B Local → Gemini 2.5 Flash → Gemini 4 Argon", fontsize=12.8, fontweight="bold")

    # Panel 1: BIRD Test A scaling
    b0 = axes[0].bar(x, bird_vals, width=0.58, color=c_bird, edgecolor="#0f172a", linewidth=0.6)
    axes[0].set_title("Test A: BIRD Mini-Dev 2026 (N=150) — Frontier Scale Unlocks 77%")
    axes[0].set_ylabel("Execution Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.4)
    axes[0].set_ylim(0, max(bird_vals) + 14)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, v in zip(b0, bird_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    # Panel 2: Test B R1 vs R2 + FP callouts across scale
    axes[1].bar(x - w / 2, r1_vals, width=w, color="#f59e0b", edgecolor="#78350f", linewidth=0.6, label="Single-DB R1 (base)")
    axes[1].bar(x + w / 2, r2_vals, width=w, color="#059669", edgecolor="#064e3b", linewidth=0.6, label="Multi-DB Suite R2 (all 6)")
    axes[1].set_title("Test B (N=180): FP Drops 95.7% → 28.1% → 5.2% at Frontier")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.4)
    axes[1].set_ylim(0, max(r1_vals) + 22)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.3, loc="upper left")
    for i, (v1, v2, fp) in enumerate(zip(r1_vals, r2_vals, fp_vals)):
        axes[1].text(x[i] - w / 2, v1 + 1.1, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#92400e", fontweight="bold")
        axes[1].text(x[i] + w / 2, v2 + 1.1, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#065f46", fontweight="bold")
        top_y = max(v1, v2) + 8.0
        axes[1].text(
            x[i],
            top_y,
            f"FP: {fp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#b45309",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor="#fde68a", lw=0.8),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_final_plots(
    metrics_path: Path,
    train_root: Path,
    plot_dir: Path,
    eval_root: Path = Path("artifacts/eval"),
) -> list[Path]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    e2_groups = [
        json.loads(l)
        for l in (train_root / "E2" / "rollout_groups.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    e3_groups = [
        json.loads(l)
        for l in (train_root / "E3" / "rollout_groups.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    outputs = [
        plot_fig1_main_accuracy(metrics, plot_dir / "final_fig1_main_accuracy.png"),
        plot_fig2_single_vs_suite(metrics, plot_dir / "final_fig2_single_vs_suite.png"),
        plot_fig3_grpo_e2_vs_e3(e2_groups, e3_groups, metrics, plot_dir / "final_fig3_grpo_e2_vs_e3.png"),
        plot_fig4_template_schema_heatmap(metrics, plot_dir / "final_fig4_template_schema_heatmap.png"),
        plot_fig5_cost_quality(metrics, plot_dir / "final_fig5_cost_quality.png"),
    ]
    q7b_path = eval_root / "final_Ref_Qwen7B" / "summary.json"
    gem_path = eval_root / "final_Ref_Gemini25Flash" / "summary.json"
    gem4_path = eval_root / "final_Ref_Gemini4Argon" / "summary.json"
    if q7b_path.is_file() and gem_path.is_file():
        outputs.append(
            plot_fig6_scaling_reference(
                metrics,
                json.loads(q7b_path.read_text(encoding="utf-8")),
                json.loads(gem_path.read_text(encoding="utf-8")),
                plot_dir / "final_fig6_scaling_reference.png",
                gemini4_summary=json.loads(gem4_path.read_text(encoding="utf-8")) if gem4_path.is_file() else None,
            )
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 5 Section 9 final plots.")
    parser.add_argument("--metrics", default="artifacts/day9/final_metrics.json")
    parser.add_argument("--train-root", default="artifacts/train")
    parser.add_argument("--plot-dir", default="artifacts/plots")
    args = parser.parse_args()

    outs = generate_all_final_plots(Path(args.metrics), Path(args.train_root), Path(args.plot_dir))
    for p in outs:
        print(f"[plots] Wrote {p}")
    print("FINAL_PLOTS_OK")


if __name__ == "__main__":
    main()
