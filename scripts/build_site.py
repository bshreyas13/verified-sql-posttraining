"""Build the tightened, narrative-first GitHub Pages site (`docs/index.html`) from live repo artifacts.

Narrative flow:
  1. Hero & Executive Snapshot (4 headline metrics)
  2. Landscape of NL-to-SQL (#landscape) — why analytical SQL is hard & why single-DB checks mislead
  3. Motivation & Verifier Evidence (#motivation) — live E0/E1 counterexample + 51.3% mutation audit
  4. Experimental Setup & Notation (#setup) — RQs, compact symbol legend, arms, benchmarks & verifier
  5. Locked 3-Seed Results (#results) — full matrix, 3-seed replication table, Fig 1 & Fig 2
  6. Diagnostics & Frontier Scaling (#scaling) — Fig 3 (GRPO), Fig 4 (Heatmap), Fig 5 (Cost), Fig 6 (Scaling)
  7. Takeaways, Limitations & Collapsible Engineering Appendix (#takeaways) — Day 4–8 curves & 10-day log

Usage:
  python3 scripts/build_site.py
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_PLOTS_DIR = DOCS_DIR / "assets" / "plots"
SITE_DATA_DIR = DOCS_DIR / "data"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _git_short_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:.{digits}f}%"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _render_mutation_bars(mutation_audit: dict[str, Any]) -> str:
    by_mut = mutation_audit.get("by_mutation_type", {})
    if not by_mut:
        return "<p class='muted'>Mutation audit not run yet.</p>"

    rows_html = []
    items = sorted(by_mut.items(), key=lambda kv: kv[1].get("r1_pass_r2_fail", 0), reverse=True)
    for mtype, counts in items:
        total = max(int(counts.get("total", 0)), 1)
        fp = int(counts.get("r1_pass_r2_fail", 0))
        both = int(counts.get("caught_by_both", 0))
        surv = int(counts.get("survived_both", 0))
        wrong = int(counts.get("wrong", fp + both))

        w_fp = 100.0 * fp / total
        w_both = 100.0 * both / total
        w_surv = 100.0 * surv / total
        fp_share = (100.0 * fp / wrong) if wrong else 0.0

        rows_html.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">
                <code>{_esc(mtype)}</code>
                <span class="bar-meta">{fp}/{wrong} wrong exposed only by R2 ({fp_share:.0f}%)</span>
              </div>
              <div class="bar-track" title="Pass R1 / Fail R2: {fp} | Caught Both: {both} | Survived Both: {surv}">
                <div class="bar-seg seg-fp" style="width: {w_fp:.2f}%"></div>
                <div class="bar-seg seg-both" style="width: {w_both:.2f}%"></div>
                <div class="bar-seg seg-surv" style="width: {w_surv:.2f}%"></div>
              </div>
              <div class="bar-nums">{fp} / {both} / {surv}</div>
            </div>
            """
        )
    return "\n".join(rows_html)


def build_site() -> None:
    bird = _read_json(REPO_ROOT / "data/manifests/bird_summary.json") or {}
    ctrl = _read_json(REPO_ROOT / "data/manifests/controlled_summary.json") or {}
    hard_ctrl = _read_json(REPO_ROOT / "data/manifests/controlled_rl_hard_summary.json") or {}
    audit = _read_json(REPO_ROOT / "artifacts/day3/mutation_audit.json") or {}
    preflight = _read_json(REPO_ROOT / "artifacts/day3/sft_preflight.json") or {}

    e0_cval = _read_json(REPO_ROOT / "artifacts/eval/E0_controlled_val/summary.json")
    e0_bval = _read_json(REPO_ROOT / "artifacts/eval/E0_bird_val_200/summary.json")
    e0_oracle = _read_json(REPO_ROOT / "artifacts/eval/E0_controlled_val_oracle4/summary.json")
    e1_cval = _read_json(REPO_ROOT / "artifacts/eval/E1_controlled_val/summary.json")
    e1_bval = _read_json(REPO_ROOT / "artifacts/eval/E1_bird_val_200/summary.json")
    e1_oracle = _read_json(REPO_ROOT / "artifacts/eval/E1_controlled_val_oracle4/summary.json")

    e1_manifest = _read_json(REPO_ROOT / "artifacts/train/E1/manifest.json")
    e1b_manifest = _read_json(REPO_ROOT / "artifacts/train/E1b/manifest.json")
    e2_manifest = _read_json(REPO_ROOT / "artifacts/train/E2/manifest.json")
    e3_manifest = _read_json(REPO_ROOT / "artifacts/train/E3/manifest.json")
    e2_s43 = _read_json(REPO_ROOT / "artifacts/train/E2_s43/manifest.json")
    e3_s43 = _read_json(REPO_ROOT / "artifacts/train/E3_s43/manifest.json")
    e2_s44 = _read_json(REPO_ROOT / "artifacts/train/E2_s44/manifest.json")
    e3_s44 = _read_json(REPO_ROOT / "artifacts/train/E3_s44/manifest.json")
    pilot_r1 = _read_json(REPO_ROOT / "artifacts/train/pilot_R1/manifest.json")
    pilot_r2 = _read_json(REPO_ROOT / "artifacts/train/pilot_R2/manifest.json")
    pilot_r1_res = _read_json(REPO_ROOT / "artifacts/train/pilot_R1_resume/manifest.json")
    pilot_hard_r1 = _read_json(REPO_ROOT / "artifacts/train/pilot_hard_R1/manifest.json")
    pilot_hard_r2 = _read_json(REPO_ROOT / "artifacts/train/pilot_hard_R2/manifest.json")

    day5_gate = _read_json(REPO_ROOT / "artifacts/day5/sparse_reward_gate.json")
    day6_lock = _read_json(REPO_ROOT / "artifacts/day6/rl_budget_lock.json")
    final_metrics = _read_json(REPO_ROOT / "artifacts/day9/final_metrics.json") or {}
    ref_qwen7b = _read_json(REPO_ROOT / "artifacts/eval/final_Ref_Qwen7B/summary.json")
    ref_gemini25 = _read_json(REPO_ROOT / "artifacts/eval/final_Ref_Gemini25Flash/summary.json")
    ref_gemini4 = _read_json(REPO_ROOT / "artifacts/eval/final_Ref_Gemini4Argon/summary.json")

    # Sync plot PNGs into docs/assets/plots/
    ASSETS_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    plots_src = REPO_ROOT / "artifacts/plots"
    copied_plots: list[str] = []
    if plots_src.is_dir():
        for png in sorted(plots_src.glob("*.png")):
            shutil.copy2(png, ASSETS_PLOTS_DIR / png.name)
            copied_plots.append(png.name)

    def _fig(fname: str, alt: str) -> str:
        return f'<img src="assets/plots/{fname}" alt="{_esc(alt)}" class="chart-img" loading="lazy" />' if fname in copied_plots else ""

    git_sha = _git_short_sha()
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Aggregate local GPU hours spent
    gpu_sec = 0.0
    for obj in (e0_cval, e0_bval, e0_oracle, e1_cval, e1_bval, e1_oracle):
        if obj:
            for ds in obj.get("datasets", {}).values():
                gpu_sec += float(ds.get("compute", {}).get("elapsed_sec", 0.0))
    for final_eval_dir in sorted((REPO_ROOT / "artifacts/eval").glob("final_*")):
        if "Gemini" in final_eval_dir.name:
            continue  # Vertex AI API calls use no local GPU
        fe = _read_json(final_eval_dir / "summary.json")
        if fe:
            for ds in fe.get("datasets", {}).values():
                gpu_sec += float(ds.get("compute", {}).get("elapsed_sec", 0.0))
    for m in (
        e1_manifest, pilot_r1, pilot_r2, pilot_r1_res, pilot_hard_r1, pilot_hard_r2,
        e1b_manifest, e2_manifest, e3_manifest, e2_s43, e3_s43, e2_s44, e3_s44,
    ):
        if m:
            gpu_sec += float(m.get("compute", {}).get("elapsed_sec", 0.0))
    if preflight:
        gpu_sec += float(preflight.get("training", {}).get("elapsed_sec", 0.0))
    gpu_hours_used = gpu_sec / 3600.0
    gpu_budget_nominal = 19.5

    # Core metrics extraction
    ms = final_metrics.get("multiseed") or {}
    e1_e0 = final_metrics.get("paired_comparisons", {}).get("E1_minus_E0", {}).get("test_b_suite_r2", {})
    pooled_r2 = ms.get("summary", {}).get("E3_minus_E2_task_pooled_test_b_r2", {})
    audit_totals = audit.get("totals", {})
    audit_rates = audit.get("rates", {})
    wrong_muts = int(audit_totals.get("semantically_wrong_mutants", 0))
    fp_muts = int(audit_totals.get("r1_false_positive_exposed_by_r2", 0))
    fp_wrong_rate = audit_rates.get("r1_fp_among_wrong_mutants")

    # Machine-readable status snapshot
    status_snapshot = {
        "generated_at_utc": built_at,
        "git_commit": git_sha,
        "day_completed": 10,
        "status": "Study Complete (10/10 Days + 3-Seed RL + 5-Tier Scaling Reference)",
        "gpu_hours_measured": round(gpu_hours_used, 3),
        "gpu_hours_nominal_budget": gpu_budget_nominal,
        "plots": copied_plots,
        "final_metrics_summary": {
            "per_arm": {
                a: {
                    "bird_test_a": final_metrics["per_arm"][a]["test_a_bird"]["exec_acc"],
                    "test_b_r1": final_metrics["per_arm"][a]["test_b_controlled"]["single_acc"],
                    "test_b_r2": final_metrics["per_arm"][a]["test_b_controlled"]["suite_acc"],
                    "test_b_fp": final_metrics["per_arm"][a]["test_b_controlled"]["accidental_match"],
                }
                for a in final_metrics.get("arms", [])
            },
            "multiseed": ms.get("summary"),
        },
    }
    (SITE_DATA_DIR / "status.json").write_text(json.dumps(status_snapshot, indent=2) + "\n", encoding="utf-8")

    # Build 3-seed replication table rows
    seed_rows_html = []
    if ms:
        for s in ms["seeds"]:
            sr = ms["by_seed"][str(s)]
            e2r, e3r = sr["E2"], sr["E3"]
            dr2 = sr["E3_minus_E2_test_b_r2"]
            seed_rows_html.append(
                f"""
                <tr>
                  <td><strong>Seed {s}</strong></td>
                  <td class="num">{_pct(e2r['test_b_r2'])} ({e2r['test_b_r2_count']}/180)</td>
                  <td class="num">{_pct(e3r['test_b_r2'])} ({e3r['test_b_r2_count']}/180)</td>
                  <td class="num"><strong>{100*dr2['delta']:+.2f} pp</strong></td>
                  <td class="num">[{100*dr2['ci_low']:+.1f}, {100*dr2['ci_high']:+.1f}] pp</td>
                  <td class="num">{dr2['a_only_wins']} : {dr2['b_only_wins']} (p={dr2['mcnemar_exact_p']:.4f})</td>
                  <td class="num">{_pct(e2r['accidental_match']['rate'])} / {_pct(e3r['accidental_match']['rate'])}</td>
                </tr>
                """
            )
        s2_agg = ms["summary"]["E2"]
        s3_agg = ms["summary"]["E3"]
        sd_d = ms["summary"]["E3_minus_E2_seed_deltas_r2"]
        seed_rows_html.append(
            f"""
            <tr class="row-highlight">
              <td><strong>3-Seed Pooled</strong></td>
              <td class="num"><strong>{100*s2_agg['test_b_r2']['mean']:.2f}% ± {100*s2_agg['test_b_r2']['sd']:.2f}%</strong></td>
              <td class="num"><strong>{100*s3_agg['test_b_r2']['mean']:.2f}% ± {100*s3_agg['test_b_r2']['sd']:.2f}%</strong></td>
              <td class="num"><strong>{100*pooled_r2['delta']:+.2f} pp (±{100*sd_d['sd']:.2f})</strong></td>
              <td class="num"><strong>[{100*pooled_r2['ci_low']:+.2f}, {100*pooled_r2['ci_high']:+.2f}] pp</strong></td>
              <td class="num">Task-pooled</td>
              <td class="num">{100*s2_agg['accidental_match_rate']['mean']:.1f}% / {100*s3_agg['accidental_match_rate']['mean']:.1f}%</td>
            </tr>
            """
        )

    # Helper to format locked matrix rows cleanly
    def _arm_row(arm: str, init_desc: str, method: str, pill_txt: str, badge_cls: str = "pill-done") -> str:
        pa = final_metrics["per_arm"][arm]
        ta = pa["test_a_bird"]
        tb = pa["test_b_controlled"]
        if arm in ("E2", "E3") and ms:
            agg = ms["summary"][arm]
            bird_str = f"{100*agg['bird_acc']['mean']:.1f}% ± {100*agg['bird_acc']['sd']:.1f}%"
            r1_str = f"{100*agg['test_b_r1']['mean']:.1f}% ± {100*agg['test_b_r1']['sd']:.1f}%"
            r2_str = f"{100*agg['test_b_r2']['mean']:.1f}% ± {100*agg['test_b_r2']['sd']:.1f}%"
            fp_str = f"{100*agg['accidental_match_rate']['mean']:.1f}% ± {100*agg['accidental_match_rate']['sd']:.1f}%"
            arm_lbl = f"<strong>{arm}</strong> <em>(3 seeds)</em>"
        else:
            am = tb["accidental_match"]
            bird_str = f"{_pct(ta['exec_acc'])} ({ta['exec_count']}/150)"
            r1_str = f"{_pct(tb['single_acc'])} ({tb['single_count']}/180)"
            r2_str = f"{_pct(tb['suite_acc'])} ({tb['suite_count']}/180)"
            fp_str = f"{_pct(am['rate'])} ({am['count']}/{am['denom']})"
            arm_lbl = f"<strong>{arm}</strong>"
        return f"""
        <tr>
          <td>{arm_lbl}</td>
          <td>{init_desc}</td>
          <td>{method}</td>
          <td><span class="pill {badge_cls}">{_esc(pill_txt)}</span></td>
          <td class="num">{bird_str}</td>
          <td class="num">{r1_str}</td>
          <td class="num"><strong>{r2_str}</strong></td>
          <td class="num">{fp_str}</td>
        </tr>
        """

    def _ref_row(name: str, desc: str, role: str, summary_obj: dict[str, Any] | None, bg: str = "#f8fafc", bold_all: bool = False) -> str:
        if not summary_obj:
            return ""
        ta = summary_obj["datasets"]["bird_minidev_test_subset"]["metrics"]
        tb = summary_obj["datasets"]["controlled_test_b"]["metrics"]
        b_s = f"{_pct(ta['single_exec_acc'])} ({ta['single_exec_count']}/150)"
        r1_s = f"{_pct(tb['single_exec_acc'])} ({tb['single_exec_count']}/180)"
        r2_s = f"{_pct(tb['suite_exec_acc'])} ({tb['suite_exec_count']}/180)"
        fp_s = f"{_pct(tb['accidental_match_task_rate'])} ({tb['accidental_match_task_count']}/{tb['accidental_match_task_denom']})"
        if bold_all:
            b_s = f"<strong>{b_s}</strong>"
            fp_s = f"<strong>{fp_s}</strong>"
        return f"""
        <tr style="background:{bg};">
          <td><strong>{_esc(name)}</strong></td>
          <td>{desc}</td>
          <td>{_esc(role)}</td>
          <td><span class="pill pill-ref">Zero-Shot Ref</span></td>
          <td class="num">{b_s}</td>
          <td class="num">{r1_s}</td>
          <td class="num"><strong>{r2_s}</strong></td>
          <td class="num">{fp_s}</td>
        </tr>
        """

    # Day 6 hard pilot divergence rows for Appendix
    div_rows_html = []
    if day6_lock:
        for d in day6_lock.get("pilot_hard_r1_vs_r2_divergence", []):
            r1_vec = "[" + ", ".join(str(int(x)) for x in d["r1_rewards"]) + "]"
            r2_vec = "[" + ", ".join(str(int(x)) for x in d["r2_rewards"]) + "]"
            div_rows_html.append(
                f"""
                <tr>
                  <td class="num"><strong>Step {d['step']}</strong></td>
                  <td><code>{_esc(d['task_id'])}</code> <span class="muted">({_esc(d['template_family'])})</span></td>
                  <td><code>{r1_vec}</code> (grad {d['r1_grad_norm']:.2f})</td>
                  <td><code>{r2_vec}</code> (grad {d['r2_grad_norm']:.2f})</td>
                  <td>{_esc(d['effect'])}</td>
                </tr>
                """
            )

    sprint_days = [
        (1, "Environment & BIRD Splits", "CUDA 12.8 Blackwell Docker, pinned Qwen2.5-Coder-1.5B, zero-overlap BIRD 2026 splits"),
        (2, "Read-Only SQLite Verifier", "AST allowlist parser, spawn sandbox executor, multiset/ordered comparator, TRL rewards, 55 tests"),
        (3, "Controlled Suite, Audit & E0", "4 schemas (held-out transit), 3,180 DBs, 51.3% R1-FP mutation audit, E0 val, SFT preflight, Rich CLI"),
        (4, "LoRA SFT Run (E1)", "1-epoch BF16 LoRA SFT (1,560 ex, 5m 38s, loss 0.264→0.120, 6.39 GiB VRAM, bit-exact reload)"),
        (5, "E0 vs E1 Val & Sparse Gate", "E1 BIRD val +11.0pp (41.5%), Ctrl R2 +68.8pp (69.8%); gate PASSED (31.2% R1 / 30.2% R2 mixed)"),
        (6, "GRPO Trainer & Hard Pilots", "6-template hard synthetic RL curriculum (T=1.0); 10-step pilots hit 40% mixed & direct R1/R2 divergence"),
        (7, "E1b Control & E2 (R1 GRPO)", "E1b (26.9s, loss 0.205→0.075) + E2 R1 GRPO (10m 47s, 50% mixed, Q1→Q4 0.467→0.625)"),
        (8, "E3 (R2 Suite GRPO)", "E3 R2 GRPO (11m 02s, +2.3% wall time for 2.03× fixtures, Q1→Q4 R2 0.217→0.567)"),
        (9, "3-Seed Locked Eval & Scaling", "Pre-registered seeds 42/43/44 + Qwen-7B, Gemini 2.5 Flash & Gemini 4 Argon scaling ladder"),
        (10, "Report, Cards & Offline CI", "71/71 offline CPU & GPU tests; Research Report, Model Card, Data Card & tightened site"),
    ]
    sprint_rows = "".join(
        f"<tr><td><strong>Day {d}</strong></td><td>{_esc(t)}</td><td class='muted'>{_esc(desc)}</td><td><span class='pill pill-done'>DONE</span></td></tr>"
        for d, t, desc in sprint_days
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Verifier-Aware Post-Training for Reliable Analytical SQL</title>
  <meta name="description" content="Single-GPU empirical study on NL-to-SQL reliability: read-only multi-instance SQLite verification (R2 vs R1), BF16 LoRA SFT, 3-seed GRPO, and scaling from 1.5B to 7B and Gemini 4 Argon." />
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --accent: #2563eb;
      --accent-2: #059669;
      --warn: #d97706;
      --purple: #7c3aed;
      --code-bg: #f1f5f9;
      --radius: 12px;
      --shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.04);
      --maxw: 1060px;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background:
        radial-gradient(1000px 440px at 12% -6%, rgba(37,99,235,0.065), transparent 60%),
        radial-gradient(850px 400px at 90% -5%, rgba(5,150,105,0.055), transparent 55%),
        var(--bg);
      color: var(--text);
      line-height: 1.62;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    code {{
      background: #eff6ff;
      color: #1d4ed8;
      border: 1px solid #dbeafe;
      padding: 0.08em 0.36em;
      border-radius: 5px;
      font-size: 0.86em;
    }}
    pre {{
      background: var(--code-bg);
      border: 1px solid var(--border-strong);
      border-radius: 9px;
      padding: 0.85rem 0.95rem;
      overflow-x: auto;
      font-size: 0.81rem;
      line-height: 1.48;
      margin: 0.55rem 0 0;
      color: #0f172a;
    }}
    .wrap {{ max-width: var(--maxw); margin: 0 auto; padding: 0 1.25rem; }}

    nav {{
      position: sticky; top: 0; z-index: 30;
      backdrop-filter: blur(12px);
      background: rgba(255, 255, 255, 0.90);
      border-bottom: 1px solid var(--border);
    }}
    .nav-inner {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 1rem; height: 56px;
    }}
    .brand {{
      font-weight: 700; font-size: 0.94rem; letter-spacing: -0.01em;
      color: var(--text); display: flex; align-items: center; gap: 0.55rem;
    }}
    .brand-dot {{
      width: 9px; height: 9px; border-radius: 50%;
      background: var(--accent-2); box-shadow: 0 0 0 3px rgba(5,150,105,0.18);
    }}
    .nav-links {{ display: flex; gap: 1.25rem; font-size: 0.87rem; flex-wrap: wrap; }}
    .nav-links a {{ color: var(--muted); font-weight: 500; }}
    .nav-links a:hover {{ color: var(--accent); text-decoration: none; }}

    .hero {{ padding: 3.1rem 0 2rem; }}
    .badge-row {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 1rem; }}
    .pill {{
      display: inline-flex; align-items: center; gap: 0.3rem;
      font-size: 0.74rem; font-weight: 600; letter-spacing: 0.02em;
      padding: 0.25rem 0.68rem; border-radius: 999px;
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
    }}
    .pill-done {{ background: #ecfdf5; border-color: #a7f3d0; color: #047857; }}
    .pill-ref {{ background: #f5f3ff; border-color: #ddd6fe; color: #6d28d9; }}
    .pill-warn {{ background: #fffbeb; border-color: #fde68a; color: #b45309; }}

    h1 {{
      font-size: clamp(1.9rem, 3.6vw, 2.7rem);
      line-height: 1.15; letter-spacing: -0.028em;
      margin: 0 0 0.8rem; max-width: 820px;
    }}
    .lead {{ font-size: 1.04rem; color: var(--muted); max-width: 780px; margin: 0 0 1.4rem; }}
    .action-links {{ display: flex; flex-wrap: wrap; gap: 0.65rem; margin-bottom: 1.5rem; font-size: 0.86rem; font-weight: 600; }}
    .btn {{
      display: inline-flex; align-items: center; gap: 0.35rem;
      padding: 0.48rem 0.9rem; border-radius: 8px;
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }}
    .btn:hover {{ border-color: var(--accent); color: var(--accent); text-decoration: none; }}
    .btn-primary {{ background: var(--accent); border-color: var(--accent); color: #ffffff; }}
    .btn-primary:hover {{ background: #1d4ed8; color: #ffffff; }}

    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 0.85rem; margin-top: 0.75rem;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 0.95rem 1.1rem; box-shadow: var(--shadow);
    }}
    .kpi-label {{
      font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); font-weight: 700;
    }}
    .kpi-val {{
      font-size: 1.42rem; font-weight: 700; margin: 0.22rem 0 0.18rem;
      letter-spacing: -0.02em; color: var(--text);
    }}
    .kpi-sub {{ font-size: 0.80rem; color: var(--muted); }}

    .section {{ padding: 2.35rem 0; border-top: 1px solid var(--border); }}
    .section-head {{
      display: flex; align-items: flex-end; justify-content: space-between;
      gap: 1rem; flex-wrap: wrap; margin-bottom: 1.15rem;
    }}
    .eyebrow {{
      display: block; font-size: 0.73rem; text-transform: uppercase;
      letter-spacing: 0.09em; color: var(--accent); font-weight: 700; margin-bottom: 0.22rem;
    }}
    h2 {{ margin: 0; font-size: 1.48rem; letter-spacing: -0.018em; }}
    h3 {{ margin: 0 0 0.5rem; font-size: 1.03rem; }}
    p {{ margin: 0.45rem 0 0.85rem; }}
    .muted {{ color: var(--muted); }}

    .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.95rem; }}
    @media (max-width: 820px) {{
      .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow); min-width: 0;
    }}
    .card-accent {{
      border-color: #93c5fd;
      background: linear-gradient(180deg, #eff6ff 0%, #ffffff 65%);
    }}
    .card-tag {{
      font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.07em; color: var(--accent); margin-bottom: 0.35rem;
    }}
    .verdict-row {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.45rem;
    }}

    .explainer {{
      background: #f8fafc; border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 0 var(--radius) var(--radius) 0;
      padding: 0.9rem 1.1rem; margin-top: 0.9rem;
      font-size: 0.87rem; color: #334155;
    }}
    .explainer h4 {{
      margin: 0 0 0.35rem; font-size: 0.80rem; text-transform: uppercase;
      letter-spacing: 0.06em; color: var(--accent);
    }}
    .explainer ul {{ margin: 0.25rem 0 0; padding-left: 1.1rem; }}
    .explainer li {{ margin: 0.28rem 0; }}

    .table-wrap {{
      overflow-x: auto; border: 1px solid var(--border);
      border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow);
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{ padding: 0.66rem 0.85rem; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{
      background: var(--surface-2); color: #334155; font-weight: 600;
      font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em;
    }}
    tr:last-child td {{ border-bottom: none; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    tr.row-highlight {{ background: #f0fdf4; }}

    .chart-frame {{
      background: #ffffff; border-radius: 9px; padding: 0.45rem;
      border: 1px solid var(--border);
    }}
    .chart-img {{ display: block; width: 100%; height: auto; border-radius: 5px; }}

    .legend {{
      display: flex; gap: 1rem; flex-wrap: wrap;
      font-size: 0.80rem; color: var(--muted); margin-bottom: 0.75rem;
    }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 0.38rem; font-weight: 500; }}
    .swatch {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}
    .seg-fp {{ background: #d97706; }}
    .seg-both {{ background: #059669; }}
    .seg-surv {{ background: #cbd5e1; }}

    .bar-row {{
      display: grid; grid-template-columns: minmax(215px, 1.3fr) 2fr 88px;
      align-items: center; gap: 0.75rem; padding: 0.42rem 0;
      border-bottom: 1px solid var(--border);
    }}
    .bar-row:last-child {{ border-bottom: none; }}
    .bar-label {{ display: flex; flex-direction: column; gap: 0.12rem; }}
    .bar-meta {{ font-size: 0.74rem; color: var(--muted); }}
    .bar-track {{
      display: flex; height: 14px; border-radius: 7px; overflow: hidden;
      background: #f1f5f9; border: 1px solid var(--border-strong);
    }}
    .bar-seg {{ height: 100%; }}
    .bar-nums {{ font-size: 0.76rem; color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }}
    @media (max-width: 720px) {{
      .bar-row {{ grid-template-columns: 1fr; gap: 0.3rem; }}
      .bar-nums {{ text-align: left; }}
    }}

    .def-list {{ margin: 0.3rem 0 0; padding: 0; list-style: none; }}
    .def-list li {{
      display: grid; grid-template-columns: 98px 1fr; gap: 0.55rem;
      padding: 0.38rem 0; border-bottom: 1px solid var(--border);
      font-size: 0.84rem; align-items: baseline;
    }}
    .def-list li:last-child {{ border-bottom: none; }}
    .def-term {{ font-weight: 700; color: var(--text); }}
    .def-desc {{ color: var(--muted); }}

    details.appendix {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 0.95rem 1.2rem;
      margin-bottom: 0.85rem; box-shadow: var(--shadow);
    }}
    details.appendix summary {{
      cursor: pointer; font-weight: 700; font-size: 0.95rem;
      color: var(--text); list-style: none;
      display: flex; align-items: center; justify-content: space-between;
    }}
    details.appendix summary::after {{
      content: "Expand ▾"; font-size: 0.78rem; font-weight: 600; color: var(--accent);
    }}
    details.appendix[open] summary::after {{ content: "Collapse ▴"; }}
    details.appendix[open] summary {{ margin-bottom: 0.9rem; padding-bottom: 0.65rem; border-bottom: 1px solid var(--border); }}

    abbr[title] {{ text-decoration: underline dotted rgba(71,85,105,0.55); text-underline-offset: 3px; cursor: help; }}

    footer {{ border-top: 1px solid var(--border); padding: 1.8rem 0 2.6rem; color: var(--muted); font-size: 0.82rem; }}
    .foot-grid {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.8rem; }}
  </style>
</head>
<body>
  <nav>
    <div class="wrap nav-inner">
      <div class="brand">
        <span class="brand-dot"></span>
        <span>verified-sql-posttraining</span>
      </div>
      <div class="nav-links">
        <a href="#landscape">Landscape</a>
        <a href="#motivation">Motivation</a>
        <a href="#setup">Setup</a>
        <a href="#results">Results</a>
        <a href="#scaling">Scaling</a>
        <a href="#takeaways">Takeaways &amp; Appendix</a>
      </div>
    </div>
  </nav>

  <main class="wrap">
    <!-- HERO -->
    <header class="hero">
      <div class="badge-row">
        <span class="pill pill-done">Study Complete · 10/10 Days · 3 Seeds</span>
        <span class="pill">Qwen2.5-Coder-1.5B · BF16 LoRA SFT + GRPO</span>
        <span class="pill">7B &amp; Gemini 2.5 / 4 Scaling Reference</span>
        <span class="pill">1× RTX 5070 Ti (16 GB) · 71/71 Tests</span>
      </div>
      <h1>Verifier-Aware Post-Training for Reliable Analytical SQL</h1>
      <p class="lead">
        A single-GPU empirical study of a core reliability failure in NL-to-SQL: <strong>wrong SQL queries frequently return the right answer by coincidence on a single database snapshot</strong>.
        We build a deterministic multi-instance SQLite verifier (<code>R2</code>), compare SFT and 3-seed GRPO (<code>R1</code> vs <code>R2</code>) on <code>Qwen2.5-Coder-1.5B</code>, and benchmark how the failure mode behaves across model scales up to <code>Gemini 4 Argon</code>.
      </p>
      <div class="action-links">
        <a class="btn btn-primary" href="#results">Jump to Locked Results</a>
        <a class="btn" href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/RESEARCH_REPORT.md">Research Report</a>
        <a class="btn" href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/MODEL_CARD.md">Model Card</a>
        <a class="btn" href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/DATA_CARD.md">Data Card</a>
        <a class="btn" href="https://github.com/bshreyas13/verified-sql-posttraining">GitHub Repo</a>
      </div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Single-DB Blind Spot (Audit)</div>
          <div class="kpi-val">{_pct(fp_wrong_rate)}</div>
          <div class="kpi-sub">{fp_muts}/{wrong_muts} wrong SQL mutants fooled <code>R1</code>, caught only by <code>R2</code></div>
        </div>
        <div class="kpi">
          <div class="kpi-label">RQ1: 5.6-Min SFT Gain (E0→E1)</div>
          <div class="kpi-val">{100*e1_e0.get('delta', 0):+.1f} pp</div>
          <div class="kpi-sub">0.6% → 30.0% Test B <code>R2</code> (p &lt; 1e-15) — beat frozen 7B</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">RQ3: 3-Seed Pooled E3 − E2</div>
          <div class="kpi-val">{100*pooled_r2.get('delta', 0):+.2f} pp</div>
          <div class="kpi-sub">95% CI [{100*pooled_r2.get('ci_low', 0):+.2f}, {100*pooled_r2.get('ci_high', 0):+.2f}] · honest null at 120 steps (β=0)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Scaling FP Cliff (1.5B → Frontier)</div>
          <div class="kpi-val">48.1% → 28.1% → 5.2%</div>
          <div class="kpi-sub"><code>E1</code> → <code>Gemini 2.5 Flash</code> → <code>Gemini 4 Argon</code> (91.7% R2)</div>
        </div>
      </div>
    </header>

    <!-- 1. LANDSCAPE -->
    <section class="section" id="landscape">
      <div class="section-head">
        <div>
          <span class="eyebrow">1 · Problem Landscape</span>
          <h2>The NL-to-SQL Task &amp; Why Execution Accuracy Lies</h2>
        </div>
      </div>
      <p class="muted" style="max-width:860px;">
        Natural-language-to-SQL (NL-to-SQL) translates an analytical question plus a relational schema into an executable query.
        Unlike free-form prose, SQL has an executable oracle — which made <strong>execution accuracy</strong> the standard metric for both evaluation (e.g., BIRD, Spider) and RL post-training (RLVR / GRPO).
        Yet execution on a <em>single</em> static database snapshot suffers from a structural flaw:
      </p>
      <div class="grid-3">
        <div class="card">
          <div class="card-tag">Challenge 1 · Silent Semantic Bugs</div>
          <h3>Right Output, Wrong Query</h3>
          <p class="muted" style="font-size:0.87rem; margin:0;">
            In analytical SQL, structural bugs — replacing <code>LEFT JOIN</code> with <code>INNER JOIN</code>, moving <code>ON</code> filters into <code>WHERE</code>, dropping <code>DISTINCT</code>, or double-counting across 1-to-many joins — often return the <strong>exact same table</strong> as gold whenever the test database happens to lack empty groups, <code>NULL</code>s, or duplicate keys.
          </p>
        </div>
        <div class="card">
          <div class="card-tag">Challenge 2 · Reward Hacking in RLVR</div>
          <h3>Proxy Optimization Risk</h3>
          <p class="muted" style="font-size:0.87rem; margin:0;">
            In RL with Verifiable Rewards (RLVR), a single-snapshot reward (<code>R1</code>) gives full credit (<code>1.0</code>) to accidental matches. Worse, if all sampled rollouts fool the base snapshot, GRPO sees zero variance and produces zero gradient — leaving brittle SQL uncorrected.
          </p>
        </div>
        <div class="card">
          <div class="card-tag">Challenge 3 · Small Local vs. Frontier</div>
          <h3>Adaptation vs. Model Scale</h3>
          <p class="muted" style="font-size:0.87rem; margin:0;">
            Small open models (<code>1.5B</code>) are cheap to run locally and adapt fast via LoRA SFT, but lack deep multi-table reasoning. A complete reliability picture must separate <strong>verifier quality</strong>, <strong>post-training method (SFT vs. GRPO)</strong>, and <strong>model scale (1.5B → 7B → Frontier)</strong>.
          </p>
        </div>
      </div>
    </section>

    <!-- 2. MOTIVATION -->
    <section class="section" id="motivation">
      <div class="section-head">
        <div>
          <span class="eyebrow">2 · Experimental Motivation</span>
          <h2>Multi-Instance Verification (<code>R2</code>) Catches What <code>R1</code> Misses</h2>
        </div>
        <span class="pill pill-warn">Real counterexample + 612-mutant verifier audit</span>
      </div>

      <p class="muted" style="margin-top:0;">
        Instead of checking SQL on one static database (<code>R1</code>), a <strong>multi-instance suite verifier (<code>R2</code>)</strong> runs the same query against multiple constraint-valid snapshots sharing the identical schema — injecting zero-match parents, 1-to-many fan-out, <code>NULL</code>s, and tie-breaking edge cases.
      </p>

      <!-- Compact Live Counterexample -->
      <div class="card" style="margin-bottom:1.1rem;">
        <div class="verdict-row">
          <h3>Real Validation Trace — <code>retail_val_0053</code></h3>
          <span class="muted" style="font-size:0.82rem;">"How many completed orders did each online store have in 2026, including stores with zero completed orders?"</span>
        </div>
        <div class="grid-2" style="margin-top:0.65rem;">
          <div>
            <div class="verdict-row">
              <strong>Frozen <code>E0</code></strong>
              <span class="pill pill-warn">R1: PASS (1.0) · R2: FAIL (1/5)</span>
            </div>
            <p class="muted" style="font-size:0.83rem; margin:0 0 0.4rem;">
              Wrote an <code>INNER JOIN</code>. Because every online store in <code>base</code> happened to have 1 order, <code>R1</code> rewarded it <code>1.0</code>. All 4 perturbed snapshots (<code>v1–v4</code>) exposed the bug.
            </p>
            <pre>SELECT T1.store_id, COUNT(T1.order_id) AS order_count
FROM orders AS T1
JOIN stores AS T2 ON T1.store_id = T2.store_id
WHERE T2.channel = 'online' AND T1.status = 'completed'
  AND STRFTIME('%Y', T1.order_date) = '2026'
GROUP BY T1.store_id;</pre>
          </div>
          <div>
            <div class="verdict-row">
              <strong>LoRA SFT <code>E1</code></strong>
              <span class="pill pill-done">R1: PASS (1.0) · R2: PASS (5/5)</span>
            </div>
            <p class="muted" style="font-size:0.83rem; margin:0 0 0.4rem;">
              Moved predicates into <code>LEFT JOIN ... ON</code>, preserving zero-order online stores across all 5 perturbed snapshots.
            </p>
            <pre>SELECT s.store_id, COUNT(o.order_id) AS order_count
FROM stores AS s
LEFT JOIN orders AS o
  ON o.store_id = s.store_id AND o.status = 'completed'
 AND o.order_date LIKE '2026%'
WHERE s.channel = 'online'
GROUP BY s.store_id;</pre>
          </div>
        </div>
      </div>

      <!-- Mutation Audit -->
      <div class="card">
        <div class="verdict-row">
          <h3>Pre-Training SQL Mutation Audit (Verifier Quality Check)</h3>
          <span class="muted" style="font-size:0.82rem;">216 non-test tasks · 612 valid mutants · 464 provably wrong</span>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="swatch seg-fp"></span> Passed R1, Caught only by R2 ({fp_muts} / {wrong_muts} = {_pct(fp_wrong_rate)})</span>
          <span class="legend-item"><span class="swatch seg-both"></span> Caught by Both ({audit_totals.get('caught_by_both_r1_and_r2', 0)})</span>
          <span class="legend-item"><span class="swatch seg-surv"></span> Survived Both ({audit_totals.get('survived_both_r1_and_r2', 0)})</span>
          <span class="legend-item" style="margin-left:auto;"><code>FP / Both / Survived</code></span>
        </div>
        {_render_mutation_bars(audit)}
        <div class="explainer">
          <h4>What This Audit Establishes Before Any Model Trains</h4>
          <ul>
            <li>Injecting 10 realistic SQL bugs into verified gold queries showed that <strong>{_pct(fp_wrong_rate)} ({fp_muts}/{wrong_muts}) of provably wrong queries passed single-instance <code>R1</code></strong> and were exposed solely by <code>R2</code> — led by <code>drop_distinct</code> (90%), <code>naive_fanout_join</code> (83%), <code>move_on_predicate_to_where</code> (73%), and <code>count_col_to_count_star</code> (70%).</li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 3. EXPERIMENTAL SETUP -->
    <section class="section" id="setup">
      <div class="section-head">
        <div>
          <span class="eyebrow">3 · Experimental Setup &amp; Notation</span>
          <h2>Research Questions, Benchmarks, Arms &amp; Verifier Design</h2>
        </div>
      </div>

      <!-- Research Questions -->
      <div class="grid-2" style="margin-bottom:1rem;">
        <div class="card">
          <div class="card-tag">Four Pre-Registered Research Questions</div>
          <ul class="def-list">
            <li><span class="def-term">RQ1</span><span class="def-desc"><strong>SFT Adaptation:</strong> Does 1-epoch BF16 LoRA SFT (<code>E1</code>) improve SQL validity and robust accuracy over frozen <code>E0</code>?</span></li>
            <li><span class="def-term">RQ2</span><span class="def-desc"><strong>RLVR vs. SFT:</strong> From identical <code>E1</code>, does GRPO beat continued gold SFT (<code>E1b</code>) on OOD reliability?</span></li>
            <li><span class="def-term">RQ3 (Primary)</span><span class="def-desc"><strong>Reward Validity:</strong> Does multi-instance <code>R2</code> reduce accidental matches over single-instance <code>R1</code> under matched prompts &amp; compute?</span></li>
            <li><span class="def-term">RQ4</span><span class="def-desc"><strong>Cost:</strong> How much extra verifier CPU and GPU wall time does multi-instance RL require?</span></li>
          </ul>
        </div>
        <div class="card card-accent">
          <div class="card-tag">Symbol &amp; Arm Legend</div>
          <ul class="def-list">
            <li><span class="def-term"><code>R1 / R2</code></span><span class="def-desc"><code>R1</code> = match on base DB only; <code>R2</code> = match on <em>every</em> perturbed DB snapshot (<code>base + v1…vₖ</code>).</span></li>
            <li><span class="def-term"><code>FP Rate</code></span><span class="def-desc">Accidental-match rate = <code>|pass R1 ∧ fail R2| / |pass R1|</code> (explicit numerator/denominator).</span></li>
            <li><span class="def-term"><code>E0 / E1 / E1b</code></span><span class="def-desc"><code>E0</code> frozen <code>Qwen2.5-Coder-1.5B</code>; <code>E1</code> 1-ep LoRA SFT (1,560 demos); <code>E1b</code> continued SFT on 120 RL prompts + gold.</span></li>
            <li><span class="def-term"><code>E2 / E3</code></span><span class="def-desc">Paired 120-step GRPO (<code>G=4, T=1.0, β=0, DAPO</code>) from identical <code>E1</code> across <strong>3 pre-registered seeds (42, 43, 44)</strong>: <code>E2</code> uses <code>R1</code>, <code>E3</code> uses <code>R2</code>.</span></li>
          </ul>
        </div>
      </div>

      <!-- Benchmarks & Isolation -->
      <div class="grid-2">
        <div class="card">
          <h3>Two Complementary Locked Benchmarks</h3>
          <div class="table-wrap" style="margin-top:0.5rem;">
            <table>
              <thead><tr><th>Benchmark</th><th>Role &amp; Split</th><th class="num">Tasks</th><th class="num">DBs / Task</th></tr></thead>
              <tbody>
                <tr><td><strong>Test A: BIRD Mini-Dev 2026</strong></td><td>Public real-world anchor (<code>114</code> chal / <code>28</code> mod / <code>8</code> simp, zero DB overlap)</td><td class="num">150</td><td class="num">1</td></tr>
                <tr><td><strong>Test B: Controlled OOD</strong></td><td><code>90</code> completely held-out <code>transit</code> schema + <code>90</code> unseen templates on known schemas</td><td class="num">180</td><td class="num">6</td></tr>
                <tr><td><code>bird_train_sft</code> + <code>ctrl_sft</code></td><td><code>E1</code> 1-epoch BF16 LoRA SFT (<code>1,200</code> BIRD + <code>360</code> controlled)</td><td class="num">1,560</td><td class="num">1 / 3</td></tr>
                <tr><td><code>controlled_rl_hard_120</code></td><td>Locked 6-template hard synthetic RL sequence (identical order for <code>E1b/E2/E3</code>)</td><td class="num">120</td><td class="num">3</td></tr>
              </tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <h3>Read-Only Sandbox &amp; Experimental Controls</h3>
          <ul style="margin:0.4rem 0 0; padding-left:1.15rem; font-size:0.86rem; color:#334155;">
            <li><strong>Defense-in-depth SQLite verifier:</strong> Single-statement AST allowlist (<code>sqlglot</code>, <code>SELECT</code>/CTE only), CUDA-safe <code>spawn</code> subprocess, immutable read-only URI, <code>PRAGMA query_only=ON</code>, authorizer whitelist, hard timeout, and multiset/ordered float-tolerant comparison (<code>71/71</code> offline CPU tests).</li>
            <li><strong>Strict symmetry &amp; zero leakage:</strong> Identical <code>checkpoints/E1/final_adapter</code> init (bit-exact reload <code>Δ = 0.0</code>), locked prompt order (<code>shuffle_dataset=False</code>, <code>120/120</code> verified), zero schema/template/seed overlap into Test B.</li>
            <li><strong>Pre-registered 3-seed protocol:</strong> Seeds <code>43</code> &amp; <code>44</code> for matched <code>E2</code>/<code>E3</code> were locked in <code>rl_budget_lock.json</code> <em>before</em> viewing any <code>E2</code>/<code>E3</code> test scores to eliminate outcome-dependent rerunning.</li>
            <li><strong>Hardware &amp; total compute:</strong> Single local RTX 5070 Ti (16 GB, CUDA 12.8, sequential jobs); total 10-day local GPU spend = <strong>{gpu_hours_used:.2f} / {gpu_budget_nominal:.1f} GPU-h</strong>.</li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 4. LOCKED FINAL RESULTS -->
    <section class="section" id="results">
      <div class="section-head">
        <div>
          <span class="eyebrow">4 · Locked Final Results</span>
          <h2>Test A &amp; Test B Evaluation (5 Arms + 3 Seeds + Scaling References)</h2>
        </div>
        <span class="pill pill-done">Evaluated Once · Zero Test Tuning</span>
      </div>

      <!-- Main Locked Matrix -->
      <div class="table-wrap" style="margin-bottom:1.2rem;">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Init / Data</th>
              <th>Method</th>
              <th>Type</th>
              <th class="num">BIRD Test A (150)</th>
              <th class="num">Test B Single R1</th>
              <th class="num">Test B Suite R2 (Primary)</th>
              <th class="num">Accidental Match (FP/R1)</th>
            </tr>
          </thead>
          <tbody>
            {_arm_row("E0", "Frozen <code>Qwen2.5-Coder-1.5B-Instruct</code>", "None", "0.000 h")}
            {_arm_row("E1", "<code>E0</code> + 1,200 BIRD + 360 controlled", "BF16 LoRA SFT", "0.094 h")}
            {_arm_row("E1b", "<code>E1</code> + 120 hard RL prompts + gold", "Continued SFT", "0.008 h")}
            {_arm_row("E2", "<code>E1</code> + 120 hard RL (<code>R1</code>)", "GRPO (single)", "3 seeds")}
            {_arm_row("E3", "<code>E1</code> + 120 hard RL (<code>R2</code>)", "GRPO (suite)", "3 seeds")}
            {_ref_row("Ref_Qwen7B", "Frozen <code>Qwen2.5-Coder-7B-Instruct</code> (4-bit)", "Same-family 4.7× scale", ref_qwen7b, "#f8fafc")}
            {_ref_row("Ref_Gemini25Flash", "<code>gemini-2.5-flash</code> (Vertex AI, thinking=1024)", "Mid-tier reasoning API", ref_gemini25, "#f8fafc")}
            {_ref_row("Ref_Gemini4Argon", "<code>gemini-4-argon</code> (Vertex AI global)", "Next-gen frontier API", ref_gemini4, "#faf5ff", True)}
          </tbody>
        </table>
      </div>

      <!-- 3-Seed Table -->
      <h3>Pre-Registered 3-Seed Replication (<code>E3 − E2</code> on Locked Test B, N=180)</h3>
      <div class="table-wrap" style="margin-bottom:1.25rem;">
        <table>
          <thead>
            <tr>
              <th>Seed</th>
              <th class="num">E2 Test B R2</th>
              <th class="num">E3 Test B R2</th>
              <th class="num">Paired E3 − E2</th>
              <th class="num">95% Bootstrap CI</th>
              <th class="num">Wins (E3:E2) / McNemar</th>
              <th class="num">FP Rate (E2 / E3)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(seed_rows_html)}
          </tbody>
        </table>
      </div>

      <!-- Fig 1 & Fig 2 -->
      <div class="card" style="margin-bottom:1rem;">
        <h3>Figure 1 — Locked Test A (BIRD Mini-Dev 2026) vs. Controlled Test B Suite Accuracy (<code>R2</code>)</h3>
        <div class="chart-frame">{_fig("final_fig1_main_accuracy.png", "Figure 1 main accuracy")}</div>
        <div class="explainer">
          <h4>How to Read Figure 1</h4>
          <ul>
            <li><strong>RQ1 (SFT wins decisively):</strong> 5m 38s of BF16 LoRA SFT (<code>E1</code>) lifted locked Test B <code>R2</code> by <strong>+29.4 pp</strong> (<code>0.6% → 30.0%</code>, 53:0 wins, <code>p &lt; 1e-15</code>) and raised BIRD executable-SQL validity from <code>40.7% → 58.0%</code>.</li>
            <li><strong>RQ2 &amp; RQ3 (3-seed null at 120 steps):</strong> Black dots show individual seeds (42, 43, 44). Seed 42 (<code>+3.3 pp</code>) and Seed 44 (<code>+5.6 pp</code>) leaned toward <code>E3</code>, while Seed 43 dropped <code>−10.0 pp</code> under unconstrained <code>β=0</code> GRPO — yielding a 3-seed pooled <code>E3 − E2</code> of <strong><code>−0.37 pp</code> (95% CI <code>[−4.07, +3.33]</code>)</strong>. Pre-registering 3 seeds prevented an overclaimed single-seed result.</li>
          </ul>
        </div>
      </div>

      <div class="card">
        <h3>Figure 2 — The Single-DB Reliability Gap (<code>R1</code> vs <code>R2</code>) &amp; OOD Shift Axes</h3>
        <div class="chart-frame">{_fig("final_fig2_single_vs_suite.png", "Figure 2 single vs suite")}</div>
        <div class="explainer">
          <h4>How to Read Figure 2</h4>
          <ul>
            <li><strong>Left (Orange vs. Green gap):</strong> Across every trained <code>1.5B</code> arm, single-DB <code>R1</code> (<code>~47%–58%</code>) overstates multi-DB <code>R2</code> (<code>~28%–31%</code>) by ~25 percentage points — <strong>40%–48% of base passes fail perturbed snapshots</strong>.</li>
            <li><strong>Right (Held-out schema vs. unseen templates):</strong> <code>E1</code> transfers strongly to the completely unseen <code>transit</code> schema (<code>44.4%</code> R2), whereas unseen compositional SQL templates remain hard (<code>15.6%</code> R2, <code>64%–72%</code> FP).</li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 5. DIAGNOSTICS & FRONTIER SCALING -->
    <section class="section" id="scaling">
      <div class="section-head">
        <div>
          <span class="eyebrow">5 · Diagnostics &amp; Model Scaling</span>
          <h2>Why RL Didn't Transfer — and Does Model Scale Solve It?</h2>
        </div>
      </div>

      <!-- Fig 6 (Front and center!) -->
      <div class="card card-accent" style="margin-bottom:1.1rem;">
        <h3>Figure 6 — Scaling Reference: 1.5B Local → 7B Local → Gemini 2.5 Flash → Gemini 4 Argon</h3>
        <div class="chart-frame">{_fig("final_fig6_scaling_reference.png", "Figure 6 scaling reference")}</div>
        <div class="explainer">
          <h4>Does Model Size Solve the Failure Modes?</h4>
          <ul>
            <li><strong>Left — BIRD Mini-Dev 2026 Test A (N=150):</strong> Accuracy climbs <code>1.3% → 2.0% → 4.7% (7B) → 23.3% (Gemini 2.5 Flash) → 77.3% (Gemini 4 Argon)</code>. <code>Gemini 4 Argon</code> solving <code>75.4%</code> of <code>challenging</code> queries (<code>99.3%</code> executable) proves our BIRD 2026 harness is completely clean and solvable — the <code>1.5B</code> cliff is pure model capacity.</li>
            <li><strong>Right — Controlled Test B (<code>R1</code> vs <code>R2</code> &amp; FP badges):</strong> 5.6 minutes of <code>1.5B</code> SFT (<code>E1: 30.0%</code>) <strong>matched/beat frozen <code>Qwen2.5-Coder-7B</code> (<code>28.3%</code>)</strong>. Mid-tier <code>Gemini 2.5 Flash</code> jumped to <code>53.9%</code> <code>R2</code> yet <strong>still suffered a <code>28.1%</code> (<code>38/135</code>) accidental-match rate</strong> (<code>42.9%</code> FP on unseen templates).</li>
            <li><strong>Next-gen frontier (<code>Gemini 4 Argon</code>):</strong> Finally closed both cliffs — reaching <strong><code>91.7%</code> Test B <code>R2</code></strong> (<code>100%</code> on <code>join_grain_sum</code>, <code>weighted_rate</code>, <code>cte_above_family_avg</code>, and <code>having_ratio_threshold</code>) and cutting FP to <strong><code>5.2%</code> (<code>9/174</code>)</strong>. Auditing those 9 FPs uncovered <code>6/9</code> gold-SQL <code>COALESCE</code> edge cases (where <code>Gemini 4 Argon</code> was actually safer on empty snapshots!) plus <code>3/9</code> genuine omitted filter/casing bugs caught only by <code>R2</code>.</li>
          </ul>
        </div>
      </div>

      <!-- Fig 3 & Fig 5 side by side -->
      <div class="grid-2" style="margin-bottom:1rem;">
        <div class="card">
          <h3>Figure 3 — GRPO Online Learning vs. OOD Test B</h3>
          <div class="chart-frame">{_fig("final_fig3_grpo_e2_vs_e3.png", "Figure 3 GRPO progression")}</div>
          <div class="explainer">
            <h4>Optimization ≠ Generalization</h4>
            <ul>
              <li><code>E3</code> surged <strong>+35.0 pp</strong> online (<code>0.217 → 0.567</code> across 120 hard prompts) with ~50% active mixed groups — yet horizontal Test B lines stay near <code>~30%</code>.</li>
              <li><strong>RQ4 cost:</strong> Checking <code>2.03×</code> fixtures (<code>957</code> vs <code>472</code>) added only <code>+0.10 s</code> verifier CPU and <code>+15 s</code> (<code>+2.3%</code>) GPU wall time via fail-fast + gold caching.</li>
            </ul>
          </div>
        </div>
        <div class="card">
          <h3>Figure 5 — Cost–Quality &amp; Reliability Frontier</h3>
          <div class="chart-frame">{_fig("final_fig5_cost_quality.png", "Figure 5 cost quality")}</div>
          <div class="explainer">
            <h4>Return on Local Compute</h4>
            <ul>
              <li><code>E1</code> (<code>0.094</code> GPU-h) captures the entire <code>1.5B</code> reliability gain; <code>3×</code> more GPU-h in 120-step unconstrained GRPO (<code>~0.28</code> h) did not expand the Pareto frontier on Test B.</li>
              <li>Controlled RL preserved BIRD Test A (<code>2.2%</code> vs <code>2.0%</code>) with zero catastrophic forgetting.</li>
            </ul>
          </div>
        </div>
      </div>

      <!-- Fig 4 Heatmap -->
      <div class="card">
        <h3>Figure 4 — Test B Suite Accuracy (<code>R2</code>) Heatmap by Template Family</h3>
        <div class="chart-frame">{_fig("final_fig4_template_schema_heatmap.png", "Figure 4 template heatmap")}</div>
        <div class="explainer">
          <h4>Why 120-Step RL Stalled on Test B</h4>
          <ul>
            <li>On <code>transit</code>, <code>E1</code> already mastered 4/8 templates at <code>100%</code> and <code>top_k_ordered</code> jumped <code>75% → 100%</code> across <code>E1b/E2/E3</code>, while <code>join_grain_sum</code>, <code>weighted_rate</code>, and <code>temporal_group_by</code> stayed at <code>0%–12%</code> at 1.5B.</li>
            <li>Without KL regularization (<code>β=0</code>), individual RL seeds drifted on already-mastered skills (e.g., <code>E2</code> s42 dropped <code>100% → 11%</code> on <code>null_handling</code>; <code>E3</code> s43 dropped on <code>transit</code>).</li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 6. TAKEAWAYS & COLLAPSIBLE APPENDIX -->
    <section class="section" id="takeaways">
      <div class="section-head">
        <div>
          <span class="eyebrow">6 · Synthesis &amp; Technical Appendix</span>
          <h2>Key Takeaways, Limitations &amp; Full Training Diagnostics</h2>
        </div>
      </div>

      <div class="grid-2" style="margin-bottom:1.25rem;">
        <div class="card">
          <h3>Five Evidence-Backed Conclusions</h3>
          <ol style="margin:0.4rem 0 0; padding-left:1.2rem; font-size:0.87rem; color:#334155;">
            <li style="margin:0.35rem 0;"><strong>Single-DB evaluation hides real bugs at every non-frontier scale:</strong> <code>51.3%</code> in mutation audit, <code>44%–48%</code> FP at <code>1.5B</code>, <code>35.4%</code> at <code>7B</code>, and <code>28.1%</code> even on <code>Gemini 2.5 Flash</code>.</li>
            <li style="margin:0.35rem 0;"><strong>Small domain SFT punches far above its weight:</strong> 5.6 min of LoRA SFT (<code>E1</code>, <code>1.5B</code>) delivered <code>+29.4 pp</code> Test B <code>R2</code> and beat frozen <code>7B</code> (<code>30.0%</code> vs <code>28.3%</code>).</li>
            <li style="margin:0.35rem 0;"><strong>Short-horizon unconstrained GRPO (<code>120</code> steps, <code>β=0</code>) was a 3-seed null OOD:</strong> Online reward surged <code>+35 pp</code>, but OOD <code>E3 − E2 = −0.37 pp</code> with high cross-seed variance (<code>±8.4 pp</code>).</li>
            <li style="margin:0.35rem 0;"><strong>Multi-instance verification is practically free:</strong> <code>2.03×</code> DB checks cost only <code>+2.3%</code> wall time and <code>+0.10 s</code> verifier CPU.</li>
            <li style="margin:0.35rem 0;"><strong>Next-gen frontier scale (<code>Gemini 4 Argon</code>) largely closes both gaps</strong> (<code>77.3%</code> BIRD / <code>91.7%</code> Test B <code>R2</code> / <code>5.2%</code> FP) — while <code>R2</code> still catches subtle omitted predicates and even audits benchmark gold SQL.</li>
          </ol>
        </div>
        <div class="card">
          <h3>Limitations &amp; Highest-Leverage Next Steps</h3>
          <ul style="margin:0.4rem 0 0; padding-left:1.15rem; font-size:0.87rem; color:#334155;">
            <li style="margin:0.35rem 0;"><strong>Re-enable mild KL anchoring (<code>β ∈ [0.01, 0.04]</code>):</strong> Prevents single-seed drift on mastered <code>E1</code> templates with zero extra base-model VRAM via PEFT adapter toggling.</li>
            <li style="margin:0.35rem 0;"><strong>Scale RL prompt diversity &amp; base capacity:</strong> <code>120</code> unique prompts at <code>1.5B</code> sufficed for in-distribution gains but not zero-shot unseen-template composition; scaling to <code>1,000+</code> prompts or <code>7B</code> QLoRA is the natural follow-on.</li>
            <li style="margin:0.35rem 0;"><strong>Benchmark audit note:</strong> <code>Gemini 4 Argon</code> exposed a gold-SQL missing-<code>COALESCE</code> edge case on <code>null_handling</code> (6/9 FPs); we documented it transparently rather than mutating locked Test B.</li>
            <li style="margin:0.35rem 0;"><strong>Full documentation:</strong> <a href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/RESEARCH_REPORT.md">RESEARCH_REPORT.md</a> · <a href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/MODEL_CARD.md">MODEL_CARD.md</a> · <a href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/DATA_CARD.md">DATA_CARD.md</a> · <a href="data/status.json">status.json</a></li>
          </ul>
        </div>
      </div>

      <!-- COLLAPSIBLE ENGINEERING APPENDIX (keeps main page uncluttered while preserving all provenance) -->
      <h3 style="margin:1.25rem 0 0.65rem;">Engineering &amp; Training Diagnostics Appendix (Expandable)</h3>

      <details class="appendix">
        <summary>Appendix A — E1 &amp; E1b SFT Curves + Day 5 Validation &amp; Sparse-Reward Gate</summary>
        <div class="grid-2" style="margin-bottom:0.85rem;">
          <div>
            <p class="muted" style="font-size:0.83rem; margin-top:0;"><strong>E1 (1-epoch SFT, 1,560 ex, 5m 38s):</strong> Loss <code>0.2644 → 0.1195</code>, 96.0% token acc, <code>6.39 GiB</code> reserved VRAM, bit-exact reload.</p>
            <div class="chart-frame">{_fig("E1_sft_curves.png", "E1 SFT curves")}</div>
          </div>
          <div>
            <p class="muted" style="font-size:0.83rem; margin-top:0;"><strong>Day 5 Validation &amp; Gate:</strong> BIRD val <code>30.5% → 41.5%</code>; Controlled val <code>R2</code> <code>1.0% → 69.8%</code>; Mixed groups <code>31.3% R1 / 30.2% R2</code> (3× above 10% gate).</p>
            <div class="chart-frame">{_fig("day5_e0_vs_e1_val.png", "Day 5 validation")}</div>
          </div>
        </div>
        <p class="muted" style="font-size:0.83rem;"><strong>E1b Continued SFT Control (15 steps, 26.9s):</strong> Loss <code>0.2052 → 0.0752</code> on exact locked 120 hard RL prompts + gold SQL.</p>
        <div class="chart-frame">{_fig("E1b_sft_curves.png", "E1b SFT curves")}</div>
      </details>

      <details class="appendix">
        <summary>Appendix B — Day 6 Hard-Curriculum Pilots &amp; Direct R1-vs-R2 Divergence Traces</summary>
        <p class="muted" style="font-size:0.84rem; margin-top:0;">
          Initial 8-step pilots on <code>controlled_rl_120.jsonl</code> (<code>T=0.8</code>) saturated <code>7/8</code> groups at <code>[1,1,1,1]</code>. Upgrading to the 6-template synthetic hard curriculum (<code>controlled_rl_hard_120.jsonl</code>, <code>T=1.0</code>) lifted mixed groups to <code>40%</code> and produced direct <code>R1</code>-vs-<code>R2</code> divergence on 3 of the first 10 steps:
        </p>
        <div class="grid-2" style="margin-bottom:0.85rem;">
          <div class="chart-frame">{_fig("pilot_hard_R1_grpo_curves.png", "pilot_hard_R1 curves")}</div>
          <div class="chart-frame">{_fig("pilot_hard_R2_grpo_curves.png", "pilot_hard_R2 curves")}</div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th class="num">Step</th><th>Task &amp; Template</th><th>R1 Rewards</th><th>R2 Rewards</th><th>Divergence Effect</th></tr></thead>
            <tbody>{"".join(div_rows_html)}</tbody>
          </table>
        </div>
      </details>

      <details class="appendix">
        <summary>Appendix C — Full 120-Step E2 &amp; E3 Smoothed GRPO Diagnostic Curves (Seed 42)</summary>
        <p class="muted" style="font-size:0.84rem; margin-top:0;">
          20-step rolling averages over all 120 unique hard RL prompts (<code>480</code> rollouts/arm, <code>4.01 GiB</code> peak reserved VRAM, <code>0</code> timeouts). Note that DAPO policy loss naturally oscillates around <code>0.0</code>; judge optimization by the left rolling reward &amp; mixed-group curves.
        </p>
        <div class="grid-2">
          <div>
            <p class="muted" style="font-size:0.82rem; margin:0 0 0.35rem;"><strong>E2 (R1 single-DB, 10m 47s):</strong> Q1→Q4 reward <code>0.467 → 0.625</code>, 50.0% mixed.</p>
            <div class="chart-frame">{_fig("E2_grpo_curves.png", "E2 GRPO curves")}</div>
          </div>
          <div>
            <p class="muted" style="font-size:0.82rem; margin:0 0 0.35rem;"><strong>E3 (R2 suite, 11m 02s):</strong> Q1→Q4 reward <code>0.217 → 0.567 (+35 pp)</code>, 49.2% mixed.</p>
            <div class="chart-frame">{_fig("E3_grpo_curves.png", "E3 GRPO curves")}</div>
          </div>
        </div>
      </details>

      <details class="appendix">
        <summary>Appendix D — 10-Day Sprint Execution Log &amp; Compute Provenance ({gpu_hours_used:.2f} / {gpu_budget_nominal:.1f} GPU-h)</summary>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Day</th><th>Milestone</th><th>Delivered</th><th>Status</th></tr></thead>
            <tbody>{sprint_rows}</tbody>
          </table>
        </div>
      </details>
    </section>
  </main>

  <footer>
    <div class="wrap foot-grid">
      <div>
        <strong>Verified SQL Post-Training</strong> · <code>Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397</code> · <code>torch 2.7.0+cu128</code> · <code>trl 0.26.1</code> · Commit <code>{_esc(git_sha)}</code>
      </div>
      <div>
        <a href="https://github.com/bshreyas13/verified-sql-posttraining">GitHub</a> ·
        <a href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/reports/RESEARCH_REPORT.md">Report</a> ·
        <a href="https://github.com/bshreyas13/verified-sql-posttraining/blob/main/docs/PROGRESS.md">PROGRESS.md</a> ·
        <a href="data/status.json">status.json</a> ·
        Updated {_esc(built_at)}
      </div>
    </div>
  </footer>
</body>
</html>
"""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    out_html = DOCS_DIR / "index.html"
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"[site] Built {out_html} ({len(html_doc):,} bytes), copied {len(copied_plots)} plot(s), wrote docs/data/status.json")
    print("SITE_BUILD_OK")


if __name__ == "__main__":
    build_site()
