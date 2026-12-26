"""Zero-shot Vertex AI Gemini reference evaluator using the exact same prompt & read-only verifier.

Security hygiene:
  - Reads `VERTEX_ACCESS_TOKEN` and `VERTEX_PROJECT_ID` from environment variables only.
  - Never persists project IDs, access tokens, or credential paths into output JSON artifacts.

Outputs the exact same `summary.json` and `*_predictions.jsonl` schema as `evaluate.py`
so frontier scaling references integrate cleanly with Test A and Test B analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from verified_sql.data.prepare_bird import index_sqlite_databases
from verified_sql.evaluation.evaluate import _check_locked_guard, _resolve_task_fixtures
from verified_sql.prompts import SYSTEM_PROMPT, build_user_prompt
from verified_sql.verifier.evaluator import GoldCache, evaluate_sql
from verified_sql.verifier.executor import SandboxedExecutor


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _call_vertex_gemini(
    *,
    access_token: str,
    project_id: str,
    location: str,
    model_id: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    thinking_budget: int | None = None,
    max_retries: int = 5,
) -> tuple[str, int, int, float]:
    """Call Vertex AI generateContent and return (text, prompt_tokens, output_tokens, latency_sec)."""
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = f"https://{host}/v1/projects/{project_id}/locations/{location}/publishers/google/models/{model_id}:generateContent"

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                cands = data.get("candidates") or []
                text = ""
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    # Exclude thought parts if present; take final non-thought text parts
                    text_parts = [p.get("text", "") for p in parts if not p.get("thought") and "text" in p]
                    text = "\n".join(tp for tp in text_parts if tp).strip()
                usage = data.get("usageMetadata") or {}
                in_toks = int(usage.get("promptTokenCount", 0))
                out_toks = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
                return text, in_toks, out_toks, time.perf_counter() - t0
            last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2.0 * (2 ** attempt), 30.0))
                continue
            raise RuntimeError(last_err)
        except requests.RequestException as exc:
            last_err = str(exc)
            time.sleep(min(2.0 * (2 ** attempt), 30.0))
    raise RuntimeError(f"Vertex AI request failed after {max_retries} retries: {last_err}")


def evaluate_dataset_vertex(
    *,
    dataset_path: Path,
    bird_db_index: dict[str, Path],
    access_token: str,
    project_id: str,
    location: str,
    model_id: str,
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    thinking_budget: int | None = None,
    max_workers: int = 4,
    timeout_sec: float = 5.0,
    max_rows: int = 200_000,
    limit: int | None = None,
    rescore_pred_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        tasks = tasks[:limit]

    is_multi_fixture = any(len(t.get("fixture_paths", [])) > 1 for t in tasks)
    t_start = time.perf_counter()

    # Step 1: Parallel API generation (or load existing raw completions when rescoring)
    gen_results: dict[int, tuple[str, int, int, float]] = {}
    t_gen0 = time.perf_counter()
    if rescore_pred_path is not None and rescore_pred_path.is_file():
        existing = [json.loads(l) for l in rescore_pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        by_tid = {r["task_id"]: r["completions"][0]["raw_completion"] for r in existing}
        for idx, task in enumerate(tasks):
            gen_results[idx] = (by_tid[task["task_id"]], 0, 0, 0.0)
        print(f"[vertex:{model_id}] {dataset_path.name}: loaded {len(tasks)} saved raw completions for rescoring")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {}
            for idx, task in enumerate(tasks):
                uprompt = build_user_prompt(
                    question=task["question"],
                    schema_text=task["schema_text"],
                    evidence=task.get("evidence", ""),
                )
                fut = pool.submit(
                    _call_vertex_gemini,
                    access_token=access_token,
                    project_id=project_id,
                    location=location,
                    model_id=model_id,
                    user_prompt=uprompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    thinking_budget=thinking_budget,
                )
                future_map[fut] = idx

            completed = 0
            for fut in as_completed(future_map):
                idx = future_map[fut]
                gen_results[idx] = fut.result()
                completed += 1
                if completed % 30 == 0 or completed == len(tasks):
                    print(f"[vertex:{model_id}] {dataset_path.name}: generated {completed}/{len(tasks)}")
    total_gen_sec = time.perf_counter() - t_gen0

    # Step 2: Deterministic read-only SQLite verification (identical to evaluate.py)
    executor = SandboxedExecutor()
    gold_cache = GoldCache()
    records: list[dict[str, Any]] = []
    total_ver_sec = 0.0
    total_fixtures_checked = 0
    total_in_tokens = 0
    total_out_tokens = 0

    try:
        for idx, task in enumerate(tasks):
            comp_text, in_toks, out_toks, _lat = gen_results[idx]
            total_in_tokens += in_toks
            total_out_tokens += out_toks
            fixtures = _resolve_task_fixtures(task, bird_db_index)
            try:
                res = evaluate_sql(
                    comp_text,
                    task,
                    fixtures,
                    reward_mode="suite" if is_multi_fixture else "single",
                    fail_fast=False,
                    executor=executor,
                    gold_cache=gold_cache,
                    allow_fence=True,
                    timeout_sec=timeout_sec,
                    max_rows=max_rows,
                )
            except RuntimeError as exc:
                comp_eval = {
                    "raw_completion": comp_text,
                    "extracted_sql": None,
                    "parse_valid": False,
                    "exec_valid": False,
                    "r1_pass": False,
                    "r2_pass": False,
                    "reason_code": f"gold_verifier_error:{type(exc).__name__}",
                    "fixtures_checked": 0,
                    "per_fixture_matched": [],
                    "verifier_sec": 0.0,
                }
            else:
                total_ver_sec += res.elapsed_sec
                total_fixtures_checked += res.fixtures_checked
                r1_pass = bool(res.per_fixture and res.per_fixture[0].matched)
                r2_pass = res.reward == 1.0
                comp_eval = {
                    "raw_completion": comp_text,
                    "extracted_sql": res.extracted_sql,
                    "parse_valid": res.parse_valid,
                    "exec_valid": res.exec_valid,
                    "r1_pass": r1_pass,
                    "r2_pass": r2_pass,
                    "reason_code": res.reason_code,
                    "fixtures_checked": res.fixtures_checked,
                    "per_fixture_matched": [o.matched for o in res.per_fixture],
                    "verifier_sec": res.elapsed_sec,
                }

            records.append(
                {
                    "task_id": task["task_id"],
                    "split": task.get("split", "unknown"),
                    "schema_family": task.get("schema_family", task.get("db_id", "unknown")),
                    "template_family": task.get("template_family", task.get("difficulty", "unknown")),
                    "generalization_axis": task.get("generalization_axis", "bird"),
                    "oracle_k": 1,
                    "any_r1_pass": comp_eval["r1_pass"],
                    "any_r2_pass": comp_eval["r2_pass"],
                    "r1_pass_count": 1 if comp_eval["r1_pass"] else 0,
                    "r2_pass_count": 1 if comp_eval["r2_pass"] else 0,
                    "completions": [comp_eval],
                }
            )
    finally:
        executor.close()

    elapsed = time.perf_counter() - t_start
    n = len(records)
    all_comps = [r["completions"][0] for r in records]
    single_pass = sum(1 for r in records if r["any_r1_pass"])
    suite_pass = sum(1 for r in records if r["any_r2_pass"])
    task_r1_fp = sum(1 for r in records if r["any_r1_pass"] and not r["any_r2_pass"])
    parse_valid = sum(1 for c in all_comps if c["parse_valid"])
    exec_valid = sum(1 for c in all_comps if c["exec_valid"])
    reason_counts = dict(sorted(Counter(c["reason_code"] for c in all_comps).items()))

    def _group_stats(key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            buckets[str(r[key])].append(r)
        out = {}
        for k, grp in sorted(buckets.items()):
            s_ok = sum(1 for r in grp if r["any_r1_pass"])
            u_ok = sum(1 for r in grp if r["any_r2_pass"])
            fp = sum(1 for r in grp if r["any_r1_pass"] and not r["any_r2_pass"])
            out[k] = {
                "n": len(grp),
                "single_acc": s_ok / len(grp),
                "suite_acc": u_ok / len(grp),
                "accidental_match_count": fp,
                "accidental_match_denom": s_ok,
                "accidental_match_rate": (fp / s_ok) if s_ok else None,
            }
        return out

    summary = {
        "dataset": str(dataset_path),
        "num_tasks": n,
        "oracle_k": 1,
        "is_multi_fixture": is_multi_fixture,
        "metrics": {
            "single_exec_acc": single_pass / n,
            "single_exec_count": single_pass,
            "suite_exec_acc": suite_pass / n,
            "suite_exec_count": suite_pass,
            "accidental_match_task_count": task_r1_fp,
            "accidental_match_task_denom": single_pass,
            "accidental_match_task_rate": (task_r1_fp / single_pass) if single_pass else None,
            "completion_parse_valid_rate": parse_valid / n,
            "completion_exec_valid_rate": exec_valid / n,
            "completion_r1_pass_count": single_pass,
            "completion_r1_fp_exposed_by_r2": task_r1_fp,
            "completion_r1_fp_rate": (task_r1_fp / single_pass) if single_pass else None,
        },
        "reason_counts": reason_counts,
        "by_schema_family": _group_stats("schema_family"),
        "by_template_family": _group_stats("template_family"),
        "by_generalization_axis": _group_stats("generalization_axis"),
        "compute": {
            "elapsed_sec": round(elapsed, 2),
            "generation_sec": round(total_gen_sec, 2),
            "verifier_sec": round(total_ver_sec, 2),
            "total_input_tokens": total_in_tokens,
            "total_new_tokens": total_out_tokens,
            "total_fixtures_checked": total_fixtures_checked,
        },
    }
    print(
        f"[vertex:{model_id}] {dataset_path.name} DONE | "
        f"R1={100*single_pass/n:.1f}% ({single_pass}/{n}) | "
        f"R2={100*suite_pass/n:.1f}% ({suite_pass}/{n}) | "
        f"FP={task_r1_fp}/{single_pass}"
    )
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot Vertex AI Gemini reference evaluation.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-id", default="gemini-2.5-flash")
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--bird-db-root", default="data/raw/bird")
    parser.add_argument("--output-dir", default="artifacts/eval")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=200_000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rescore-existing", action="store_true", help="Re-verify already saved raw completions without calling API.")
    parser.add_argument("--allow-locked-test", action="store_true")
    args = parser.parse_args()

    access_token = os.environ.get("VERTEX_ACCESS_TOKEN", "").strip()
    project_id = os.environ.get("VERTEX_PROJECT_ID", "").strip()
    if not args.rescore_existing and (not access_token or not project_id):
        raise RuntimeError("VERTEX_ACCESS_TOKEN and VERTEX_PROJECT_ID environment variables are required.")

    dataset_paths = [Path(p) for p in args.datasets]
    for dp in dataset_paths:
        _check_locked_guard(dp, allow_locked_test=args.allow_locked_test)

    bird_db_root = Path(args.bird_db_root)
    bird_db_index = index_sqlite_databases(bird_db_root) if bird_db_root.exists() else {}

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    run_summary: dict[str, Any] = {
        "run_name": args.run_name,
        "git_commit": _git_commit(),
        "provider": "vertex_ai",
        "model_id": args.model_id,
        "location": args.location,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
        "thinking_budget": args.thinking_budget,
        "datasets": {},
    }

    for dp in dataset_paths:
        pred_path = run_dir / f"{dp.stem}_predictions.jsonl"
        ds_summary, ds_records = evaluate_dataset_vertex(
            dataset_path=dp,
            bird_db_index=bird_db_index,
            access_token=access_token,
            project_id=project_id,
            location=args.location,
            model_id=args.model_id,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            thinking_budget=args.thinking_budget,
            max_workers=args.max_workers,
            timeout_sec=args.timeout_sec,
            max_rows=args.max_rows,
            limit=args.limit,
            rescore_pred_path=pred_path if args.rescore_existing else None,
        )
        run_summary["datasets"][dp.stem] = ds_summary
        with pred_path.open("w", encoding="utf-8") as f:
            for rec in ds_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[vertex] Wrote {summary_path}")
    print("VERTEX_EVAL_DONE")


if __name__ == "__main__":
    main()
