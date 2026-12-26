"""Deterministic evaluation runner for BIRD and controlled SQL benchmarks (E0/E1/E1b/E2/E3).

Supports:
  - Frozen base (`E0`) or PEFT LoRA adapter (`--adapter <path>`)
  - Greedy evaluation (`do_sample=False`, `max_new_tokens=256`)
  - Validation-only oracle best-of-K sampling + group reward variance diagnostic (`--oracle-k 4`)
  - Locked test split protection (refuses Test A / Test B unless `--allow-locked-test` is passed)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from verified_sql.config import load_model_config
from verified_sql.data.prepare_bird import index_sqlite_databases
from verified_sql.prompts import render_prompt
from verified_sql.verifier.evaluator import EvalResult, FixtureSpec, GoldCache, evaluate_sql
from verified_sql.verifier.executor import SandboxedExecutor

LOCKED_SPLIT_MARKERS = ("test_a", "test_b", "minidev")


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _query_nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode()
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    *,
    adapter_path: str | Path | None = None,
    local_files_only: bool = True,
    load_in_4bit: bool = False,
):
    model_id = model_cfg["model_id"]
    revision = model_cfg["revision"]
    device = model_cfg["device"]
    trust_remote_code = bool(model_cfg["trust_remote_code"])

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if str(model_cfg["dtype"]).lower() == "bfloat16" else torch.float16
    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
        "attn_implementation": model_cfg["attn_implementation"],
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if adapter_path is not None:
        adapter_dir = Path(adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"LoRA adapter path not found: {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)

    if not load_in_4bit:
        model = model.to(device)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_completions(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.8,
    top_p: float = 0.95,
    num_return_sequences: int = 1,
) -> tuple[list[str], int]:
    """Generate SQL completions for a batch of rendered prompts; returns (texts, total_new_tokens)."""
    device = next(model.parameters()).device
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(device)
    input_len = enc["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": num_return_sequences,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        # Clear sampling defaults on generation_config to avoid spurious warnings on greedy decode.
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    out_ids = model.generate(**enc, **gen_kwargs)
    new_ids = out_ids[:, input_len:]
    texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)

    # Count non-pad generated tokens accurately
    pad_id = tokenizer.pad_token_id
    new_tokens = int((new_ids != pad_id).sum().item()) if pad_id is not None else int(new_ids.numel())
    return [t.strip() for t in texts], new_tokens


def _resolve_task_fixtures(
    task: dict[str, Any],
    bird_db_index: dict[str, Path],
) -> list[FixtureSpec]:
    if "fixture_paths" in task and "fixture_ids" in task:
        return [
            FixtureSpec(fixture_id=fid, db_path=Path(fp))
            for fid, fp in zip(task["fixture_ids"], task["fixture_paths"])
        ]
    db_id = task["db_id"]
    if db_id not in bird_db_index:
        raise FileNotFoundError(f"BIRD SQLite database not found for db_id={db_id!r}")
    return [FixtureSpec(fixture_id=db_id, db_path=bird_db_index[db_id])]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check_locked_guard(dataset_path: Path, allow_locked_test: bool) -> None:
    lower = dataset_path.name.lower()
    if any(m in lower for m in LOCKED_SPLIT_MARKERS) and not allow_locked_test:
        raise PermissionError(
            f"Refusing to evaluate locked test file '{dataset_path}' without --allow-locked-test."
        )


def evaluate_dataset(
    *,
    dataset_path: Path,
    model,
    tokenizer,
    bird_db_index: dict[str, Path],
    batch_size: int = 1,
    max_new_tokens: int = 256,
    limit: int | None = None,
    oracle_k: int = 1,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 42,
    timeout_sec: float = 2.0,
    max_rows: int = 100_000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = _load_jsonl(dataset_path)
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"No tasks found in {dataset_path}")

    is_multi_fixture = "fixture_paths" in tasks[0] and len(tasks[0]["fixture_paths"]) > 1
    do_sample = oracle_k > 1
    if do_sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    total_gen_sec = 0.0
    total_ver_sec = 0.0
    total_new_tokens = 0
    total_fixtures_checked = 0

    records: list[dict[str, Any]] = []
    executor = SandboxedExecutor()
    gold_cache = GoldCache()

    try:
        step = 1 if do_sample else max(1, batch_size)
        for i in range(0, len(tasks), step):
            batch = tasks[i : i + step]
            prompts = [
                render_prompt(tokenizer, t["question"], t["schema_text"], t.get("evidence", ""))
                for t in batch
            ]

            t_g0 = time.perf_counter()
            if do_sample:
                # Sample oracle_k completions for one prompt
                completions, n_toks = generate_completions(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=oracle_k,
                )
            else:
                completions, n_toks = generate_completions(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_return_sequences=1,
                )
            total_gen_sec += time.perf_counter() - t_g0
            total_new_tokens += n_toks

            for b_idx, task in enumerate(batch):
                fixtures = _resolve_task_fixtures(task, bird_db_index)
                task_comps = completions[b_idx * oracle_k : (b_idx + 1) * oracle_k]

                comp_evals: list[dict[str, Any]] = []
                for comp_text in task_comps:
                    try:
                        res: EvalResult = evaluate_sql(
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
                        comp_evals.append(
                            {
                                "raw_completion": comp_text,
                                "extracted_sql": None,
                                "parse_valid": False,
                                "exec_valid": False,
                                "r1_pass": False,
                                "r2_pass": False,
                                "reason_code": "gold_verifier_error",
                                "detail": str(exc),
                                "fixtures_checked": 0,
                                "per_fixture_matched": [],
                                "verifier_sec": 0.0,
                            }
                        )
                        continue
                    total_ver_sec += res.elapsed_sec
                    total_fixtures_checked += res.fixtures_checked
                    r1_pass = bool(res.per_fixture and res.per_fixture[0].matched)
                    r2_pass = res.reward == 1.0
                    comp_evals.append(
                        {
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
                    )

                r1_sum = sum(1 for c in comp_evals if c["r1_pass"])
                r2_sum = sum(1 for c in comp_evals if c["r2_pass"])
                rec = {
                    "task_id": task["task_id"],
                    "split": task.get("split", "unknown"),
                    "schema_family": task.get("schema_family", task.get("db_id", "unknown")),
                    "template_family": task.get("template_family", task.get("difficulty", "unknown")),
                    "generalization_axis": task.get("generalization_axis", "bird"),
                    "oracle_k": oracle_k,
                    "any_r1_pass": r1_sum > 0,
                    "any_r2_pass": r2_sum > 0,
                    "r1_pass_count": r1_sum,
                    "r2_pass_count": r2_sum,
                    "completions": comp_evals,
                }
                records.append(rec)

            if (i // step + 1) % 20 == 0 or (i + step) >= len(tasks):
                done = min(i + step, len(tasks))
                r1_so_far = sum(1 for r in records if r["any_r1_pass"]) / len(records)
                r2_so_far = sum(1 for r in records if r["any_r2_pass"]) / len(records)
                print(
                    f"[eval] {dataset_path.name}: {done}/{len(tasks)} "
                    f"| R1={'best@' + str(oracle_k) if do_sample else 'greedy'}={100*r1_so_far:.1f}% "
                    f"| R2={100*r2_so_far:.1f}%"
                )
    finally:
        executor.close()

    elapsed = time.perf_counter() - t_start
    n = len(records)
    all_comps = [c for r in records for c in r["completions"]]
    n_comps = len(all_comps)

    single_pass = sum(1 for r in records if r["any_r1_pass"])
    suite_pass = sum(1 for r in records if r["any_r2_pass"])
    comp_r1_pass = sum(1 for c in all_comps if c["r1_pass"])
    comp_r1_fp = sum(1 for c in all_comps if c["r1_pass"] and not c["r2_pass"])
    task_r1_fp = sum(1 for r in records if r["any_r1_pass"] and not r["any_r2_pass"])

    parse_valid = sum(1 for c in all_comps if c["parse_valid"])
    exec_valid = sum(1 for c in all_comps if c["exec_valid"])
    reason_counts = dict(sorted(Counter(c["reason_code"] for c in all_comps).items()))

    # Per-schema and per-template breakdowns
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

    summary: dict[str, Any] = {
        "dataset": str(dataset_path),
        "num_tasks": n,
        "oracle_k": oracle_k,
        "is_multi_fixture": is_multi_fixture,
        "metrics": {
            "single_exec_acc": single_pass / n,
            "single_exec_count": single_pass,
            "suite_exec_acc": suite_pass / n,
            "suite_exec_count": suite_pass,
            "accidental_match_task_count": task_r1_fp,
            "accidental_match_task_denom": single_pass,
            "accidental_match_task_rate": (task_r1_fp / single_pass) if single_pass else None,
            "completion_parse_valid_rate": parse_valid / n_comps,
            "completion_exec_valid_rate": exec_valid / n_comps,
            "completion_r1_pass_count": comp_r1_pass,
            "completion_r1_fp_exposed_by_r2": comp_r1_fp,
            "completion_r1_fp_rate": (comp_r1_fp / comp_r1_pass) if comp_r1_pass else None,
        },
        "reason_counts": reason_counts,
        "by_schema_family": _group_stats("schema_family"),
        "by_template_family": _group_stats("template_family"),
        "by_generalization_axis": _group_stats("generalization_axis"),
        "compute": {
            "elapsed_sec": round(elapsed, 2),
            "generation_sec": round(total_gen_sec, 2),
            "verifier_sec": round(total_ver_sec, 2),
            "total_new_tokens": total_new_tokens,
            "gen_tokens_per_sec": round(total_new_tokens / max(total_gen_sec, 1e-6), 2),
            "total_fixtures_checked": total_fixtures_checked,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0,
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0,
            "nvidia_smi_used_mib": _query_nvidia_smi_used_mib(),
        },
    }

    if oracle_k > 1:
        r1_all_pass = sum(1 for r in records if r["r1_pass_count"] == oracle_k)
        r1_all_fail = sum(1 for r in records if r["r1_pass_count"] == 0)
        r1_mixed = n - r1_all_pass - r1_all_fail

        r2_all_pass = sum(1 for r in records if r["r2_pass_count"] == oracle_k)
        r2_all_fail = sum(1 for r in records if r["r2_pass_count"] == 0)
        r2_mixed = n - r2_all_pass - r2_all_fail

        summary["group_variance_diagnostic"] = {
            "r1": {
                "all_pass": r1_all_pass,
                "all_fail": r1_all_fail,
                "mixed": r1_mixed,
                "mixed_fraction": r1_mixed / n,
            },
            "r2": {
                "all_pass": r2_all_pass,
                "all_fail": r2_all_fail,
                "mixed": r2_mixed,
                "mixed_fraction": r2_mixed / n,
            },
        }

    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SQL generation models on BIRD or controlled datasets.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--model-id", default=None, help="Optional HF model ID override (e.g. Qwen/Qwen2.5-Coder-7B-Instruct).")
    parser.add_argument("--model-revision", default=None, help="Optional HF model revision override.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 via bitsandbytes.")
    parser.add_argument("--allow-download", action="store_true", help="Allow HF Hub download if model is not cached locally.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--run-name", required=True, help="Label such as E0_val or E1_val.")
    parser.add_argument("--datasets", nargs="+", required=True, help="JSONL dataset paths to evaluate.")
    parser.add_argument("--bird-db-root", default="data/raw/bird", help="Root dir containing extracted BIRD SQLite DBs.")
    parser.add_argument("--output-dir", default="artifacts/eval")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--oracle-k", type=int, default=1, help="Set >1 (e.g. 4) for best-of-K oracle diagnostic.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--allow-locked-test", action="store_true")
    args = parser.parse_args()

    dataset_paths = [Path(p) for p in args.datasets]
    for dp in dataset_paths:
        _check_locked_guard(dp, allow_locked_test=args.allow_locked_test)

    model_cfg = load_model_config(args.model_config)
    if args.model_id:
        model_cfg["model_id"] = args.model_id
    if args.model_revision:
        model_cfg["revision"] = args.model_revision
    bird_db_root = Path(args.bird_db_root)
    bird_db_index = index_sqlite_databases(bird_db_root) if bird_db_root.exists() else {}

    print(
        f"[eval] Loading {model_cfg['model_id']}@{model_cfg['revision']} "
        f"(adapter={args.adapter or 'none'}, 4bit={args.load_in_4bit})..."
    )
    model, tokenizer = load_model_and_tokenizer(
        model_cfg,
        adapter_path=args.adapter,
        local_files_only=not args.allow_download,
        load_in_4bit=args.load_in_4bit,
    )

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    run_summary: dict[str, Any] = {
        "run_name": args.run_name,
        "git_commit": _git_commit(),
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "adapter": str(args.adapter) if args.adapter else None,
        "oracle_k": args.oracle_k,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "datasets": {},
    }

    for dp in dataset_paths:
        ds_summary, ds_records = evaluate_dataset(
            dataset_path=dp,
            model=model,
            tokenizer=tokenizer,
            bird_db_index=bird_db_index,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
            oracle_k=args.oracle_k,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            timeout_sec=args.timeout_sec,
            max_rows=args.max_rows,
        )
        run_summary["datasets"][dp.stem] = ds_summary
        pred_path = run_dir / f"{dp.stem}_predictions.jsonl"
        with pred_path.open("w", encoding="utf-8") as f:
            for rec in ds_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[eval] Wrote {summary_path}")
    print(json.dumps(run_summary, indent=2))
    print("EVAL_DONE")


if __name__ == "__main__":
    main()
