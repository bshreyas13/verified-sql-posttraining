"""GRPO RLVR training entrypoint for paired R1 (E2) vs R2 (E3) experiments and Day 6 pilots.

Design guarantees (Section 7.1–7.3):
  - Starts from an independent fresh copy of the selected E1 LoRA adapter (`is_trainable=True`)
  - Uses `shuffle_dataset=False` on the frozen `controlled_rl_120.jsonl` prompt sequence so E2 and E3
    receive identical prompts in identical order
  - Asserts group integrity on every rollout batch (`len(set(task_id)) == 1`, `len == G`)
  - Uses DAPO token-normalized loss, `G=4`, `beta=0.0` (no separate reference model in VRAM),
    `disable_dropout=True`, `bf16=True`, `gradient_checkpointing=True`, `use_vllm=False`
  - Logs per-step wall time (median/p95 excluding warmup), group reward variance, verifier CPU sec,
    peak allocated/reserved/device VRAM, bit-exact reload check, and 3-panel GRPO diagnostics PNG
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOTrainer

from verified_sql.config import build_trl_grpo_config, load_grpo_config, load_model_config
from verified_sql.prompts import render_prompt
from verified_sql.rewards import RewardBatchStats, make_grpo_reward_fn
from verified_sql.verifier.evaluator import FixtureSpec, GoldCache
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _query_nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode()
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_grpo_dataset(
    dataset_path: Path,
    tokenizer,
    *,
    prompt_cap: int = 1024,
) -> tuple[Dataset, list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[FixtureSpec]]]:
    """Load frozen RL prompt sequence in exact file order and build verifier lookup maps."""
    records = _load_jsonl(dataset_path)
    if not records:
        raise ValueError(f"Empty RL dataset: {dataset_path}")

    task_map: dict[str, dict[str, Any]] = {}
    fixture_map: dict[str, list[FixtureSpec]] = {}
    ds_rows: list[dict[str, Any]] = []

    for r in records:
        tid = str(r["task_id"])
        ptoks = int(r.get("prompt_tokens", 0))
        if ptoks > prompt_cap:
            raise ValueError(f"RL task {tid} has prompt_tokens={ptoks} > prompt_cap={prompt_cap}")
        rendered = render_prompt(tokenizer, r["question"], r["schema_text"], r.get("evidence", ""))
        task_map[tid] = r
        fixture_map[tid] = [
            FixtureSpec(fixture_id=fid, db_path=Path(fp).resolve())
            for fid, fp in zip(r["fixture_ids"], r["fixture_paths"])
        ]
        ds_rows.append(
            {
                "prompt": rendered,
                "task_id": tid,
                "schema_family": r.get("schema_family", "unknown"),
                "template_family": r.get("template_family", "unknown"),
            }
        )

    hf_ds = Dataset.from_list(ds_rows)
    return hf_ds, records, task_map, fixture_map


def make_instrumented_grpo_reward_fn(
    *,
    task_map: dict[str, dict[str, Any]],
    fixture_map: dict[str, list[FixtureSpec]],
    reward_mode: str,
    fail_fast: bool,
    executor: SandboxedExecutor,
    gold_cache: GoldCache,
    expected_group_size: int,
    timeout_sec: float = 2.0,
    group_log: list[dict[str, Any]],
    stats_history: list[RewardBatchStats],
):
    """Wrap make_grpo_reward_fn with strict prompt-grouping assertions and per-group audit logs."""
    base_fn = make_grpo_reward_fn(
        task_lookup=lambda tid: task_map[tid],
        fixture_lookup=lambda tid: fixture_map[tid],
        reward_mode=reward_mode,
        fail_fast=fail_fast,
        executor=executor,
        gold_cache=gold_cache,
        allow_fence=True,
        timeout_sec=timeout_sec,
        stats_history=stats_history,
    )

    def _wrapped(completions: list[Any], task_id: list[str], **kwargs: Any) -> list[float]:
        if len(completions) != len(task_id):
            raise ValueError(f"completions ({len(completions)}) vs task_id ({len(task_id)}) mismatch")
        if len(completions) % expected_group_size != 0:
            raise AssertionError(
                f"Expected batch multiple of G={expected_group_size}, got {len(completions)}"
            )

        rewards = base_fn(completions=completions, task_id=task_id, **kwargs)
        batch_stat = stats_history[-1]

        # Verify each contiguous slice of size G belongs to ONE prompt (Section 7.1 grouping guarantee)
        for start in range(0, len(task_id), expected_group_size):
            slice_ids = task_id[start : start + expected_group_size]
            unique_ids = set(slice_ids)
            if len(unique_ids) != 1:
                raise AssertionError(
                    f"GRPO grouping violated! Expected {expected_group_size} rollouts for 1 prompt, "
                    f"got {len(unique_ids)} distinct prompts: {slice_ids}"
                )
            tid = slice_ids[0]
            g_rewards = rewards[start : start + expected_group_size]
            r_mean = sum(g_rewards) / len(g_rewards)
            r_std = statistics.pstdev(g_rewards) if len(g_rewards) > 1 else 0.0
            is_mixed = (min(g_rewards) < max(g_rewards))
            group_log.append(
                {
                    "group_idx": len(group_log) + 1,
                    "task_id": tid,
                    "schema_family": task_map[tid].get("schema_family", "unknown"),
                    "template_family": task_map[tid].get("template_family", "unknown"),
                    "rewards": g_rewards,
                    "reward_mean": r_mean,
                    "reward_std": r_std,
                    "is_mixed": is_mixed,
                    "parse_valid_rate": batch_stat.parse_valid_rate,
                    "exec_valid_rate": batch_stat.exec_valid_rate,
                    "timeout_count": batch_stat.timeout_count,
                    "fixtures_checked": batch_stat.total_fixtures_checked,
                    "verifier_sec": round(batch_stat.total_verifier_sec, 4),
                }
            )
        return rewards

    _wrapped.__name__ = f"verified_sql_grpo_{reward_mode}"
    return _wrapped


class StepTimerCallback(TrainerCallback):
    """Records exact wall-clock seconds per optimizer step for Section 7.3 budget recalibration."""

    def __init__(self) -> None:
        self._last_t: float | None = None
        self.step_durations_sec: list[float] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self._last_t = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        now = time.perf_counter()
        if self._last_t is not None:
            self.step_durations_sec.append(round(now - self._last_t, 3))
        self._last_t = now


def summarize_step_times(durations: list[float]) -> dict[str, Any]:
    """Compute median and p95 step times excluding step 1 warmup (Section 7.3)."""
    if not durations:
        return {"count": 0, "warmup_step_sec": None, "steady_count": 0, "median_sec": None, "p95_sec": None}
    warmup = durations[0]
    steady = durations[1:] if len(durations) > 1 else durations
    sorted_s = sorted(steady)
    p95_idx = min(len(sorted_s) - 1, max(0, int(math.ceil(0.95 * len(sorted_s))) - 1))
    return {
        "count": len(durations),
        "warmup_step_sec": warmup,
        "steady_count": len(steady),
        "median_sec": round(statistics.median(sorted_s), 3),
        "p95_sec": round(sorted_s[p95_idx], 3),
        "all_sec": durations,
    }


def compute_recalibrated_step_budget(
    median_step_r1: float,
    median_step_r2: float,
    *,
    per_arm_hours: float = 4.0,
    slack_factor: float = 1.25,
    max_cap: int = 120,
) -> int:
    """Section 7.3 budget formula: min(120, floor(3600 * H / (1.25 * max(med_R1, med_R2))))."""
    worst = max(float(median_step_r1), float(median_step_r2), 1e-6)
    return min(max_cap, int(math.floor((3600.0 * per_arm_hours) / (slack_factor * worst))))


def _rolling_mean(values: list[float], window: int) -> list[float]:
    """Causal rolling mean (expands up to `window` at the start)."""
    out: list[float] = []
    running = 0.0
    for idx, val in enumerate(values):
        running += val
        if idx >= window:
            running -= values[idx - window]
            out.append(running / window)
        else:
            out.append(running / (idx + 1))
    return out


def plot_grpo_curves(
    log_history: list[dict[str, Any]],
    group_log: list[dict[str, Any]],
    out_path: Path,
    run_name: str,
    reward_mode: str,
    rolling_window: int = 20,
) -> Path:
    """Plot Reward Mean & Trend, Completion Length, and Loss/Grad Norm vs Step."""
    step_logs = [e for e in log_history if "step" in e and ("reward" in e or "loss" in e)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_smoothing = len(group_log) > rolling_window

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{run_name} ({reward_mode}) — GRPO Training Diagnostics", fontsize=13, fontweight="bold")

    # Panel 1: Per-group reward mean & smoothed trend
    if group_log:
        g_idx = [g["group_idx"] for g in group_log]
        g_rmean = [float(g["reward_mean"]) for g in group_log]
        g_rstd = [float(g["reward_std"]) for g in group_log]
        if use_smoothing:
            roll_r = _rolling_mean(g_rmean, rolling_window)
            roll_mixed = _rolling_mean([1.0 if g.get("is_mixed", g["reward_std"] > 0) else 0.0 for g in group_log], rolling_window)
            axes[0].scatter(g_idx, g_rmean, s=14, alpha=0.22, color="#2563eb", zorder=1, label="Per-prompt reward")
            axes[0].plot(g_idx, roll_r, linewidth=2.6, color="#1d4ed8", zorder=3, label=f"{rolling_window}-step rolling reward")
            axes[0].plot(g_idx, roll_mixed, linewidth=1.8, linestyle="--", color="#d97706", zorder=2, label=f"{rolling_window}-step mixed-group rate")
            axes[0].set_title(f"Online Reward Trend ({rolling_window}-Step Rolling)")
        else:
            axes[0].plot(g_idx, g_rmean, marker="o", markersize=4, linewidth=1.6, color="#2563eb", label="Group Reward Mean")
            axes[0].plot(g_idx, g_rstd, marker="s", markersize=3.5, linewidth=1.3, linestyle="--", color="#d97706", label="Group Reward Std")
            axes[0].set_title("Group Reward Mean & Std")
        axes[0].set_ylim(-0.05, 1.1)
        axes[0].legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.0, loc="lower right")
    else:
        axes[0].set_title("Group Reward Mean & Std")
    axes[0].set_xlabel("Prompt Group (1 prompt = 4 rollouts)")
    axes[0].set_ylabel("Reward / Mixed Rate")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Mean completion length (tokens)
    comp_steps = [int(e["step"]) for e in step_logs if "completions/mean_length" in e]
    comp_lens = [float(e["completions/mean_length"]) for e in step_logs if "completions/mean_length" in e]
    if comp_lens:
        if use_smoothing and len(comp_lens) > rolling_window:
            roll_len = _rolling_mean(comp_lens, rolling_window)
            axes[1].plot(comp_steps, comp_lens, linewidth=0.9, alpha=0.25, color="#059669", label="Per-step mean")
            axes[1].plot(comp_steps, roll_len, linewidth=2.5, color="#047857", label=f"{rolling_window}-step rolling mean")
            axes[1].legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.0, loc="upper right")
        else:
            axes[1].plot(comp_steps, comp_lens, marker="o", markersize=4, linewidth=1.8, color="#059669")
        axes[1].set_ylabel("Mean Completion Tokens")
    else:
        axes[1].text(0.5, 0.5, "No length logs", ha="center", va="center")
    axes[1].set_title("Mean Completion Length")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Grad Norm & Policy Loss
    g_steps = [int(e["step"]) for e in step_logs if "grad_norm" in e and e["grad_norm"] is not None]
    gnorms = [float(e["grad_norm"]) for e in step_logs if "grad_norm" in e and e["grad_norm"] is not None]
    l_steps = [int(e["step"]) for e in step_logs if "loss" in e and e["loss"] is not None]
    losses = [float(e["loss"]) for e in step_logs if "loss" in e and e["loss"] is not None]
    if gnorms:
        if use_smoothing and len(gnorms) > rolling_window:
            roll_g = _rolling_mean(gnorms, rolling_window)
            axes[2].scatter(g_steps, gnorms, s=12, alpha=0.22, color="#ea580c", label="Step grad norm")
            axes[2].plot(g_steps, roll_g, linewidth=2.4, color="#c2410c", label=f"{rolling_window}-step rolling grad norm")
            axes[2].legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.0, loc="upper left")
        else:
            axes[2].plot(g_steps, gnorms, marker="o", markersize=4, linewidth=1.7, color="#ea580c", label="Grad Norm")
    axes[2].set_title("Gradient Norm & Policy Loss")
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("Grad Norm", color="#c2410c")
    axes[2].grid(True, alpha=0.3)
    if losses:
        ax_l = axes[2].twinx()
        if use_smoothing and len(losses) > rolling_window:
            roll_l = _rolling_mean(losses, rolling_window)
            ax_l.plot(l_steps, roll_l, linestyle="--", linewidth=1.8, color="#7c3aed", label=f"{rolling_window}-step rolling loss")
        else:
            ax_l.plot(l_steps, losses, linestyle="--", marker=".", linewidth=1.4, color="#7c3aed", label="Loss")
        ax_l.set_ylabel("DAPO Loss", color="#7c3aed")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRPO RLVR training (pilots, E2 single, E3 suite, or E4 dense).")
    parser.add_argument("--run-name", required=True, help="Run label (e.g., pilot_R1, pilot_R2, E2, E3).")
    parser.add_argument("--reward-mode", required=True, choices=["single", "suite", "dense"])
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--grpo-config", default="configs/grpo_5070ti.yaml")
    parser.add_argument("--init-adapter", default="checkpoints/E1/final_adapter")
    parser.add_argument("--dataset", default="data/processed/controlled/controlled_rl_120.jsonl")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override (e.g. 43, 44 for replicates).")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--no-fail-fast", action="store_true", help="Disable fail-fast short-circuiting on suite mode.")
    parser.add_argument("--timeout-sec", type=float, default=2.0)
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--artifact-root", default="artifacts/train")
    parser.add_argument("--plot-dir", default="artifacts/plots")
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    grpo_cfg = load_grpo_config(args.grpo_config)

    init_adapter = Path(args.init_adapter)
    if not init_adapter.exists():
        raise FileNotFoundError(f"Init adapter not found: {init_adapter}")
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"RL dataset not found: {dataset_path}")

    ckpt_dir = Path(args.checkpoint_root) / args.run_name
    final_adapter_dir = ckpt_dir / "final_adapter"
    art_dir = Path(args.artifact_root) / args.run_name
    plot_path = Path(args.plot_dir) / f"{args.run_name}_grpo_curves.png"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    idle_used_mib = _query_nvidia_smi_used_mib()
    print(
        f"[grpo:{args.run_name}] Starting | reward={args.reward_mode} | init={init_adapter} "
        f"| idle_gpu_mib={idle_used_mib} | resume={args.resume_from_checkpoint or 'none'}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    hf_ds, raw_records, task_map, fixture_map = prepare_grpo_dataset(
        dataset_path,
        tokenizer,
        prompt_cap=int(model_cfg["prompt_cap_rl"]),
    )
    dataset_sha = _sha256_file(dataset_path)
    print(f"[grpo:{args.run_name}] Loaded {len(raw_records)} RL prompts from {dataset_path} (sha256={dataset_sha[:12]})")

    dtype = torch.bfloat16 if str(model_cfg["dtype"]).lower() == "bfloat16" else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
        dtype=dtype,
        attn_implementation=model_cfg["attn_implementation"],
    )
    base_model.config.use_cache = False

    # Load a fresh independent trainable copy of E1 LoRA adapter
    model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[grpo:{args.run_name}] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f}%)"
    )

    overrides: dict[str, Any] = {
        "shuffle_dataset": False,  # Lock identical prompt order across R1 and R2 arms
    }
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.warmup_steps is not None:
        overrides["warmup_steps"] = args.warmup_steps
    if args.logging_steps is not None:
        overrides["logging_steps"] = args.logging_steps
    if args.save_steps is not None:
        overrides["save_steps"] = args.save_steps
    if args.seed is not None:
        overrides["seed"] = args.seed

    trl_args = build_trl_grpo_config(grpo_cfg, output_dir=ckpt_dir / "trainer_ckpts", **overrides)

    executor = SandboxedExecutor()
    gold_cache = GoldCache()
    group_log: list[dict[str, Any]] = []
    stats_history: list[RewardBatchStats] = []
    timer_cb = StepTimerCallback()

    reward_fn = make_instrumented_grpo_reward_fn(
        task_map=task_map,
        fixture_map=fixture_map,
        reward_mode=args.reward_mode,
        fail_fast=not args.no_fail_fast,
        executor=executor,
        gold_cache=gold_cache,
        expected_group_size=int(trl_args.num_generations),
        timeout_sec=args.timeout_sec,
        group_log=group_log,
        stats_history=stats_history,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=trl_args,
        train_dataset=hf_ds,
        processing_class=tokenizer,
        callbacks=[timer_cb],
    )

    trainable_named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    name_a, param_a = next((n, p) for n, p in trainable_named if "lora_A" in n)
    name_b, param_b = next((n, p) for n, p in trainable_named if "lora_B" in n)
    before_b = param_b.detach().float().cpu().clone()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        executor.close()
    elapsed_sec = time.perf_counter() - t0
    finished_at = datetime.now(timezone.utc).isoformat()

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    post_used_mib = _query_nvidia_smi_used_mib()

    log_history = list(trainer.state.log_history)
    for entry in log_history:
        for key in ("loss", "grad_norm", "reward"):
            if key in entry and entry[key] is not None:
                val = float(entry[key])
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite {key}={val} at step {entry.get('step')}")

    delta_b = float((param_b.detach().float().cpu() - before_b).abs().max().item())

    # Save final adapter + tokenizer and verify bit-exact reload
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    saved_a = param_a.detach().to(dtype).float().cpu().clone()
    saved_b = param_b.detach().to(dtype).float().cpu().clone()
    trainer.model.eval()
    trainer.model.to(dtype)
    probe_text = hf_ds[0]["prompt"]
    probe_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, :128].to(
        trainer.model.device
    )
    with torch.inference_mode():
        logits_orig = trainer.model(input_ids=probe_ids).logits.float().cpu()

    del trainer
    del model
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reload_base = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
        dtype=dtype,
        attn_implementation=model_cfg["attn_implementation"],
    )
    reload_base.config.use_cache = False
    reloaded = PeftModel.from_pretrained(reload_base, str(final_adapter_dir), is_trainable=False).to(
        device=model_cfg["device"], dtype=dtype
    )
    reloaded.eval()
    reloaded_params = dict(reloaded.named_parameters())
    weight_diff_a = float((saved_a - reloaded_params[name_a].detach().float().cpu()).abs().max().item())
    weight_diff_b = float((saved_b - reloaded_params[name_b].detach().float().cpu()).abs().max().item())
    with torch.inference_mode():
        logits_reload = reloaded(input_ids=probe_ids.to(model_cfg["device"])).logits.float().cpu()
    max_logit_diff = float((logits_orig - logits_reload).abs().max().item())
    argmax_match = float((logits_orig.argmax(dim=-1) == logits_reload.argmax(dim=-1)).float().mean().item())
    print(
        f"[grpo:{args.run_name}] Reload check: weight_diff_a={weight_diff_a:.2e}, "
        f"weight_diff_b={weight_diff_b:.2e}, max_logit_diff={max_logit_diff:.2e}, argmax_match={argmax_match:.4f}"
    )
    assert weight_diff_a == 0.0 and weight_diff_b == 0.0 and argmax_match == 1.0, "GRPO adapter reload check failed!"

    # Write logs & curves
    (art_dir / "log_history.json").write_text(json.dumps(log_history, indent=2) + "\n", encoding="utf-8")
    with (art_dir / "rollout_groups.jsonl").open("w", encoding="utf-8") as f:
        for g in group_log:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    plot_grpo_curves(log_history, group_log, plot_path, run_name=args.run_name, reward_mode=args.reward_mode)

    n_groups = len(group_log)
    n_rollouts = n_groups * int(trl_args.num_generations)
    mixed_groups = sum(1 for g in group_log if g["is_mixed"])
    all_pass_groups = sum(1 for g in group_log if min(g["rewards"]) == 1.0)
    all_fail_groups = sum(1 for g in group_log if max(g["rewards"]) == 0.0)
    mean_reward = (sum(g["reward_mean"] for g in group_log) / n_groups) if n_groups else 0.0
    total_verifier_sec = sum(g["verifier_sec"] for g in group_log)
    total_fixtures_checked = sum(g["fixtures_checked"] for g in group_log)
    total_timeouts = sum(g["timeout_count"] for g in group_log)
    mean_parse_valid = (sum(g["parse_valid_rate"] for g in group_log) / n_groups) if n_groups else 0.0
    mean_exec_valid = (sum(g["exec_valid_rate"] for g in group_log) / n_groups) if n_groups else 0.0
    step_time_summary = summarize_step_times(timer_cb.step_durations_sec)

    effective_grpo_cfg = dict(grpo_cfg)
    effective_grpo_cfg.update(overrides)

    manifest = {
        "run_name": args.run_name,
        "reward_mode": args.reward_mode,
        "fail_fast": not args.no_fail_fast,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "git_commit": _git_commit(),
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "init_adapter": str(init_adapter),
        "resume_from_checkpoint": str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
        "final_adapter_dir": str(final_adapter_dir),
        "plot_path": str(plot_path),
        "dataset": {
            "path": str(dataset_path),
            "rows": len(raw_records),
            "sha256": dataset_sha,
        },
        "effective_grpo_config": effective_grpo_cfg,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "rollout_summary": {
            "global_step": int(train_result.global_step),
            "num_groups": n_groups,
            "num_rollouts": n_rollouts,
            "unique_prompts_seen": len({g["task_id"] for g in group_log}),
            "prompt_task_ids_seen": [g["task_id"] for g in group_log],
            "mean_reward": round(mean_reward, 4),
            "all_pass_groups": all_pass_groups,
            "mixed_groups": mixed_groups,
            "all_fail_groups": all_fail_groups,
            "mixed_group_fraction": round(mixed_groups / n_groups, 4) if n_groups else 0.0,
            "mean_parse_valid_rate": round(mean_parse_valid, 4),
            "mean_exec_valid_rate": round(mean_exec_valid, 4),
            "total_timeouts": total_timeouts,
            "total_fixtures_checked": total_fixtures_checked,
            "total_verifier_sec": round(total_verifier_sec, 3),
            "gold_cache_hits": gold_cache.hits,
            "gold_cache_misses": gold_cache.misses,
            "lora_b_max_abs_delta": delta_b,
        },
        "reload_verification": {
            "weight_diff_a": weight_diff_a,
            "weight_diff_b": weight_diff_b,
            "max_logit_diff": max_logit_diff,
            "argmax_match": argmax_match,
        },
        "compute": {
            "elapsed_sec": round(elapsed_sec, 2),
            "gpu_hours": round(elapsed_sec / 3600.0, 4),
            "step_times": step_time_summary,
            "idle_device_used_mib": idle_used_mib,
            "peak_torch_allocated_gib": round(peak_alloc_gib, 3),
            "peak_torch_reserved_gib": round(peak_res_gib, 3),
            "post_train_device_used_mib": post_used_mib,
        },
    }

    manifest_path = art_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[grpo:{args.run_name}] Wrote manifest to {manifest_path}")
    print(json.dumps(manifest["rollout_summary"], indent=2))
    print(json.dumps(manifest["compute"], indent=2))
    print(f"GRPO_{args.run_name}_DONE")


if __name__ == "__main__":
    main()
