"""LoRA SFT training entrypoint for E1 (initial SFT) and E1b (continued SFT control).

Features:
  - Uses pinned configs (`configs/model_5070ti.yaml`, `configs/sft_5070ti.yaml`) and shared `prompts.py`
  - Supports fresh LoRA (`E1`) or continued trainable adapter (`--init-adapter`, for `E1b`)
  - Verifies TRL `completion_only_loss` label masking and EOS presence on the actual collated batch
  - Checks finite losses/gradients and exact post-training LoRA adapter reload identity
  - Emits full provenance manifest (`manifest.json`), `log_history.json`, and a 3-panel training curve PNG
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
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
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer

from verified_sql.config import build_trl_sft_config, load_model_config, load_sft_config
from verified_sql.training.preflight import build_prompt_completion_rows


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


def prepare_sft_dataset(
    dataset_paths: list[Path],
    tokenizer,
    seed: int,
    *,
    limit: int | None = None,
) -> tuple[Dataset, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, combine, deterministically shuffle, and format SFT datasets."""
    all_records: list[dict[str, Any]] = []
    source_meta: list[dict[str, Any]] = []
    for dp in dataset_paths:
        rows = _load_jsonl(dp)
        source_meta.append(
            {
                "path": str(dp),
                "rows": len(rows),
                "sha256": _sha256_file(dp),
            }
        )
        all_records.extend(rows)

    formatted = build_prompt_completion_rows(all_records, tokenizer)
    rng = random.Random(seed)
    rng.shuffle(formatted)
    if limit is not None and limit > 0:
        formatted = formatted[:limit]

    hf_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in formatted]
    )
    return hf_ds, formatted, source_meta


def plot_sft_curves(log_history: list[dict[str, Any]], out_path: Path, run_name: str) -> Path:
    """Plot Loss, Mean Token Accuracy, and Grad Norm / LR from TRL Trainer log_history."""
    step_logs = [entry for entry in log_history if "loss" in entry and "step" in entry]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=150)
    fig.suptitle(f"{run_name} — LoRA SFT Training Diagnostics", fontsize=13, fontweight="bold")

    if not step_logs:
        for ax in axes:
            ax.text(0.5, 0.5, "No step logs recorded", ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    steps = [int(e["step"]) for e in step_logs]
    losses = [float(e["loss"]) for e in step_logs]
    accs = [float(e["mean_token_accuracy"]) for e in step_logs if "mean_token_accuracy" in e]
    acc_steps = [int(e["step"]) for e in step_logs if "mean_token_accuracy" in e]
    gnorms = [float(e["grad_norm"]) for e in step_logs if "grad_norm" in e]
    gnorm_steps = [int(e["step"]) for e in step_logs if "grad_norm" in e]
    lrs = [float(e["learning_rate"]) for e in step_logs if "learning_rate" in e]
    lr_steps = [int(e["step"]) for e in step_logs if "learning_rate" in e]

    # Panel 1: Loss
    axes[0].plot(steps, losses, marker="o", markersize=3.5, linewidth=1.8, color="#2563eb")
    axes[0].set_title("Completion-Only Loss")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Mean Token Accuracy
    if accs:
        axes[1].plot(acc_steps, [100.0 * a for a in accs], marker="o", markersize=3.5, linewidth=1.8, color="#16a34a")
        axes[1].set_ylabel("Token Accuracy (%)")
    axes[1].set_title("Mean Completion Token Accuracy")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Grad Norm + LR twin axis
    if gnorms:
        axes[2].plot(gnorm_steps, gnorms, marker="o", markersize=3.5, linewidth=1.8, color="#ea580c", label="Grad Norm")
    axes[2].set_title("Gradient Norm & Learning Rate")
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("Grad Norm", color="#ea580c")
    axes[2].grid(True, alpha=0.3)
    if lrs:
        ax_lr = axes[2].twinx()
        ax_lr.plot(lr_steps, lrs, linestyle="--", linewidth=1.5, color="#7c3aed", label="LR")
        ax_lr.set_ylabel("Learning Rate", color="#7c3aed")
        ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BF16 LoRA SFT (E1 or E1b continued SFT).")
    parser.add_argument("--run-name", default="E1", help="Run identifier (e.g., E1 or E1b).")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--sft-config", default="configs/sft_5070ti.yaml")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "data/processed/bird/bird_train_sft.jsonl",
            "data/processed/controlled/controlled_sft.jsonl",
        ],
    )
    parser.add_argument("--init-adapter", default=None, help="Existing LoRA adapter dir to continue training (E1b).")
    parser.add_argument("--learning-rate", type=float, default=None, help="Optional LR override (e.g. 5e-5 for E1b).")
    parser.add_argument("--num-train-epochs", type=float, default=None, help="Optional epochs override.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max_steps override (-1 = full epoch).")
    parser.add_argument("--logging-steps", type=int, default=None, help="Optional logging_steps override (e.g. 1 for E1b).")
    parser.add_argument("--limit", type=int, default=None, help="Optional example limit for smoke runs.")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--artifact-root", default="artifacts/train")
    parser.add_argument("--plot-dir", default="artifacts/plots")
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    sft_cfg = load_sft_config(args.sft_config)
    seed = int(sft_cfg["seed"])

    ckpt_dir = Path(args.checkpoint_root) / args.run_name
    final_adapter_dir = ckpt_dir / "final_adapter"
    art_dir = Path(args.artifact_root) / args.run_name
    plot_path = Path(args.plot_dir) / f"{args.run_name}_sft_curves.png"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    idle_used_mib = _query_nvidia_smi_used_mib()
    print(f"[sft:{args.run_name}] Starting | idle_gpu_mib={idle_used_mib} | init_adapter={args.init_adapter or 'none'}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset_paths = [Path(p) for p in args.datasets]
    hf_ds, formatted_rows, source_meta = prepare_sft_dataset(
        dataset_paths,
        tokenizer,
        seed=seed,
        limit=args.limit,
    )
    total_prompt_tokens = sum(r["prompt_tokens"] for r in formatted_rows)
    total_comp_tokens = sum(r["completion_tokens"] for r in formatted_rows)
    print(
        f"[sft:{args.run_name}] Combined dataset: {len(formatted_rows)} examples "
        f"(prompt_toks={total_prompt_tokens:,}, completion_toks={total_comp_tokens:,})"
    )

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

    peft_config: LoraConfig | None
    if args.init_adapter:
        init_path = Path(args.init_adapter)
        if not init_path.exists():
            raise FileNotFoundError(f"Init adapter not found: {init_path}")
        model_for_trainer = PeftModel.from_pretrained(base_model, str(init_path), is_trainable=True)
        peft_config = None
    else:
        model_for_trainer = base_model
        peft_config = LoraConfig(**model_cfg["lora"])

    overrides: dict[str, Any] = {}
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.num_train_epochs is not None:
        overrides["num_train_epochs"] = args.num_train_epochs
    if args.max_steps is not None and args.max_steps > 0:
        overrides["max_steps"] = args.max_steps
    if args.logging_steps is not None and args.logging_steps > 0:
        overrides["logging_steps"] = args.logging_steps

    trl_args = build_trl_sft_config(sft_cfg, output_dir=ckpt_dir / "trainer_ckpts", **overrides)

    trainer = SFTTrainer(
        model=model_for_trainer,
        args=trl_args,
        train_dataset=hf_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # Verify parameter counts and completion-only label masking on the actual collated batch
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"[sft:{args.run_name}] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f}%)"
    )

    sample_batch = next(iter(trainer.get_train_dataloader()))
    sample_labels = sample_batch["labels"]
    sample_masked = int((sample_labels == -100).sum().item())
    sample_loss_toks = int((sample_labels != -100).sum().item())
    sample_eos_in_loss = int(((sample_labels != -100) & (sample_labels == tokenizer.eos_token_id)).sum().item())
    print(
        f"[sft:{args.run_name}] Collator mask check: masked={sample_masked}, "
        f"loss_bearing={sample_loss_toks}, eos_in_loss={sample_eos_in_loss}"
    )
    assert sample_masked > 0 and sample_loss_toks > 0 and sample_eos_in_loss >= 1, (
        "SFTTrainer completion_only_loss masking verification failed!"
    )

    trainable_named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    name_a, param_a = next((n, p) for n, p in trainable_named if "lora_A" in n)
    name_b, param_b = next((n, p) for n, p in trainable_named if "lora_B" in n)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    train_result = trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0
    finished_at = datetime.now(timezone.utc).isoformat()

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    post_used_mib = _query_nvidia_smi_used_mib()

    # Check all logged losses & grad norms are finite
    log_history = list(trainer.state.log_history)
    for entry in log_history:
        for key in ("loss", "grad_norm"):
            if key in entry and entry[key] is not None:
                val = float(entry[key])
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite {key}={val} detected in log_history at step {entry.get('step')}")

    # Save final adapter + tokenizer
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    print(f"[sft:{args.run_name}] Saved final LoRA adapter to {final_adapter_dir}")

    # Post-training reloadability verification
    saved_a = param_a.detach().to(dtype).float().cpu().clone()
    saved_b = param_b.detach().to(dtype).float().cpu().clone()
    trainer.model.eval()
    trainer.model.to(dtype)
    probe_ids = sample_batch["input_ids"][:, :128].to(trainer.model.device)
    with torch.inference_mode():
        logits_orig = trainer.model(input_ids=probe_ids).logits.float().cpu()

    del trainer
    del model_for_trainer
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
        f"[sft:{args.run_name}] Reload check: weight_diff_a={weight_diff_a:.2e}, "
        f"weight_diff_b={weight_diff_b:.2e}, max_logit_diff={max_logit_diff:.2e}, argmax_match={argmax_match:.4f}"
    )
    assert weight_diff_a == 0.0 and weight_diff_b == 0.0 and argmax_match == 1.0, "Adapter reload verification failed!"

    # Save log history and generate training curve plot
    log_path = art_dir / "log_history.json"
    log_path.write_text(json.dumps(log_history, indent=2) + "\n", encoding="utf-8")
    plot_sft_curves(log_history, plot_path, run_name=args.run_name)
    print(f"[sft:{args.run_name}] Saved training curves plot to {plot_path}")

    total_processed_tokens = total_prompt_tokens + total_comp_tokens
    effective_sft_cfg = dict(sft_cfg)
    effective_sft_cfg.update(overrides)

    manifest = {
        "run_name": args.run_name,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "git_commit": _git_commit(),
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "final_adapter_dir": str(final_adapter_dir),
        "plot_path": str(plot_path),
        "datasets": source_meta,
        "num_examples": len(formatted_rows),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_comp_tokens,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "effective_sft_config": effective_sft_cfg,
        "lora_config": model_cfg["lora"],
        "collator_mask_check": {
            "prompt_masked": sample_masked,
            "completion_loss_bearing": sample_loss_toks,
            "eos_in_loss": sample_eos_in_loss,
        },
        "metrics": {
            "global_step": int(train_result.global_step),
            "training_loss": float(train_result.training_loss),
            "initial_logged_loss": next((float(e["loss"]) for e in log_history if "loss" in e), None),
            "final_logged_loss": next((float(e["loss"]) for e in reversed(log_history) if "loss" in e), None),
            "final_mean_token_accuracy": next(
                (float(e["mean_token_accuracy"]) for e in reversed(log_history) if "mean_token_accuracy" in e),
                None,
            ),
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
            "processed_tokens_per_sec": round(total_processed_tokens / max(elapsed_sec, 1e-6), 1),
            "sec_per_optimizer_step": round(elapsed_sec / max(int(train_result.global_step), 1), 2),
            "idle_device_used_mib": idle_used_mib,
            "peak_torch_allocated_gib": round(peak_alloc_gib, 3),
            "peak_torch_reserved_gib": round(peak_res_gib, 3),
            "post_train_device_used_mib": post_used_mib,
        },
    }

    manifest_path = art_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[sft:{args.run_name}] Wrote manifest to {manifest_path}")
    print(json.dumps(manifest["metrics"], indent=2))
    print(json.dumps(manifest["compute"], indent=2))
    print(f"SFT_{args.run_name}_DONE")


if __name__ == "__main__":
    main()
