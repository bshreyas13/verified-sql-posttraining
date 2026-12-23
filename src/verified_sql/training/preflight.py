"""Longest-context BF16 LoRA SFT preflight validating TRL completion-only masking, VRAM, reload, and throughput."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer

from verified_sql.config import build_trl_sft_config, load_model_config, load_sft_config
from verified_sql.prompts import render_prompt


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


def build_prompt_completion_rows(records: list[dict[str, Any]], tokenizer) -> list[dict[str, Any]]:
    eos = tokenizer.eos_token or ""
    rows: list[dict[str, Any]] = []
    for r in records:
        prompt = render_prompt(tokenizer, r["question"], r["schema_text"], r.get("evidence", ""))
        completion = r["gold_sql"].strip() + eos
        rows.append(
            {
                "task_id": r["task_id"],
                "prompt": prompt,
                "completion": completion,
                "total_tokens": int(r["prompt_tokens"]) + int(r["completion_tokens"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "completion_tokens": int(r["completion_tokens"]),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run longest-context BF16 LoRA SFT preflight on RTX 5070 Ti.")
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
    parser.add_argument("--num-steps", type=int, default=3, help="Optimizer updates to run on longest examples.")
    parser.add_argument("--out-json", default="artifacts/day3/sft_preflight.json")
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    sft_cfg = load_sft_config(args.sft_config)

    idle_used_mib = _query_nvidia_smi_used_mib()
    print(f"[preflight] Idle GPU memory used before load: {idle_used_mib} MiB")

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    all_records: list[dict[str, Any]] = []
    for ds_path in args.datasets:
        all_records.extend(_load_jsonl(Path(ds_path)))

    formatted = build_prompt_completion_rows(all_records, tokenizer)
    formatted.sort(key=lambda r: r["total_tokens"], reverse=True)

    grad_accum = int(sft_cfg["gradient_accumulation_steps"])
    microbatch = int(sft_cfg["per_device_train_batch_size"])
    needed = args.num_steps * grad_accum * microbatch
    longest_subset = formatted[:needed]

    print(
        f"[preflight] Combined SFT pool={len(formatted)} examples; "
        f"selected top {len(longest_subset)} longest "
        f"(total_tokens range: {longest_subset[-1]['total_tokens']}..{longest_subset[0]['total_tokens']}, "
        f"max_length={sft_cfg['max_length']})"
    )

    hf_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in longest_subset]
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

    lora_cfg = LoraConfig(**model_cfg["lora"])

    with tempfile.TemporaryDirectory(prefix="sft_preflight_") as tmp_dir:
        trl_args = build_trl_sft_config(
            sft_cfg,
            output_dir=tmp_dir,
            max_steps=args.num_steps,
            warmup_ratio=0.0,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
        )

        trainer = SFTTrainer(
            model=base_model,
            args=trl_args,
            train_dataset=hf_ds,
            processing_class=tokenizer,
            peft_config=lora_cfg,
        )

        # 1. Inspect the ACTUAL collated batch produced by TRL SFTTrainer to verify completion_only_loss masking.
        dl = trainer.get_train_dataloader()
        sample_batch = next(iter(dl))
        input_ids = sample_batch["input_ids"]
        labels = sample_batch["labels"]
        total_toks = int(input_ids.numel())
        masked_toks = int((labels == -100).sum().item())
        loss_toks = int((labels != -100).sum().item())
        eos_in_loss = int(((labels != -100) & (labels == tokenizer.eos_token_id)).sum().item())

        print(
            f"[preflight] Collator check on longest batch: shape={tuple(input_ids.shape)}, "
            f"masked={masked_toks}, loss_bearing={loss_toks}, eos_in_loss={eos_in_loss}"
        )
        assert masked_toks > 0, "Prompt tokens were NOT masked (-100) by SFTTrainer!"
        assert loss_toks > 0, "No loss-bearing completion tokens found!"
        assert eos_in_loss >= 1, "EOS token missing from loss-bearing completion labels!"

        # Snapshot both lora_A and lora_B before training (lora_B is zero-init, so lora_A updates starting step 2)
        trainable_named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
        assert trainable_named, "No trainable LoRA parameters found"
        name_a, param_a = next((n, p) for n, p in trainable_named if "lora_A" in n)
        name_b, param_b = next((n, p) for n, p in trainable_named if "lora_B" in n)
        before_a = param_a.detach().cpu().clone()
        before_b = param_b.detach().cpu().clone()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        train_out = trainer.train()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
        after_used_mib = _query_nvidia_smi_used_mib()

        delta_a = (param_a.detach().cpu() - before_a).float().abs().max().item()
        delta_b = (param_b.detach().cpu() - before_b).float().abs().max().item()
        train_loss = float(train_out.training_loss)
        assert torch.isfinite(torch.tensor(train_loss)), f"Non-finite training loss: {train_loss}"
        assert delta_b > 0.0, f"LoRA param {name_b} did not update!"
        assert delta_a > 0.0, f"LoRA param {name_a} did not update!"
        print(f"[preflight] LoRA deltas: {name_b}={delta_b:.6e}, {name_a}={delta_a:.6e}")

        # 2. Save adapter and verify clean reload preserves exact LoRA weights and forward-pass outputs
        adapter_dir = Path(tmp_dir) / "adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        saved_lora_a = param_a.detach().float().cpu().clone()
        saved_lora_b = param_b.detach().float().cpu().clone()

        trainer.model.eval()
        trainer.model.to(dtype)
        probe_ids = input_ids[:, :128].to(trainer.model.device)
        with torch.inference_mode():
            logits_orig = trainer.model(input_ids=probe_ids).logits.float().cpu()

        # Free trainer model before reload check to keep VRAM low
        del trainer
        del base_model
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
        reloaded = PeftModel.from_pretrained(reload_base, str(adapter_dir), is_trainable=False).to(
            device=model_cfg["device"], dtype=dtype
        )
        reloaded.eval()
        reloaded_params = dict(reloaded.named_parameters())
        weight_diff_a = float((saved_lora_a.to(dtype).float() - reloaded_params[name_a].detach().float().cpu()).abs().max().item())
        weight_diff_b = float((saved_lora_b.to(dtype).float() - reloaded_params[name_b].detach().float().cpu()).abs().max().item())

        with torch.inference_mode():
            logits_reload = reloaded(input_ids=probe_ids.to(model_cfg["device"])).logits.float().cpu()
        diff = (logits_orig - logits_reload).abs()
        max_logit_diff = float(diff.max().item())
        mean_logit_diff = float(diff.mean().item())
        argmax_match = float((logits_orig.argmax(dim=-1) == logits_reload.argmax(dim=-1)).float().mean().item())
        print(
            f"[preflight] Reload check: weight_diff_a={weight_diff_a:.2e}, weight_diff_b={weight_diff_b:.2e}, "
            f"mean_logit_diff={mean_logit_diff:.4e}, max_logit_diff={max_logit_diff:.4e}, "
            f"argmax_match={argmax_match:.4f}"
        )
        assert weight_diff_a == 0.0 and weight_diff_b == 0.0, "Reloaded LoRA weights do not match saved weights!"
        assert mean_logit_diff < 1e-2 and argmax_match == 1.0, (
            f"Reloaded adapter output diverged: mean={mean_logit_diff}, argmax_match={argmax_match}"
        )

    total_processed_tokens = sum(r["total_tokens"] for r in longest_subset)
    sec_per_step = elapsed / max(args.num_steps, 1)
    est_steps_full_epoch = len(formatted) / (grad_accum * microbatch)
    est_full_epoch_min = (est_steps_full_epoch * sec_per_step) / 60.0

    report = {
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "combined_sft_examples": len(formatted),
        "preflight_examples": len(longest_subset),
        "preflight_optimizer_steps": args.num_steps,
        "longest_batch_tokens": {
            "total": total_toks,
            "prompt_masked": masked_toks,
            "completion_loss_bearing": loss_toks,
            "eos_in_loss": eos_in_loss,
            "max_example_tokens": longest_subset[0]["total_tokens"],
            "min_preflight_example_tokens": longest_subset[-1]["total_tokens"],
        },
        "training": {
            "training_loss": round(train_loss, 6),
            "sample_lora_a_param": name_a,
            "sample_lora_a_max_abs_delta": delta_a,
            "sample_lora_b_param": name_b,
            "sample_lora_b_max_abs_delta": delta_b,
            "adapter_reload_weight_diff_a": weight_diff_a,
            "adapter_reload_weight_diff_b": weight_diff_b,
            "adapter_reload_mean_logit_diff": mean_logit_diff,
            "adapter_reload_max_abs_logit_diff": max_logit_diff,
            "adapter_reload_argmax_match": argmax_match,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_optimizer_step_worst_case": round(sec_per_step, 2),
            "processed_tokens_per_sec": round(total_processed_tokens / max(elapsed, 1e-6), 1),
            "est_full_epoch_steps": round(est_steps_full_epoch, 1),
            "est_full_epoch_upper_bound_min": round(est_full_epoch_min, 1),
        },
        "memory": {
            "idle_device_used_mib": idle_used_mib,
            "peak_torch_allocated_gib": round(peak_alloc_gib, 3),
            "peak_torch_reserved_gib": round(peak_res_gib, 3),
            "post_step_device_used_mib": after_used_mib,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("SFT_PREFLIGHT_PASSED")


if __name__ == "__main__":
    main()
