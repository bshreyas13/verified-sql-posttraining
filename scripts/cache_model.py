"""Download/pin Qwen model weights and run a 1-step BF16 LoRA masked-loss preflight."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verified_sql.config import load_model_config
from verified_sql.prompts import render_prompt


def main() -> None:
    cfg = load_model_config("configs/model_5070ti.yaml")
    model_id = cfg["model_id"]
    revision = cfg["revision"]
    device = cfg["device"]

    print(f"[cache] Ensuring {model_id}@{revision} is cached in HF_HOME...")
    local_dir = snapshot_download(repo_id=model_id, revision=revision)
    print(f"[cache] Snapshot ready at: {local_dir}")

    print("[preflight] Loading tokenizer & BF16 model from local cache only...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        trust_remote_code=bool(cfg["trust_remote_code"]),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        trust_remote_code=bool(cfg["trust_remote_code"]),
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["attn_implementation"],
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    lora_cfg = LoraConfig(**cfg["lora"])
    model = get_peft_model(model, lora_cfg)
    model.train()
    model.print_trainable_parameters()

    # Single motivating example for prompt-masked loss check.
    schema = (
        "CREATE TABLE segments (segment_id INTEGER PRIMARY KEY, road_class TEXT NOT NULL);\n"
        "CREATE TABLE incidents (incident_id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL, "
        "severity TEXT NOT NULL, occurred_at TEXT NOT NULL);"
    )
    question = "How many severe incidents occurred on each arterial segment in 2025, including zero?"
    evidence = "Include arterial segments with zero severe incidents."
    gold_sql = (
        "SELECT s.segment_id, COUNT(i.incident_id) AS severe_count "
        "FROM segments AS s "
        "LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
        "AND i.severity = 'severe' AND i.occurred_at LIKE '2025%' "
        "WHERE s.road_class = 'arterial' "
        "GROUP BY s.segment_id;"
    )

    prompt_text = render_prompt(tokenizer, question, schema, evidence)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    comp_ids = tokenizer.encode(gold_sql, add_special_tokens=False) + [tokenizer.eos_token_id]

    input_ids = torch.tensor([prompt_ids + comp_ids], device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([[-100] * len(prompt_ids) + comp_ids], device=device, dtype=torch.long)

    masked_count = int((labels == -100).sum().item())
    loss_count = int((labels != -100).sum().item())
    print(f"[preflight] tokens: total={input_ids.shape[1]}, prompt_masked={masked_count}, loss_bearing={loss_count}")
    assert masked_count == len(prompt_ids)
    assert loss_count == len(comp_ids)

    torch.cuda.reset_peak_memory_stats()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    lib_loss = outputs.loss

    # Manual shifted cross-entropy verification.
    shift_logits = outputs.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    manual_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    print(f"[preflight] lib_loss={lib_loss.item():.6f}, manual_loss={manual_loss.item():.6f}")
    assert torch.isfinite(lib_loss) and torch.isfinite(manual_loss)
    assert abs(lib_loss.item() - manual_loss.item()) < 1e-3, "Manual vs library masked loss mismatch"

    # Snapshot one LoRA parameter before step.
    trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen_params = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    assert len(trainable_params) > 0, "No trainable LoRA parameters found"
    sample_name, sample_param = next((n, p) for n, p in trainable_params if "lora_A" in n)
    before = sample_param.detach().clone()

    optimizer = torch.optim.AdamW([p for _, p in trainable_params], lr=1e-4)
    lib_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable_params)
    assert all(p.grad is None for _, p in frozen_params), "Frozen base param received gradient!"
    optimizer.step()
    delta = (sample_param.detach() - before).float().abs().max().item()
    print(f"[preflight] updated {sample_name}: max_abs_delta={delta:.8f}")
    assert delta > 0.0, "LoRA parameter did not update after optimizer step"

    torch.cuda.synchronize()
    alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(f"[preflight] peak max_memory_allocated={alloc_gib:.2f} GiB, max_memory_reserved={res_gib:.2f} GiB")
    print("MODEL_CACHE_AND_PREFLIGHT_OK")


if __name__ == "__main__":
    main()
