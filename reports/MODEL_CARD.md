# Model Card — Verified SQL LoRA Adapters (`E1`, `E1b`, `E2`, `E3`)

**Base Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` pinned at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`  
**Adapter Architecture:** BF16 LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05` during SFT / `disable_dropout=True` during GRPO, targets: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), `18,464,768` trainable parameters (`1.18%` of `1.56B`), `73.91 MB` per adapter (`adapter_model.safetensors`).  
**Training Hardware:** Single local NVIDIA GeForce RTX 5070 Ti (16 GB), `torch==2.7.0+cu128`, `trl==0.26.1`, `transformers==4.57.6`, `peft==0.18.1`.  

---

## Available Checkpoints (Local `checkpoints/`, Gitignored)

| Checkpoint | Init | Training Objective & Data | Compute | Test B Suite `R2` (`N=180`) | BIRD Test A (`N=150`) |
|---|---|---|---:|---:|---:|
| `E1` | Base `E0` | 1-epoch completion-only SFT (`1,200` BIRD + `360` controlled) | `0.094` GPU-h | `30.0%` (`54/180`) | `2.0%` (`3/150`) |
| `E1b` | `E1` | 1-epoch continued SFT (`120` hard synthetic RL prompts + gold, `lr=5e-5`) | `0.008` GPU-h | `30.0%` (`54/180`) | `3.3%` (`5/150`) |
| `E2` (`s42/43/44`) | `E1` | 120-step GRPO (`G=4`, `T=1.0`, `β=0`, DAPO) with single-DB `R1` | `0.180` GPU-h/seed | `29.3% ± 3.1%` (3 seeds) | `2.2% ± 0.4%` |
| `E3` (`s42/43/44`) | `E1` | 120-step GRPO (`G=4`, `T=1.0`, `β=0`, DAPO) with 3-DB suite `R2` | `0.184` GPU-h/seed | `28.9% ± 5.4%` (3 seeds) | `2.2% ± 0.4%` |

All adapters passed bit-exact post-training reload verification (`weight_diff_a = 0.0`, `weight_diff_b = 0.0`, `max_logit_diff = 0.0`, `argmax_match = 1.0`).

---

## Intended Use & Out-of-Scope Use

- **Intended use:** Research and educational reproduction of single-GPU SFT + RLVR (GRPO) Text-to-SQL post-training, verifier-aware reward diagnostics, and local read-only SQLite querying via `scripts/query_db.py`.
- **Out-of-scope / Not for production:** Do **not** deploy these 1.5B research adapters directly against production or write-enabled databases. Always execute generated SQL inside a read-only, AST-validated, timeout-bounded sandbox (`src/verified_sql/verifier/`).

---

## Known Limitations & Risks

1. **High accidental-match rate on unseen SQL compositions:** Even the strongest adapters (`E1`, `E1b`, `E3` s44) still produce `~45%–48%` single-DB false positives on Test B (concentrated on unseen analytical templates).
2. **Low absolute accuracy on BIRD Mini-Dev 2026 (`1.3%–3.3%`):** At `1.5B` parameters, the model executes valid SQL on `~58%` of Mini-Dev 2026 queries but struggles with complex hint-stripped multi-join `challenging` schemas.
3. **Cross-seed GRPO variance without KL regularization:** With `beta = 0.0`, individual GRPO seeds varied by up to `±10 pp` on held-out `transit` tasks (`E3` s43 dropped to `22.8%` while s42/s44 reached `31.1%` and `32.8%`).
4. **Prompt contract sensitivity:** Trained with the system/user schema prompt format defined in `src/verified_sql/prompts.py` expecting SQLite dialect `SELECT`/CTE queries.

---

## Reproducing & Querying Locally

```bash
# Interactive Rich CLI against any local SQLite DB or validation task
docker exec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 verified-sql-5070ti \
  python scripts/query_db.py --task-id retail_val_0053 --adapter checkpoints/E1/final_adapter

# Re-run full E1 SFT (~5.6 min) and paired E2/E3 GRPO (~11 min each)
docker exec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True verified-sql-5070ti \
  python -m verified_sql.training.sft --run-name E1
docker exec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True verified-sql-5070ti \
  python -m verified_sql.training.grpo --run-name E3 --reward-mode suite \
    --dataset data/processed/controlled/controlled_rl_hard_120.jsonl --max-steps 120 --logging-steps 1 --seed 42
```

**Base Model License:** Apache 2.0 (`Qwen/Qwen2.5-Coder-1.5B-Instruct`). Project code and synthetic fixtures are original and public-safe.
