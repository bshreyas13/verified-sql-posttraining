# Reference Notebooks for Verified SQL Post-Training

Curated upstream notebooks from **Unsloth** and **Hugging Face** (`trl`, `cookbook`, `notebooks`, `smol-course`, `peft`) pulled into one directory for reference during SFT, LoRA/QLoRA, and GRPO/RLVR development and Section 8 theory study.

Full upstream commit SHAs and URLs are recorded in [MANIFEST.json](MANIFEST.json).

> **Running notebooks in Docker:**
> - **HF / TRL / PEFT / QLoRA / Text-to-SQL notebooks:** Supported directly in the primary `verified-sql:5070ti` image (`jupyterlab`, `ipykernel`, `ipywidgets`, `bitsandbytes==0.51.0` verified 4-bit NF4 on `sm_120`, `scipy`, `sqlalchemy`, `smolagents`, `math-verify`, `sentencepiece`, `protobuf`, `einops`, `jmespath`, `dataclass-csv`). Launch JupyterLab at `http://127.0.0.1:8888`:
>   ```bash
>   docker exec -it verified-sql-5070ti jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
>   ```
> - **Unsloth notebooks:** Supported in the isolated companion image `verified-sql:5070ti-unsloth` ([Dockerfile.unsloth](../../Dockerfile.unsloth), `unsloth==2026.12.14`, `transformers-cfg==0.2.7`, `datasets==4.8.5`) so primary training stays free of custom-kernel/dependency confounds. Launch via Compose profile `unsloth` at `http://127.0.0.1:8889`:
>   ```bash
>   docker compose --profile unsloth up -d unsloth
>   docker exec -it verified-sql-5070ti-unsloth jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
>   ```
> - **Deliberately excluded:** `vllm` and `flash-attn` (not required for the single-GPU in-process training setup) and `trackio` (conflicts with `huggingface_hub<1` required by `transformers==4.57.6`). Note that on Blackwell (`sm_120`), Unsloth logs an informational warning about `xformers 0.0.30` FA3 dispatch and falls back cleanly. Production training scripts in `src/verified_sql/training/` follow [configs/](../../configs/).

---

## 1. Unsloth (`unslothai/notebooks`)

| Notebook | Topic | Why it helps this build |
|---|---|---|
| [unsloth__Qwen2.5_Coder_1.5B_Tool_Calling.ipynb](unsloth__Qwen2.5_Coder_1.5B_Tool_Calling.ipynb) | LoRA/QLoRA SFT | Exact base model (`Qwen2.5-Coder-1.5B`) fine-tuning setup and chat templating |
| [unsloth__Qwen2.5_Coder_14B_Conversational.ipynb](unsloth__Qwen2.5_Coder_14B_Conversational.ipynb) | LoRA/QLoRA SFT | Qwen2.5-Coder conversational SFT and assistant-only loss conventions |
| [unsloth__Qwen2.5_7B_Alpaca_SFT_LoRA.ipynb](unsloth__Qwen2.5_7B_Alpaca_SFT_LoRA.ipynb) | LoRA/QLoRA SFT | Standard Unsloth Qwen2.5 LoRA configuration and adapter saving |
| [unsloth__Qwen2.5_3B_GRPO.ipynb](unsloth__Qwen2.5_3B_GRPO.ipynb) | RL (GRPO) | Qwen2.5 GRPO with custom Python verifiable reward functions |
| [unsloth__Advanced_Llama3.1_3B_GRPO_LoRA.ipynb](unsloth__Advanced_Llama3.1_3B_GRPO_LoRA.ipynb) | RL (GRPO + LoRA) | Advanced GRPO + LoRA reward design and rollout tuning |

## 2. Hugging Face TRL (`huggingface/trl`)

| Notebook | Topic | Why it helps this build |
|---|---|---|
| [trl__grpo_sql_agent.ipynb](trl__grpo_sql_agent.ipynb) | RL (SQL GRPO) | Official TRL GRPO example targeting SQL execution/verification |
| [trl__grpo_qlora.ipynb](trl__grpo_qlora.ipynb) | RL (GRPO + QLoRA) | Official TRL GRPO with 4-bit QLoRA (matches Section 7.2 OOM fallback #4) |
| [trl__sft_qlora.ipynb](trl__sft_qlora.ipynb) | SFT + QLoRA | Official TRL `SFTTrainer` + QLoRA fallback reference |

## 3. Hugging Face Cookbook (`huggingface/cookbook`)

| Notebook | Topic | Why it helps this build |
|---|---|---|
| [hf_cookbook__fine_tuning_code_llm_on_single_gpu.ipynb](hf_cookbook__fine_tuning_code_llm_on_single_gpu.ipynb) | Single-GPU Code SFT | Single-GPU code LLM fine-tuning (LoRA/QLoRA memory hygiene) |
| [hf_cookbook__fine_tuning_llm_grpo_trl.ipynb](hf_cookbook__fine_tuning_llm_grpo_trl.ipynb) | RL (GRPO) | End-to-end GRPO post-training workflow with TRL |
| [hf_cookbook__trl_grpo_reasoning_advanced_reward.ipynb](hf_cookbook__trl_grpo_reasoning_advanced_reward.ipynb) | RL (Custom Rewards) | Structuring custom multi-signal verifiable reward functions in TRL |
| [hf_cookbook__agent_text_to_sql.ipynb](hf_cookbook__agent_text_to_sql.ipynb) | Text-to-SQL | Text-to-SQL prompting, schema presentation, and execution patterns |

## 4. Hugging Face Courses & PEFT (`notebooks`, `smol-course`, `peft`)

| Notebook | Topic | Why it helps this build |
|---|---|---|
| [hf_course__ch13_grpo_finetune.ipynb](hf_course__ch13_grpo_finetune.ipynb) | RL (GRPO) | Concise HF LLM Course Ch. 13 GRPO walkthrough (Section 8D) |
| [hf_notebooks__qlora_peft_4bit_bnb.ipynb](hf_notebooks__qlora_peft_4bit_bnb.ipynb) | QLoRA (`bitsandbytes`) | Official PEFT + 4-bit NF4 `BitsAndBytesConfig` setup (Section 7.2 / 8B) |
| [hf_smol_course__finetune_sft_peft_lora.ipynb](hf_smol_course__finetune_sft_peft_lora.ipynb) | SFT + LoRA | Clean `SFTTrainer` + PEFT LoRA workflow (Section 8A/8B) |
| [hf_smol_course__load_lora_adapter.ipynb](hf_smol_course__load_lora_adapter.ipynb) | LoRA Adapters | Saving, reloading, and validating PEFT LoRA checkpoints (for `E1 -> E1b/E2/E3`) |
| [hf_smol_course__dpo_finetuning_example.ipynb](hf_smol_course__dpo_finetuning_example.ipynb) | Post-Training (DPO) | Offline preference alignment contrast with online RLVR (Section 8E) |
| [hf_peft__lora_clm.ipynb](hf_peft__lora_clm.ipynb) | Causal LM LoRA | Pure PEFT causal LM LoRA training loop without high-level wrappers |
| [hf_peft__lora_merging.ipynb](hf_peft__lora_merging.ipynb) | LoRA Merging | Adapter merging and multi-adapter evaluation patterns |
