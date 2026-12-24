# Verifier-Aware Post-Training for Reliable Analytical SQL

**A two-week research-engineering and learning project**  
**Working repository name:** `verified-sql-posttraining`  
**Planning date:** December 22, 2026  
**Status:** Proposed study; no experimental results yet.  
**Execution target:** One desktop NVIDIA GeForce RTX 5070 Ti (16 GB GDDR7), Windows + WSL 2 + Docker; no second GPU or institutional GPU required.  
**Compute envelope:** 20 GPU-hours target; 30 GPU-hours hard planning cap; sequential jobs, one GPU. Runtime and peak-memory estimates are planning assumptions to be replaced by measured pilot data.

## 1. Objective and portfolio rationale

Build, train, and evaluate a small open-weight language model that translates natural-language analytical requests into SQL. The primary question is not whether an LLM can write SQL, nor whether fine-tuning improves a benchmark. It is whether a more discriminating, executable reward can teach the model to produce queries whose correctness survives changes in the underlying data.

This is deliberately adjacent to applied research on trustworthy enterprise data analysis, execution-grounded reasoning, and agent reliability. It builds on Shreyas's prior experience with NL-to-SQL, multi-agent analytics, reproducible evaluation, self-hosted models, and GPU infrastructure, while introducing the missing portfolio evidence: model-level supervised and reinforcement post-training. The project is independent of proprietary VTTI/VDOT data, code, and evaluation fixtures unless separate authorization is obtained.

The final artifact should be a small but rigorous research repository, not a chatbot, a generic fine-tuning notebook, or a claim of state-of-the-art SQL accuracy. A negative result is valuable if the experiments are reproducible and the failure modes are quantified.

### Research questions

- **RQ1 — Adaptation:** Does supervised fine-tuning (SFT) improve valid SQL generation and execution accuracy over a frozen instruction-tuned model?
- **RQ2 — Post-training:** Given the same SFT checkpoint, does reinforcement learning with verifiable rewards (RLVR) improve out-of-distribution semantic reliability over additional SFT?
- **RQ3 — Reward validity (primary):** Does a reward requiring correct results on several schema-preserving data instances reduce accidental correctness relative to a single-instance execution reward, holding the training setup constant?
- **RQ4 — Cost:** How much extra verifier computation, GPU time, and training-sample complexity are required for any reliability improvement?

Hypothesis: single-instance execution rewards may encourage superficially successful queries that omit predicates, use the wrong join, or aggregate at the wrong grain. More discriminating verification may improve performance on independently perturbed instances, but may also make rewards sparser and slow learning. Neither the direction nor magnitude is assumed.

## 2. Research positioning and novelty guardrails

| Prior work | Relevance | What this project studies instead |
|---|---|---|
| Arctic-Text2SQL-R1 [1] | Demonstrates strong SQL post-training with execution-based RL rewards and supervised initialization. | Small compute, matched-budget baseline comparisons, and robustness beyond a single database state. |
| Zhong, Yu & Klein (2020) [2] | Evaluates SQL semantic correctness with distilled test suites of database instances. | Use a controlled instance suite both as a training reward and as an independently generated evaluation stress test. |
| Thinking Machines Lab (2026) [3] | Directly studies inaccurate execution rewards; adds bounded semantic checking and rule-based grounding rewards. | Reproduce the underlying false-positive problem at small scale, comparing a simple test-suite verifier rather than claiming the idea of improving rewards is new. |
| Rai, Singh & Aggarwal (2026, preprint) [19] | **Closest prior work.** Pays the RL reward only if results match on hidden code-generated database copies. In one synthetic schema, a 3.35B model, 60 GRPO steps and 3 seeds, the stricter reward did not improve in-domain accuracy. | Replicate and extend: held-out schema family, continued-SFT control (E1b) and BIRD evaluation. The multi-database reward is not claimed as new. |
| ReViSQL (2026, preprint) [20] | Uses bounded equivalence checking (VeriEQL) to down-weight execution-matched but non-equivalent queries during RL. Same authors as [3], so not independent confirmation. | Use extra fixtures rather than a formal verifier. |
| FLEX (2024, preprint) [21]; SpotIt+ (2026, preprint) [22] | Show that single-database execution accuracy can misjudge queries, using an LLM judge and bounded verification respectively. | Report suite accuracy and accidental-match rate; passing a suite is not proof of semantic correctness. |
| Jin et al. (2026, preprint) [23] | Reports high annotation error rates in BIRD Mini-Dev (measured before the 2026 revision of the dataset). | Treat Test A labels as imperfect and report it separately from the controlled suite. |
| TrustSQL and PRACTIQ [4,5] | Address abstention, ambiguous requests and unanswerable questions. | Optional follow-on on selective answering; the primary two-week experiment uses answerable questions. |
| GRPO / DeepSeekMath [6] | Provides the group-relative RL optimization method. | Apply it to a verifiable analytical domain rather than a math benchmark. |

This is a research-aligned replication and extension, not a verified novel scientific contribution. A focused literature review should be revisited before any publication or novelty claim. Random or targeted data perturbations are counterexamples to query equivalence, not a proof of equivalence or a causal counterfactual analysis.

## 3. Technical scope and model selection

**Core task:** one-turn generation of a single read-only SQLite SELECT statement (including permitted CTEs), given a natural-language question, complete relevant schema, and standardized evidence/definitions. The model never sees gold SQL, expected output, private reward fixtures, or evaluator internals at inference time. The model emits SQL only, using the same instruction and output format for every experimental condition.

**Primary model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` [7]. Keep this checkpoint for every primary arm: the 1.5B model provides a realistic opportunity to complete SFT and two on-policy RL arms within 16 GB. It is pretrained and already instruction-tuned, not an unadapted base model. A 3B–4B model is a separate follow-on, preferably QLoRA and a new matched experiment rather than an in-sprint substitution. Do not assume that a 7B/14B checkpoint that fits for inference also fits for GRPO.

**Stack:** WSL 2 Linux environment with Docker GPU passthrough; PyTorch CUDA build supporting Blackwell (SM 12.0), Transformers, PEFT, Hugging Face TRL, `datasets`, SQLite, SQLGlot, `pytest`, YAML configs and JSONL logs. Start with BF16 LoRA, gradient checkpointing and one in-process Transformers policy for generation and training. QLoRA is the measured-memory fallback (quantization adds its own kernel/version and numerical confound); vLLM, FlashAttention extensions, fused custom kernels, DeepSpeed, FSDP, Kubernetes and multi-GPU infrastructure are deliberately excluded from the initial environment. Docker captures dependencies but does not guarantee a supported GPU driver or kernel, so validate before training.

### Hard scope limits

- Read-only SELECT; no SQL mutation or arbitrary Python execution.
- A single policy and reward environment. Multi-turn repair is a stretch extension.
- SQL correctness and robustness, not natural-language explanations or answer style.
- Three or four meaningful training comparisons, not a hyperparameter sweep.
- Two directly measurable outcomes: conventional execution correctness and robust-instance correctness. Support with cost and failure analysis.

## 4. Why the verifier matters: motivating example

Consider a public-style fleet analytics schema:

```sql
CREATE TABLE segments (
    segment_id INTEGER PRIMARY KEY,
    road_class TEXT NOT NULL
);
CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    severity TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);
CREATE TABLE exposure (
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    year INTEGER NOT NULL,
    vehicle_miles REAL NOT NULL,
    PRIMARY KEY(segment_id, year)
);
```

Question: How many severe incidents occurred on each arterial segment in 2025, including segments with zero severe incidents?

Gold query uses a LEFT JOIN with severity/year predicates in the join and counts non-null incident IDs. A candidate query uses an INNER JOIN. If every arterial segment in one snapshot has at least one severe incident, both answers are identical. Add an arterial segment without a severe incident in a constraint-valid second snapshot and their results diverge.

| Candidate | Snapshot A: all segments have an incident | Snapshot B: one segment has none | Single-instance reward | All-instance reward |
|---|---|---|---:|---:|
| Correct LEFT JOIN | Match | Match | 1 | 1 |
| Wrong INNER JOIN | Match | Mismatch | 1 | 0 |
| Wrong count / predicate | May match | Mismatch | Depends on A | 0 if a mismatch is exposed |

Other failure families: duplicate dimension matches that inflate sums; ratio-of-sums versus average-of-ratios; dropped date/category filters; NULL handling; incorrect tie behavior; denominator mismatch; wrong grain after one-to-many joins; fixed constants and empty results. These are realistic enterprise analytics mistakes, not merely syntactic SQL errors.

## 5. Data and experimental design

Use two complementary sources. A benchmark anchors the work in real-world workloads; controlled schema families make otherwise hard-to-identify verifier errors measurable.

### 5.1 Public benchmark

- Use BIRD filtered training data [8] (6,601 labeled examples, 69 training database IDs in the published viewer). Download the corresponding official SQLite databases separately.
- Use a reproducible subset: target 1,000–1,500 valid, SELECT-only training examples across multiple training databases. Filter out impossible/ambiguous golds, unsupported SQL operations, timeouts and context overflow; publish counts for every filter. Tokenize with the pinned model's exact chat template before freezing splits; use a default formatted prompt cap of 1,280 tokens plus up to 256 generated SQL tokens (1,536 total) for BIRD/SFT. Controlled RL uses a tighter 1,024-token prompt cap plus 256 completion tokens. Exclude records exceeding a cap with a documented reason rather than silently dropping relevant schema columns or truncating gold SQL. Report the compatible benchmark subset and excluded-task coverage; long-context BIRD tasks are not covered by this compute-limited design.
- Reserve multiple training database IDs for validation, not random question-level splits that reuse every schema. Ensure no BIRD official dev database appears in training.
- Use BIRD Mini-Dev 2026 [9], SQLite SELECT tasks only, as an independent final benchmark. Start with a preselected stratified subset of 100–200 questions for practical iteration; use the whole verified compatible split as a stretch. Freeze the IDs before inspecting test model results. Do not use Mini-Dev for training, prompt tuning or checkpoint choice. Report exact dataset revision and sample size.
- Public benchmark contamination from upstream model training cannot be ruled out. Treat this as a standardized benchmark, not proof that a model has never encountered its contents.
- Respect model and data licenses: the BIRD filtered data lists CC BY-SA 4.0; review the licenses of underlying databases before publishing any data. Release code, download/prep instructions, IDs, independently generated fixtures, and allowed artifacts rather than redistributing source databases blindly.

### 5.2 Controlled relational stress benchmark

Construct independent, synthetic but realistic relational workloads. Target 3–4 small schema families: fleet/transit operations, retail, maintenance/logistics, and one additional domain if time allows. At least one schema family must be held out entirely; include a held-out template family or composition pattern within known schemas as a second generalization axis. All simulated data is clearly labeled; do not imply institutional or real-world origin.

Each task comprises a question, a schema+definitions contract, deterministic gold SQL, task family, and a set of constraint-valid database instances. Generate with reproducible seeds and enforce foreign keys, units, time semantics and non-negative denominators as relevant. Use the same input schema and unchanged question across variants; only database contents change. Do not perturb facts that contradict the question's literal assumptions. Test templates by intentionally constructing wrong-query mutations and verifying that the suite can distinguish them.

Core controlled patterns: filtered aggregate, temporal group-by, LEFT versus INNER JOIN, event count vs distinct entity count, join-grain error, rates/weighted averages, NULLs, and top-k with explicit ties/ordering. Aim for 300–500 controlled SFT examples, a frozen pool of 150–250 separate RL prompts (a preselected shared 120-prompt training sequence is the default budget), 80–120 validation, and 150–250 final test tasks. Initial primary SFT combines 1,000–1,500 BIRD examples and 300–500 controlled demonstrations, about 1,300–2,000 total after filtering. These are planning targets, not a promise of independent sample sizes; many generated tasks share structural families. It is better to use fewer well-verified templates than many near-duplicates.

For each training task, generate one base instance plus two targeted/random valid variants. For final testing, generate five or more independent variants using disjoint seeds and, where possible, perturbation templates not used in training. Never let RL see test variants, test task IDs or gold answers as prompt components. A single task's variants all remain in one split. Record all dataset hashes. Reserve a fixed set of adversarial instances for final testing.

### 5.3 Split policy

| Split | Intended use | Isolation |
|---|---|---|
| SFT training | Gold demonstrations | Training BIRD DB IDs + controlled training schemas/templates |
| RL training | Gold SQL available only to the reward evaluator | Controlled training prompts disjoint from SFT exact tasks; select BIRD only as a shared auxiliary corpus if needed |
| Validation | Model size/prompt/reward pilot, checkpoint selection | Independent DB IDs or held-out template/fixture seeds; use same validation objective for all runs |
| Test A | BIRD conventional execution accuracy | Official dev-only IDs locked at start |
| Test B | Controlled robust-instance accuracy and failure analysis | Held-out schema family + unseen templates/compositions; independent fixtures |

For the primary RL comparison, both reward arms must use exactly the same RL prompt IDs, source-instance distribution, initial SFT weights, generation limits, optimizer setup, update budget, and evaluation schedule. The held-out test evaluates both single-instance and suite correctness for all checkpoints. Additional SFT uses the same RL prompts plus their gold SQL, with its own stated compute budget. This control distinguishes an effect of RL from merely exposing the model to more tasks.

### 5.4 Dataset record contract

```json
{
  "task_id": "fleet_00123",
  "split": "rl_train",
  "schema_family": "fleet",
  "template_family": "left_join_zero_count",
  "question": "...",
  "schema_text": "...",
  "evidence": "...",
  "gold_sql": "SELECT ...",
  "fixture_ids": ["base_123", "train_123_v1", "train_123_v2"],
  "result_contract": {"ordered": false, "numeric_tolerance": 1e-6},
  "source": "synthetic",
  "generator_version": "v0.1",
  "seed": 123
}
```

## 6. Implement the verifier before training

Write a deterministic `evaluate_sql(candidate, task, fixtures)` that returns parse validity, execution validity, per-fixture outcome, elapsed time, reason code, and aggregate reward. Precompute and cache gold answers for every fixture; verify repeatability. Do not reward a query solely because it executed without error.

1. Strip only the agreed wrapper (if permitted), parse exactly one statement, allow read-only SELECT/CTE, reject DDL/DML, PRAGMA, ATTACH, external loading and multiple statements. Use both parser and database authorizer; never rely on a string prefix alone.
2. Execute in a separate restricted process, against a read-only copy or immutable database; no network, proprietary data or credentials. Use a deadline, SQLite progress handler or parent-process termination, row/memory limits, and safe temporary paths. Fail closed on malformed candidates.
3. Compare results with an explicit contract: compare multisets when ordering is not requested, preserve duplicate multiplicity, compare ordered sequences when ordering is part of the task, normalize NULL and numeric types explicitly, and apply declared absolute/relative numeric tolerance. Enforce expected output shape. Use deliberate handling of nondeterministic time/function calls and tie semantics. Log timeouts separately from mismatches.
4. Never expose expected rows, gold SQL, fixture seeds, or numeric reward details in the inference prompt. Training uses a scoring function internally; evaluation uses independent fixtures. Do not feed a database execution result back into the policy in the core single-turn experiment.

### Reward arms

Let `M(q,d)` be 1 iff a candidate query q passes parse, safe execution and result comparison on fixture d. Otherwise 0.

- **R1 single:** `M(q, d0)` where d0 is the base instance.
- **R2 suite:** `min(M(q,d0), M(q,d1), M(q,d2))` (all must pass). This preserves the binary reward range and isolates the use of extra fixtures.
- **R3 optional dense:** `mean(M(q,d0), M(q,d1), M(q,d2))`. This introduces partial credit and changes reward sparsity; run only as an explicitly separate ablation.

Keep invalid, dangerous, timeout, and semantically wrong outputs at zero for the primary comparison. Avoid arbitrary format bonuses or speculative judge scores. A suite that fails to expose a wrong query is imperfect; passing it means only that no implemented test exposed the error.

### Verifier tests

At least 20–30 automated regression tests, including equivalent SQL phrasing, wrong LEFT/INNER JOIN, dropped predicate, `COUNT(*)` vs `COUNT(col)`, duplicate rows, NULL, unordered results, top-k, floating values, constants that accidentally match, empty-result matches, SQL injection/multi-statements, timeout, and forbidden writes. Include an intentionally wrong query that passes the first snapshot but fails a second as a permanent regression test.

Apply targeted mutations to verified gold SQL. Measure what fraction of injected mistakes pass R1 and fail R2; this is a diagnostic of verifier discriminatory power, not a model metric. Manually inspect 15–25 discrepant examples. Mutation validity must be checked because not every syntactic mutation changes semantics.

## 7. Training experiments and execution protocol

| Run | Checkpoint / data | Optimization | Purpose |
|---|---|---|---|
| E0 | Frozen instruction-tuned model | None | Baseline before training |
| E1 | E0 + SFT demonstrations | LoRA SFT | Establish adaptation baseline |
| E1b | E1 + same RL prompts with gold SQL | Continued SFT | Additional-data control |
| E2 | E1 + RL prompts, R1 | GRPO | Conventional RLVR baseline |
| E3 | E1 + identical RL prompts, R2 | GRPO | Primary verifier-quality experiment |
| E4 (stretch) | E1 + identical prompts, R3 | GRPO | Is dense partial credit useful? |

Also log an inference-only best-of-4 oracle pass rate on a small validation subset with the same frozen and SFT models (not a deployable selector; the gold verifier is only available for study). It reveals whether useful correct rollouts already exist before RL. An optional prompt-only stronger baseline may be added if time remains; don't compare a large API model with the 1.5B model as if only training changed.

### 7.1 Single-GPU training configurations (first reproducible implementation)

Treat the following as **pilot candidates, not measured safe limits or optimized parameters**. Resolve and lock exact installed package versions and model revision at Day 1; validate each configuration against the pinned TRL API before opening a full run. YAML is the repository's configuration contract; the loader maps trainer-specific names to SFTConfig and GRPOConfig and validates values rather than blindly forwarding every key. No full-parameter training.

| Parameter | E1 SFT | E1b continued SFT | E2 / E3 GRPO |
|---|---|---|---|
| Checkpoint | Frozen Qwen 1.5B instruct | Exact selected E1 adapter | Exact same selected E1 adapter copied independently |
| Frozen base | BF16 | BF16 | BF16 |
| LoRA | rank 16, alpha 32, dropout 0.05 | Same adapter and target modules | Same adapter/targets; disable dropout consistently for both RL arms |
| LoRA modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | Same | Same |
| Optimizer | AdamW (torch, no fused kernel initially) | AdamW, new optimizer | AdamW, new optimizer |
| Learning rate | 1e-4, cosine | 5e-5, cosine | 1e-5, constant |
| Training microbatch | 1 sequence | 1 sequence | 1 completion sequence |
| Gradient accumulation | 8 | 8 | 4 |
| Effective optimizer batch | 8 supervised examples | 8 supervised examples | 4 completions for one prompt group |
| Length | 1,536 total token cap | Same, use RL prompt IDs + their gold | 1,024 formatted prompt + 256 generated completion tokens |
| Updates | 1 epoch, about 163–250 optimizer steps at 1,300–2,000 examples | 1 epoch over exact selected RL prompts; ~15 updates for N=120 | Target 120 steps/arm; pilot may lock 60–120; 4 rollouts/prompt |
| Precision / memory | BF16, gradient checkpointing, SDPA, no packing initially | Same | Same, generation uses KV cache only during rollout |
| Warmup / clipping | 3% warmup, max_grad_norm=1.0 | 3%, 1.0 | 5 updates (or shorter if pilot budget changes), 1.0 |
| Checkpoints | end and every 50 steps | end | every 30 steps and end |
| Seed | 42 | 42 | 42; shared prompt order and generation seed policy |

Use the following concrete starting configs. Keep E0 evaluation, SFT and RL prompt templates identical; for SFT use a prompt-completion dataset with completion_only_loss=True (not full-prompt loss), validate labels and EOS manually. Qwen chat templates may not expose assistant masks in all versions; do not assume assistant_only_loss works without testing. Do not pack different SQL tasks in the first run. Record actual rendered token lengths, pad side, EOS and truncation policy; evaluation uses fixed decoding (greedy, same 256-token SQL cap) and no verifier reranking, except for the explicitly labeled oracle diagnostic.

```yaml
# configs/model_5070ti.yaml (project-level settings)
model_id: Qwen/Qwen2.5-Coder-1.5B-Instruct
revision: PIN_ON_DAY_1
dtype: bfloat16
attn_implementation: sdpa
device: cuda:0
trust_remote_code: false
quantization: none
lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  bias: none
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  task_type: CAUSAL_LM
prompt_cap_sft: 1280
prompt_cap_rl: 1024
completion_cap: 256
seed: 42
```

```yaml
# configs/sft_5070ti.yaml (SFTConfig candidate)
num_train_epochs: 1
max_length: 1536
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 0.0001
lr_scheduler_type: cosine
warmup_ratio: 0.03
optim: adamw_torch
weight_decay: 0.0
max_grad_norm: 1.0
bf16: true
fp16: false
gradient_checkpointing: true
gradient_checkpointing_kwargs: {use_reentrant: false}
completion_only_loss: true
packing: false
logging_steps: 10
save_steps: 50
save_total_limit: 2
report_to: none
seed: 42
# E1b overrides: learning_rate=0.00005;
# load E1 adapter trainable; 1 epoch over selected RL task IDs with gold SQL.
```

```yaml
# configs/grpo_5070ti.yaml (TRL 0.26.1 GRPOConfig candidate)
max_steps: 120
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
num_generations: 4
generation_batch_size: 4
max_completion_length: 256
temperature: 0.8
top_p: 0.95
top_k: 0
learning_rate: 0.00001
lr_scheduler_type: constant_with_warmup
warmup_steps: 5
optim: adamw_torch
weight_decay: 0.0
max_grad_norm: 1.0
bf16: true
fp16: false
gradient_checkpointing: true
gradient_checkpointing_kwargs: {use_reentrant: false}
disable_dropout: true
use_vllm: false
num_iterations: 1
epsilon: 0.2
beta: 0.0
loss_type: dapo
scale_rewards: group
mask_truncated_completions: false
logging_steps: 5
save_steps: 30
save_total_limit: 3
report_to: none
seed: 42
# Separate reward config: single (E2) or suite (E3)
# Filter fully rendered prompts <= 1024 tokens before training.
# Do not set steps_per_generation simultaneously with generation_batch_size.
```

**Interpretation:** with one process, microbatch 1, accumulation 4, G=4, generation batch 4 and one iteration, expect one group of four sampled SQL completions and one optimizer update per prompt, ~480 sampled completions per 120-step arm. In TRL the generation batch must satisfy grouping and divisibility constraints; confirm the actual sampler yields four responses to the *same* prompt, not four distinct prompts, and log actual unique prompts, groups, and rollouts. No second policy process or vLLM server. Use DAPO token-normalized GRPO loss explicitly, with group-normalized rewards, clipping epsilon 0.2 and no KL penalty (beta=0), a deliberate memory-conscious design that removes the need to keep a separate reference model. Without KL, monitor drift in validation quality and output behavior; this is not a faithfulness constraint. A KL-regularized repeat is optional only with an explicitly identified E1 reference policy and memory headroom. Discuss differences from original GRPO in the theory notebook. Both RL arms use identical optimizer and data order; their reward is the only treatment. Do not use final-test outcomes to choose any settings.

### 7.2 VRAM strategy and explicit pilot gates (16 GB shared desktop GPU)

The 5070 Ti has 16 GB GDDR7 [14]; Windows desktop and other GPU processes may consume some accessible capacity. The BF16 frozen 1.5B base is approximately 3.0 GB decimal (2.8 GiB) just for parameters. That excludes embeddings/allocator overhead, adapter gradients/optimizer states, attention activations, logit/softmax buffers, rollout KV cache and temporary tensors. Peak memory estimates are **unverified planning bands**, not additive guarantees:

| Stage | Estimated process peak (GiB) | Control |
|---|---:|---|
| Frozen BF16 inference / E0, batch 1–2 | 4–7 | Greedy evaluation in batches of 1–2; no train state |
| E1/E1b BF16 LoRA | 6–11 | Microbatch 1, 1,536 total tokens, checkpointing |
| E2/E3 in-process GRPO, generation group 4 | 8–13.5 | One policy; no reference model/vLLM process; 1,280 total tokens in controlled rollout |
| QLoRA fallback | Measure; weight storage lower, non-weight memory remains | NF4 4-bit, double quantization, BF16 compute; verify bitsandbytes kernels on SM 12.0 |

Aim to keep **whole-device peak usage under ~13–14 GiB** including the Windows display load, with at least ~1.5–2 GiB free headroom at the long-prompt/long-completion worst case. Measure both torch.cuda.max_memory_allocated(), max_memory_reserved() and device-level GPU memory; these are different quantities. Log host RAM/swap, GPU power/utilization, elapsed wall time, token counts, GPU temperature, peak/steady memory and OOMs. Use nvidia-smi sampling where WSL exposes metrics; use Windows-side monitoring if a field is unavailable. Do not launch another GPU service, game or concurrent training run; check the idle baseline before every run.

**Preflight:** run one real longest-format mini-batch forward/backward; inspect trainable parameters, finite loss and gradients, prompt masking, actual memory and checkpoint reloading. Assert finiteness of losses and verify a changed adapter parameter. Then complete a 5–10 optimizer-update GRPO pilot for **both** rewards from fresh E1 copies on training/validation-only tasks, including maximum-length examples. Verify group sizes, correctness of reward metadata, identical prompt order, no forbidden SQL, actual rollout throughput, saved/reloaded adapters and reward variation. Exercise a resume from a checkpoint; save both adapter and optimizer state when resume is intended. Restart production runs from E1, never from pilot-trained checkpoints.

**Sparse reward gate:** before RL, sample four completions each for 30–50 validation-only prompts with E1; compute both rewards from the *same* completions. Report all-success/all-fail/mixed group fractions under each reward and the number of R1 false positives exposed by R2. As a pragmatic trigger, if fewer than about 10% of groups have nonzero variance under either reward, inspect sample quality and improve shared SFT or use a fixed training-only solvability curriculum before full training. Do not filter prompts differently between E2/E3. If no meaningful signal survives, report the verifier audit and pilot as a negative/inconclusive RL result; do not substitute a different hypothesis.

**OOM / instability fallback order (apply before full runs, identically across arms):**

1. Close other GPU processes; lower the evaluation batch to 1; ensure the reference model is not loaded, no vLLM and no duplicated base weights. Verify SDPA, checkpointing, BF16 and no accidental full-model gradients. Retest peak.
2. Reduce formatted context cap for all affected runs to 1,024 total (e.g., 768 prompt + 256 completion), regenerate a shared eligible manifest and preserve complete schema/gold correctness. Log excluded cases. Shorten completion cap to 192 only if validation shows SQL fits; otherwise retain 256.
3. Reduce training/generation configuration if necessary: G=2, generation batch=2, microbatch=1, accumulation=2, preserving one group/update. This changes reward estimation and rollout count and must be reported as a redesigned matched experiment. G=4 is the preferred plan; no silent per-arm changes.
4. If BF16 still exceeds headroom, consider standard PEFT QLoRA: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16), PEFT prepare_model_for_kbit_training, and LoRA rank 16 (rank 8 only if shared before experiments). Re-run E1/E1b/E2/E3 with one common quantization path; confirm CUDA/SM 12.0 bitsandbytes support, meaningful generation and adapter reload first. QLoRA is not the default because BF16 avoids a quantization confound.
5. If stable G=4/2 RL cannot be established within the allocated pilot time, stop. Deliver E0/E1/E1b and verifier diagnostics plus paired pilots if possible; record the resource/implementation limitation.

**Reproducibility:** lock one seed for all primary runs and replication seed 43 for key comparison only if compute remains. Save image digest, dependency lock, actual model revision, configs, dataset/fixture manifests, fixed sampled prompt ID sequence, git commit, queue and checkpoint logs, adapters and optimizer state for resume, evaluation predictions, and model card. Compare matched-final-step checkpoints first and best-validation checkpoints separately using the same criterion (robust validation accuracy, tie-break by step/compute). Never choose by final test.

### 7.3 Compute and wall-clock budget

No rented GPU required; this is a sequential, local 20-GPU-hour target / 30-GPU-hour cap. GPU-hour = one training/evaluation process reserving the one GPU for one elapsed hour (include rollout/verifier waiting). CPU-only preparation/verifier tests are recorded separately. Do not confuse time-to-token with end-to-end GRPO time, which includes generation, scoring, policy forward/backward and logging.

| Work package | Initial sizing | GPU-hours reserved (planning) |
|---|---|---:|
| GPU/container smoke, learning micro-exercises, E1/E2/E3 pilots | BF16 matmul, SFT step, 5–10 steps each reward, sparse-reward diagnostic | 3.0 |
| E0 baseline + validation oracle sampling | Frozen held-out validation and diagnostic prompts | 1.5 |
| E1 SFT | 1,300–2,000 examples × 1 epoch; microbatch 1 / accum 8 | 3.0 |
| E1b continued SFT | 120 selected RL prompts + gold; one epoch | 1.0 |
| E2 single-instance GRPO | 120 updates × 4 generated SQL candidates = ~480 rollouts | 4.0 |
| E3 suite GRPO | Same ~480 rollouts; 1–3 fixture checks per candidate, fail-fast | 4.0 |
| Locked final evaluation of E0/E1/E1b/E2/E3 | 100–200 BIRD + 150–250 controlled tasks per checkpoint (~1,250–2,250 generations) | 3.0 |
| **Nominal reserved total** | One GPU, sequential | **19.5** |
| Contingency / optional replicate capacity | OOM/config rerun, longer evaluation; second matched seed only if both arms fit | **10.5 maximum** |
| **Hard constraint** | Stop or rescope before overrunning | **30.0 GPU-hours** |

Sizing estimates: at an illustrative mean 600–900 total tokens per SFT record, 1,300–2,000 records yield ~0.78–1.80M supervised processed tokens per epoch (not all are loss-bearing); benchmark measured tokens/sec rather than assuming a device benchmark. For each 120-step GRPO arm, 480 candidates × 100–180 mean completion tokens is ~48k–86k generated tokens (upper completion cap 122,880), plus repeated prompt processing, re-scoring and gradients. A conservative 4-hour reservation is ~120 sec/optimizer step; if the pilot measures 20–60 sec/step, 120 steps would take ~40–120 min plus startup/checkpointing, not 4 hours. These are scenario calculations, not measured 5070 Ti performance.

R1 needs at most 480 candidate database executions/arm at target; R2 at most 1,440, with cached gold results and optional short circuit on failure. To fairly diagnose verifier quality, compute all fixture outcomes on a small audit sample and on independent test; run the normal production R2 reward fail-fast and record actual fixture check counts and CPU seconds. Use a bounded CPU worker pool (e.g., 2–4 worker processes) only after correctness; verify timeout and row caps. Avoid repeated DB creation or unbounded process spawning during RL.

**Budget recalibration after pilot:** measure median and p95 elapsed seconds per optimizer update (exclude warmup separately), generated tokens/sec and actual end-to-end step time in both reward pilots. Reserve 25% slack. Let H be the smaller remaining per-arm allocation (usually 4 hours); set the shared budget to min(120, floor(3600 * H / (1.25 * max(median_step_R1, median_step_R2)))). Include startup and validation overhead in H. Require at least 60 shared optimizer updates for a main comparison; below that call it a paired pilot, not a definitive training comparison. Lock the exact common prompt sequence and count before E1b and E2/E3 run. An equal-step comparison is not strictly equal-compute because verifier CPU costs/generation lengths vary; report actual GPU-hours/tokens in addition to step count. Protect E2/E3 symmetry over optional E4 or a larger model. Reallocate contingency only after measuring actual time and before touching final test.

**Cash cost:** GPUs are already owned, so incremental cloud spend target USD 0 (apart from network/storage already available). Illustrative all-system draw 0.25–0.45 kW during these jobs, at an assumed $0.15–$0.20/kWh, gives ~4.9–8.8 kWh (~$0.73–$1.76) for 19.5 hours and 7.5–13.5 kWh (~$1.13–$2.70) for 30 hours. This excludes CPU-only development time, idle usage, cooling and hardware wear; replace assumptions with wall-meter measurement and your actual electricity tariff. The board's TGP is not whole-system wall power. Keep ~50–100 GB free in WSL/Docker storage for images/cache, dependency builds, public databases, generated fixtures and intermediate checkpoints; measure actual BIRD download footprint and reserve extra storage if needed. Avoid unnecessary model copies or full-weight merges.

**Decision priorities:** verifier quality and data isolation; clean E0/E1; paired E2/E3 with same initialization and fixed training budget; continued SFT control; robust final evaluation; then replication or dense-reward ablation if both time and resources permit. E1b uses a small one-epoch matched-data baseline, not equal optimizer steps; disclose exact compute difference. If the original budget is exceeded, reduce shared RL steps (not one arm alone) before reducing essential evaluation or changing reward definitions.

### Key model-monitoring signals

- SFT: training and validation loss, learning rate, gradient norm, tokens/sec, memory, assistant-only label masking, and examples before/after.
- GRPO: reward mean and variance, proportion of groups with no reward variance, success by difficulty, KL versus reference (if enabled), policy ratio/clipping statistics where available, entropy, completion length, truncation, invalid SQL and timeouts, rollout throughput, GPU memory.
- Distinguish optimization progress (reward rising) from genuine final-test robustness. A reward increase with a shrinking coverage or deteriorating independent test performance is a project finding, not success.

## 8. Theory syllabus and hands-on demonstrations

The intent is to understand mechanisms well enough to modify and debug the training stack rather than only run trainer configuration files. Complete small exercises personally; use coding agents for boilerplate, environment setup and testing support.

### A. Autoregressive LLM and supervised fine-tuning

For a prompt x and answer y, the language model defines `p(y|x) = product_t p(y_t | x, y_<t)`. The SFT objective is mean negative log probability of target tokens, with prompt/pad tokens masked. Teacher forcing conditions each step on preceding gold tokens; evaluation instead conditions on generated tokens. Understand tokenization, causal attention, logits, softmax, cross-entropy, batching, truncation, and EOS. Explain why training loss and execution accuracy need not track each other.

**Exercise:** use a tiny causal model or the chosen Qwen checkpoint with one batch. Construct `input_ids`, `attention_mask`, and `labels`; mask prompt tokens with -100. Compute loss manually from shifted logits with PyTorch cross-entropy, compare to the library loss, call backward, inspect gradients. Verify that only intended parameters are updated. Check gradient accumulation against equivalent larger batches where possible.

### B. LoRA and QLoRA

For a frozen weight matrix W of shape `(d_out,d_in)`, LoRA learns `W' = W + (alpha/r) B A`, with A of shape `(r,d_in)` and B of shape `(d_out,r)`. A low-rank update trains `r(d_in+d_out)` parameters instead of `d_in*d_out`. Example: a 4096-by-4096 matrix with rank 16 needs 131,072 adapter parameters, 0.78% of the original matrix. QLoRA stores the frozen model in low-bit representation and trains adapters, reducing weight memory while retaining higher-precision computation where required [10,11].

**Exercise:** implement a small `LoRALinear` manually; compare parameter count, forward output, gradients and merged evaluation output. Measure memory for the real model and distinguish weights, gradients, optimizer states, activations and generation KV cache. Explain why low-bit weight storage does not guarantee rollout memory fits.

### C. Reinforcement learning for language models

A prompt is a context/state; generated tokens are actions; query completion has a scalar terminal reward. Objective: maximize expected reward under the policy, not differentiating through the database. REINFORCE uses a score-function gradient: `E[(R-b) grad_theta log pi_theta(y|x)]`, with a baseline b to reduce variance. Summing token log probabilities gives the sequence log probability. In SFT, the gold sequence is fixed; in on-policy RL the policy samples candidates, the verifier scores them, and the next update shifts their probabilities.

**Exercise:** implement REINFORCE on a small categorical policy with several discrete actions and known 0/1 reward. Plot evolution of action probabilities. Then compute log probabilities of actual sampled SQL completions and see how positive and negative advantages affect their gradients. This is a learning exercise, not the portfolio task.

### D. PPO and GRPO

PPO constrains updates through a clipped ratio of new-policy and old-policy probabilities; advantage estimates indicate better-than-expected actions. GRPO obtains a relative advantage from a group of completions instead of learning a separate critic [6,12]. With group rewards `[1, 0, 1, 0]`, mean = .5 and population standard deviation = .5; normalized advantages are approximately `[+1,-1,+1,-1]` (the exact numbers depend on sample vs population std and epsilon conventions). Identical rewards yield no relative signal. The probability-ratio clipping limits large one-step updates; optional KL regularization discourages departure from a chosen reference distribution. Know the difference between rollout policy, current policy and reference policy; implementations vary in normalization, token weighting, KL and clipping defaults.

**Exercise:** implement normalized group advantages, inspect ratios and a clipped surrogate on hand-computed values. Compare a hand calculation with outputs from the actual configured trainer. Inspect a real rollout group: question, sampled SQL, each fixture verdict, rewards, advantages and resulting update. Demonstrate one group where R1 is misleading and R2 changes the training signal. Then measure how frequently groups have nonzero reward variance in real training.

### E. RLVR and verification as supervision

RLVR replaces human preferences or a learned reward model with a task-specific deterministic scorer. It can optimize a non-differentiable objective, but the model adapts to the proxy, not necessarily user intent. Understand reward design, sparsity/credit assignment, proxy misspecification, reward hacking, distribution shift, selection bias, test contamination and generalization. Contrast SFT, DPO (offline preference pairs), RLHF (preference-based reward learning), and RLVR (programmatic rewards), recognizing that the optimizer and reward source are separate concepts.

**Exercise:** build single-instance and suite verifiers, then run mutated SQL against both. Explain both directions of failure: a false positive because a wrong query agrees accidentally, and a false negative because the result comparator mishandles ordering, duplicates or tolerance. Distinguish falsifying a query with a counterexample from proving equivalence for all possible databases.

### F. Experimental ML and analytical reliability

Understand shared initial checkpoints, isolation of treatment, compute/matched-data controls, held-out schema/template families, paired comparisons, bootstrap confidence intervals, clustered samples, learning curves, accuracy versus latency/throughput and risk/coverage. Synthetic task variants are correlated; don't treat the same task's five fixtures as five independent observations.

**Exercise:** calculate a paired delta and confidence interval using resampling at the task level, preferably clustered by database/schema or template family where enough independent clusters exist. Inspect a confusion table across test conditions and report category counts. Distinguish uncertainty over examples from variation across seeds; one run is not a multi-seed result.

## 9. Evaluation and plots

Pre-register the primary metric: **robust execution accuracy**, percentage of controlled held-out tasks whose candidate query is correct on *all* independent test instances. Report BIRD execution accuracy separately, not blended into an aggregate.

| Metric | Definition/use |
|---|---|
| Single-instance execution accuracy | Fraction of tasks passing the designated original snapshot |
| Suite execution accuracy | Fraction passing every hidden instance per task |
| Accidental-match rate | Among original-instance successes, fraction that fail at least one independent additional instance; denominator explicitly reported |
| SQL validity and execution error rate | Malformed, rejected, timed-out or non-executing queries |
| Failure-category rates | Tag joins, predicate, grain, NULL, aggregation, time, constants, result contract; use manual review for semantic labels |
| Robustness by shift | Separate held-out schema and held-out template/composition stress tests |
| Efficiency | Tokens, GPU-hours, walltime, peak memory, verifier CPU-time/rollout, completion length and inference latency |

Report paired E3 minus E2 primary metric, with uncertainty intervals and raw counts, E1b minus E1 and E2/E3 minus E1 as secondary comparisons. If possible, evaluate a second seed and show both. Do not make a significance claim based on tiny numbers of independent schema families. Do not report performance only on the verifier used to train each arm; all arms use the same final evaluation suite.

Suggested result figures (do not fill until measured):

1. Grouped bars: E0/E1/E1b/E2/E3 on BIRD execution accuracy AND controlled suite accuracy (distinct panels, same axes within panel).
2. Paired bars: original accuracy vs suite accuracy for each model; label accidental-match counts and denominators.
3. GRPO training curves: reward mean, group reward variance, validation suite accuracy vs generated tokens/updates for E2/E3.
4. Heatmap: performance by schema/template/perturbation family, with N per cell.
5. Cost-quality plot: robust accuracy versus GPU-hours and verifier time. Include examples of a query that original reward accepted and suite reward rejected.

## 10. Repository structure and engineering plan

```text
verified-sql-posttraining/
  README.md                 # project question, main findings, reproducibility
  LICENSE                   # project code; external assets separately documented
  pyproject.toml
  Dockerfile                # pinned CUDA/Blackwell-capable Linux training environment
  requirements.lock         # resolved and validated package versions
  .dockerignore
  configs/                  # model, SFT, GRPO R1/R2, eval
  data/                    # manifests, generated datasets; raw external files ignored
  src/verified_sql/
    data/prepare_bird.py
    data/generate_fixtures.py
    data/splits.py
    prompts.py
    verifier/parser.py
    verifier/executor.py
    verifier/compare.py
    rewards.py
    training/sft.py
    training/grpo.py
    training/preflight.py  # hardware and dataset-length gates; per-step memory/timing
    evaluation/evaluate.py
    evaluation/metrics.py
    analysis/plots.py
  tests/                   # verifier, leakage, fixtures, reward, dataset, smoke
  scripts/                 # GPU smoke, sequential run queue, monitor, resume, stage CLI
  notebooks/               # personal LoRA / REINFORCE / GRPO exercises
  artifacts/               # small results and example fixtures, not giant weights
  reports/                 # research note, model/data card, limitations
```

Use typed result objects, deterministic evaluation, machine-readable logs, and unit tests. Add CLI commands such as `prepare-data`, `generate-fixtures`, `audit-verifier`, `evaluate`, `train-sft`, `train-grpo --reward single|suite`, `compare-runs`, and a CPU-only `pytest`. Every training job should emit a manifest containing effective configuration and checkpoint path, measured VRAM, CUDA/SM capability, image digest, dependency lock, benchmark token throughput and end-to-end timing. CI should test verification without requiring a GPU or private dataset.

## 10.1 WSL 2 + Docker execution plan

**Execution assumptions:** Windows host already has WSL 2 and Docker. Confirm whether Docker Desktop uses its WSL 2 backend or Docker Engine is installed inside the WSL distro. For Docker Desktop, enable WSL integration for the working distro and GPU passthrough; use the Windows NVIDIA driver with WSL support and updated WSL kernel [15]. If Docker Engine runs *inside* WSL, follow its NVIDIA Container Toolkit setup instead. Do not install a separate Linux display driver inside WSL. Do not install GPU packages globally on Windows or run two Docker daemons for this project.

From Windows PowerShell (preflight, not installation performed by this plan):

```powershell
wsl --status
wsl --list --verbose
wsl --update   # if an update is needed
nvidia-smi
```

From the WSL Linux shell, work under the distro's native Linux filesystem, not a OneDrive-backed Windows mount or /mnt/c, to reduce I/O overhead and file-permission/symlink issues. Set up persistent Linux project and cache directories; use Windows Explorer via WSL to access results if necessary. Keep Docker Desktop/WSL awake through unattended training, avoid reboot/sleep, and verify host resources. If the machine has 64 GB RAM (assumption; confirm), consider a 32–40 GB WSL memory ceiling to leave Windows room; otherwise size based on measured available RAM and avoid heavy swapping. No WSL resource changes are required unless the pilot detects pressure.

```bash
mkdir -p ~/projects/verified-sql-posttraining ~/ml-cache/huggingface
cd ~/projects/verified-sql-posttraining
docker version
docker info
docker run --rm --gpus all pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime \
  python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); print(p.name, p.total_memory, torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); assert torch.cuda.get_device_capability(0)==(12,0); assert 'sm_120' in torch.cuda.get_arch_list(); assert torch.cuda.is_bf16_supported(); x=torch.randn(256,256,device='cuda',dtype=torch.bfloat16); print((x@x).mean().item())"
```

The PyTorch 2.7.0/CUDA 12.8 runtime image is a **known Blackwell-capable baseline candidate** [16], not a tested install on this workstation. Use a more recent stable CUDA 13+ image if the existing driver and dependency compatibility demand it; consult the matching PyTorch release matrix and re-lock the stack [17]. A passing nvidia-smi alone is not enough: CUDA kernels, BF16 forward/backward and installed extension compatibility must pass. If the GPU is not visible, fix WSL/Docker GPU passthrough or driver configuration before touching training code.

Minimal **candidate Dockerfile** (validate once, replace loose ranges with resolved exact versions and include image digest). TRL 0.26.1 is a versioned documentation target [18]; the candidate dependency solve must pass pip check and actual SFT/GRPO smoke tests. Install no bitsandbytes unless fallback is needed.

```dockerfile
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
WORKDIR /work
ENV HF_HOME=/cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
# Constrain torch to the base image's CUDA-compatible build.
RUN printf 'torch==2.7.0\n' > /tmp/torch-constraint.txt && \
    python -m pip install --no-cache-dir -c /tmp/torch-constraint.txt \
       "trl==0.26.1" "transformers>=4.56,<5" "peft>=0.17,<0.19" \
       accelerate datasets sqlglot pytest pyyaml pandas matplotlib && \
    python -m pip check
CMD ["bash"]
```

Use bind mounts for the repository and shared HF cache. Project output paths are on the mounted Linux filesystem, so deleting a container will not delete checkpoints/logs. Run training sequentially using one GPU. During verifier execution, prevent untrusted SQL from accessing mounted credentials or host data; execute only against the synthetic/public fixture directory in the restricted verifier worker. Where possible use --network none after model/data are cached; do not mount Docker socket, Windows home, SSH keys or unrelated directories.

```bash
docker build -t verified-sql:5070ti .
docker image inspect verified-sql:5070ti --format '{{.Id}}'
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/work" -v "$HOME/ml-cache:/cache" \
  verified-sql:5070ti python -m pip freeze > requirements.lock
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD:/work" -v "$HOME/ml-cache:/cache" \
  verified-sql:5070ti python -m verified_sql.training.preflight
# After caches are populated and worker access verified:
docker run --rm --gpus all --shm-size=2g --network none \
  -v "$PWD:/work" -v "$HOME/ml-cache:/cache" \
  verified-sql:5070ti python -m verified_sql.training.sft --config configs/sft_5070ti.yaml
# Use analogous GRPO CLI invocations, sequentially from independent E1 copies:
# python -m verified_sql.training.grpo --config configs/grpo_5070ti.yaml --reward single
# python -m verified_sql.training.grpo --config configs/grpo_5070ti.yaml --reward suite
```

These module paths are planned entry points; implement and test them before running. Install the local package (e.g., pip install -e . --no-deps) in the container or set its source path explicitly; keep that bootstrap in the run script. Check that the image contains exactly the CUDA-enabled torch build after dependency resolution. On success, record the base image digest, OS/driver details, installed dependency freeze, model/tokenizer revision and test outputs; build again from the validated lock to verify reproducibility. A frozen lock from an untested build is not evidence of success.

During training, sample device metrics (if supported in WSL) in another shell:

```bash
mkdir -p artifacts/monitor
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu --format=csv -l 5 > artifacts/monitor/gpu.csv
```

Pair with Python time.perf_counter(), torch.cuda.reset_peak_memory_stats(), torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), actual processed/generated tokens and verifier seconds. If WSL omits some NVIDIA metrics, log available fields and use Windows-side GPU telemetry/wall meter; do not fabricate missing data. Keep checkpoint save and model evaluation sequential and clean up in-memory trainer state between processes.

## 11. Ten working-day learning and implementation sprint

Assume approximately 3–4 focused hours/day (30–40 hours of personal work) plus up to ~20 hours planned sequential, mostly unattended local GPU jobs. Allow up to 30 GPU-hours only after pilot review; no institutional GPU, cloud accelerator, or second card. WSL and Windows desktop must remain awake for unattended work. The estimates below are nominal reservations, not promises. Protect the matched E2/E3 study and learning exercises.

| Day | Theory | Implementation / output | GPU reservation / completion criterion |
|---|---|---|---|
| 1 | Causal LM, loss, teacher forcing, CUDA architecture and leakage | WSL/Docker GPU smoke, lock model/dependencies, fetch BIRD subset, inspect token-length distribution, freeze IDs, manually calculate masked loss. | ~1 h; BF16 CUDA matmul + real backward pass; exact image/versions recorded. |
| 2 | Relational semantics and reward proxies | CPU-only executor, comparator, caching, tests; motivating counterexample. | 0 h; equivalent query passes and targeted error passes base but fails suite. |
| 3 | LoRA, quantization, VRAM accounting | Generate controlled families/fixtures, mutation audit; manual LoRA demo; baseline E0 and pilot SFT. | ~1.5 h; valid splits and measured memory/candidate throughput. |
| 4 | SFT and optimization | Start E1, inspect labels, gradients, trainable count and profiler output; checkpoint and reload. | ~3 h; reloadable shared E1 adapter and loss curves. |
| 5 | Evaluation; REINFORCE | E0/E1 validation comparison, best-of-4 sparse reward diagnostic, implement REINFORCE exercise. | ~1 h; quantify mixed groups under both rewards; no test tuning. |
| 6 | Policy gradients, PPO, GRPO, reference policy | Derive advantages and clipped ratios; implement reward adapter, run 5–10 update pilots for both rewards, measure longest-context VRAM and end-to-end step time. | ~1 h nominal, use contingency if needed; lock matched RL budget/config and prompt sequence. |
| 7 | Reward misspecification, sparsity | Start E1b over exact locked RL prompts plus gold; run E2 from independent E1 copy. | ~5 h sequential including E1b; checkpoint and log actual groups/tokens/reward costs. |
| 8 | Compute and optimization diagnostics | Run E3 from fresh identical E1 copy; monitor sparsity, cost and truncation; do not start a second GPU process. | ~4 h; identical primary settings and matched final checkpoints. |
| 9 | Generalization, uncertainty | Freeze selected adapters; evaluate E0/E1/E1b/E2/E3 on locked BIRD/controlled test; paired deltas, CIs, categories. | ~3 h; results, resource table, and 3–5 measured plots with denominators. |
| 10 | Reproducibility and communication | Fresh container CPU tests, run manifest and docs, technical report/README, model card and learning notes. | ~0 h; setup and rerun commands documented; claims match evidence. |

Nominal GPU reservations total 19.5 hours (see Section 7.3 for authoritative package budget, including pilots and oracle sampling). Use up to 10.5 hours contingency only for essential fixes/evaluation or a complete second matched seed if both arms fit. Run E2/E3 sequentially; never use concurrent jobs to simulate a multi-GPU setup. Use the CPU during GPU jobs for verifier analysis, plotting preparation and literature exercises.

### If the schedule slips

Protect the verifier, clean E0/E1 and matched E2/E3 before unrelated features. If benchmark ingestion is slow, use a preselected smaller compatible official subset and synthetic tasks, report coverage and do not tune on test. If either RL arm exhausts memory or budget after lock, use the last common checkpoint/step for a comparison and report missing or unstable runs; do not adjust only one arm's hyperparameters. Do not present a 5–10-step pilot or statistically fragile result as proof of RL efficacy. If only E0/E1/E1b and a verifier audit with paired pilot findings are feasible, that remains a useful outcome. A larger model, second seed, E4, distributed infrastructure and vLLM acceleration are follow-ons, not requirements.

## 12. Extensions beyond the sprint

1. Ablate number of training fixtures (1, 2, 3, 5) and all-or-nothing vs dense rewards. Study verifier cost–quality and sparsity tradeoffs; compare to bounded semantic verification (e.g., VeriEQL) for supported SQL.
2. Selective answering: add explicit structured actions `answer/sql`, `clarify/reason`, and `abstain/reason`; use appropriately annotated unanswerable/ambiguous data inspired by TrustSQL and PRACTIQ. Measure risk versus coverage under changing abstention costs. Penalize blanket abstention using answerable coverage and category-aware reward.
3. Multi-turn tool-based SQL repair: bounded number of tool interactions with execution error feedback, compare one-shot vs iterative policies and total token/tool costs. Keep answer verification separate from training-only labels.
4. Model scaling and more seeds: replicate key comparisons at 3B–4B on the 5070 Ti only after measuring QLoRA/GRPO fit, or use a larger accelerator for a separate study. Report throughput and sensitivity to training compute. Later port to NeMo RL as an infrastructure learning exercise, after the experiment is known to work.
5. Transfer from generated relational fixtures to independently licensed transportation data. Use public datasets only unless institutional approval is obtained; examine analytical tasks such as exposure-normalized incident rates or temporal aggregation rather than treating this as a safety deployment.

## 13. Portfolio deliverables and public narrative

Minimum credible release:

- GitHub repository with pinned setup, verifier tests, data generation, benchmark manifests, train/evaluation scripts, and a short research note.
- A reproducible SFT adapter plus RL adapter(s) if training completed, with model card, dataset attribution, limitations, and usage instructions. Publish adapter checkpoints only if licensing and institutional IP policy permit.
- Results table and paired robustness plot with actual values, denominators, seed, compute and failure examples; no placeholder scores presented as findings.
- A compact executable demonstration: two database snapshots, one wrong query and the verifier behavior. It illustrates why the training experiment matters without substituting for the experiment.

Potential GitHub headline: **Verifier-Aware RLVR for Text-to-SQL: From Execution Accuracy to Robust Analytical Reasoning.**

Potential LinkedIn narrative (update only with observed evidence): "I explored a reliability problem in LLM-based data analysis: a SQL query can return the expected number for the wrong reason. I built a read-only execution verifier and trained a small open model using supervised fine-tuning and GRPO, then compared ordinary execution rewards with verification across multiple database instances. The work investigates where reward proxies fail, how that affects post-training, and the compute/reliability tradeoff. [Insert actual results and caveats.]"

An excellent repo answers five questions without a long meeting: what did you train; what was verified; what changed across experimental arms; did the effect survive held-out evaluation; and what limitations remain. This is the difference between a tutorial and an applied ML research-engineering portfolio piece.

## 14. Reading list in learning order

Read the key sections, not all papers cover to cover. The cited work informs this plan; no source's reported performance is a target or result of the proposed study.

1. Yao et al., *Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL* (Findings ACL 2026): https://aclanthology.org/2026.findings-acl.1345/ — execution reward, SFT initialization and ablations.
2. Zhong, Yu, Klein, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites* (EMNLP 2020): https://aclanthology.org/2020.emnlp-main.29/ — why single-database matching is insufficient.
3. Thinking Machines Lab, *Putting Task Expertise into RL Achieves State-of-the-Art Performance on Text-to-SQL* (2026): https://thinkingmachines.ai/news/putting-task-expertise-into-rl/ — direct related work on verifier mismatch and grounding rewards; industry technical report rather than independent validation.
4. Lee et al., *TrustSQL: Benchmarking Text-to-SQL Reliability with Penalty-Based Scoring* (2024): https://arxiv.org/abs/2403.15879 — reliability and abstention extension.
5. Dong et al., *PRACTIQ: A Practical Conversational Text-to-SQL Dataset with Ambiguous and Unanswerable Queries* (2024): https://arxiv.org/abs/2410.11076 — ambiguity extension.
6. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024): https://arxiv.org/abs/2402.03300 — GRPO derivation and relation to PPO.
7. Qwen2.5-Coder 1.5B Instruct model card: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct — chosen checkpoint, license and requirements.
8. BIRD filtered training data: https://huggingface.co/datasets/birdsql/bird23-train-filtered — data quality, labels and sourcing.
9. BIRD Mini-Dev: https://huggingface.co/datasets/birdsql/bird_mini_dev and https://github.com/bird-bench/mini_dev — benchmark protocol and current version.
10. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685 — low-rank adaptation.
11. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*: https://arxiv.org/abs/2305.14314 — low-bit training memory strategy.
12. Hugging Face TRL GRPO guide: https://huggingface.co/docs/trl/grpo_trainer; PEFT integration: https://huggingface.co/docs/trl/peft_integration — actual trainer configuration, reward APIs and implementation variants. Pin versions and check matching docs before implementation.
13. NVIDIA NeMo RL GRPO reference: https://docs.nvidia.com/nemo/rl/nightly/about/algorithms/grpo.html — optional later NVIDIA-native implementation comparison; a single-GPU example exists, but prefer one trainer stack for the sprint.

### Related work on semantic correctness (added during Day 9; numbered after the references below to keep existing citations stable)

19. Rai, Singh, Aggarwal, *Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL* (arXiv preprint, 2026): https://arxiv.org/abs/2611.34363
20. Zhu, Jin, Choi, Kang, *Human-Level Text-to-SQL via Reinforcement Learning on Verified Data, Without Pipeline Engineering* (ReViSQL; arXiv preprint, 2026): https://arxiv.org/abs/2603.20004
21. Kim et al., *FLEX: Expert-level False-Less EXecution Metric for Reliable Text-to-SQL Benchmark* (arXiv preprint, 2024): https://arxiv.org/abs/2409.19014
22. Tremante et al., *SpotIt+: Verification-based Text-to-SQL Evaluation with Database Constraints* (arXiv preprint, 2026): https://arxiv.org/abs/2603.04334
23. Jin, Choi, Zhu, Kang, *Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards* (arXiv preprint, 2026): https://arxiv.org/abs/2601.08778

### Local GPU and container references (checked for planning; pin actual installed versions)

14. NVIDIA GeForce GPU comparison, RTX 5070 Ti hardware and memory specification: https://www.nvidia.com/en-us/geforce/graphics-cards/compare/ — 16 GB GDDR7 and 300 W reference total graphics power; actual board and wall power vary.
15. Docker Desktop GPU support: https://docs.docker.com/desktop/features/gpu/ and WSL 2 backend: https://docs.docker.com/desktop/features/wsl/ — Windows host driver, WSL 2 GPU passthrough and prerequisites.
16. PyTorch 2.7 release: https://pytorch.org/blog/pytorch-2-7/ — initial Blackwell support with CUDA 12.8 Linux builds; PyTorch forum confirmation of the CUDA 12.8 runtime/devel image and sm_120: https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099/48 .
17. PyTorch installation and compatibility: https://pytorch.org/get-started/previous-versions/ ; later release discussion https://pytorch.org/blog/pytorch-2-12-release-blog/ — CUDA 12.8 is a legacy pinned candidate, not the only supported option; verify driver prerequisites before using CUDA 13+.
18. TRL version-specific GRPO docs: https://huggingface.co/docs/trl/v0.26.1/en/grpo_trainer — generation batch/steps, reward scaling, loss variants, clipping, optional KL and custom reward functions; SFT guide: https://huggingface.co/docs/trl/sft_trainer — prompt-completion label masking. These documentation links inform the candidate configuration; installed signature/behavior and real GPU smoke test determine the final lock.

