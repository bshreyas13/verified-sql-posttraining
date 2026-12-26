# Progress Tracker — Verified SQL Post-Training

**Last updated:** 2026-12-24  
**Current milestone:** **10/10 Days Complete** — 3-seed matched RL study (`seeds 42, 43, 44`), locked Test A & Test B evaluations, paired bootstrap CIs, all 5 Section 9 figures, final research report + model/data cards, GitHub Pages site, and offline CPU CI verified!  
**Repository:** `git@github.com:bshreyas13/verified-sql-posttraining.git` (public, `main`)  
**Final report:** [RESEARCH_REPORT.md](../reports/RESEARCH_REPORT.md) | [MODEL_CARD.md](../reports/MODEL_CARD.md) | [DATA_CARD.md](../reports/DATA_CARD.md)  
**Research plan:** [Verified_SQL_Post_Training_Research_and_Learning_Plan.md](Verified_SQL_Post_Training_Research_and_Learning_Plan.md)

---

## Compute Budget Tracker

Target: **20.0 GPU-hours** nominal (Section 7.3); hard cap: **30.0 GPU-hours** sequential on one RTX 5070 Ti (16 GB). CPU-only prep/tests tracked separately.

| Work package | Planned GPU-h | Actual GPU-h | Status |
|---|---:|---:|---|
| GPU/container smoke, micro-exercises, E1/E2/E3 pilots | 3.0 | `0.15` (smoke + SFT preflight + initial & hard `R1`/`R2`/resume GRPO pilots) | Done |
| E0/E1 validation + sparse-reward oracle sampling | 1.5 | `0.28` (`E0` + `E1` val + `E1` 96×4 gate) | Done (val) |
| E1 SFT (`1,300–2,000` ex × 1 epoch) | 3.0 | `0.094` (`5m 38s`, `1,560` ex, `195` steps) | Done |
| E1b continued SFT (`120` locked RL prompts + gold) | 1.0 | `0.008` (`26.9s`, `120` ex, `15` steps) | Done |
| E2 single-instance GRPO (`R1`, 480 rollouts × 3 seeds) | 4.0 | `0.56` (`3 × ~11m`, seeds `42/43/44`) | Done |
| E3 suite GRPO (`R2`, 480 rollouts × 3 seeds) | 4.0 | `0.57` (`3 × ~11m`, seeds `42/43/44`) | Done |
| Locked final evaluation (9 models × 330 tasks) | 3.0 | `0.68` (`5` seed-42 + `4` replicate arms) | Done |
| **Nominal reserved total** | **19.5** | **`~2.40`** (`12.3%` of budget) | **Complete** |
| Contingency / optional replicate seed | ≤ 10.5 | — | Reserved |
| **Hard constraint** | **30.0** | — | — |

---

## 10-Day Sprint Checklist

Mapped to Section 11 of the research plan.

### Day 1 — Environment, Model Pinning & BIRD Splits (`DONE` — optional notebook pending)
- [x] Create private GitHub repo `bshreyas13/verified-sql-posttraining` and configure SSH push (`git@github.com:bshreyas13/verified-sql-posttraining.git`).
- [x] Build CUDA 12.8 Blackwell-capable Docker image (`verified-sql:5070ti`), launch dev container (`verified-sql-5070ti`), verify BF16/`sm_120` forward+backward smoke test, export `requirements.lock`.
- [x] Create validated YAML configs (`configs/{model,sft,grpo}_5070ti.yaml`, `configs/data_bird.yaml`), `config.py`, and shared `prompts.py`.
- [x] Cache and pin `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397ee46e1388853d2af2c993145b0f1098a`; pass 1-step BF16 LoRA masked-loss preflight (`lib_loss = manual_loss = 0.437659`).
- [x] Verify offline (`--network none`) tokenizer/config reload with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- [x] Download BIRD filtered train (`birdsql/bird23-train-filtered`) + official SQLite DBs (`train.zip`) and Mini-Dev (`birdsql/bird_mini_dev` + `minidev.zip`); filter, verify zero DB overlap, freeze manifests in `data/manifests/`.
- [x] Fix `exp.Replace` false-positive AST rejection (SQLite string function `REPLACE()` allowed; `REPLACE INTO` remains blocked as `exp.Command`).
- [ ] *Optional personal exercise (Section 8A):* standalone masked-loss walkthrough notebook in `notebooks/`.

### Day 2 — Deterministic Read-Only SQLite Verifier (`DONE`)
- [x] Build `src/verified_sql/verifier/parser.py` (single-fence extraction, single-statement AST allowlist, rejects DDL/DML/PRAGMA/ATTACH/`load_extension`/`fts3_tokenizer`).
- [x] Build `src/verified_sql/verifier/executor.py` (`spawn` subprocess, immutable read-only URI, `PRAGMA query_only=ON`, strict `set_authorizer` whitelist, progress-handler timeout + parent kill/respawn, row limit cap).
- [x] Build `src/verified_sql/verifier/compare.py` (ordered/multiset with multiplicity, strict `NULL`, type-safe float tolerance + residual bipartite matching, 0-row column-count check).
- [x] Build `src/verified_sql/verifier/evaluator.py` (`GoldCache` with repeatability check; `single`/`suite`/`dense` modes, optional fail-fast).
- [x] Build `src/verified_sql/rewards.py` (TRL-compatible `make_grpo_reward_fn` for string and chat completions + `RewardBatchStats`).
- [x] Build and verify `scripts/demo_motivating_example.py` (`DEMO_COUNTEREXAMPLE_OK`).
- [x] Add `tests/test_verifier.py` — **55/55 tests passing** both in GPU container (`4.38s`) and CPU-only offline CI container (`--network none`, `3.48s`).

### Day 3 — Controlled Fixtures, Mutation Audit, E0 & Pilot SFT (`DONE` — optional notebook deferred)
- [x] Build `src/verified_sql/data/generate_fixtures.py` (4 relational schema families: `fleet`, `retail`, `maintenance`, plus completely held-out `transit`; 8 seen + 3 held-out unseen template families; `ordered=True` on all `top_k_ordered` tasks).
- [x] Generate controlled SFT (`360`, 3 fixtures/task), RL prompt pool (`180`, locked `controlled_rl_120`, 3 fixtures/task), validation (`96`, 5 fixtures/task), and locked Test B (`180` = `90` held-out `transit` + `90` unseen templates, 6 fixtures/task) with disjoint seeds and zero leakage (`tests/test_controlled_fixtures.py` passing; manifests in `data/manifests/controlled_*.json`).
- [x] Run mutation audit (`src/verified_sql/data/audit_verifier.py`) on `216` non-test tasks (`612` mutants, `464` semantically wrong): **`238 / 464` (`51.3%`)** passed `R1` and failed `R2` across all 10 bug classes and all 11 templates; inspected 20 discrepancies in `artifacts/day3/mutation_audit_discrepancies.md`.
- [x] Implement `src/verified_sql/evaluation/evaluate.py` (with locked-test guard) and run frozen baseline `E0` on validation splits: `bird_val` (`200` tasks) = `30.5%` (`61/200`); `controlled_val` (`96` tasks) = `3.1%` R1 (`3/96`), `1.0%` R2 (`1/96`), `2/3` (`66.7%`) accidental matches; oracle best-of-4 (`40` prompts) = `5.0%` R1 / `2.5%` R2 mixed groups (confirms `E1` SFT is needed before RL).
- [x] Add interactive natural-language DB query CLI `scripts/query_db.py` (`--db`, `--question`, optional `--evidence`, optional `--adapter`) and smoke-tested end-to-end.
- [x] Implement `src/verified_sql/training/preflight.py` and run 3-step longest-context (`1,191..1,348` tokens) BF16 LoRA SFT preflight: verified TRL `completion_only_loss` masking (`1,179` masked / `74` loss-bearing / `1` EOS), finite gradients (`lora_B` + `lora_A` both updated), bit-exact reload (`max_logit_diff = 0.0`, `argmax_match = 1.0`), `2.97 s/step` (`≤ 9.7 min` upper bound for full `E1` epoch), and `6.39 GiB` peak reserved (`8.94 GiB` whole device) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- [ ] *Optional personal exercise (Section 8B):* manual `LoRALinear` demo in `notebooks/` (deferred to run alongside Day 4+ training).

### Day 4 — SFT Run (`E1`) (`DONE`)
- [x] Implement `src/verified_sql/training/sft.py` (supports `E1` and Day 7 `E1b` via `--init-adapter` / `--learning-rate`, collator masking guard, provenance manifest, reload verification, and automatic 3-panel training-curve plotting) + unit tests (`tests/test_sft.py`; **63/63 tests passing** in GPU and offline CPU containers).
- [x] Run `E1` LoRA SFT (1 epoch over `1,560` combined `1,200 BIRD + 360 controlled` examples = `195` optimizer steps, `815,259` tokens): finished in **`5m 38s` (`0.094` GPU-h)**, `1.73 s/step`, `2,411.6 tok/s`, peak `5.57 GiB` allocated / `6.39 GiB` reserved (`10.77 GiB` whole device).
- [x] Verify reloadable `E1` adapter (`checkpoints/E1/final_adapter`, bit-exact `weight_diff = 0.0`, `max_logit_diff = 0.0`, `argmax_match = 1.0`), finite gradients (`0.31–0.73`), assistant-only loss masking (`1,176` masked / `54` loss-bearing / `1` EOS), smooth loss curve (`0.2644 → 0.1195`, `96.0%` final token accuracy; [E1_sft_curves.png](../artifacts/plots/E1_sft_curves.png), [manifest.json](../artifacts/train/E1/manifest.json)), and live Rich CLI check (`retail_val_0053` flipped from `E0` `ACCIDENTAL MATCH 1/5` to `E1` `PASS 5/5`).

### Day 5 — E0/E1 Validation & Sparse-Reward Gate (`DONE` — optional notebook deferred)
- [x] Evaluate `E1` on the exact same held-out validation splits as `E0`:
  - `bird_val` (`200` tasks): **`30.5%` (`61/200`) → `41.5%` (`83/200`, `+11.0 pp`)** ([E1_bird_val_200/summary.json](../artifacts/eval/E1_bird_val_200/summary.json)).
  - `controlled_val` (`96` tasks): `R1` **`3.1%` → `76.0%` (`73/96`, `+72.9 pp`)**, `R2` **`1.0%` → `69.8%` (`67/96`, `+68.8 pp`)**; accidental-match rate `8.2%` (`6/73`) overall — concentrated on `join_grain_sum` (`3/3 = 100%` FP, `0.0%` R2 greedy) and unseen templates (`3/8 = 37.5%` FP, `20.8%` R2 greedy) ([E1_controlled_val/summary.json](../artifacts/eval/E1_controlled_val/summary.json)).
- [x] Run sparse-reward diagnostic on `E1` (`G=4` completions × all `96` `controlled_val` prompts = `384` completions, `T=0.8`, `top_p=0.95`, scored identically by both `R1` and `R2`):
  - **Overall (`N=96`):** `R1` mixed = **`31.25%` (`30/96`)**, `R2` mixed = **`30.21%` (`29/96`)**; **`25 / 283` (`8.8%`)** of `R1`-passing rollouts exposed as false positives by `R2` (`15 / 33 = 45.5%` FP on unseen templates!).
  - **Seen templates (`N=72`):** `R1` mixed = **`25.0%` (`18/72`)**, `R2` mixed = **`30.6%` (`22/72`)**; `join_grain_sum` best-of-4 `R2` jumped from `0.0%` (greedy) → `77.8%` (`7/9`).
- [x] **Gate PASSED (3× above ≥10% threshold on both `R1` and `R2`)**; generated [sparse_reward_gate.json](../artifacts/day5/sparse_reward_gate.json), [day5_e0_vs_e1_val.png](../artifacts/plots/day5_e0_vs_e1_val.png), and refreshed GitHub Pages (`docs/index.html`).
- [ ] *Optional personal exercise (Section 8C):* REINFORCE demo in `notebooks/` (deferred to run alongside Day 7–8 RL runs).

### Day 6 — GRPO Implementation, Hard RL Curriculum & Paired Pilots (`DONE` — optional notebook deferred)
- [x] Implement `src/verified_sql/training/grpo.py` using fresh independent `E1` adapter copies, `shuffle_dataset=False` (locked prompt order), strict per-batch single-prompt grouping assertion, DAPO loss, `G=4`, `beta=0`, `disable_dropout=True`, step timer, reload check, and 3-panel GRPO diagnostics plotting + unit tests (`tests/test_grpo.py`).
- [x] Run initial 8-step paired pilots (`pilot_R1`, `pilot_R2`) + checkpoint resume verification (`pilot_R1_resume` from `checkpoint-4 → step 8`, exact resume & reload verified) on `controlled_rl_120.jsonl` (`T=0.8`). Diagnosed saturation (`7/8` groups `[1,1,1,1]`, mean reward `0.9688`, only `1/8` mixed) because `E1` already mastered the 6 easier seen SFT templates.
- [x] Build strictly public-safe synthetic hard RL curriculum (`src/verified_sql/data/generate_rl_curriculum.py`, `data/processed/controlled/controlled_rl_hard_120.jsonl`, `sha256=563233e6af34…`, manifest `data/manifests/controlled_rl_hard_summary.json`): `120` balanced prompts across training schemas (`fleet`, `retail`, `maintenance`) and 6 harder multi-clause analytical templates (`join_grain_sum_hard`, `exposure_rate_zero_safe`, `multi_metric_left_join`, `conditional_share_ratio`, `three_table_distinct_ordered`, `null_safe_multi_filter_agg`), disjoint seeds, zero overlap with `controlled_sft`, `controlled_val`, and locked `controlled_test_b` (regression-tested in `tests/test_controlled_fixtures.py`; **68/68 tests passing**). Bumped shared sampling `temperature` to `1.0` in `configs/grpo_5070ti.yaml`.
- [x] Run paired 10-step pilots on `controlled_rl_hard_120.jsonl` (`pilot_hard_R1` & `pilot_hard_R2`) from fresh `E1` copies:
  - Exact prompt-order symmetry (`10/10` identical task IDs); `3.80 GiB` allocated / `4.00 GiB` reserved VRAM (`< 13.8 GiB` whole device); `0` timeouts; bit-exact reload (`max_logit_diff = 0.0`, `argmax_match = 1.0`); temporary pilot checkpoints removed.
  - Strong RL signal: **`40%` (`4/10`) mixed groups** in both arms, `grad_norm` `0.44–1.00`, `lora_b_max_abs_delta ≈ 5.4e-5` (3× larger than saturated pilot), mean reward `0.400` (`R1`) vs `0.275` (`R2`).
  - **Direct `R1` vs `R2` divergence within 10 steps:** Step 5 (`join_grain_sum_hard`) `R2` caught 1 fan-out FP; Step 7 (`conditional_share_ratio`) `R1` reinforced a faulty query (`grad_norm = 0.997`) while `R2` zeroed it (`[0,0,0,0]`, `grad_norm = 0.0`); Step 9 (`multi_metric_left_join`) all 4 rollouts fooled `R1` (`[1,1,1,1]`, zero gradient) while `R2` exposed 3 FPs (`[1,0,0,0]`, `grad_norm = 0.772`), turning an `R1`-blind prompt into a high-signal update!
  - Steady-state step times: `R1` median **`4.26 s/step`** (`p95 = 8.48 s`), `R2` median **`4.70 s/step`** (`p95 = 9.40 s`) — `R2` checked `65` vs `40` fixtures (`4.26 s` vs `4.12 s` total verifier CPU).
- [x] Lock shared RL step budget at **`120` optimizer updates (`480` rollouts/arm, ~8.5–9.4 min/arm)** over `controlled_rl_hard_120.jsonl` (`T=1.0`) in [rl_budget_lock.json](../artifacts/day6/rl_budget_lock.json).
- [ ] *Optional personal exercise (Section 8D):* hand-computed group advantages and clipped ratios in `notebooks/` (deferred to run alongside Day 7–8 runs).

### Day 7 — Continued SFT Control (`E1b`) & `E2` (`R1` GRPO) (`DONE`)
- [x] Run `E1b` (1-epoch continued BF16 LoRA SFT from `checkpoints/E1/final_adapter` on the exact locked `120` hard RL prompts + gold SQL, `lr=5e-5`, `--logging-steps 1`): completed in **`26.9s` (`0.0075` GPU-h)**, `15` optimizer steps, loss `0.2052 → 0.0752` (epoch mean `0.0877`), final token acc `97.7%`, `4.16 GiB` alloc / `4.56 GiB` reserved VRAM, bit-exact reload (`max_logit_diff = 0.0`, `argmax_match = 1.0`), saved at `checkpoints/E1b/final_adapter` ([manifest.json](../artifacts/train/E1b/manifest.json), [E1b_sft_curves.png](../artifacts/plots/E1b_sft_curves.png)).
- [x] Run `E2` (120-step GRPO with `R1` single-instance reward from fresh copy of `E1`, `480` rollouts, `T=1.0`, `G=4`, `beta=0`, DAPO): completed in **`10m 47s` (`0.180` GPU-h)**, median `4.41 s/step` (`p95 = 9.19 s`), **`60/120` (`50.0%`) mixed groups** (`34` all-pass / `60` mixed / `26` all-fail), mean `R1` reward **`0.5229`** rising monotonically across quartiles (`Q1 0.467 → Q2 0.492 → Q3 0.508 → Q4 0.625`, **`+15.8 pp`**), `98.3%` parse-valid, `84.8%` exec-valid, `2.1%` clipped, **`0` timeouts**, `472` fixtures checked in `4.90s` verifier CPU, `3.80 / 4.01 GiB` peak VRAM, bit-exact reload, saved at `checkpoints/E2/final_adapter` ([manifest.json](../artifacts/train/E2/manifest.json), [E2_grpo_curves.png](../artifacts/plots/E2_grpo_curves.png)).

### Day 8 — `E3` (`R2` Suite GRPO) (`DONE`)
- [x] Run `E3` (120-step GRPO with `R2` multi-instance suite reward from identical fresh copy of `E1`, verified `120/120` identical prompt order, identical optimizer/schedule/temperature/seed): completed in **`11m 02s` (`0.184` GPU-h — only `+15s` / `+2.3%` over `E2`)**, median `4.57 s/step` (`p95 = 8.94 s`), **`59/120` (`49.2%`) mixed groups** (`24` all-pass / `59` mixed / `37` all-fail), mean `R2` reward **`0.4250`** surging across quartiles (`Q1 0.217 → Q2 0.392 → Q3 0.525 → Q4 0.567`, **`+35.0 pp` / 2.6× gain!**), `96.3%` parse-valid, `85.4%` exec-valid, `2.1%` clipped, **`0` timeouts**, **`957` fixtures checked (`2.03×` `E2`) in `5.00s` verifier CPU (`+0.10s` overhead)**, `3.80 / 4.01 GiB` peak VRAM, bit-exact reload, saved at `checkpoints/E3/final_adapter` ([manifest.json](../artifacts/train/E3/manifest.json), [E3_grpo_curves.png](../artifacts/plots/E3_grpo_curves.png)).

### Day 9 — Locked Final Evaluation, 3-Seed Replicates & Analysis (`DONE`)
- [x] Pre-registered 2 additional matched `E2`/`E3` seeds (`43`, `44`) in `artifacts/day6/rl_budget_lock.json` **before** viewing `E2`/`E3` test results; trained & evaluated `E2_s43`, `E3_s43`, `E2_s44`, `E3_s44` sequentially (`56m 18s`).
- [x] Evaluated all 9 frozen models (`E0`, `E1`, `E1b`, `E2`×3, `E3`×3) once on locked Test A (`bird_minidev_test_subset`, `150` tasks) and Test B (`controlled_test_b`, `180` tasks × `6` DBs/task).
- [x] Implemented `src/verified_sql/evaluation/metrics.py` (`paired_bootstrap_diff` `B=10,000`, exact two-sided McNemar tests, explicit-denominator accidental-match rates, 3-seed aggregation, qualitative `E3` vs `E2` traces → [final_metrics.json](../artifacts/day9/final_metrics.json)) and `src/verified_sql/analysis/plots.py` (all 5 Section 9 figures in `artifacts/plots/final_fig*.png`) + CPU unit tests (`tests/test_metrics_and_plots.py`).
- [x] Key locked findings: **`E0 → E1` `+29.4 pp` Test B `R2`** (`0.6% → 30.0%`, `p < 1e-15`); single-DB `R1` overstates `R2` by `~25 pp` across all arms (`44%–48%` FP); **3-seed pooled `E3 − E2` = `-0.37 pp`** (`95% CI [-4.07, +3.33]`, per-seed `+3.33 / -10.00 / +5.56 pp`, null result at 120 steps with `beta=0.0`); BIRD Test A `1.3%–3.3%` (`exec_valid` `40.7% → 58.7%`, zero forgetting).

### Day 10 — Reproducibility & Final Release (`DONE`)
- [x] Verified **71/71 tests passing** in both GPU container and fresh offline CPU-only CI container (`--network none`).
- [x] Authored [reports/RESEARCH_REPORT.md](../reports/RESEARCH_REPORT.md), [reports/MODEL_CARD.md](../reports/MODEL_CARD.md), and [reports/DATA_CARD.md](../reports/DATA_CARD.md) with full limitations, denominators, and rerun instructions.
- [x] Updated `docs/PROGRESS.md`, `README.md`, and rebuilt final GitHub Pages site (`docs/index.html` with all 5 Section 9 figures and 3-seed results).

---

## Experiment Matrix (Locked Test A & Test B — Measured)

| Run | Init / Data | Method | Status | BIRD Exec Acc (Test A, N=150) | Controlled Single `R1` (Test B, N=180) | **Controlled Suite `R2` (Test B, Primary)** | Accidental-Match Rate (`FP / R1`) | Cum. Train GPU-h |
|---|---|---|---|---:|---:|---:|---:|---:|
| `E0` | Frozen `Qwen2.5-Coder-1.5B-Instruct` | None | Measured | `1.3%` (`2/150`) | `12.8%` (`23/180`) | **`0.6%`** (`1/180`) | `95.7%` (`22/23`) | `0.000` |
| `E1` | `E0` + 1,200 BIRD + 360 controlled | LoRA SFT | Measured | `2.0%` (`3/150`) | `57.8%` (`104/180`) | **`30.0%`** (`54/180`) | `48.1%` (`50/104`) | `0.094` |
| `E1b` | `E1` + locked 120 hard RL + gold | Continued SFT | Measured | `3.3%` (`5/150`) | `54.4%` (`98/180`) | **`30.0%`** (`54/180`) | `44.9%` (`44/98`) | `0.101` |
| `E2` (3 seeds) | `E1` + locked 120 hard RL (`R1`) | GRPO (`single`) | Measured (`42/43/44`) | `2.2% ± 0.4%` | `52.6% ± 5.4%` | **`29.3% ± 3.1%`** | `44.0% ± 7.3%` | `0.274` / seed |
| `E3` (3 seeds) | `E1` + locked 120 hard RL (`R2`) | GRPO (`suite`) | Measured (`42/43/44`) | `2.2% ± 0.4%` | `54.8% ± 7.3%` | **`28.9% ± 5.4%`** | `47.6% ± 3.1%` | `0.278` / seed |
| `Ref_Qwen7B` | Frozen `Qwen2.5-Coder-7B` (4-bit) | Zero-Shot Scale Ref | Measured | `4.7%` (`7/150`) | `43.9%` (`79/180`) | **`28.3%`** (`51/180`) | `35.4%` (`28/79`) | `0.000` |
| `Ref_Gemini25Flash` | `gemini-2.5-flash` (`thinking=1024`) | Zero-Shot Mid-Tier Ref | Measured | `23.3%` (`35/150`) | `75.0%` (`135/180`) | **`53.9%`** (`97/180`) | `28.1%` (`38/135`) | API |
| `Ref_Gemini4Argon` | `gemini-4-argon` (`global`) | Zero-Shot Frontier Ref | Measured | **`77.3%`** (`116/150`) | **`96.7%`** (`174/180`) | **`91.7%`** (`165/180`) | **`5.2%`** (`9/174`) | API |

---

## Verified Artifacts & Provenance Log

### Container & Hardware
- **GPU:** NVIDIA GeForce RTX 5070 Ti (`15.92 GiB` / `16303 MiB`), compute capability `12.0` (`sm_120`), BF16 supported
- **Host:** Windows driver `610.88` (CUDA UMD `13.3`), WSL 2 Ubuntu `24.04` (`6.6.87.2-microsoft-standard-WSL2`), `31 GiB` RAM
- **Docker:** Docker Engine `29.1.3`, Docker Compose `v5.0.0`, `nvidia-container-runtime`
- **Base image digest:** `docker.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime@sha256:7db0e1bf4b1ac274ea09cf6358ab516f8a5c7d3d0e02311bed445f7e236a5d80`
- **Built image:** `verified-sql:5070ti` (`sha256:3a9e941b89d0fd543635ee40f670e97e7d482ff21a4162104c48dac0643f9ca3`)
- **Optional Unsloth companion image:** `verified-sql:5070ti-unsloth` (`sha256:602e58945ede1cd1a61bd2f44cbfab718aebb184632674af9542c289a80bebc9`, `Dockerfile.unsloth`)
- **Key locked packages (`requirements.lock`):** `torch==2.7.0+cu128`, `trl==0.26.1`, `transformers==4.57.6`, `peft==0.18.1`, `accelerate==1.16.0`, `datasets==5.0.1`, `bitsandbytes==0.51.0`, `jupyterlab==4.7.0`, `sqlglot==30.41.0`, `pytest==9.2.0`

### Pinned Model & Datasets
- **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397ee46e1388853d2af2c993145b0f1098a` (cached in `~/ml-cache/huggingface`)
- **BIRD Train:** `birdsql/bird23-train-filtered@4068469807b255fcfc0816bdd520946fe460d256` (`train.zip` SHA-256: `66e9e3115b59559554013aa3b124156249f30437a6b4e4f96de3d2dfb5ae8cbc`)
  - Kept: `5,317 / 6,601` (drops: `1,276` prompt over cap, `7` gold timeout, `1` completion over cap)
  - `bird_train_sft`: `1,200` rows / `54` DBs (balanced sample from `bird_train_all`: `4,363` rows / `54` DBs)
  - `bird_val`: `954` rows / `9` held-out training DBs
- **BIRD Mini-Dev:** `birdsql/bird_mini_dev@5b256b5a9c17478f06ed6912612e9a14d17065c8` (`minidev.zip` SHA-256: `cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f`)
  - Kept: `396 / 500` (drops: `89` prompt over cap, `15` completion over cap)
  - `bird_minidev_test_subset`: `150` rows / `9` DBs (`challenging: 114, moderate: 28, simple: 8`)
- **DB isolation:** Verified zero overlap across train / val / mini-dev (`db_isolation_verified: true`). Manifests: [bird_summary.json](../data/manifests/bird_summary.json), [bird_splits_ids.json](../data/manifests/bird_splits_ids.json).

### Commit History
| Commit | Summary |
|---|---|
| `874d822` | Initialize private repo with research plan |
| `87cdff9` | Add CUDA 12.8 Docker setup, GPU smoke test, lockfile, and getting-started README |
| `a674319` | Complete Day 1 setup: configs, prompt contract, cached model, and BIRD splits |
| `a9750a2` | Implement Day 2 read-only SQLite verifier, reward adapter, demo, and 55 tests |

### Pitfalls Found & Resolved
- **Docker build-time `sm_120` check:** `torch.cuda.get_arch_list()` returns `[]` during `docker build` without an attached GPU. Kept `torch.version.cuda` check in `Dockerfile` and `sm_120` check at runtime in `scripts/gpu_smoke.py`.
- **HTTPS `git push` hang:** Switched `origin` remote and `gh` default protocol to `ssh`.
- **`transformers 4.57.6` offline mode:** Tokenizer regex check contacts HF even with `local_files_only=True`; always pass `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1` with `--network none`.
- **SQLite `REPLACE()` false positive:** `sqlglot` parses read-only string function `REPLACE(s, a, b)` as `exp.Replace` (whereas DML `REPLACE INTO` parses as `exp.Command`). Removed `"Replace"` from forbidden AST names; regression-tested both forms.
- **CPU-only CI `SFTConfig(bf16=True)`:** `TrainingArguments.__post_init__` rejects `bf16=True` on CPU-only machines; unit test now checks YAML `bf16 is True` and passes `torch.cuda.is_available() and torch.cuda.is_bf16_supported()` when constructing the TRL config object.
- **CUDA caching allocator fragmentation on longest SFT batches:** Without `expandable_segments`, worst-case 1,348-token SFT batches reserved `12.88 GiB` (`15.23 GiB` whole device) despite only `5.58 GiB` allocated. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (now baked into `compose.yaml`) dropped peak reserved to `6.39 GiB` (`8.94 GiB` whole device).
- **BIRD gold SQL row-limit edge cases:** Two `bird_val` queries (`movies_4` = `16,649` rows, `talkingdata` = `112,887` rows) exceed the default `10,000`-row sandbox cap; `evaluate.py` now supports `--max-rows` (e.g. `200000` for BIRD eval) and catches gold verifier errors gracefully rather than aborting evaluation.

---

## Operational Notes & Risks
- **Shared desktop VRAM:** Windows desktop apps consumed ~3.8 GiB of the 16 GiB RTX 5070 Ti during setup. Close unnecessary GPU-accelerated apps before SFT/GRPO to keep whole-device peak under 13–14 GiB.
- **Disk usage:** `data/raw/` is ~`52 GB` (276 GB free on `/`). Raw `.zip` archives can be removed after training data extraction is no longer needed.
- **Test isolation:** Never inspect or tune prompts, hyperparameters, or checkpoints on `bird_minidev_test_subset` or controlled Test B.
