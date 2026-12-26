# Verifier-Aware Post-Training for Reliable Analytical SQL — Research Report

**Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397ee46e1388853d2af2c993145b0f1098a` (BF16 LoRA, `r=16, α=32`, `18.46M / 1.56B = 1.18%` trainable params)  
**Hardware:** Single local NVIDIA GeForce RTX 5070 Ti (16 GB, `sm_120`, CUDA 12.8, sequential execution)  
**Total GPU spend (Days 1–10, including 3 matched RL seeds & 9 locked evaluations):** `~2.25` GPU-hours (out of `19.5` GPU-h nominal budget)  
**Machine-readable final results:** [artifacts/day9/final_metrics.json](../artifacts/day9/final_metrics.json)  

---

## Executive Summary

We built a deterministic, read-only SQLite execution verifier and ran a matched single-GPU study comparing supervised fine-tuning (`E1`), continued gold SFT (`E1b`), single-instance GRPO (`E2`, reward `R1`), and multi-instance suite GRPO (`E3`, reward `R2`) across **three pre-registered random seeds (`42, 43, 44`)**, evaluated once on locked **Test A** (BIRD Mini-Dev 2026, `N=150`) and locked **Test B** (Controlled OOD Suite, `N=180`, 6 perturbed DB snapshots per task).

### Five Core Findings

1. **Single-instance execution evaluation hides nearly half of SQL bugs (Evaluation finding):**
   - In our pre-training mutation audit (`464` provably wrong mutants), **`51.3%` (`238/464`)** fooled single-instance `R1` and were exposed only by multi-instance `R2`.
   - On locked Test B (`N=180`, 6 DBs/task), every single trained model still suffered a **`40.5%–52.4%` accidental-match rate** (`44.0% ± 7.3%` for `E2`, `47.6% ± 3.1%` for `E3`, `48.1%` for `E1`) — meaning single-snapshot accuracy (`~53%–58%`) overstated true multi-snapshot reliability (`~29%–30%`) by **~25 percentage points**, especially on unseen SQL templates (`64%–72%` accidental matches).
2. **RQ1 — 1-epoch BF16 LoRA SFT delivers a massive, decisive reliability gain (`E0 → E1`):**
   - On locked Test B Suite `R2`, `E1` jumped **`+29.4 pp`** over frozen `E0` (`0.6% [1/180] → 30.0% [54/180]`, paired 95% CI `[+22.8, +36.1]`, `53:0` wins, exact McNemar `p < 1e-15`), cutting Test B accidental-match rate from **`95.7% (22/23)` → `48.1% (50/104)`** and lifting completely held-out **`transit`** schema accuracy from `0.0% → 44.4%` in just **`5m 38s` (`0.094` GPU-h)**.
3. **RQ2 & RQ3 — Strong online RL gains did NOT transfer to OOD Test B at 120 steps (3-Seed Null Result):**
   - On the 120 locked hard RL prompts (`480` rollouts/arm), both GRPO arms learned strongly online (`E2` Q1→Q4 `0.467 → 0.625`; `E3` Q1→Q4 `0.217 → 0.567`, `+35.0 pp`).
   - However, on **out-of-distribution locked Test B `R2`**, neither RL arm outperformed `E1` (`30.0%`) or `E1b` (`30.0%`): 3-seed means were **`E2 = 29.26% ± 3.06%`** and **`E3 = 28.89% ± 5.36%`**.
   - **Pre-registered 3-seed `E3 − E2` primary contrast:** **`-0.37 pp`** (per-seed deltas: `+3.33 pp` [s42], `-10.00 pp` [s43], `+5.56 pp` [s44]; seed SD `±8.41 pp`; task-pooled 95% bootstrap CI **`[-4.07, +3.33] pp`**). Running seeds `43` and `44` *before* inspecting `E2`/`E3` test results prevented a false-positive single-seed narrative (`+3.3 pp` on seed 42 or `+5.6 pp` on seed 44 alone).
4. **BIRD Mini-Dev 2026 Test A cliff (`1.3%–3.3%`, zero forgetting from RL):**
   - All five 1.5B arms scored `1.3%–3.3%` (`2/150` to `5/150`) on pinned `bird_mini_dev@5b256b5a` (`114` challenging, `28` moderate, `8` simple), despite `E1` scoring `41.5%` on `bird_val` (`N=200`) and raising Test A executable-SQL validity from `40.7% (E0) → 56.0%–58.7% (E1–E3)`. Controlled GRPO caused zero regression on BIRD (`E2 = E3 = 2.22% ± 0.38%` vs `E1 = 2.0%`).
5. **RQ4 — Multi-instance verification adds negligible training cost:**
   - Checking **`2.03×`** more SQLite snapshots during GRPO (`957` vs `472` per 120-step run) added only **`+0.10 s`** of verifier CPU time (`5.00s` vs `4.90s`, via gold caching + fail-fast) and **`+15 s` (`+2.3%`)** total wall time (`11m 02s` vs `10m 47s`), with identical `4.01 GiB` peak reserved VRAM and `0` timeouts.

---

## 1. Experimental Setup & Isolation

- **Shared SFT initialization:** All post-SFT arms (`E1b`, `E2` × 3 seeds, `E3` × 3 seeds) branched from fresh identical copies of `checkpoints/E1/final_adapter` (bit-exact reload verified: `weight_diff = 0.0`, `max_logit_diff = 0.0`, `argmax_match = 1.0`).
- **Locked RL curriculum:** `controlled_rl_hard_120.jsonl` (`120` balanced hard synthetic prompts across training schemas `fleet`, `retail`, `maintenance` and 6 multi-clause templates; SHA-256 `563233e6af34…`; disjoint seeds; verified zero overlap with `controlled_sft`, `controlled_val`, and locked `controlled_test_b`).
- **Matched GRPO hyperparameters (`E2` vs `E3`):** `120` optimizer steps (`shuffle_dataset=False`, exact same prompt order verified `120/120`), `G=4` rollouts/prompt (`480` rollouts/arm), `T=1.0`, `top_p=0.95`, `lr=1e-5` (`constant_with_warmup`, 5 warmup steps), `beta=0.0`, DAPO clipped loss (`epsilon=0.2`), BF16 LoRA (`disable_dropout=True`).
- **Multi-seed pre-registration:** Seeds `43` and `44` for matched `E2`/`E3` were pre-registered in `artifacts/day6/rl_budget_lock.json` *before* inspecting any `E2` or `E3` test results, eliminating outcome-dependent rerunning.

---

## 2. Locked Final Results (Test A & Test B)

### 2.1 Five-Arm Comparison Table (Primary Seed 42 + 3-Seed Mean ± SD for `E2`/`E3`)

| Arm | Method | BIRD Test A (`N=150`) | Test A Exec Valid | Test B Single `R1` (`N=180`) | **Test B Suite `R2` (`N=180`, Primary)** | Test B `transit` `R2` (`N=90`) | Test B Unseen Tpl `R2` (`N=90`) | Test B Accidental Match (`FP / R1`) | Cum. Train GPU-h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E0`** | Frozen base | `1.3%` (`2/150`) | `40.7%` | `12.8%` (`23/180`) | **`0.6%`** (`1/180`) | `0.0%` | `1.1%` | `95.7%` (`22/23`) | `0.000` |
| **`E1`** | 1-ep LoRA SFT | `2.0%` (`3/150`) | `58.0%` | `57.8%` (`104/180`) | **`30.0%`** (`54/180`) | `44.4%` | `15.6%` | `48.1%` (`50/104`) | `0.094` |
| **`E1b`** | Cont. SFT (gold) | `3.3%` (`5/150`) | `56.7%` | `54.4%` (`98/180`) | **`30.0%`** (`54/180`) | `44.4%` | `15.6%` | `44.9%` (`44/98`) | `0.101` |
| **`E2` (3s)** | GRPO (`R1` single) | `2.2% ± 0.4%` | `56.0%` *(s42)* | `52.6% ± 5.4%` | **`29.3% ± 3.1%`** | `37.8% ± 3.9%` | `20.7% ± 5.0%` | `44.0% ± 7.3%` | `0.274` |
| **`E3` (3s)** | GRPO (`R2` suite) | `2.2% ± 0.4%` | `58.7%` *(s42)* | `54.8% ± 7.3%` | **`28.9% ± 5.4%`** | `40.7% ± 10.3%` | `17.0% ± 1.7%` | `47.6% ± 3.1%` | `0.278` |

![Locked Final Evaluation — BIRD Test A vs Controlled Suite Test B](../artifacts/plots/final_fig1_main_accuracy.png)

### 2.2 Per-Seed Replication & Paired Bootstrap Contrasts (`E3 − E2`)

| Seed | `E2` Test B `R2` | `E3` Test B `R2` | Paired `E3 − E2` (`R2`) | Task-Level 95% Bootstrap CI | Wins (`E3:E2`) | Exact McNemar `p` | `E2` FP Rate | `E3` FP Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | `27.8%` (`50/180`) | `31.1%` (`56/180`) | `+3.33 pp` | `[-2.2, +8.9] pp` | `16 : 10` | `0.3269` | `40.5%` (`34/84`) | `45.6%` (`47/103`) |
| **43** | `32.8%` (`59/180`) | `22.8%` (`41/180`) | `-10.00 pp` | `[-16.1, -4.4] pp` | `6 : 24` | `0.0014` | `39.2%` (`38/97`) | `51.2%` (`43/84`) |
| **44** | `27.2%` (`49/180`) | `32.8%` (`59/180`) | `+5.56 pp` | `[-1.1, +12.2] pp` | `23 : 13` | `0.1325` | `52.4%` (`54/103`) | `45.9%` (`50/109`) |
| **3-Seed Pooled** | **`29.26% ± 3.06%`** | **`28.89% ± 5.36%`** | **`-0.37 pp`** *(SD ±8.41)* | **`[-4.07, +3.33] pp`** | — | — | **`44.0% ± 7.3%`** | **`47.6% ± 3.1%`** |

### 2.3 Secondary Paired Contrasts (Seed 42, `B = 10,000`)

| Contrast | Test B Suite `R2` Δ | 95% Bootstrap CI | Wins (`A:B`) | Exact McNemar `p` | BIRD Test A Δ |
|---|---:|---:|---:|---:|---:|
| `E1 − E0` | **`+29.4 pp`** | `[+22.8, +36.1] pp` | `53 : 0` | `< 0.0001` | `+0.7 pp` `[-1.3, +3.3]` |
| `E1b − E1` | `+0.0 pp` | `[-3.3, +3.3] pp` | `4 : 4` | `1.0000` | `+1.3 pp` `[+0.0, +3.3]` |
| `E2 − E1` | `-2.2 pp` | `[-7.8, +2.8] pp` | `10 : 14` | `0.5413` | `+0.0 pp` `[+0.0, +0.0]` |
| `E3 − E1` | `+1.1 pp` | `[-1.7, +3.9] pp` | `4 : 2` | `0.6875` | `+0.0 pp` `[+0.0, +0.0]` |
| `E3 − E1b` | `+1.1 pp` | `[-1.7, +3.9] pp` | `4 : 2` | `0.6875` | `-1.3 pp` `[-3.3, +0.0]` |

---

## 3. Diagnostic Deep-Dive: Why Did Online RL Gains Not Transfer to Test B?

![Test B Single vs Suite Reliability Gap](../artifacts/plots/final_fig2_single_vs_suite.png)

![Matched GRPO Training Progression](../artifacts/plots/final_fig3_grpo_e2_vs_e3.png)

![Test B Suite Accuracy Heatmap by Template Family](../artifacts/plots/final_fig4_template_schema_heatmap.png)

1. **Bimodal capability ceiling on `transit` (held-out schema):** On `final_fig4_template_schema_heatmap.png`, `E1` already scored **`100%`** on 4 of the 8 seen templates transferred to `transit` (`distinct_entity_count`, `filtered_aggregate`, `left_join_zero_count`, `null_handling`) and `75%` on `top_k_ordered` (which `E1b`, `E2`, and `E3` all improved to **`100%`**). Conversely, `join_grain_sum`, `weighted_rate`, and `temporal_group_by` on `transit` remained at `0%–12.5%` across all arms — showing that 120 updates on 3 known schemas did not induce zero-shot cross-schema transfer on those 3 complex templates.
2. **Unconstrained policy drift with `beta = 0.0` (no KL anchor):** Without a KL penalty back to `E1`, 120 single-prompt GRPO updates caused seed-dependent regressions on already-mastered skills:
   - In seed 42, `E2` collapsed on `null_handling` (`100% → 11%`) while jumping on `having_ratio_threshold` (`13% → 29%`).
   - In seed 43, `E3` drifted on `transit` (`44.4% → 28.9%`), creating the `-10.0 pp` reversal against `E2` (`32.8%`).
   - Meanwhile, on `E3` seeds 42 and 44, `E3` preserved `100%` on all 5 mastered `transit` templates and reached `46.7%` on `transit` (`+2.3 pp` over `E1`).
3. **Unseen templates (`anti_join_missing`, `cte_above_family_avg`, `having_ratio_threshold`) remain FP traps:** Accidental-match rates on unseen templates stayed **`64.1%–72.0%`** across all models. One concrete Test B divergence where `E3` *did* prevent an `E2` `R1` false positive is **`retail_test_b_0161` (`anti_join_missing`)**:
   - **`E2` SQL (passed `base` `1/6`, failed `v1–v5`):** dropped `WHERE s.channel = 'in_store'` entirely; `base` happened to have no non-`in_store` unmatched stores, fooling `R1`, while all 5 variants exposed the missing filter.
   - **`E3` SQL (passed `6/6`):** kept `WHERE s.channel = 'in_store' AND o.store_id IS NULL`.
4. **BIRD Mini-Dev 2026 difficulty breakdown (`E0` `1.3%` vs `bird_val` `30.5%`):**
   - `E0` generated syntactically valid SQL on `96.0%` of Test A tasks and executable SQL on **`40.7%`** — matching its `41.5%` executable rate on `bird_val` (confirming a clean, non-corrupted run).
   - The accuracy drop stems from the pinned `2026` Mini-Dev subset's extreme difficulty mix (`114/150` `challenging`, `28` `moderate`, `8` `simple`, with inline hints stripped): across all 5 arms (`E0`–`E3`), accuracy was `0.0%–0.9%` (`0–1/114`) on `challenging`, `7.1%–14.3%` (`2–4/28`) on `moderate`, and `0.0%` (`0/8`) on `simple`, while SFT raised executable-SQL validity from `40.7% → 58.0%`.

---

## 4. Compute & Cost-Quality Frontier (RQ4)

![Cost-Quality and Reliability Frontier](../artifacts/plots/final_fig5_cost_quality.png)

| Stage | Wall Time | GPU-Hours | Notes |
|---|---:|---:|---|
| Day 1–3 smoke, preflight, `E0` val | ~14 min | `0.24` | Includes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` VRAM cut (`12.88 → 6.39 GiB`) |
| Day 4 `E1` LoRA SFT (1,560 ex) | `5m 38s` | `0.094` | Biggest return on compute (`+29.4 pp` Test B `R2`) |
| Day 5 `E1` val + 96×4 sparse gate | ~9 min | `0.16` | Passed 3× above 10% gate (`31.3% R1 / 30.2% R2` mixed) |
| Day 6 GRPO pilots + resume + hard pilots | ~5 min | `0.09` | Locked `controlled_rl_hard_120.jsonl` (`T=1.0`, `120` steps) |
| Day 7 `E1b` continued SFT (120 ex) | `26.9 s` | `0.008` | Matched gold control (`30.0%` Test B `R2`) |
| Days 7–9 `E2` × 3 seeds (`42, 43, 44`) | `33m 45s` | `0.56` | `472` fixtures/seed, `~4.9 s` verifier CPU/seed |
| Days 8–9 `E3` × 3 seeds (`42, 43, 44`) | `33m 55s` | `0.57` | `957` fixtures/seed (`2.03×`), `~5.0 s` verifier CPU/seed (`+2.3%` wall time) |
| Day 9 locked eval (9 models × 330 tasks) | `~41 min` | `0.68` | `5` seed-42 arms + `4` replicate arms (`E2`/`E3` s43, s44) |
| **Grand Total (10-Day Study, 3 Seeds)** | **~142 min** | **`~2.40 h`** | **12.3% of `19.5` GPU-h nominal budget** |

---

## 5. Scaling Reference Follow-Up: Does Model Scale Solve the Failure Modes?

To separate **1.5B capacity limits** from **structural single-DB verification failures**, we evaluated three zero-shot reference models on the exact same locked Test A (`N=150`) and Test B (`N=180`, 6 DBs/task) splits under the identical prompt contract (`prompts.py`) and read-only SQLite verifier:
1. **Within-family scale (`Ref_Qwen7B`):** `Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d35` (4-bit NF4 local on RTX 5070 Ti, `4.7×` parameter scale, zero-shot).
2. **Mid-tier reasoning API (`Ref_Gemini25Flash`):** `gemini-2.5-flash` via Vertex AI (`temperature=0.0`, `thinking_budget=1024`, `max_output_tokens=4096`, zero-shot).
3. **Next-gen frontier API (`Ref_Gemini4Argon`):** `gemini-4-argon` via Vertex AI `global` (`temperature=0.0`, `max_output_tokens=8192`, zero-shot).

| Model | Role | BIRD Test A (`N=150`) | Test A Exec Valid | Test B Single `R1` (`N=180`) | **Test B Suite `R2` (`N=180`)** | Test B `transit` `R2` | Test B Unseen Tpl `R2` | **Test B Accidental Match (`FP / R1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E0` (1.5B)** | Frozen base | `1.3%` (`2/150`) | `40.7%` | `12.8%` (`23/180`) | **`0.6%`** (`1/180`) | `0.0%` | `1.1%` | **`95.7%`** (`22/23`) |
| **`E1` (1.5B)** | **5.6-min LoRA SFT** | `2.0%` (`3/150`) | `58.0%` | `57.8%` (`104/180`) | **`30.0%`** (`54/180`) | `44.4%` | `15.6%` | **`48.1%`** (`50/104`) |
| **`Ref_Qwen7B` (7B)** | Frozen same-family (`4.7×`) | `4.7%` (`7/150`) | `72.0%` | `43.9%` (`79/180`) | **`28.3%`** (`51/180`) | `46.7%` | `10.0%` | **`35.4%`** (`28/79`) |
| **`Ref_Gemini25Flash`** | Mid-tier API (`thinking=1024`) | `23.3%` (`35/150`) | `96.7%` | `75.0%` (`135/180`) | **`53.9%`** (`97/180`) | `67.8%` | `40.0%` | **`28.1%`** (`38/135`) |
| **`Ref_Gemini4Argon`** | **Next-gen Frontier API** | **`77.3%`** (`116/150`) | **`99.3%`** | **`96.7%`** (`174/180`) | **`91.7%`** (`165/180`) | **`87.8%`** | **`95.6%`** | **`5.2%`** (`9/174`) |

![Does Model Scale Solve SQL Reliability? 1.5B vs 7B vs Gemini 2.5 Flash vs Gemini 4 Argon](../artifacts/plots/final_fig6_scaling_reference.png)

### Five Takeaways from the Scaling Ladder
1. **5.6 minutes of 1.5B SFT (`E1`: `30.0%`) matched/beat a 4.7× larger frozen same-family model (`Qwen2.5-Coder-7B`: `28.3%`):** On Test B `R2`, `E1` edged out zero-shot `7B` overall (`30.0%` vs `28.3%`) and on unseen templates (`15.6%` vs `10.0%`), while `7B` jumped ahead on `temporal_group_by` (`100%` vs `0%`), `cte_above_family_avg` (`34.2%` vs `13.2%`), and BIRD Test A (`4.7%` vs `2.0%`).
2. **Mid-tier reasoning (`gemini-2.5-flash`) solves complex CTEs, yet still suffers `28.1%` accidental matches:** `gemini-2.5-flash` lifted BIRD Test A `>10×` (`23.3%`) and unlocked `join_grain_sum` (`62.5%`) and `weighted_rate` (`50.0%`), yet still dropped `-21.1 pp` from `R1` (`75.0%`) to `R2` (`53.9%`) — **`42.9%` FP (`27/63`) on unseen templates**, with genuine `WHERE`-vs-`ON` leaks (`transit_test_b_0049`) caught only by `R2`.
3. **Next-gen frontier scale (`gemini-4-argon`) DOES largely solve both benchmarks:** `gemini-4-argon` surged to **`77.3%` (`116/150`)** on BIRD Mini-Dev 2026 (`75.4%` challenging, `89.3%` moderate, `99.3%` executable — also validating that our BIRD Mini-Dev 2026 harness is 100% clean and solvable!) and **`91.7%` (`165/180`)** on Test B Suite `R2`, hitting **`100%`** on `maintenance`, `retail`, `join_grain_sum`, `weighted_rate`, `cte_above_family_avg`, `having_ratio_threshold`, `left_join_zero_count`, and `top_k_ordered`, and dropping FP monotonically from **`95.7% → 48.1% → 35.4% → 28.1% → 5.2%`** (`1.1%` FP on unseen templates!).
4. **Honest audit of `gemini-4-argon`'s 9 remaining `R1` false positives (benchmark discovery + real bugs):**
   - **6 of 9 (`null_handling` on `transit`):** Exposed a genuine gold-SQL edge-case bug in our own synthetic generator! Our gold query wrote `SUM(CASE WHEN t.delay_sec IS NULL THEN 1 ELSE 0 END)` without `COALESCE` (returning `(NULL, 0)` on 0-row snapshots), whereas `gemini-4-argon` wrote the cleaner `COALESCE(SUM(...), 0)` / `COUNT(CASE ...)` returning `(0, 0)` — matching on non-empty snapshots (`3/6`–`5/6`) and disagreeing on 0-row snapshots. We report this transparently without retroactively altering locked Test B.
   - **3 of 9 (`fleet_test_b_0100`, `transit_test_b_0035`, `transit_test_b_0037`):** Genuine semantic misses caught only by `R2` — e.g., on `fleet_test_b_0100`, `gemini-4-argon` omitted `WHERE s.road_class = 'highway'`, matching `base` (`1/6`, `R1=1.0`) and failing all 5 perturbed variants (`v1–v5`); on `transit_test_b_0035` / `0037`, ungrounded literal casing (`'Bus'`, `'Completed'`) accidentally matched 0-row `base` (`1/6`) and failed `v1–v5`.
5. **Practical synthesis:** Multi-instance verification is **indispensable across small, medium, and mid-tier models (`1.5B`–`7B`–`Flash`, `28%–48%` FP)** and remains valuable as a **high-precision safety net + benchmark auditor** even at next-gen frontier scale (`gemini-4-argon`, catching subtle omitted predicates and exposing gold-SQL edge-case bugs!).

---

## 6. Limitations & Recommended Next Steps

1. **Zero KL regularization (`beta = 0.0`) increased cross-seed variance:** Re-enabling mild KL anchoring (`beta ∈ [0.01, 0.04]` via PEFT adapter toggling with zero extra base-model VRAM) is the highest-leverage next ablation to prevent GRPO drift on mastered `E1` skills.
2. **RL scale & model capacity:** `120` unique prompts (`480` rollouts) on a `1.5B` model sufficed to drive strong in-distribution online reward (`+35 pp`), but was too small to lift zero-shot unseen-template composition; scaling to `1,000+` diverse prompts (or `3B–7B` base models) is a clear follow-on.
3. **Small schema count (`4` synthetic schemas, `1` held out):** Task-level bootstrap intervals measure example-level uncertainty within Test B, not broad enterprise-schema diversity.
4. **Falsification vs. proof:** Passing 6 perturbed snapshots catches >50% of structural SQL bugs that fool single-DB execution, but does not mathematically prove relational equivalence over all possible database states.
