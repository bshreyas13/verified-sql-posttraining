# Data Card — Verified SQL Post-Training

**Project:** `verified-sql-posttraining`  
**Repository:** [https://github.com/bshreyas13/verified-sql-posttraining](https://github.com/bshreyas13/verified-sql-posttraining)  
**Last updated:** 2026-12-24  

This data card documents all public external benchmarks and synthetic SQLite datasets used in this study, their pinned revisions, licensing/attribution, filtering rules, split-isolation guarantees, and known limitations.

---

## 1. Public Anchor Benchmark: BIRD 2026

### Source & Pinned Revisions
- **Training set:** `birdsql/bird23-train-filtered` pinned at commit `4068469807b255fcfc0816bdd520946fe460d256` (`train.zip` SHA-256: `66e9e3115b59559554013aa3b124156249f30437a6b4e4f96de3d2dfb5ae8cbc`).
- **Evaluation set (Test A):** `birdsql/bird_mini_dev` pinned at commit `5b256b5a9c17478f06ed6912612e9a14d17065c8` (`minidev.zip` SHA-256: `cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f`).
- **Attribution & License:** BIRD-SQL / HKU & Alibaba DAMO Academy (CC BY-SA 4.0 / original benchmark terms). Raw SQLite database archives (`data/raw/bird/`) are **not redistributed** in this repository; users fetch them directly via `python -m verified_sql.data.prepare_bird`.

### Filtering & DB-Level Split Isolation
All records were tokenized with `Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397ee46e1388853d2af2c993145b0f1098a` under the shared prompt contract (`src/verified_sql/prompts.py`), filtered to `≤ 1,280` prompt tokens and `≤ 256` completion tokens, and verified for gold SQL execution inside the read-only sandbox:

| Split | Rows | Distinct DBs | Role | Notes |
|---|---:|---:|---|---|
| `bird_train_sft` | `1,200` | `54` | `E1` SFT training | Balanced sample from `4,363` kept train rows |
| `bird_val` | `954` | `9` | Non-test validation | Held-out training DBs (200-task slice used in Day 3/5 val) |
| `bird_minidev_test_subset` | `150` | `9` | **Locked Test A** | Stratified subset (`114` challenging, `28` moderate, `8` simple) |
| `bird_minidev_compatible` | `396` | `9` | Stretch full Mini-Dev | All length-compatible Mini-Dev rows |

- **Drops:** Train dropped `1,276` over prompt cap, `7` gold timeouts, `1` over completion cap (`5,317 / 6,601` kept). Mini-Dev dropped `89` over prompt cap, `15` over completion cap (`396 / 500` kept).
- **Zero DB overlap:** Verified programmatically (`db_isolation_verified: true`) across train, val, and Mini-Dev. Frozen IDs and SHA-256 checksums live in [bird_summary.json](../data/manifests/bird_summary.json) and [bird_splits_ids.json](../data/manifests/bird_splits_ids.json).
- **Version caveat:** The pinned Hugging Face `bird_mini_dev` release (`2026` update) is substantially harder and has fewer inline hints than the legacy `minidev.zip` JSON (`114/150` labeled `challenging` vs. `102/500` in the older JSON; only `13` shared question strings). Scores on Test A are therefore **not directly comparable** to published numbers on the legacy Mini-Dev split, and the `8` `simple` tasks are too few to interpret standalone.

---

## 2. Controlled Multi-Instance Synthetic Suite

### Purpose & Construction
BIRD provides only **one static SQLite snapshot per database**, making it impossible to distinguish semantically correct SQL from accidental single-snapshot matches. To test **RQ3**, we generated a 100% synthetic, foreign-key-valid relational suite (`src/verified_sql/data/generate_fixtures.py`) across **4 schema families** and **11 analytical SQL templates**:

- **Training schemas (`3`):** `fleet` (vehicles, routes, trips, telemetry), `retail` (stores, customers, orders, order_items), `maintenance` (assets, work_orders, inspections, parts_used).
- **Completely held-out OOD schema (`1`, Test B only):** `transit` (agencies, lines, stops, ridership_logs).
- **Seen templates (`8`):** `left_join_zero_count`, `left_join_on_vs_where`, `null_safe_coalesce_sum`, `distinct_entity_count`, `join_grain_sum`, `having_group_filter`, `case_conditional_rate`, `top_k_ordered` (`ordered: true`).
- **Held-out unseen templates (`3`, validation + Test B only):** `having_ratio_threshold`, `anti_join_missing`, `cte_above_family_avg`.

### Snapshot Perturbations (`base`, `v1`, …, `v5`)
Every task shares one identical schema and natural-language question across multiple constraint-valid SQLite snapshots generated with disjoint seeds:
- `base_clean`: moderate baseline population where naive SQL mistakes frequently match gold by coincidence.
- Perturbed variants (`v1`–`v5`): systematically inject **zero-match parent entities**, **1-to-many join fan-out duplicates**, **NULL values in filtered/aggregated columns**, **skewed group weights**, **date-boundary rows**, and **tie-breaking stress cases**.

### Frozen Splits (Controlled Suite + Hard RL Curriculum)

| Split | Tasks | Fixtures / Task | Schemas | Templates | Role |
|---|---:|---:|---|---|---|
| `controlled_sft` | `360` | `3` | `fleet`, `retail`, `maintenance` | 8 seen | `E1` SFT training |
| `controlled_rl_pool` / `controlled_rl_120` | `180` / `120` | `3` | `fleet`, `retail`, `maintenance` | 8 seen | Original RL pool (saturated in Day 6 easy pilot) |
| `controlled_rl_hard_120` | `120` | `3` | `fleet` (40), `maintenance` (41), `retail` (39) | **6 hard multi-clause RL templates** | **Locked Days 7–8 `E1b`/`E2`/`E3` training** |
| `controlled_val` | `96` | `5` | `fleet`, `retail`, `maintenance` | `72` seen + `24` unseen | Non-test validation & sparse-reward gate |
| `controlled_test_b` | `180` | `6` | `90` held-out `transit` + `90` known | `90` seen (`transit`) + `90` unseen | **Locked Test B (Primary RQ3 evaluation)** |

### Hard RL Curriculum (`controlled_rl_hard_120.jsonl`)
Generated by `src/verified_sql/data/generate_rl_curriculum.py` (`seed=42`, disjoint fixture seed base `250,000+`, SHA-256 `563233e6af3409f92900d23a03dfe8ec7dad88bfddf678c947bb01b572f9dd12`) across 6 multi-clause analytical templates on training schemas only:
- `join_grain_sum_hard` (20), `exposure_rate_zero_safe` (20), `multi_metric_left_join` (20), `conditional_share_ratio` (21), `three_table_distinct_ordered` (20, `ordered=True`), `null_safe_multi_filter_agg` (19).

### Leakage & Privacy Guarantees
- **Zero leakage:** Automated regression tests (`tests/test_controlled_fixtures.py`) enforce zero overlap of `task_id`, `(schema, question)`, `(schema, gold_sql)`, task seeds, fixture seeds, and fixture paths across `controlled_sft`, `controlled_rl_pool`, `controlled_rl_hard_120`, `controlled_val`, and locked `controlled_test_b`, plus strict exclusion of `transit` and `UNSEEN_TEMPLATES` from all training splits.
- **100% synthetic / public-safe:** Zero proprietary, private, or personally identifiable data appears anywhere in the controlled suite or hard RL curriculum.

---

## 3. Known Data Limitations
1. **Small number of schema families (`4` total, `1` held out):** Task-level bootstrap CIs capture example-level uncertainty within Test B, not broad cross-domain schema diversity.
2. **Counterexample falsification ≠ equivalence proof:** Passing all 6 Test B snapshots (`R2 = 1.0`) falsifies many structural SQL bugs (51.3% of wrong mutants fooled `R1` and were exposed by `R2`), but does not mathematically prove relational equivalence over all possible databases.
3. **Synthetic prompt phrasing regularity:** Controlled prompts follow clean analytical wording with explicit column/contract hints; real-world enterprise schemas and BIRD questions contain noisier naming and implicit business logic.
