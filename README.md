# Verifier-Aware Post-Training for Reliable Analytical SQL

> **Project Overview & Live Results Page:** [https://bshreyas13.github.io/verified-sql-posttraining/](https://bshreyas13.github.io/verified-sql-posttraining/) (built from [docs/index.html](docs/index.html) via `python3 scripts/build_site.py`)

A two-week research-engineering and learning project investigating whether a more discriminating, multi-instance executable reward improves out-of-distribution semantic reliability when post-training a small open-weight language model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`) with SFT and GRPO on a single RTX 5070 Ti (16 GB).

**Status:** **10/10 Days Complete** — Full 3-seed matched RL study (`seeds 42, 43, 44`), locked Test A & Test B evaluation, paired bootstrap CIs, all 5 Section 9 figures, final reports, and **71/71 offline CPU & GPU tests** passing (`~2.40` GPU-h total spent on 1× RTX 5070 Ti).

## Key Measured Findings (Locked Test A & Test B)

Full write-up & limitations: [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md) | [reports/MODEL_CARD.md](reports/MODEL_CARD.md) | [reports/DATA_CARD.md](reports/DATA_CARD.md)

| Arm | Method | BIRD Test A (`N=150`) | Test B Single `R1` (`N=180`) | **Test B Suite `R2` (Primary)** | Accidental-Match (`FP / R1`) | Cum. Train GPU-h |
|---|---|---:|---:|---:|---:|---:|
| **`E0`** | Frozen base | `1.3%` (`2/150`) | `12.8%` (`23/180`) | **`0.6%`** (`1/180`) | `95.7%` (`22/23`) | `0.000` |
| **`E1`** | 1-ep BF16 LoRA SFT | `2.0%` (`3/150`) | `57.8%` (`104/180`) | **`30.0%`** (`54/180`) | `48.1%` (`50/104`) | `0.094` |
| **`E1b`** | Cont. SFT (gold) | `3.3%` (`5/150`) | `54.4%` (`98/180`) | **`30.0%`** (`54/180`) | `44.9%` (`44/98`) | `0.101` |
| **`E2`** *(3 seeds)* | GRPO (`R1` single) | `2.2% ± 0.4%` | `52.6% ± 5.4%` | **`29.3% ± 3.1%`** | `44.0% ± 7.3%` | `0.274` / seed |
| **`E3`** *(3 seeds)* | GRPO (`R2` suite) | `2.2% ± 0.4%` | `54.8% ± 7.3%` | **`28.9% ± 5.4%`** | `47.6% ± 3.1%` | `0.278` / seed |
| **`Ref_Qwen7B`** *(7B)* | Frozen same-family (4-bit) | `4.7%` (`7/150`) | `43.9%` (`79/180`) | **`28.3%`** (`51/180`) | `35.4%` (`28/79`) | `0.000` *(zero-shot)* |
| **`Ref_Gemini25Flash`** | Mid-tier API (`thinking=1024`) | `23.3%` (`35/150`) | `75.0%` (`135/180`) | **`53.9%`** (`97/180`) | `28.1%` (`38/135`) | API *(zero-shot)* |
| **`Ref_Gemini4Argon`** | Next-gen Frontier API | **`77.3%`** (`116/150`) | **`96.7%`** (`174/180`) | **`91.7%`** (`165/180`) | **`5.2%`** (`9/174`) | API *(zero-shot)* |

- **RQ1 (SFT adaptation):** `E1` delivered **`+29.4 pp`** on locked Test B `R2` (`p < 1e-15`, `53:0` wins) in `5m 38s`, matching/beating a 4.7× larger frozen `Qwen2.5-Coder-7B` (`28.3%`).
- **Single-DB evaluation gap across scale:** Accidental matches drop monotonically with capability — `95.7%` (`1.5B` frozen) → `48.1%` (`1.5B` SFT) → `35.4%` (`7B`) → `28.1%` (`gemini-2.5-flash`, `42.9%` on unseen templates) → **`5.2%` (`9/174` on `gemini-4-argon`**, where `6/9` exposed a gold-SQL `COALESCE` edge case and `3/9` caught genuine omitted filter/casing bugs). Next-gen frontier scale (`gemini-4-argon`: `77.3%` BIRD Test A, `91.7%` Test B `R2`) largely solves structural SQL traps while confirming our verifier harness is clean and solvable.
- **RQ2 & RQ3 (3-seed null result at 120 steps, `β=0`):** Despite `E3` surging `+35.0 pp` online during training (`0.217 → 0.567`), 3-seed pooled `E3 − E2` on OOD Test B `R2` was **`-0.37 pp`** (`95% CI [-4.07, +3.33]`, per-seed `+3.33 / -10.00 / +5.56 pp`). Pre-registering seeds `43` and `44` before inspecting test scores exposed high cross-seed variance under `beta=0.0` and prevented a false single-seed claim.
- **RQ4 (Multi-DB cost):** Checking `2.03×` fixtures (`957` vs `472`) added only `+0.10 s` verifier CPU and `+2.3%` (`+15 s`) wall time per 120-step arm.

## Research Plan & Progress

- Project overview & current results site: [https://bshreyas13.github.io/verified-sql-posttraining/](https://bshreyas13.github.io/verified-sql-posttraining/) ([docs/index.html](docs/index.html))
- Progress tracker (live checklist, budget, experiment matrix, provenance): [docs/PROGRESS.md](docs/PROGRESS.md)
- Full plan, hypotheses, splits, training configs, and Day 1–10 schedule: [docs/Verified_SQL_Post_Training_Research_and_Learning_Plan.md](docs/Verified_SQL_Post_Training_Research_and_Learning_Plan.md)

### Research Questions

- **RQ1 (Adaptation):** Does SFT improve valid SQL generation and execution accuracy over a frozen instruction-tuned model?
- **RQ2 (Post-training):** Given the same SFT checkpoint, does RLVR improve out-of-distribution semantic reliability over additional SFT?
- **RQ3 (Reward validity, primary):** Does a multi-instance suite reward (`R2`) reduce accidental correctness compared to a single-instance execution reward (`R1`) under a matched training setup?
- **RQ4 (Cost):** How much extra verifier compute, GPU time, and training-sample complexity are required?

### Notation & Symbol Legend

| Symbol | Meaning |
|---|---|
| `M(q, d)` | Binary match (`1` or `0`): candidate SQL `q` parses as read-only `SELECT`/CTE, executes safely on DB instance `d`, and matches gold output under the task contract. |
| `R1` | **Single-instance execution reward:** `M(q, d₀)` evaluated only on the base database snapshot (`base`). |
| `R2` | **Multi-instance suite reward:** `min(M(q, d₀), …, M(q, dₖ))` — `1` iff the query matches *every* schema-preserving perturbed snapshot (`base` + `v1…vₖ`). |
| `R3` | **Optional dense reward:** mean pass fraction across snapshots (stretch ablation only). |
| `FP` / Accidental Match | Query passes `R1` (`1.0`) on `base` but fails ≥1 perturbed variant under `R2` (`0.0`). Rate = `|pass R1 ∧ fail R2| / |pass R1|`. |
| `E0` / `E1` / `E1b` | `E0`: frozen `Qwen2.5-Coder-1.5B-Instruct`; `E1`: 1-epoch BF16 LoRA SFT (1,560 demos); `E1b`: continued SFT control from `E1` on the locked 120 RL prompts + gold SQL. |
| `E2` / `E3` | Paired GRPO (`G=4`, `β=0`, DAPO) runs from identical fresh copies of `E1` under matched prompt order & budget: `E2` uses `R1`, `E3` uses `R2`. |
| `Test A` / `Test B` | Locked final benchmarks (untouched until Day 9): **Test A** = BIRD Mini-Dev 2026 (`150` tasks); **Test B** = Controlled suite (`180` tasks: `90` held-out `transit` schema + `90` unseen templates, `6` DBs/task). |

## Related Work

Checking SQL against several database instances is not new, and this project is a small-scale replication and extension:

- Zhong, Yu & Klein, [Semantic Evaluation for Text-to-SQL with Distilled Test Suites](https://arxiv.org/abs/2010.02840) (EMNLP 2020): test-suite evaluation.
- Rai, Singh & Aggarwal, [Single-Database Rewards Are Hackable](https://arxiv.org/abs/2611.34363) (preprint, 2026): the closest prior work, using multi-database execution as a GRPO reward. It found no in-domain accuracy gain in its setting (one synthetic schema, 3.35B model, 60 steps, 3 seeds).

Passing a test suite does not prove semantic equivalence. This study's training runs use a single seed (42), so treat the R1 vs R2 comparison as exploratory. Full reference list: [research plan](docs/Verified_SQL_Post_Training_Research_and_Learning_Plan.md).

## Verified Environment

Validated on this workstation (`2026-12-22`):

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti (`15.92 GiB` / `16303 MiB`), compute capability `12.0` (`sm_120`), BF16 supported |
| Host driver | NVIDIA driver `610.88` (CUDA UMD `13.3`) |
| WSL 2 | Ubuntu `24.04` (kernel `6.6.87.2-microsoft-standard-WSL2`), `31 GiB` host RAM |
| Docker | Docker Engine `29.1.3`, Docker Compose `v5.0.0`, `nvidia-container-runtime` |
| Base image | `docker.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime@sha256:7db0e1bf4b1ac274ea09cf6358ab516f8a5c7d3d0e02311bed445f7e236a5d80` |
| Built image | `verified-sql:5070ti` (`sha256:3a9e941b89d0fd543635ee40f670e97e7d482ff21a4162104c48dac0643f9ca3`) |
| Optional Unsloth image | `verified-sql:5070ti-unsloth` (`sha256:602e58945ede1cd1a61bd2f44cbfab718aebb184632674af9542c289a80bebc9`, [Dockerfile.unsloth](Dockerfile.unsloth)) |
| Dev container | `verified-sql-5070ti` (non-root UID/GID `1000:1000`, `shm_size: 2gb`, `127.0.0.1:8888:8888`) |

Key locked versions (full freeze in [requirements.lock](requirements.lock)):

- `torch==2.7.0+cu128` (`CUDA 12.8`), `torchvision==0.22.0+cu128`, `torchaudio==2.7.0+cu128`
- `trl==0.26.1` (`SFTConfig`, `GRPOConfig` verified)
- `transformers==4.57.6`, `peft==0.18.1`, `accelerate==1.16.0`, `datasets==5.0.1`, `bitsandbytes==0.51.0` (4-bit NF4 verified on `sm_120`)
- `sqlglot==30.41.0`, `pytest==9.2.0`, `pyyaml==6.0.2`, `pandas==3.1.2`, `matplotlib==3.11.2`, `jupyterlab==4.7.0`

## Getting Started

Run all commands from the **WSL 2 Ubuntu-24.04 shell** under the native Linux filesystem (do not run from `/mnt/c` or OneDrive).

### 1. Prerequisites & Cache Setup

Verify GPU visibility from WSL and create the persistent host Hugging Face cache directory (so it is owned by your user rather than `root`):

```bash
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,compute_cap --format=csv
mkdir -p ~/ml-cache/huggingface
```

### 2. Build the Docker Image

```bash
cd /home/bshreyas/projects/fine-tuning-experiements/verified-sql-posttraining
docker build -t verified-sql:5070ti .
```

The `Dockerfile` pins `torch`, `torchvision`, and `torchaudio` to the base image's CUDA builds via a pip constraint file so dependency resolution cannot accidentally replace CUDA PyTorch with a CPU wheel, and verifies `pip check` passes.

> **Note:** On another user/machine where your UID/GID is not `1000:1000`, pass `--build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g)` when building and export `LOCAL_UID=$(id -u) LOCAL_GID=$(id -g)` before running `docker compose up -d`.

### 3. Start the Dev Container

```bash
docker compose up -d
docker ps --filter name=verified-sql-5070ti
```

Open an interactive shell inside the container:

```bash
docker exec -it verified-sql-5070ti bash
```

Launch JupyterLab for notebooks (available at `http://127.0.0.1:8888`):

```bash
docker exec -it verified-sql-5070ti jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

For Unsloth reference notebooks (isolated image so primary training stays free of custom-kernel/dependency confounds, available at `http://127.0.0.1:8889`):

```bash
docker build -f Dockerfile.unsloth -t verified-sql:5070ti-unsloth .
docker compose --profile unsloth up -d unsloth
docker exec -it verified-sql-5070ti-unsloth jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

Stop and remove the container when finished (checkpoints and cached models persist on host bind mounts):

```bash
docker compose down
```

### 4. Run the GPU & Stack Smoke Test

Inside the running container:

```bash
docker exec verified-sql-5070ti python scripts/gpu_smoke.py
```

This checks CUDA availability, `compute_capability == (12, 0)`, `sm_120` in `torch.cuda.get_arch_list()`, BF16 support, a real BF16 forward/backward pass with finite loss and gradients, key package imports (including `SFTConfig` and `GRPOConfig`), and write access to `/cache/huggingface`.

### 5. Ephemeral / Offline Run Pattern

Once models and datasets are cached in `~/ml-cache/huggingface`, run isolated training or verifier jobs with `--network none`. Pass `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` because `transformers 4.57.6` otherwise tries to contact Hugging Face during tokenizer regex checks even when `local_files_only=True`:

```bash
docker run --rm --gpus all --shm-size=2g --network none \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" -v "$HOME/ml-cache:/cache" \
  verified-sql:5070ti python scripts/gpu_smoke.py
```

Do not mount SSH keys, the Docker socket, or unrelated host directories during verifier execution.

## Day 1 Setup: Model & BIRD Data

### Pinned Model & Preflight

- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` pinned at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a` in [configs/model_5070ti.yaml](configs/model_5070ti.yaml)
- Cache weights and verify a 1-step BF16 LoRA masked-loss forward/backward pass:

```bash
docker exec verified-sql-5070ti python scripts/cache_model.py
```

Verified result: `18.46M / 1.56B` trainable LoRA params (`1.18%`), exact match between library and manual shifted cross-entropy loss (`0.437659`), peak `3.54 GiB` allocated / `4.02 GiB` reserved.

### BIRD Datasets & Frozen Splits

- Train metadata: `birdsql/bird23-train-filtered@4068469807b255fcfc0816bdd520946fe460d256` (6,601 rows)
- Mini-Dev metadata: `birdsql/bird_mini_dev@5b256b5a9c17478f06ed6912612e9a14d17065c8` (500 rows)
- Re-run data preparation (downloads `train.zip` 8.92 GB + `minidev.zip` 801 MB into gitignored `data/raw/bird/`; ~52 GB extracted on disk):

```bash
docker exec verified-sql-5070ti python -m verified_sql.data.prepare_bird
```

Frozen DB-level split summary (full provenance, SHA-256 checksums, and filter counts in [data/manifests/bird_summary.json](data/manifests/bird_summary.json) and [data/manifests/bird_splits_ids.json](data/manifests/bird_splits_ids.json); zero DB overlap verified):

| Split | Rows | DBs | Notes |
|---|---:|---:|---|
| `bird_train_sft` | 1,200 | 54 | Balanced sample from `bird_train_all` (4,363 kept / 54 DBs) |
| `bird_val` | 954 | 9 | Held-out training DBs |
| `bird_minidev_compatible` | 396 | 9 | Compatible (`<=1280` prompt / `<=256` completion tokens) |
| `bird_minidev_test_subset` | 150 | 9 | Stratified locked Test A subset (`challenging: 114, moderate: 28, simple: 8`) |

Filter drops:
- Train: `1,276` prompt over cap, `7` gold timeout, `1` completion over cap (`5,317 / 6,601` kept)
- Mini-Dev: `89` prompt over cap, `15` completion over cap (`396 / 500` kept)

Run CPU unit tests anytime (passes offline with no GPU):

```bash
docker exec verified-sql-5070ti pytest -v
```

## Day 2: Deterministic Read-Only SQLite Verifier

Built defense-in-depth SQL verification (`src/verified_sql/verifier/`) and TRL-compatible reward adapter ([src/verified_sql/rewards.py](src/verified_sql/rewards.py)):

- **Parser ([parser.py](src/verified_sql/verifier/parser.py)):** strict wrapper extraction (optional single SQL fence), single-statement SQLite AST validation via `sqlglot` (`SELECT`/`WITH`/set-ops only), rejects DDL/DML/PRAGMA/ATTACH and dangerous functions (`load_extension`, `fts3_tokenizer`).
- **Executor ([executor.py](src/verified_sql/verifier/executor.py)):** isolated `"spawn"` subprocess (CUDA-safe for GRPO), read-only immutable URI (`mode=ro&immutable=1`), `PRAGMA query_only=ON`, strict `set_authorizer` whitelist, progress-handler timeout + parent kill/respawn recovery, and row-limit enforcement.
- **Comparator ([compare.py](src/verified_sql/verifier/compare.py)):** ordered sequence or unordered multiset matching preserving duplicate multiplicity, strict `NULL` semantics, type-safe numeric tolerance (`int`/`float` equivalence, NaN rejected, tolerance bipartite matching on residual rows), and shape/column checks even on 0-row outputs.
- **Evaluator & rewards ([evaluator.py](src/verified_sql/verifier/evaluator.py), [rewards.py](src/verified_sql/rewards.py)):** `GoldCache` with repeatability checks; `single` (`R1`), `suite` (`R2`, fail-fast optional), and `dense` (`R3`) modes; `make_grpo_reward_fn` supporting raw string and chat-message completions plus `RewardBatchStats` logging.

Run the Section 4 motivating fleet counterexample demo:

```bash
docker exec verified-sql-5070ti python scripts/demo_motivating_example.py
```

Observed output (`DEMO_COUNTEREXAMPLE_OK`):

| Candidate | Snap A | Snap B | R1 | R2 |
|---|---|---|---:|---:|
| Correct `LEFT JOIN` (gold) | Match | Match | `1.0` | `1.0` |
| Wrong `INNER JOIN` | Match | Mismatch | `1.0` | `0.0` |
| Wrong `COUNT(*)` on `LEFT JOIN` | Match | Mismatch | `1.0` | `0.0` |

## VRAM Hygiene & GPU Monitoring

Windows desktop processes share the 16 GB RTX 5070 Ti (idle desktop usage was ~3.8 GiB during setup). Before starting SFT or GRPO runs, close unnecessary GPU-accelerated desktop apps so whole-device peak usage stays under ~13–14 GiB.

To sample GPU telemetry in a separate WSL terminal during a run:

```bash
mkdir -p artifacts/monitor
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu \
  --format=csv -l 5 > artifacts/monitor/gpu.csv
```

## Updating `requirements.lock`

If dependencies change after rebuilding the image, re-export the lockfile from the container:

```bash
docker exec verified-sql-5070ti python -m pip freeze > requirements.lock
```

## Repository Structure

```text
verified-sql-posttraining/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── compose.yaml
├── pyproject.toml
├── requirements.lock
├── configs/
│   ├── data_bird.yaml
│   ├── grpo_5070ti.yaml
│   ├── model_5070ti.yaml
│   └── sft_5070ti.yaml
├── data/
│   └── manifests/                  # tracked IDs, filter stats & SHA-256 hashes (raw/processed gitignored)
│       ├── bird_splits_ids.json
│       └── bird_summary.json
├── docs/
│   ├── PROGRESS.md
│   └── Verified_SQL_Post_Training_Research_and_Learning_Plan.md
├── scripts/
│   ├── cache_model.py
│   ├── demo_motivating_example.py
│   └── gpu_smoke.py
├── src/
│   └── verified_sql/
│       ├── __init__.py
│       ├── config.py
│       ├── prompts.py
│       ├── rewards.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── prepare_bird.py
│       └── verifier/
│           ├── __init__.py
│           ├── compare.py
│           ├── evaluator.py
│           ├── executor.py
│           └── parser.py
└── tests/
    ├── test_config_and_prompts.py
    └── test_verifier.py
```

## Next Steps (Day 1–10 Plan)

See Section 11 of [docs/Verified_SQL_Post_Training_Research_and_Learning_Plan.md](docs/Verified_SQL_Post_Training_Research_and_Learning_Plan.md):

1. **(Done)** Pin `Qwen/Qwen2.5-Coder-1.5B-Instruct`, fetch the compatible BIRD subset, and freeze split IDs.
2. **(Done)** Build and test the deterministic read-only SQLite verifier (`parser`, `executor`, `compare`), reward adapter, and counterexample regression tests.
3. **(Done — Day 3)** Generate controlled relational schema families and fixtures, run the mutation audit (`51.3%` R1 false positives exposed by R2), evaluate frozen `E0`, and pass longest-context SFT preflight.
4. **(Done — Days 4–8)** Trained `E1` (`5m 38s`), validated `E0 → E1` & passed sparse-reward gate, built hard synthetic RL curriculum (`controlled_rl_hard_120.jsonl`), verified paired `R1`/`R2` pilots & resume, and completed all matched production runs: `E1b` (`26.9s`), `E2` (`10m 47s`, `50.0%` mixed, `R1` Q1→Q4 `0.467→0.625`), and `E3` (`11m 02s`, `49.2%` mixed, `R2` Q1→Q4 `0.217→0.567`, `+35.0 pp`!).
5. **(Done — Days 9–10)** Evaluated all 5 arms + pre-registered 3-seed `E2`/`E3` replicates (`42, 43, 44`) on locked Test A (`150`) & Test B (`180`), computed paired bootstrap CIs & McNemar tests, generated all 5 Section 9 figures, verified `71/71` offline CPU tests, and published [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md), [MODEL_CARD.md](reports/MODEL_CARD.md), and [DATA_CARD.md](reports/DATA_CARD.md).
