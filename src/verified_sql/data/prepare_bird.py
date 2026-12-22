"""Download, validate, tokenize, filter, and split BIRD train and Mini-Dev datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import sqlglot
from huggingface_hub import hf_hub_download
from sqlglot import exp
from transformers import AutoTokenizer

from verified_sql.config import load_bird_data_config, load_model_config
from verified_sql.prompts import count_task_tokens, extract_sqlite_schema

_FORBIDDEN_EXP_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
)
FORBIDDEN_EXP_TYPES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_EXP_NAMES if hasattr(exp, name)
)
ALLOWED_ROOT_TYPES = tuple(
    getattr(exp, name) for name in ("Select", "Union", "Intersect", "Except") if hasattr(exp, name)
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[download] Using existing file: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0

    req = urllib.request.Request(url, headers={"User-Agent": "verified-sql-posttraining/0.1"})
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")
        print(f"[download] Resuming {dest.name} from {existing / 1e6:.1f} MB")
    else:
        print(f"[download] Downloading {url} -> {dest}")

    t0 = time.monotonic()
    downloaded_this_run = 0
    last_report = existing
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status == 200:
            # Server ignored Range header; restart cleanly.
            existing = 0
            mode = "wb"
        elif existing > 0 and status == 206:
            mode = "ab"
        else:
            mode = "wb"

        content_length = resp.headers.get("Content-Length")
        total = existing + int(content_length) if content_length else None

        with part.open(mode) as f:
            while chunk := resp.read(chunk_size):
                f.write(chunk)
                downloaded_this_run += len(chunk)
                current = existing + downloaded_this_run
                if current - last_report >= 100 * 1024 * 1024:
                    elapsed = max(time.monotonic() - t0, 1e-6)
                    speed_mbs = (downloaded_this_run / 1e6) / elapsed
                    if total:
                        pct = 100.0 * current / total
                        print(
                            f"[download] {dest.name}: {current / 1e6:.1f}/{total / 1e6:.1f} MB "
                            f"({pct:.1f}%) @ {speed_mbs:.2f} MB/s"
                        )
                    else:
                        print(f"[download] {dest.name}: {current / 1e6:.1f} MB @ {speed_mbs:.2f} MB/s")
                    last_report = current

    elapsed = max(time.monotonic() - t0, 1e-6)
    part.replace(dest)
    print(
        f"[download] Completed {dest.name}: {dest.stat().st_size / 1e6:.1f} MB "
        f"(this run: {downloaded_this_run / 1e6:.1f} MB in {elapsed:.1f}s)"
    )
    return dest


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_resolved / member.filename).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise ValueError(f"Unsafe zip member path blocked: {member.filename}")
        zf.extractall(target_resolved)


def extract_zip_recursive(zip_path: Path, target_dir: Path) -> Path:
    marker = target_dir / ".extracted_ok"
    if marker.is_file():
        print(f"[extract] Already extracted: {target_dir}")
        return target_dir

    print(f"[extract] Extracting {zip_path.name} -> {target_dir}")
    _safe_extract_zip(zip_path, target_dir)

    seen: set[Path] = set()
    while True:
        nested = [
            p
            for p in sorted(target_dir.rglob("*.zip"))
            if p not in seen and "__MACOSX" not in p.parts
        ]
        if not nested:
            break
        for nzip in nested:
            seen.add(nzip)
            out_dir = nzip.with_suffix("")
            print(f"[extract] Extracting nested archive {nzip.relative_to(target_dir)} -> {out_dir.relative_to(target_dir)}")
            _safe_extract_zip(nzip, out_dir)

    marker.write_text("ok\n", encoding="utf-8")
    return target_dir


def index_sqlite_databases(root_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in sorted(root_dir.rglob("*.sqlite")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        db_id = p.stem
        if db_id not in index:
            index[db_id] = p
    return index


def validate_select_only_sql(sql: str) -> tuple[bool, str]:
    text = (sql or "").strip()
    if not text:
        return False, "empty_sql"
    try:
        statements = [s for s in sqlglot.parse(text, read="sqlite") if s is not None]
    except Exception:
        return False, "parse_error"

    if len(statements) != 1:
        return False, "multi_statement"

    root = statements[0]
    if not isinstance(root, ALLOWED_ROOT_TYPES):
        return False, "non_select_root"

    for node in root.walk():
        if isinstance(node, FORBIDDEN_EXP_TYPES):
            return False, f"forbidden_{type(node).__name__.lower()}"

    return True, "ok"


def check_gold_executes(db_path: Path, sql: str, timeout_sec: float = 5.0) -> tuple[bool, str]:
    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro&immutable=1"
    deadline = time.monotonic() + timeout_sec
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)

        def _progress() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress, 10000)
        cur = conn.execute(sql)
        cur.fetchmany(1)
        return True, "ok"
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return False, "gold_timeout"
        return False, "gold_exec_error"
    except Exception:
        return False, "gold_exec_error"
    finally:
        if conn is not None:
            conn.close()


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def summarize_lengths(values: list[int]) -> dict[str, int]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "max": 0}
    return {
        "count": len(values),
        "min": min(values),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "max": max(values),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sha256_file(path)


def filter_bird_rows(
    rows: list[dict[str, Any]],
    db_index: dict[str, Path],
    tokenizer,
    prompt_cap: int,
    completion_cap: int,
    timeout_sec: float,
    source_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    schema_cache: dict[str, str] = {}
    filter_counts: Counter[str] = Counter()
    all_prompt_lens: list[int] = []
    all_comp_lens: list[int] = []
    kept: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        db_id = str(row.get("db_id", "")).strip()
        question = str(row.get("question", "")).strip()
        evidence = str(row.get("evidence", "") or "").strip()
        sql = str(row.get("SQL", "")).strip()
        qid = row.get("question_id", idx)

        if not db_id or not question or not sql:
            filter_counts["missing_fields"] += 1
            continue

        db_path = db_index.get(db_id)
        if db_path is None:
            filter_counts["missing_db"] += 1
            continue

        ok_sql, sql_reason = validate_select_only_sql(sql)
        if not ok_sql:
            filter_counts[sql_reason] += 1
            continue

        if db_id not in schema_cache:
            schema_cache[db_id] = extract_sqlite_schema(db_path)
        schema_text = schema_cache[db_id]
        if not schema_text:
            filter_counts["empty_schema"] += 1
            continue

        prompt_toks, comp_toks = count_task_tokens(tokenizer, question, schema_text, evidence, sql)
        all_prompt_lens.append(prompt_toks)
        all_comp_lens.append(comp_toks)

        if prompt_toks > prompt_cap:
            filter_counts["prompt_over_cap"] += 1
            continue
        if comp_toks > completion_cap:
            filter_counts["completion_over_cap"] += 1
            continue

        ok_exec, exec_reason = check_gold_executes(db_path, sql, timeout_sec=timeout_sec)
        if not ok_exec:
            filter_counts[exec_reason] += 1
            continue

        rec: dict[str, Any] = {
            "task_id": f"{source_prefix}_{qid}",
            "source_id": qid,
            "db_id": db_id,
            "question": question,
            "schema_text": schema_text,
            "evidence": evidence,
            "gold_sql": sql,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "result_contract": {"ordered": False, "numeric_tolerance": 1e-6},
            "source": "bird",
        }
        if "difficulty" in row and row["difficulty"] is not None:
            rec["difficulty"] = str(row["difficulty"])
        kept.append(rec)

    stats = {
        "total_input": len(rows),
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "drop_reasons": dict(sorted(filter_counts.items())),
        "prompt_tokens_all_parsed": summarize_lengths(all_prompt_lens),
        "completion_tokens_all_parsed": summarize_lengths(all_comp_lens),
        "prompt_tokens_kept": summarize_lengths([r["prompt_tokens"] for r in kept]),
        "completion_tokens_kept": summarize_lengths([r["completion_tokens"] for r in kept]),
    }
    return kept, stats


def sample_balanced_by_db(rows: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_db[r["db_id"]].append(r)

    db_order = sorted(by_db.keys())
    for db_id in db_order:
        rng.shuffle(by_db[db_id])
    rng.shuffle(db_order)

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < target:
        added_any = False
        for db_id in db_order:
            if round_idx < len(by_db[db_id]):
                selected.append(by_db[db_id][round_idx])
                added_any = True
                if len(selected) >= target:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


def sample_stratified_minidev(rows: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r.get("difficulty", "unknown"), r["db_id"])
        buckets[key].append(r)

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < target:
        added_any = False
        for k in keys:
            if round_idx < len(buckets[k]):
                selected.append(buckets[k][round_idx])
                added_any = True
                if len(selected) >= target:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned BIRD train/val/mini-dev splits.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--data-config", default="configs/data_bird.yaml")
    parser.add_argument("--raw-dir", default="data/raw/bird")
    parser.add_argument("--processed-dir", default="data/processed/bird")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    data_cfg = load_bird_data_config(args.data_config)

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    manifest_dir = Path(args.manifest_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    print("[bird] Downloading pinned HF JSONL metadata files...")
    train_jsonl_path = Path(
        hf_hub_download(
            data_cfg["train_dataset_id"],
            data_cfg["train_file"],
            repo_type="dataset",
            revision=data_cfg["train_revision"],
        )
    )
    minidev_jsonl_path = Path(
        hf_hub_download(
            data_cfg["minidev_dataset_id"],
            data_cfg["minidev_file"],
            repo_type="dataset",
            revision=data_cfg["minidev_revision"],
        )
    )

    train_zip = raw_dir / "train.zip"
    minidev_zip = raw_dir / "minidev.zip"
    if not args.skip_download:
        download_resumable(data_cfg["train_db_zip_url"], train_zip)
        download_resumable(data_cfg["minidev_db_zip_url"], minidev_zip)
    elif not train_zip.is_file() or not minidev_zip.is_file():
        raise FileNotFoundError("--skip-download set but train.zip or minidev.zip is missing")

    train_extracted = extract_zip_recursive(train_zip, raw_dir / "train_extracted")
    minidev_extracted = extract_zip_recursive(minidev_zip, raw_dir / "minidev_extracted")

    train_db_index = index_sqlite_databases(train_extracted)
    minidev_db_index = index_sqlite_databases(minidev_extracted)
    print(f"[bird] Indexed {len(train_db_index)} train DBs and {len(minidev_db_index)} mini-dev DBs")

    train_rows = _load_jsonl(train_jsonl_path)
    minidev_rows = _load_jsonl(minidev_jsonl_path)

    train_db_ids_raw = {str(r["db_id"]).strip() for r in train_rows}
    minidev_db_ids_raw = {str(r["db_id"]).strip() for r in minidev_rows}
    overlap_raw = sorted(train_db_ids_raw & minidev_db_ids_raw)
    if overlap_raw:
        raise RuntimeError(f"DB overlap detected between BIRD train and mini-dev: {overlap_raw}")

    print(f"[bird] Loading tokenizer {model_cfg['model_id']}@{model_cfg['revision']}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )

    print("[bird] Filtering BIRD train split...")
    train_kept, train_stats = filter_bird_rows(
        rows=train_rows,
        db_index=train_db_index,
        tokenizer=tokenizer,
        prompt_cap=int(data_cfg["prompt_cap_tokens"]),
        completion_cap=int(data_cfg["completion_cap_tokens"]),
        timeout_sec=float(data_cfg["gold_exec_timeout_sec"]),
        source_prefix="bird_train",
    )
    print(f"[bird] Train kept {train_stats['kept']}/{train_stats['total_input']} | drops={train_stats['drop_reasons']}")

    print("[bird] Filtering BIRD Mini-Dev SQLite split...")
    minidev_kept, minidev_stats = filter_bird_rows(
        rows=minidev_rows,
        db_index=minidev_db_index,
        tokenizer=tokenizer,
        prompt_cap=int(data_cfg["prompt_cap_tokens"]),
        completion_cap=int(data_cfg["completion_cap_tokens"]),
        timeout_sec=float(data_cfg["gold_exec_timeout_sec"]),
        source_prefix="bird_minidev",
    )
    print(
        f"[bird] Mini-Dev kept {minidev_stats['kept']}/{minidev_stats['total_input']} | "
        f"drops={minidev_stats['drop_reasons']}"
    )

    seed = int(data_cfg["seed"])
    eligible_train_dbs = sorted({r["db_id"] for r in train_kept})
    rng = random.Random(seed)
    shuffled_dbs = list(eligible_train_dbs)
    rng.shuffle(shuffled_dbs)
    num_val_dbs = max(1, round(float(data_cfg["val_db_fraction"]) * len(shuffled_dbs)))
    val_dbs = sorted(shuffled_dbs[:num_val_dbs])
    val_db_set = set(val_dbs)
    train_dbs = sorted(shuffled_dbs[num_val_dbs:])
    train_db_set = set(train_dbs)
    minidev_dbs = sorted({r["db_id"] for r in minidev_kept})
    minidev_db_set = set(minidev_dbs)

    assert not (train_db_set & val_db_set), "train/val DB overlap"
    assert not (train_db_set & minidev_db_set), "train/minidev DB overlap"
    assert not (val_db_set & minidev_db_set), "val/minidev DB overlap"

    bird_train_all = [{**r, "split": "sft_train_pool"} for r in train_kept if r["db_id"] in train_db_set]
    bird_val = [{**r, "split": "val"} for r in train_kept if r["db_id"] in val_db_set]
    bird_train_sft = [
        {**r, "split": "sft_train"}
        for r in sample_balanced_by_db(bird_train_all, int(data_cfg["train_sft_target"]), seed)
    ]
    bird_minidev_compatible = [{**r, "split": "test_a_full"} for r in minidev_kept]
    bird_minidev_test_subset = [
        {**r, "split": "test_a_subset"}
        for r in sample_stratified_minidev(
            bird_minidev_compatible, int(data_cfg["minidev_subset_target"]), seed
        )
    ]

    output_files = {
        "bird_train_sft": bird_train_sft,
        "bird_train_all": bird_train_all,
        "bird_val": bird_val,
        "bird_minidev_compatible": bird_minidev_compatible,
        "bird_minidev_test_subset": bird_minidev_test_subset,
    }
    output_hashes: dict[str, str] = {}
    for name, records in output_files.items():
        out_path = processed_dir / f"{name}.jsonl"
        output_hashes[name] = _write_jsonl(out_path, records)

    print("[bird] Computing archive SHA-256 checksums...")
    summary = {
        "seed": seed,
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "prompt_cap_tokens": int(data_cfg["prompt_cap_tokens"]),
        "completion_cap_tokens": int(data_cfg["completion_cap_tokens"]),
        "gold_exec_timeout_sec": float(data_cfg["gold_exec_timeout_sec"]),
        "sources": {
            "train_dataset_id": data_cfg["train_dataset_id"],
            "train_revision": data_cfg["train_revision"],
            "minidev_dataset_id": data_cfg["minidev_dataset_id"],
            "minidev_revision": data_cfg["minidev_revision"],
            "train_zip_bytes": train_zip.stat().st_size,
            "train_zip_sha256": sha256_file(train_zip),
            "minidev_zip_bytes": minidev_zip.stat().st_size,
            "minidev_zip_sha256": sha256_file(minidev_zip),
        },
        "filters": {
            "train": train_stats,
            "minidev": minidev_stats,
        },
        "splits": {
            "bird_train_sft": {"rows": len(bird_train_sft), "dbs": len({r["db_id"] for r in bird_train_sft})},
            "bird_train_all": {"rows": len(bird_train_all), "dbs": len(train_dbs)},
            "bird_val": {"rows": len(bird_val), "dbs": len(val_dbs)},
            "bird_minidev_compatible": {"rows": len(bird_minidev_compatible), "dbs": len(minidev_dbs)},
            "bird_minidev_test_subset": {
                "rows": len(bird_minidev_test_subset),
                "dbs": len({r["db_id"] for r in bird_minidev_test_subset}),
                "difficulty_counts": dict(
                    sorted(Counter(r.get("difficulty", "unknown") for r in bird_minidev_test_subset).items())
                ),
            },
        },
        "db_isolation_verified": True,
        "processed_jsonl_sha256": output_hashes,
    }

    splits_ids = {
        "seed": seed,
        "db_ids": {
            "train": train_dbs,
            "val": val_dbs,
            "minidev": minidev_dbs,
        },
        "task_ids": {
            "bird_train_sft": [r["task_id"] for r in bird_train_sft],
            "bird_val": [r["task_id"] for r in bird_val],
            "bird_minidev_compatible": [r["task_id"] for r in bird_minidev_compatible],
            "bird_minidev_test_subset": [r["task_id"] for r in bird_minidev_test_subset],
        },
    }

    summary_path = manifest_dir / "bird_summary.json"
    ids_path = manifest_dir / "bird_splits_ids.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ids_path.write_text(json.dumps(splits_ids, indent=2) + "\n", encoding="utf-8")

    print(f"[bird] Wrote {summary_path} and {ids_path}")
    print("BIRD_PREP_DONE")


if __name__ == "__main__":
    main()
