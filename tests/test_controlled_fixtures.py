"""Regression tests for controlled relational fixture generation, split isolation, and contracts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from verified_sql.data.generate_fixtures import (
    CANDIDATE_BUILDERS,
    HELD_OUT_SCHEMAS,
    SCHEMA_DDLS,
    SEEN_SCHEMAS,
    SEEN_TEMPLATES,
    UNSEEN_TEMPLATES,
    build_fixture_db,
)
from verified_sql.verifier.parser import parse_and_validate_sql


def test_all_schema_families_build_cleanly_with_foreign_keys(tmp_path: Path) -> None:
    for sf in SEEN_SCHEMAS + HELD_OUT_SCHEMAS:
        for idx, profile in enumerate(("base_clean", "edge_zero_parent", "test_full_adversarial")):
            db_path = tmp_path / f"{sf}_{profile}.sqlite"
            build_fixture_db(db_path, sf, seed=1000 + idx, profile=profile)
            conn = sqlite3.connect(db_path)
            try:
                fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
                assert fk_errors == [], f"FK violation in {sf}/{profile}: {fk_errors}"
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                }
                assert len(tables) == len(SCHEMA_DDLS[sf])
            finally:
                conn.close()


def test_all_candidate_gold_sql_pass_readonly_ast_and_topk_ordered() -> None:
    for sf, builder in CANDIDATE_BUILDERS.items():
        by_tpl = builder()
        for tpl, cands in by_tpl.items():
            assert len(cands) > 0, f"Empty template pool {sf}/{tpl}"
            for c in cands:
                parsed = parse_and_validate_sql(c.gold_sql, allow_fence=False)
                assert parsed.valid, f"Invalid gold SQL in {sf}/{tpl}: {parsed.reason_code}"
                if tpl == "top_k_ordered":
                    assert c.ordered is True, f"top_k_ordered must set ordered=True ({sf})"


def test_generated_controlled_splits_isolation_and_manifests() -> None:
    """Verify frozen controlled splits (if generated on disk) have zero leakage or overlap."""
    manifest_path = Path("data/manifests/controlled_summary.json")
    processed_dir = Path("data/processed/controlled")
    if not manifest_path.is_file() or not (processed_dir / "controlled_sft.jsonl").is_file():
        pytest.skip("Controlled splits not generated on this machine")

    summary = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["isolation_verified"] is True

    split_files = {
        "sft": processed_dir / "controlled_sft.jsonl",
        "rl_pool": processed_dir / "controlled_rl_pool.jsonl",
        "val": processed_dir / "controlled_val.jsonl",
        "test_b": processed_dir / "controlled_test_b.jsonl",
    }
    loaded: dict[str, list[dict]] = {}
    for name, path in split_files.items():
        loaded[name] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Verify target sizes within research plan bands
    assert 300 <= len(loaded["sft"]) <= 500
    assert 150 <= len(loaded["rl_pool"]) <= 250
    assert 80 <= len(loaded["val"]) <= 120
    assert 150 <= len(loaded["test_b"]) <= 250

    rl_120 = [
        json.loads(line)
        for line in (processed_dir / "controlled_rl_120.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rl_120) == 120
    rl_pool_ids = {r["task_id"] for r in loaded["rl_pool"]}
    assert {r["task_id"] for r in rl_120}.issubset(rl_pool_ids)

    # Zero leakage of questions, gold SQL, task IDs, seeds, or fixture paths across primary splits
    seen_task_ids: set[str] = set()
    seen_questions: set[tuple[str, str]] = set()
    seen_sqls: set[tuple[str, str]] = set()
    seen_seeds: set[int] = set()
    seen_fseeds: set[int] = set()
    seen_fpaths: set[str] = set()

    expected_fix_counts = {"sft": 3, "rl_pool": 3, "val": 5, "test_b": 6}
    for name, rows in loaded.items():
        for r in rows:
            assert r["source"] == "synthetic"
            assert len(r["fixture_ids"]) == expected_fix_counts[name]
            assert len(r["fixture_paths"]) == expected_fix_counts[name]
            assert r["prompt_tokens"] <= (1280 if name == "sft" else 1024)
            assert r["completion_tokens"] <= 256
            if r["template_family"] == "top_k_ordered":
                assert r["result_contract"]["ordered"] is True

            assert r["task_id"] not in seen_task_ids
            seen_task_ids.add(r["task_id"])

            qk = (r["schema_family"], r["question"])
            assert qk not in seen_questions
            seen_questions.add(qk)

            sk = (r["schema_family"], r["gold_sql"])
            assert sk not in seen_sqls
            seen_sqls.add(sk)

            assert r["seed"] not in seen_seeds
            seen_seeds.add(r["seed"])

            for fs in r["fixture_seeds"]:
                assert fs not in seen_fseeds
                seen_fseeds.add(fs)
            for fp in r["fixture_paths"]:
                assert fp not in seen_fpaths
                seen_fpaths.add(fp)

    # Held-out schema isolation
    for name in ("sft", "rl_pool", "val"):
        schemas = {r["schema_family"] for r in loaded[name]}
        assert not (schemas & set(HELD_OUT_SCHEMAS)), f"Held-out schema leaked into {name}"
    assert set(HELD_OUT_SCHEMAS).issubset({r["schema_family"] for r in loaded["test_b"]})

    # Unseen template isolation
    for name in ("sft", "rl_pool"):
        tpls = {r["template_family"] for r in loaded[name]}
        assert not (tpls & set(UNSEEN_TEMPLATES)), f"Unseen template leaked into {name}"
    assert set(UNSEEN_TEMPLATES).issubset({r["template_family"] for r in loaded["test_b"]})


def test_generated_hard_rl_curriculum_isolation_and_manifest() -> None:
    """Verify controlled_rl_hard_120.jsonl (if generated) has zero leakage into SFT/val/Test B."""
    import hashlib

    hard_manifest_path = Path("data/manifests/controlled_rl_hard_summary.json")
    hard_jsonl_path = Path("data/processed/controlled/controlled_rl_hard_120.jsonl")
    processed_dir = Path("data/processed/controlled")
    if not hard_manifest_path.is_file() or not hard_jsonl_path.is_file():
        pytest.skip("Hard RL curriculum not generated on this machine")

    manifest = json.loads(hard_manifest_path.read_text(encoding="utf-8"))
    assert manifest["isolation_verified_against_sft_val_test_b"] is True
    actual_sha = hashlib.sha256(hard_jsonl_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["sha256"]

    hard_rows = [json.loads(line) for line in hard_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(hard_rows) == 120

    # Collect existing split keys to confirm strict disjointness
    existing_ids: set[str] = set()
    existing_q: set[tuple[str, str]] = set()
    existing_sql: set[tuple[str, str]] = set()
    existing_seeds: set[int] = set()
    existing_fseeds: set[int] = set()
    existing_fpaths: set[str] = set()
    for fname in ("controlled_sft.jsonl", "controlled_rl_pool.jsonl", "controlled_val.jsonl", "controlled_test_b.jsonl"):
        p = processed_dir / fname
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                existing_ids.add(r["task_id"])
                existing_q.add((r["schema_family"], r["question"]))
                existing_sql.add((r["schema_family"], r["gold_sql"]))
                existing_seeds.add(r["seed"])
                existing_fseeds.update(r["fixture_seeds"])
                existing_fpaths.update(r["fixture_paths"])

    seen_hard_ids: set[str] = set()
    for r in hard_rows:
        assert r["source"] == "synthetic"
        assert r["schema_family"] in SEEN_SCHEMAS
        assert r["schema_family"] not in HELD_OUT_SCHEMAS
        assert r["template_family"] not in UNSEEN_TEMPLATES
        assert len(r["fixture_ids"]) == 3 and len(r["fixture_paths"]) == 3
        assert r["prompt_tokens"] <= 1024
        assert r["completion_tokens"] <= 256
        if r["template_family"] == "three_table_distinct_ordered":
            assert r["result_contract"]["ordered"] is True

        assert r["task_id"] not in seen_hard_ids
        seen_hard_ids.add(r["task_id"])
        assert r["task_id"] not in existing_ids
        assert (r["schema_family"], r["question"]) not in existing_q
        assert (r["schema_family"], r["gold_sql"]) not in existing_sql
        assert r["seed"] not in existing_seeds
        assert not (set(r["fixture_seeds"]) & existing_fseeds)
        assert not (set(r["fixture_paths"]) & existing_fpaths)
