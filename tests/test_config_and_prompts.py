"""CPU-only unit tests for YAML configs, TRL config mapping, prompt rendering, and SQL filtering."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from verified_sql.config import (
    build_trl_grpo_config,
    build_trl_sft_config,
    load_bird_data_config,
    load_grpo_config,
    load_model_config,
    load_sft_config,
)
from verified_sql.data.prepare_bird import validate_select_only_sql
from verified_sql.prompts import build_messages, build_user_prompt, extract_sqlite_schema


def test_load_all_yaml_configs(tmp_path: Path) -> None:
    model_cfg = load_model_config("configs/model_5070ti.yaml")
    sft_cfg = load_sft_config("configs/sft_5070ti.yaml")
    grpo_cfg = load_grpo_config("configs/grpo_5070ti.yaml")
    bird_cfg = load_bird_data_config("configs/data_bird.yaml")

    assert model_cfg["model_id"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert len(model_cfg["revision"]) == 40
    assert bird_cfg["prompt_cap_tokens"] == 1280
    assert sft_cfg["bf16"] is True
    assert grpo_cfg["bf16"] is True

    import torch

    cuda_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    trl_sft = build_trl_sft_config(sft_cfg, tmp_path / "sft", bf16=cuda_bf16)
    trl_grpo = build_trl_grpo_config(grpo_cfg, tmp_path / "grpo", bf16=cuda_bf16)
    assert trl_sft.max_length == 1536
    assert trl_sft.completion_only_loss is True
    assert trl_grpo.num_generations == 4
    assert trl_grpo.loss_type == "dapo"


def test_prompt_builders_and_schema_extraction(tmp_path: Path) -> None:
    db_path = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE segments (segment_id INTEGER PRIMARY KEY, road_class TEXT NOT NULL)")
    conn.execute("CREATE TABLE incidents (incident_id INTEGER PRIMARY KEY, segment_id INTEGER NOT NULL)")
    conn.commit()
    conn.close()

    schema = extract_sqlite_schema(db_path)
    assert "CREATE TABLE incidents" in schema
    assert "CREATE TABLE segments" in schema
    assert schema.index("incidents") < schema.index("segments")

    user_prompt = build_user_prompt("Count rows", schema, "")
    assert "### Database Schema" in user_prompt
    assert "### Evidence / Definitions\nNone" in user_prompt
    assert "### Question\nCount rows" in user_prompt

    msgs = build_messages("Count rows", schema, "Only arterial")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "Only arterial" in msgs[1]["content"]


@pytest.mark.parametrize(
    "sql,expected_ok",
    [
        ("SELECT COUNT(*) FROM t", True),
        ("WITH cte AS (SELECT id FROM t) SELECT * FROM cte", True),
        ("SELECT id FROM a UNION SELECT id FROM b", True),
        ("SELECT REPLACE('abc', 'a', 'b')", True),
        ("INSERT INTO t VALUES (1)", False),
        ("REPLACE INTO t VALUES (1)", False),
        ("UPDATE t SET x = 1", False),
        ("DELETE FROM t WHERE id = 1", False),
        ("DROP TABLE t", False),
        ("PRAGMA table_info(t)", False),
        ("ATTACH DATABASE 'x.db' AS x", False),
        ("SELECT 1; SELECT 2", False),
        ("", False),
        ("SELECT FROM WHERE", False),
    ],
)
def test_validate_select_only_sql(sql: str, expected_ok: bool) -> None:
    ok, _reason = validate_select_only_sql(sql)
    assert ok is expected_ok
