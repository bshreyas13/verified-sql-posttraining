"""CPU-only unit tests for SFT dataset preparation and curve plotting."""

from __future__ import annotations

import json
from pathlib import Path

from verified_sql.training.sft import plot_sft_curves, prepare_sft_dataset


class _DummyTokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + "\nassistant:"


def test_prepare_sft_dataset_is_deterministic(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    rows_a = [
        {
            "task_id": f"a_{i}",
            "question": f"Q {i}",
            "schema_text": "CREATE TABLE t (id INT);",
            "evidence": "",
            "gold_sql": f"SELECT {i} FROM t",
            "prompt_tokens": 40,
            "completion_tokens": 8,
        }
        for i in range(4)
    ]
    rows_b = [
        {
            "task_id": f"b_{i}",
            "question": f"QB {i}",
            "schema_text": "CREATE TABLE u (id INT);",
            "evidence": "ev",
            "gold_sql": f"SELECT {i} FROM u",
            "prompt_tokens": 45,
            "completion_tokens": 9,
        }
        for i in range(3)
    ]
    p1.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    p2.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

    ds1, fmt1, meta1 = prepare_sft_dataset([p1, p2], _DummyTokenizer(), seed=42)
    ds2, fmt2, _ = prepare_sft_dataset([p1, p2], _DummyTokenizer(), seed=42)

    assert len(ds1) == 7
    assert [r["task_id"] for r in fmt1] == [r["task_id"] for r in fmt2]
    assert meta1[0]["rows"] == 4 and meta1[1]["rows"] == 3
    assert len(meta1[0]["sha256"]) == 64


def test_plot_sft_curves_writes_png(tmp_path: Path) -> None:
    out_png = tmp_path / "e1_curves.png"
    logs = [
        {"step": 10, "loss": 0.95, "mean_token_accuracy": 0.78, "grad_norm": 1.1, "learning_rate": 1e-4},
        {"step": 20, "loss": 0.52, "mean_token_accuracy": 0.87, "grad_norm": 0.7, "learning_rate": 8e-5},
        {"step": 30, "loss": 0.31, "mean_token_accuracy": 0.92, "grad_norm": 0.5, "learning_rate": 3e-5},
    ]
    plot_sft_curves(logs, out_png, run_name="E1_test")
    assert out_png.is_file() and out_png.stat().st_size > 5_000
