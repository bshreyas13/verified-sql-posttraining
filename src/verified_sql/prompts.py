"""Shared prompt contract, chat rendering, token counting, and SQLite schema extraction."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Translate the user's question into a single "
    "read-only SQLite SELECT query (WITH common table expressions are permitted) "
    "using only the provided database schema and evidence definitions. "
    "Output ONLY the SQL query with no explanation, commentary, or markdown code fences."
)


def build_user_prompt(question: str, schema_text: str, evidence: str = "") -> str:
    ev = (evidence or "").strip() or "None"
    return (
        "### Database Schema\n"
        f"{schema_text.strip()}\n\n"
        "### Evidence / Definitions\n"
        f"{ev}\n\n"
        "### Question\n"
        f"{question.strip()}\n\n"
        "### SQLite Query"
    )


def build_messages(question: str, schema_text: str, evidence: str = "") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, schema_text, evidence)},
    ]


def render_prompt(tokenizer, question: str, schema_text: str, evidence: str = "") -> str:
    messages = build_messages(question, schema_text, evidence)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def count_task_tokens(
    tokenizer,
    question: str,
    schema_text: str,
    evidence: str,
    gold_sql: str,
) -> tuple[int, int]:
    prompt_text = render_prompt(tokenizer, question, schema_text, evidence)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_ids = tokenizer.encode(gold_sql.strip(), add_special_tokens=False)
    # Add 1 token for EOS terminator.
    return len(prompt_ids), len(completion_ids) + 1


def extract_sqlite_schema(db_path: str | Path) -> str:
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    uri = f"file:{quote(str(resolved))}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
              AND sql IS NOT NULL
            ORDER BY name
            """
        ).fetchall()
    finally:
        conn.close()
    ddl_parts = [row[0].strip().rstrip(";") + ";" for row in rows if row[0] and row[0].strip()]
    return "\n\n".join(ddl_parts)
