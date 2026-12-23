"""Interactive natural-language CLI to query any SQLite database safely via the read-only verifier.

Usage:
  python scripts/query_db.py \
      --db path/to/database.sqlite \
      --question "How many severe incidents occurred on each arterial segment in 2025?" \
      [--evidence "Include segments with zero incidents."] \
      [--adapter checkpoints/E1] \
      [--max-rows 20]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from verified_sql.config import load_model_config
from verified_sql.evaluation.evaluate import generate_completions, load_model_and_tokenizer
from verified_sql.prompts import extract_sqlite_schema, render_prompt
from verified_sql.verifier.executor import SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql


def _format_table(columns: tuple[str, ...], rows: list[tuple], max_rows: int) -> str:
    shown = rows[:max_rows]
    headers = list(columns)
    str_rows = [[("NULL" if v is None else str(v)) for v in row] for row in shown]
    widths = [len(h) for h in headers]
    for r in str_rows:
        for idx, cell in enumerate(r):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    lines = [sep, header_line, sep]
    for r in str_rows:
        lines.append("| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |")
    lines.append(sep)
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows omitted; total {len(rows)} rows)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query any SQLite database in natural language (read-only).")
    parser.add_argument("--db", required=True, help="Path to SQLite database file.")
    parser.add_argument("--question", required=True, help="Natural-language analytical question.")
    parser.add_argument("--evidence", default="", help="Optional domain definitions or constraints.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path (E1/E1b/E2/E3).")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=25)
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    schema_text = extract_sqlite_schema(db_path)
    model_cfg = load_model_config(args.model_config)
    model, tokenizer = load_model_and_tokenizer(model_cfg, adapter_path=args.adapter)

    prompt = render_prompt(tokenizer, args.question, schema_text, args.evidence)
    completions, n_toks = generate_completions(
        model,
        tokenizer,
        [prompt],
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    raw_output = completions[0]
    print("=== Generated SQL ===")
    print(raw_output)
    print(f"(tokens={n_toks}, adapter={args.adapter or 'E0_frozen'})")

    parsed = parse_and_validate_sql(raw_output, allow_fence=True)
    if not parsed.valid or parsed.sql is None:
        print(f"\n[REJECTED BY READ-ONLY PARSER] reason={parsed.reason_code}: {parsed.detail}")
        raise SystemExit(1)

    with SandboxedExecutor() as executor:
        res = executor.execute(db_path, parsed.sql, timeout_sec=args.timeout_sec, max_rows=max(args.max_rows, 1000))

    if not res.ok:
        print(f"\n[EXECUTION FAILED] reason={res.reason_code}: {res.detail}")
        raise SystemExit(1)

    print(f"\n=== Results ({len(res.rows)} rows, {res.elapsed_sec * 1000:.1f} ms, read-only) ===")
    if res.columns:
        print(_format_table(res.columns, res.rows, max_rows=args.max_rows))
    else:
        print("(no columns returned)")


if __name__ == "__main__":
    main()
