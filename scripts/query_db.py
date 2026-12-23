"""Rich interactive & single-shot NL-to-SQL CLI with read-only execution and ground-truth evaluation.

Examples:
  1. Single validation task with full ground-truth + R1/R2 suite verdict:
     python scripts/query_db.py --task-id retail_val_0053

  2. Ad-hoc query against any SQLite DB (optional --gold-sql for eval):
     python scripts/query_db.py \
         --db data/raw/bird/train_extracted/train/train_databases/train_databases/movie/movie.sqlite \
         --question "List the top 5 movies with the highest budget, showing title and budget." \
         --gold-sql "SELECT title, budget FROM movie ORDER BY budget DESC LIMIT 5" --ordered

  3. Interactive REPL (loads the model ONCE, then query DB or inspect validation tasks instantaneously):
     python scripts/query_db.py --interactive [--db path/to/db.sqlite] [--adapter checkpoints/E1]
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from verified_sql.config import load_model_config
from verified_sql.data.prepare_bird import index_sqlite_databases
from verified_sql.evaluation.evaluate import (
    _check_locked_guard,
    generate_completions,
    load_model_and_tokenizer,
)
from verified_sql.prompts import extract_sqlite_schema, render_prompt
from verified_sql.verifier.evaluator import FixtureSpec, GoldCache, evaluate_sql
from verified_sql.verifier.executor import SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql

DEFAULT_VAL_DATASETS = (
    Path("data/processed/controlled/controlled_val.jsonl"),
    Path("data/processed/bird/bird_val.jsonl"),
)

console = Console()


def _build_result_table(
    title: str,
    columns: tuple[str, ...],
    rows: list[tuple[Any, ...]],
    max_rows: int,
    border_style: str = "cyan",
) -> Table:
    table = Table(
        title=title,
        box=box.ROUNDED,
        border_style=border_style,
        header_style="bold white",
        show_lines=False,
    )
    for col in columns:
        table.add_column(str(col), overflow="fold")
    for row in rows[:max_rows]:
        cells = []
        for v in row:
            if v is None:
                cells.append("[dim italic]NULL[/]")
            else:
                cells.append(str(v))
        table.add_row(*cells)
    if len(rows) > max_rows:
        table.caption = f"Showing {max_rows} of {len(rows)} rows"
    return table


def _load_val_index(dataset_path: str | None, allow_locked_test: bool) -> list[tuple[dict[str, Any], Path]]:
    candidates = [Path(dataset_path)] if dataset_path else list(DEFAULT_VAL_DATASETS)
    items: list[tuple[dict[str, Any], Path]] = []
    for dp in candidates:
        _check_locked_guard(dp, allow_locked_test=allow_locked_test)
        if not dp.is_file():
            continue
        for line in dp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append((json.loads(line), dp))
    return items


def _find_task(
    task_id: str,
    dataset_path: str | None,
    allow_locked_test: bool,
) -> tuple[dict[str, Any], Path]:
    for row, dp in _load_val_index(dataset_path, allow_locked_test=allow_locked_test):
        if row.get("task_id") == task_id:
            return row, dp
    raise LookupError(f"Task '{task_id}' not found.")


def _resolve_task_fixtures(task: dict[str, Any], bird_db_root: Path) -> list[FixtureSpec]:
    if "fixture_paths" in task and "fixture_ids" in task:
        return [
            FixtureSpec(fixture_id=fid, db_path=Path(fp).resolve())
            for fid, fp in zip(task["fixture_ids"], task["fixture_paths"])
        ]
    bird_index = index_sqlite_databases(bird_db_root)
    db_id = task["db_id"]
    if db_id not in bird_index:
        raise FileNotFoundError(f"BIRD DB not found for db_id={db_id!r}")
    return [FixtureSpec(fixture_id=db_id, db_path=bird_index[db_id].resolve())]


def run_single_query(
    *,
    model,
    tokenizer,
    executor: SandboxedExecutor,
    question: str,
    schema_text: str,
    fixtures: list[FixtureSpec],
    evidence: str = "",
    gold_sql: str | None = None,
    task: dict[str, Any] | None = None,
    task_header: str | None = None,
    adapter_label: str = "E0_frozen",
    max_new_tokens: int = 256,
    timeout_sec: float = 5.0,
    max_rows: int = 20,
    eval_max_rows: int = 200_000,
) -> None:
    # Header panel
    header_lines = [f"[bold white]Question:[/] {question}"]
    if evidence:
        header_lines.append(f"[bold white]Evidence:[/] [dim]{evidence}[/]")
    header_lines.append(
        f"[bold white]Model:[/] [cyan]{adapter_label}[/]  |  "
        f"[bold white]Fixtures:[/] {len(fixtures)} ({', '.join(f.fixture_id for f in fixtures)})"
    )
    console.print(
        Panel(
            "\n".join(header_lines),
            title=task_header or f"NL-to-SQL Query ({fixtures[0].fixture_id})",
            border_style="blue",
            box=box.ROUNDED,
        )
    )

    prompt = render_prompt(tokenizer, question, schema_text, evidence)
    with console.status("[cyan]Generating SQL...[/]", spinner="dots"):
        completions, n_toks = generate_completions(
            model,
            tokenizer,
            [prompt],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    raw_output = completions[0]
    parsed = parse_and_validate_sql(raw_output, allow_fence=True)
    display_cand_sql = parsed.sql if (parsed.valid and parsed.sql) else raw_output

    cand_panel = Panel(
        Syntax(display_cand_sql, "sql", theme="monokai", word_wrap=True),
        title=f"Generated SQL ({adapter_label}, {n_toks} tok)",
        border_style="cyan" if parsed.valid else "red",
        box=box.ROUNDED,
    )

    if gold_sql:
        gold_panel = Panel(
            Syntax(gold_sql.strip(), "sql", theme="monokai", word_wrap=True),
            title="Ground-Truth (Gold) SQL",
            border_style="green",
            box=box.ROUNDED,
        )
        console.print(Columns([cand_panel, gold_panel], equal=True, expand=True))
    else:
        console.print(cand_panel)

    base_db = fixtures[0].db_path
    result_panels = []

    if not parsed.valid or parsed.sql is None:
        result_panels.append(
            Panel(
                f"[bold red]REJECTED BY READ-ONLY PARSER[/]\nreason={parsed.reason_code}: {parsed.detail}",
                title=f"Candidate Output ({fixtures[0].fixture_id})",
                border_style="red",
            )
        )
    else:
        cand_res = executor.execute(
            base_db,
            parsed.sql,
            timeout_sec=timeout_sec,
            max_rows=eval_max_rows,
        )
        if not cand_res.ok:
            result_panels.append(
                Panel(
                    f"[bold red]EXECUTION FAILED[/]\nreason={cand_res.reason_code}: {cand_res.detail}",
                    title=f"Candidate Output ({fixtures[0].fixture_id})",
                    border_style="red",
                )
            )
        elif cand_res.columns:
            result_panels.append(
                _build_result_table(
                    f"Candidate Output ({fixtures[0].fixture_id}: {len(cand_res.rows)} rows, {cand_res.elapsed_sec * 1000:.1f} ms)",
                    cand_res.columns,
                    cand_res.rows,
                    max_rows=max_rows,
                    border_style="cyan",
                )
            )

    if gold_sql and task is not None:
        gold_res = executor.execute(
            base_db,
            gold_sql,
            timeout_sec=max(timeout_sec, 5.0),
            max_rows=eval_max_rows,
        )
        if gold_res.ok and gold_res.columns:
            result_panels.append(
                _build_result_table(
                    f"Ground-Truth Output ({fixtures[0].fixture_id}: {len(gold_res.rows)} rows, {gold_res.elapsed_sec * 1000:.1f} ms)",
                    gold_res.columns,
                    gold_res.rows,
                    max_rows=max_rows,
                    border_style="green",
                )
            )
        elif not gold_res.ok:
            result_panels.append(
                Panel(
                    f"[bold red]GOLD EXECUTION FAILED[/]\nreason={gold_res.reason_code}: {gold_res.detail}",
                    title=f"Ground-Truth Output ({fixtures[0].fixture_id})",
                    border_style="red",
                )
            )

    if len(result_panels) == 2:
        console.print(Columns(result_panels, equal=True, expand=True))
    elif result_panels:
        console.print(result_panels[0])

    if gold_sql and task is not None:
        gold_cache = GoldCache()
        eval_res = evaluate_sql(
            raw_output,
            task,
            fixtures,
            reward_mode="suite" if len(fixtures) > 1 else "single",
            fail_fast=False,
            executor=executor,
            gold_cache=gold_cache,
            allow_fence=True,
            timeout_sec=timeout_sec,
            max_rows=eval_max_rows,
        )
        r1_pass = bool(eval_res.per_fixture and eval_res.per_fixture[0].matched)
        r2_pass = eval_res.reward == 1.0
        passed_cnt = sum(1 for o in eval_res.per_fixture if o.matched)

        if r2_pass:
            verdict_text = Text("PASS — Exact match on all fixtures", style="bold green")
            verdict_border = "green"
        elif r1_pass and len(fixtures) > 1:
            verdict_text = Text(
                f"ACCIDENTAL MATCH — Passed base R1 (1.0) but EXPOSED by suite R2 ({passed_cnt}/{len(fixtures)})",
                style="bold yellow",
            )
            verdict_border = "yellow"
        else:
            verdict_text = Text(
                f"FAIL — {eval_res.reason_code} (R1={'1.0' if r1_pass else '0.0'}, R2={passed_cnt}/{len(fixtures)})",
                style="bold red",
            )
            verdict_border = "red"

        fix_table = Table(box=box.SIMPLE_HEAD, show_edge=False, expand=True)
        fix_table.add_column("Fixture", style="bold")
        fix_table.add_column("Verdict", justify="center")
        fix_table.add_column("Rows", justify="right")
        fix_table.add_column("Time (ms)", justify="right")
        fix_table.add_column("Reason / Detail", overflow="fold")
        for o in eval_res.per_fixture:
            badge = "[bold green]PASS[/]" if o.matched else "[bold red]FAIL[/]"
            rows_str = "-" if o.row_count is None else str(o.row_count)
            reason_str = o.reason_code + (f": {o.detail}" if o.detail else "")
            fix_table.add_row(o.fixture_id, badge, rows_str, f"{o.elapsed_sec * 1000:.1f}", reason_str)

        console.print(Panel(verdict_text, title="Verifier Verdict", border_style=verdict_border, box=box.ROUNDED))
        if eval_res.per_fixture:
            console.print(fix_table)


def run_repl(args: argparse.Namespace, model, tokenizer, executor: SandboxedExecutor) -> None:
    adapter_label = str(args.adapter) if args.adapter else "E0_frozen"
    bird_root = Path(args.bird_db_root)
    val_items = _load_val_index(args.dataset, allow_locked_test=args.allow_locked_test)
    val_map = {row["task_id"]: (row, dp) for row, dp in val_items}

    active_db: Path | None = Path(args.db).resolve() if args.db else None
    active_schema: str | None = extract_sqlite_schema(active_db) if active_db else None

    console.print(
        Panel(
            "[bold cyan]Interactive Verified-SQL Console[/]\n"
            f"Model: [bold]{adapter_label}[/]  |  Loaded validation tasks: [bold]{len(val_map)}[/]\n"
            "Commands:\n"
            "  [bold green]:task <task_id>[/]        Run & evaluate a validation task with gold SQL + full R1/R2 suite\n"
            "  [bold green]:list [filter][/]         List matching validation task IDs (e.g. `:list retail` or `:list bird`)\n"
            "  [bold green]:db <path.sqlite>[/]      Switch active SQLite DB for ad-hoc natural-language questions\n"
            "  [bold green]:schema[/]                Print the active DB schema\n"
            "  [bold green]:quit[/]                  Exit\n"
            "Or type any natural-language question directly when an active DB is set.",
            border_style="cyan",
            box=box.DOUBLE,
        )
    )

    while True:
        prompt_label = f"[bold cyan]sql[/]([dim]{active_db.name if active_db else 'no-db'}[/])"
        try:
            raw = Prompt.ask(prompt_label).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/]")
            break
        if not raw:
            continue
        if raw in (":q", ":quit", ":exit"):
            break

        if raw.startswith(":list"):
            parts = shlex.split(raw)
            filt = parts[1].lower() if len(parts) > 1 else ""
            tbl = Table(title=f"Validation Tasks (filter={filt!r})", box=box.SIMPLE)
            tbl.add_column("task_id", style="cyan")
            tbl.add_column("schema/db")
            tbl.add_column("template/diff")
            tbl.add_column("question", overflow="fold")
            shown = 0
            for tid, (row, _) in val_map.items():
                hay = f"{tid} {row.get('schema_family', row.get('db_id', ''))} {row.get('template_family', '')} {row['question']}".lower()
                if filt and filt not in hay:
                    continue
                tbl.add_row(
                    tid,
                    str(row.get("schema_family", row.get("db_id", ""))),
                    str(row.get("template_family", row.get("difficulty", ""))),
                    row["question"][:90],
                )
                shown += 1
                if shown >= 20:
                    break
            console.print(tbl)
            continue

        if raw.startswith(":db "):
            new_path = Path(raw[4:].strip()).resolve()
            if not new_path.is_file():
                console.print(f"[red]File not found:[/] {new_path}")
                continue
            active_db = new_path
            active_schema = extract_sqlite_schema(active_db)
            console.print(f"[green]Active DB set to:[/] {active_db}")
            continue

        if raw == ":schema":
            if active_schema:
                console.print(Panel(Syntax(active_schema, "sql", theme="monokai"), title=str(active_db)))
            else:
                console.print("[yellow]No active DB. Use `:db <path.sqlite>` first.[/]")
            continue

        if raw.startswith(":task "):
            tid = raw[6:].strip()
            if tid not in val_map:
                console.print(f"[red]Unknown task_id:[/] {tid} (use `:list` to browse)")
                continue
            task, src_path = val_map[tid]
            fixtures = _resolve_task_fixtures(task, bird_root)
            run_single_query(
                model=model,
                tokenizer=tokenizer,
                executor=executor,
                question=task["question"],
                schema_text=task["schema_text"],
                fixtures=fixtures,
                evidence=task.get("evidence", ""),
                gold_sql=task["gold_sql"],
                task=task,
                task_header=f"Task {tid} ({src_path.name})",
                adapter_label=adapter_label,
                max_new_tokens=args.max_new_tokens,
                timeout_sec=args.timeout_sec,
                max_rows=args.max_rows,
                eval_max_rows=args.eval_max_rows,
            )
            continue

        if active_db is None or active_schema is None:
            console.print("[yellow]Set a DB first with `:db <path.sqlite>`, or run a task with `:task <task_id>`.[/]")
            continue

        run_single_query(
            model=model,
            tokenizer=tokenizer,
            executor=executor,
            question=raw,
            schema_text=active_schema,
            fixtures=[FixtureSpec(fixture_id=active_db.stem, db_path=active_db)],
            evidence=args.evidence,
            adapter_label=adapter_label,
            max_new_tokens=args.max_new_tokens,
            timeout_sec=args.timeout_sec,
            max_rows=args.max_rows,
            eval_max_rows=args.eval_max_rows,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rich NL-to-SQL CLI with read-only execution and ground-truth evaluation."
    )
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive REPL (loads model once).")
    parser.add_argument("--task-id", default=None, help="Load question, gold SQL, and fixtures by task_id.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="JSONL dataset path for --task-id (default searches controlled_val and bird_val).",
    )
    parser.add_argument("--bird-db-root", default="data/raw/bird", help="Root dir for BIRD SQLite DBs.")
    parser.add_argument("--db", default=None, help="Path to SQLite database file (base snapshot).")
    parser.add_argument("--extra-dbs", nargs="*", default=[], help="Optional extra perturbed DB paths for R2 suite check.")
    parser.add_argument("--question", default=None, help="Natural-language analytical question.")
    parser.add_argument("--evidence", default="", help="Optional domain definitions or constraints.")
    parser.add_argument("--gold-sql", default=None, help="Optional ground-truth SQL to compare against.")
    parser.add_argument("--ordered", action="store_true", help="Require exact row ordering when evaluating --gold-sql.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path (E1/E1b/E2/E3).")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--eval-max-rows", type=int, default=200_000)
    parser.add_argument("--allow-locked-test", action="store_true")
    args = parser.parse_args()

    if not args.interactive and not args.task_id and not (args.db and args.question):
        parser.error("Provide --interactive, --task-id, or both --db and --question.")

    model_cfg = load_model_config(args.model_config)
    adapter_label = str(args.adapter) if args.adapter else "E0_frozen"
    with console.status(f"[cyan]Loading {model_cfg['model_id']} ({adapter_label})...[/]", spinner="dots"):
        model, tokenizer = load_model_and_tokenizer(model_cfg, adapter_path=args.adapter)

    with SandboxedExecutor() as executor:
        if args.interactive:
            run_repl(args, model, tokenizer, executor)
            return

        if args.task_id:
            task, src_path = _find_task(args.task_id, args.dataset, allow_locked_test=args.allow_locked_test)
            fixtures = _resolve_task_fixtures(task, Path(args.bird_db_root))
            run_single_query(
                model=model,
                tokenizer=tokenizer,
                executor=executor,
                question=task["question"],
                schema_text=task["schema_text"],
                fixtures=fixtures,
                evidence=task.get("evidence", ""),
                gold_sql=task["gold_sql"],
                task=task,
                task_header=f"Task {args.task_id} ({src_path.name})",
                adapter_label=adapter_label,
                max_new_tokens=args.max_new_tokens,
                timeout_sec=args.timeout_sec,
                max_rows=args.max_rows,
                eval_max_rows=args.eval_max_rows,
            )
            return

        base_db = Path(args.db).resolve()
        fixtures = [FixtureSpec(fixture_id=base_db.stem, db_path=base_db)]
        for extra in args.extra_dbs:
            ep = Path(extra).resolve()
            fixtures.append(FixtureSpec(fixture_id=ep.stem, db_path=ep))
        task_dict = (
            {"gold_sql": args.gold_sql, "result_contract": {"ordered": bool(args.ordered), "numeric_tolerance": 1e-6}}
            if args.gold_sql
            else None
        )
        run_single_query(
            model=model,
            tokenizer=tokenizer,
            executor=executor,
            question=args.question,
            schema_text=extract_sqlite_schema(base_db),
            fixtures=fixtures,
            evidence=args.evidence,
            gold_sql=args.gold_sql,
            task=task_dict,
            adapter_label=adapter_label,
            max_new_tokens=args.max_new_tokens,
            timeout_sec=args.timeout_sec,
            max_rows=args.max_rows,
            eval_max_rows=args.eval_max_rows,
        )


if __name__ == "__main__":
    main()
