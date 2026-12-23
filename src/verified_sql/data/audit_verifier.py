"""Targeted SQL mutation audit measuring R1 (single-instance) vs R2 (suite) discriminatory power.

Applies realistic analytical SQL mistakes to verified gold queries from non-test splits
(`controlled_rl_120`, `controlled_val`) and quantifies:
  - Total mutants generated
  - Semantically non-equivalent mutants (fail on >= 1 fixture)
  - Mutants passing R1 (base snapshot) while failing R2 (full suite) — exposed false positives
  - Breakdown by mutation family and template family

Outputs:
  - artifacts/day3/mutation_audit.json
  - artifacts/day3/mutation_audit_discrepancies.md (20 manually inspectable discrepant examples)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verified_sql.verifier.evaluator import FixtureSpec, GoldCache, evaluate_sql
from verified_sql.verifier.executor import SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql


@dataclass(frozen=True)
class SQLMutant:
    mutation_type: str
    mutated_sql: str
    description: str


def _mutate_left_to_inner(sql: str) -> SQLMutant | None:
    if "LEFT JOIN" not in sql:
        return None
    mut = sql.replace("LEFT JOIN", "INNER JOIN", 1)
    return SQLMutant("left_to_inner_join", mut, "Replaced LEFT JOIN with INNER JOIN")


def _mutate_count_col_to_star(sql: str) -> SQLMutant | None:
    if "LEFT JOIN" not in sql:
        return None
    m = re.search(r"COUNT\(\s*([a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*)\s*\)", sql)
    if not m:
        return None
    mut = sql[: m.start()] + "COUNT(*)" + sql[m.end() :]
    return SQLMutant("count_col_to_count_star", mut, f"Replaced COUNT({m.group(1)}) with COUNT(*)")


def _mutate_move_on_filter_to_where(sql: str) -> SQLMutant | None:
    """Move extra `AND ...` condition from LEFT JOIN ON clause into WHERE."""
    m = re.search(
        r"(LEFT JOIN\s+\w+\s+AS\s+\w+\s+ON\s+\w+\.\w+\s*=\s*\w+\.\w+)\s+AND\s+(.+?)\s+(WHERE|GROUP BY)",
        sql,
    )
    if not m:
        return None
    join_head, moved_pred, next_kw = m.group(1), m.group(2).strip(), m.group(3)
    if next_kw == "WHERE":
        replacement = f"{join_head} WHERE {moved_pred} AND "
    else:
        replacement = f"{join_head} WHERE {moved_pred} GROUP BY"
    mut = sql[: m.start()] + replacement + sql[m.end() :]
    return SQLMutant(
        "move_on_predicate_to_where",
        mut,
        f"Moved LEFT JOIN ON predicate ({moved_pred}) into WHERE clause",
    )


def _mutate_drop_distinct(sql: str) -> SQLMutant | None:
    if "COUNT(DISTINCT " not in sql:
        return None
    mut = sql.replace("COUNT(DISTINCT ", "COUNT(", 1)
    return SQLMutant("drop_distinct", mut, "Replaced COUNT(DISTINCT col) with COUNT(col)")


def _mutate_ratio_of_sums_to_avg_ratio(sql: str) -> SQLMutant | None:
    m = re.search(r"SUM\(([^)]+)\)\s*\*\s*1\.0\s*/\s*SUM\(([^)]+)\)", sql)
    if not m:
        return None
    num, den = m.group(1).strip(), m.group(2).strip()
    mut = sql[: m.start()] + f"AVG(({num}) * 1.0 / ({den}))" + sql[m.end() :]
    return SQLMutant(
        "ratio_of_sums_to_avg_ratio",
        mut,
        f"Replaced SUM({num})*1.0/SUM({den}) with AVG(({num})*1.0/({den}))",
    )


def _mutate_drop_coalesce(sql: str) -> SQLMutant | None:
    m = re.search(r"COALESCE\(([^,]+),\s*0(?:\.0)?\)", sql)
    if not m:
        return None
    inner = m.group(1).strip()
    mut = sql[: m.start()] + inner + sql[m.end() :]
    return SQLMutant("drop_coalesce", mut, f"Dropped COALESCE({inner}, 0) -> {inner}")


def _mutate_drop_where_year_filter(sql: str) -> SQLMutant | None:
    m = re.search(r"\s+AND\s+\w+\.\w+\s+LIKE\s+'20\d\d%'", sql)
    if not m:
        return None
    mut = sql[: m.start()] + sql[m.end() :]
    return SQLMutant("drop_year_filter", mut, f"Dropped year predicate ({m.group(0).strip()})")


def _mutate_drop_tie_breaker(sql: str) -> SQLMutant | None:
    m = re.search(r"(ORDER BY\s+[^,]+?),\s*[a-zA-Z0-9_.]+\s+ASC(\s+LIMIT\s+\d+|\s*$)", sql)
    if not m:
        return None
    mut = sql[: m.start()] + m.group(1) + m.group(2) + sql[m.end() :]
    return SQLMutant("drop_tie_breaker", mut, "Removed secondary ASC tie-breaker from ORDER BY")


def _mutate_flip_order_direction(sql: str) -> SQLMutant | None:
    if "ORDER BY " not in sql or " DESC" not in sql:
        return None
    mut = sql.replace(" DESC", " ASC", 1)
    return SQLMutant("flip_order_direction", mut, "Flipped primary ORDER BY from DESC to ASC")


def _mutate_naive_fanout_join(task: dict[str, Any]) -> SQLMutant | None:
    """Replace grain-preserving 2-CTE join_grain_sum with a naive direct 1-to-many join."""
    if task.get("template_family") != "join_grain_sum":
        return None
    sql = task["gold_sql"]
    sf = task["schema_family"]

    if sf == "fleet" and "exp_agg" in sql:
        m = re.search(r"road_class = '(\w+)' AND e\.year = (\d+).*?i\.severity = '(\w+)'", sql)
        if m:
            rc, yr, sev = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT s.region, SUM(e.vehicle_miles) AS total_vmt, COUNT(i.incident_id) AS inc_cnt "
                f"FROM segments AS s "
                f"JOIN exposure AS e ON e.segment_id = s.segment_id AND e.year = {yr} "
                f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                f"WHERE s.road_class = '{rc}' GROUP BY s.region"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join exposure+incidents inflates SUM(vehicle_miles)")

    if sf == "fleet" and "seg_len" in sql:
        m = re.search(r"region = '(\w+)'.*?i\.severity = '(\w+)' AND i\.occurred_at LIKE '(\d+)%'", sql)
        if m:
            reg, sev, yr = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT s.road_class, SUM(s.length_miles) AS total_miles, COUNT(i.incident_id) AS cnt "
                f"FROM segments AS s "
                f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                f"WHERE s.region = '{reg}' GROUP BY s.road_class"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join segments+incidents inflates SUM(length_miles)")

    if sf == "retail" and "ord_agg" in sql:
        m = re.search(r"s\.channel = '(\w+)' AND o\.status = '(\w+)' AND o\.order_date LIKE '(\d+)%'", sql)
        if m:
            ch, status, yr = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT s.region, COALESCE(SUM(o.discount_usd), 0.0) AS total_disc, "
                f"COALESCE(SUM(oi.quantity * oi.unit_price), 0.0) AS item_rev "
                f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                f"LEFT JOIN order_items AS oi ON oi.order_id = o.order_id "
                f"WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                f"GROUP BY s.region"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join orders+order_items inflates SUM(discount_usd)")

    if sf == "retail" and "tgt AS" in sql:
        m = re.search(r"s\.channel = '(\w+)' AND s\.region = '(\w+)' AND st\.year = (\d+)", sql)
        if m:
            ch, reg, yr = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT COALESCE(SUM(st.target_revenue), 0.0) AS total_target, COUNT(o.order_id) AS completed_orders "
                f"FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id AND st.year = {yr} "
                f"LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.status = 'completed' AND o.order_date LIKE '{yr}%' "
                f"WHERE s.channel = '{ch}' AND s.region = '{reg}'"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join store_targets+orders inflates SUM(target_revenue)")

    if sf == "maintenance" and "wo_agg" in sql:
        m = re.search(r"a\.asset_type = '(\w+)' AND w\.priority = '(\w+)' AND w\.opened_at LIKE '(\d+)%'", sql)
        if m:
            at, prio, yr = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT a.site_zone, SUM(w.labor_cost) AS total_labor, "
                f"COALESCE(SUM(p.qty * p.unit_cost), 0.0) AS total_parts "
                f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                f"LEFT JOIN parts_usage AS p ON p.wo_id = w.wo_id "
                f"WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                f"GROUP BY a.site_zone"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join work_orders+parts_usage inflates SUM(labor_cost)")

    if sf == "maintenance" and "ops AS" in sql:
        m = re.search(r"a\.asset_type = '(\w+)' AND a\.site_zone = '(\w+)' AND au\.year = (\d+)", sql)
        if m:
            at, zn, yr = m.group(1), m.group(2), m.group(3)
            mut = (
                f"SELECT COALESCE(SUM(au.operating_hours), 0.0) AS total_hours, COUNT(w.wo_id) AS wo_cnt "
                f"FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id AND au.year = {yr} "
                f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.opened_at LIKE '{yr}%' "
                f"WHERE a.asset_type = '{at}' AND a.site_zone = '{zn}'"
            )
            return SQLMutant("naive_fanout_join", mut, "Direct join asset_usage+work_orders inflates SUM(operating_hours)")

    return None


def generate_mutants(task: dict[str, Any]) -> list[SQLMutant]:
    sql = task["gold_sql"]
    candidates = [
        _mutate_left_to_inner(sql),
        _mutate_count_col_to_star(sql),
        _mutate_move_on_filter_to_where(sql),
        _mutate_drop_distinct(sql),
        _mutate_ratio_of_sums_to_avg_ratio(sql),
        _mutate_drop_coalesce(sql),
        _mutate_drop_where_year_filter(sql),
        _mutate_drop_tie_breaker(sql),
        _mutate_flip_order_direction(sql),
        _mutate_naive_fanout_join(task),
    ]
    valid: list[SQLMutant] = []
    seen_sql: set[str] = {sql.strip()}
    for m in candidates:
        if m is None:
            continue
        cleaned = m.mutated_sql.strip()
        if cleaned in seen_sql:
            continue
        parsed = parse_and_validate_sql(cleaned, allow_fence=False)
        if parsed.valid:
            seen_sql.add(cleaned)
            valid.append(m)
    return valid


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQL mutation audit on non-test controlled splits.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=[
            "data/processed/controlled/controlled_rl_120.jsonl",
            "data/processed/controlled/controlled_val.jsonl",
        ],
    )
    parser.add_argument("--out-json", default="artifacts/day3/mutation_audit.json")
    parser.add_argument("--out-md", default="artifacts/day3/mutation_audit_discrepancies.md")
    parser.add_argument("--max-discrepancies", type=int, default=20)
    args = parser.parse_args()

    # Safety guard: never inspect locked Test B in the manual audit
    for sp in args.splits:
        if "test_b" in sp.lower() or "minidev" in sp.lower():
            raise ValueError(f"Refusing to run manual discrepancy audit on locked test split: {sp}")

    tasks: list[dict[str, Any]] = []
    for sp in args.splits:
        tasks.extend(_load_jsonl(Path(sp)))

    executor = SandboxedExecutor()
    gold_cache = GoldCache()

    totals = Counter()
    by_mutation: dict[str, Counter[str]] = defaultdict(Counter)
    by_template: dict[str, Counter[str]] = defaultdict(Counter)
    discrepancies: list[dict[str, Any]] = []

    try:
        for task in tasks:
            fixtures = [
                FixtureSpec(fixture_id=fid, db_path=Path(fp))
                for fid, fp in zip(task["fixture_ids"], task["fixture_paths"])
            ]
            mutants = generate_mutants(task)
            for mut in mutants:
                totals["total_mutants"] += 1
                by_mutation[mut.mutation_type]["total"] += 1
                by_template[task["template_family"]]["total"] += 1

                res = evaluate_sql(
                    mut.mutated_sql,
                    task,
                    fixtures,
                    reward_mode="suite",
                    fail_fast=False,
                    executor=executor,
                    gold_cache=gold_cache,
                    allow_fence=False,
                )
                r1_pass = bool(res.per_fixture and res.per_fixture[0].matched)
                r2_pass = res.reward == 1.0
                semantically_wrong = not r2_pass  # exposed by at least one fixture

                if semantically_wrong:
                    totals["semantically_wrong_mutants"] += 1
                    by_mutation[mut.mutation_type]["wrong"] += 1
                    by_template[task["template_family"]]["wrong"] += 1
                if r1_pass and not r2_pass:
                    totals["r1_false_positive_exposed_by_r2"] += 1
                    by_mutation[mut.mutation_type]["r1_pass_r2_fail"] += 1
                    by_template[task["template_family"]]["r1_pass_r2_fail"] += 1
                    discrepancies.append(
                        {
                            "task_id": task["task_id"],
                            "split": task["split"],
                            "schema_family": task["schema_family"],
                            "template_family": task["template_family"],
                            "mutation_type": mut.mutation_type,
                            "description": mut.description,
                            "question": task["question"],
                            "gold_sql": task["gold_sql"],
                            "mutated_sql": mut.mutated_sql,
                            "base_profile": task.get("fixture_profiles", ["unknown"])[0],
                            "per_fixture_matched": [o.matched for o in res.per_fixture],
                            "per_fixture_reasons": [o.reason_code for o in res.per_fixture],
                        }
                    )
                elif not r1_pass and not r2_pass:
                    totals["caught_by_both_r1_and_r2"] += 1
                    by_mutation[mut.mutation_type]["caught_by_both"] += 1
                    by_template[task["template_family"]]["caught_by_both"] += 1
                elif r1_pass and r2_pass:
                    totals["survived_both_r1_and_r2"] += 1
                    by_mutation[mut.mutation_type]["survived_both"] += 1
                    by_template[task["template_family"]]["survived_both"] += 1
    finally:
        executor.close()

    wrong_n = totals["semantically_wrong_mutants"]
    r1_fp_n = totals["r1_false_positive_exposed_by_r2"]
    r1_pass_total = r1_fp_n + totals["survived_both_r1_and_r2"]

    report = {
        "audited_splits": args.splits,
        "num_tasks": len(tasks),
        "totals": dict(totals),
        "rates": {
            "r1_fp_among_wrong_mutants": (r1_fp_n / wrong_n) if wrong_n else 0.0,
            "r1_fp_among_all_mutants": (r1_fp_n / totals["total_mutants"]) if totals["total_mutants"] else 0.0,
            "r1_fp_among_r1_pass": (r1_fp_n / r1_pass_total) if r1_pass_total else 0.0,
            "denominators": {
                "wrong_mutants": wrong_n,
                "all_mutants": totals["total_mutants"],
                "r1_pass_mutants": r1_pass_total,
            },
        },
        "by_mutation_type": {k: dict(v) for k, v in sorted(by_mutation.items())},
        "by_template_family": {k: dict(v) for k, v in sorted(by_template.items())},
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Select diverse discrepancies across mutation types for manual inspection (up to max_discrepancies)
    selected: list[dict[str, Any]] = []
    by_mtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in discrepancies:
        by_mtype[d["mutation_type"]].append(d)
    mtypes = sorted(by_mtype.keys())
    idx = 0
    while len(selected) < min(args.max_discrepancies, len(discrepancies)):
        progressed = False
        for mt in mtypes:
            if idx < len(by_mtype[mt]):
                selected.append(by_mtype[mt][idx])
                progressed = True
                if len(selected) >= args.max_discrepancies:
                    break
        if not progressed:
            break
        idx += 1

    md_lines = [
        "# Day 3 Verifier Mutation Audit — Discrepant Examples (Pass R1, Fail R2)",
        "",
        f"- **Audited splits:** {', '.join(args.splits)} (`{len(tasks)}` tasks)",
        f"- **Total valid mutants:** `{totals['total_mutants']}`",
        f"- **Semantically wrong mutants (failed >= 1 fixture):** `{wrong_n}`",
        f"- **Passed R1 (base) but caught by R2 (suite):** `{r1_fp_n}` "
        f"(`{100.0 * report['rates']['r1_fp_among_wrong_mutants']:.1f}%` of wrong mutants; "
        f"`{100.0 * report['rates']['r1_fp_among_r1_pass']:.1f}%` of R1-passing mutants)",
        f"- **Caught by both R1 & R2:** `{totals['caught_by_both_r1_and_r2']}`",
        f"- **Survived all fixtures (likely equivalent or unexposed):** `{totals['survived_both_r1_and_r2']}`",
        "",
        "## Breakdown by Mutation Type",
        "",
        "| Mutation Type | Total | Wrong (>=1 fail) | Pass R1 / Fail R2 | Caught Both | Survived Both |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mt, counts in sorted(by_mutation.items()):
        md_lines.append(
            f"| `{mt}` | {counts['total']} | {counts['wrong']} | {counts['r1_pass_r2_fail']} "
            f"| {counts['caught_by_both']} | {counts['survived_both']} |"
        )

    md_lines.extend(["", f"## {len(selected)} Inspected Discrepant Examples (Pass R1, Fail R2)", ""])
    for i, d in enumerate(selected, start=1):
        md_lines.extend(
            [
                f"### {i}. `{d['task_id']}` — `{d['mutation_type']}` ({d['schema_family']} / `{d['template_family']}`)",
                f"- **Base profile:** `{d['base_profile']}` | **Per-fixture matched:** `{d['per_fixture_matched']}` | **Reasons:** `{d['per_fixture_reasons']}`",
                f"- **Mutation:** {d['description']}",
                f"- **Question:** {d['question']}",
                "- **Gold SQL:**",
                "```sql",
                d["gold_sql"],
                "```",
                "- **Mutated SQL (passed R1, failed R2):**",
                "```sql",
                d["mutated_sql"],
                "```",
                "",
            ]
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\n[audit] Wrote {out_json} and {out_md} ({len(selected)} discrepancies listed)")
    print("MUTATION_AUDIT_DONE")


if __name__ == "__main__":
    main()
