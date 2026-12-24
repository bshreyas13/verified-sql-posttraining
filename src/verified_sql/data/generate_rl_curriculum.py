"""Generate a harder, non-saturated training-only 120-prompt RL curriculum (`controlled_rl_hard_120.jsonl`).

Strictly public-safe (100% synthetic on existing training schemas: `fleet`, `retail`, `maintenance`).
Strictly isolated from `controlled_sft`, `controlled_val`, and locked `controlled_test_b`:
  - Never uses the held-out `transit` schema
  - Never uses the 3 held-out unseen test template families (`having_ratio_threshold`,
    `anti_join_missing`, `cte_above_family_avg`)
  - Uses disjoint task seed base (`250_000`) and verifies zero overlap of questions, gold SQL,
    task seeds, and fixture seeds against all existing splits.

Six hard multi-clause analytical patterns (where E1 has genuine headroom and R1 vs R2 diverge):
  1. `join_grain_sum_hard`          — 2-CTE fan-out-safe multi-table totals
  2. `exposure_rate_zero_safe`      — Exposure-normalized rate per group keeping zero-event parents in denominator
  3. `multi_metric_left_join`       — LEFT JOIN with ON predicates returning count + COALESCE sum + distinct
  4. `conditional_share_ratio`      — Conditional event share `SUM(CASE ...)*1.0 / COUNT(...)` per group
  5. `three_table_distinct_ordered` — 3-table join with COUNT(DISTINCT) + filtered sum + deterministic tie-break
  6. `null_safe_multi_filter_agg`   — Conditional NULL vs non-NULL count + COALESCE metric sum across joins
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from verified_sql.config import load_model_config
from verified_sql.data.generate_fixtures import (
    GENERATOR_VERSION,
    HELD_OUT_SCHEMAS,
    TRAIN_VARIANT_PROFILES,
    TaskCandidate,
    UNSEEN_TEMPLATES,
    _write_jsonl,
    build_fixture_db,
)
from verified_sql.prompts import count_task_tokens, extract_sqlite_schema
from verified_sql.verifier.compare import ResultContract
from verified_sql.verifier.evaluator import FixtureSpec, GoldCache
from verified_sql.verifier.executor import SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql

HARD_SEED_BASE = 250_000
HARD_TEMPLATES = (
    "join_grain_sum_hard",
    "exposure_rate_zero_safe",
    "multi_metric_left_join",
    "conditional_share_ratio",
    "three_table_distinct_ordered",
    "null_safe_multi_filter_agg",
)


def _hard_fleet_candidates() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    road_classes = ("arterial", "collector", "highway")
    regions = ("north", "south", "east", "west")
    severities = ("severe", "moderate", "minor")
    years = (2024, 2025, 2026)

    # 1. join_grain_sum_hard (2-CTE combining exposure + incidents + inspections without fan-out)
    for yr in years:
        for sev in severities:
            for reg in regions:
                out["join_grain_sum_hard"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="join_grain_sum_hard",
                        question=(
                            f"In the {reg} region during {yr}, report each road_class's total vehicle_miles, "
                            f"total {sev} incident count, and total vehicles involved in {sev} incidents without "
                            f"inflating vehicle_miles across multiple incidents."
                        ),
                        evidence=(
                            f"Aggregate exposure for year={yr} per road_class separately from {sev} incidents "
                            f"(occurred_at LIKE '{yr}%'), then LEFT JOIN by road_class; use 0 when no incidents match."
                        ),
                        gold_sql=(
                            f"WITH exp_g AS ("
                            f"  SELECT s.road_class, SUM(e.vehicle_miles) AS total_vmt "
                            f"  FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                            f"  WHERE s.region = '{reg}' AND e.year = {yr} GROUP BY s.road_class"
                            f"), inc_g AS ("
                            f"  SELECT s.road_class, COUNT(i.incident_id) AS inc_cnt, SUM(i.vehicles_involved) AS tot_veh "
                            f"  FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"  WHERE s.region = '{reg}' AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"  GROUP BY s.road_class"
                            f") "
                            f"SELECT e.road_class, e.total_vmt, COALESCE(i.inc_cnt, 0) AS inc_cnt, COALESCE(i.tot_veh, 0) AS tot_veh "
                            f"FROM exp_g AS e LEFT JOIN inc_g AS i ON i.road_class = e.road_class"
                        ),
                        ordered=False,
                    )
                )

    # 2. exposure_rate_zero_safe (incidents per 100 VMT by region, keeping zero-incident segments in denominator!)
    for yr in years:
        for sev in severities:
            for rc in road_classes:
                out["exposure_rate_zero_safe"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="exposure_rate_zero_safe",
                        question=(
                            f"For each region in {yr}, compute the {sev} incident rate per 100 vehicle_miles "
                            f"across all {rc} segments, keeping zero-incident {rc} segments in the denominator."
                        ),
                        evidence=(
                            f"Return (region, rate_per_100_vmt) using 100.0 * total_{sev}_incidents / total_vehicle_miles "
                            f"per region across all {rc} segments (ratio of sums, not average of segment rates)."
                        ),
                        gold_sql=(
                            f"WITH seg_exp AS ("
                            f"  SELECT s.region, SUM(e.vehicle_miles) AS total_vmt "
                            f"  FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                            f"  WHERE s.road_class = '{rc}' AND e.year = {yr} GROUP BY s.region"
                            f"), seg_inc AS ("
                            f"  SELECT s.region, COUNT(i.incident_id) AS inc_cnt "
                            f"  FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"  WHERE s.road_class = '{rc}' AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"  GROUP BY s.region"
                            f") "
                            f"SELECT e.region, COALESCE(i.inc_cnt, 0) * 100.0 / e.total_vmt AS rate_per_100_vmt "
                            f"FROM seg_exp AS e LEFT JOIN seg_inc AS i ON i.region = e.region"
                        ),
                        ordered=False,
                    )
                )

    # 3. multi_metric_left_join (segment-level LEFT JOIN returning count + COALESCE delay + max/sum vehicles)
    for yr in years:
        for sev in severities:
            for rc in road_classes:
                out["multi_metric_left_join"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="multi_metric_left_join",
                        question=(
                            f"For every {rc} segment in {yr}, return segment_id, count of {sev} incidents, "
                            f"and total delay_minutes on {sev} incidents (0.0 if NULL or no matching incidents)."
                        ),
                        evidence="Include all segments of that road_class via LEFT JOIN with severity and year filters in ON.",
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(i.incident_id) AS inc_cnt, "
                            f"COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay "
                            f"FROM segments AS s LEFT JOIN incidents AS i "
                            f"ON i.segment_id = s.segment_id AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"WHERE s.road_class = '{rc}' GROUP BY s.segment_id"
                        ),
                        ordered=False,
                    )
                )

    # 4. conditional_share_ratio (fraction of all incidents in a year that are of target severity, per road_class)
    for yr in years:
        for sev in severities:
            for reg in regions:
                out["conditional_share_ratio"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="conditional_share_ratio",
                        question=(
                            f"In the {reg} region during {yr}, what fraction of all incidents on each road_class "
                            f"had severity '{sev}'?"
                        ),
                        evidence=(
                            f"Return (road_class, {sev}_share) for road_classes with at least one {yr} incident in '{reg}', "
                            f"computed as floating-point SUM(CASE WHEN severity='{sev}' THEN 1 ELSE 0 END) * 1.0 / COUNT(incident_id)."
                        ),
                        gold_sql=(
                            f"SELECT s.road_class, "
                            f"SUM(CASE WHEN i.severity = '{sev}' THEN 1 ELSE 0 END) * 1.0 / COUNT(i.incident_id) AS sev_share "
                            f"FROM incidents AS i JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.region = '{reg}' AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY s.road_class"
                        ),
                        ordered=False,
                    )
                )

    # 5. three_table_distinct_ordered (top-k regions/segments combining distinct segments + total vehicles, ordered)
    for yr in years:
        for sev in severities:
            for k in (2, 3):
                out["three_table_distinct_ordered"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="three_table_distinct_ordered",
                        question=(
                            f"List the top {k} regions in {yr} by number of distinct segments experiencing a {sev} incident, "
                            f"also showing total {sev} incident count, ordered by distinct_segments DESC, region ASC."
                        ),
                        evidence="Include all regions via LEFT JOIN; break ties alphabetically by region ASC.",
                        gold_sql=(
                            f"SELECT s.region, COUNT(DISTINCT i.segment_id) AS distinct_segments, "
                            f"COUNT(i.incident_id) AS inc_cnt "
                            f"FROM segments AS s LEFT JOIN incidents AS i "
                            f"ON i.segment_id = s.segment_id AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY s.region ORDER BY distinct_segments DESC, s.region ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # 6. null_safe_multi_filter_agg (per-segment inspection + incident NULL-safe summary)
    for yr in years:
        for rc in road_classes:
            for team in ("alpha", "beta", "gamma"):
                out["null_safe_multi_filter_agg"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="null_safe_multi_filter_agg",
                        question=(
                            f"For every {rc} segment in {yr}, report segment_id, count of inspections by team '{team}', "
                            f"and count of those inspections with a missing (NULL) condition_score."
                        ),
                        evidence=(
                            f"Include {rc} segments with zero team '{team}' inspections in {yr}; "
                            f"only count NULL condition_score on matching inspection rows (not unmatched LEFT JOIN rows)."
                        ),
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(ins.inspection_id) AS insp_cnt, "
                            f"SUM(CASE WHEN ins.inspection_id IS NOT NULL AND ins.condition_score IS NULL THEN 1 ELSE 0 END) AS missing_scores "
                            f"FROM segments AS s LEFT JOIN inspections AS ins "
                            f"ON ins.segment_id = s.segment_id AND ins.inspector_team = '{team}' AND ins.inspected_at LIKE '{yr}%' "
                            f"WHERE s.road_class = '{rc}' GROUP BY s.segment_id"
                        ),
                        ordered=False,
                    )
                )
    return out


def _hard_retail_candidates() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    regions = ("north", "south", "east", "west")
    channels = ("online", "in_store", "wholesale")
    statuses = ("completed", "returned", "cancelled")
    categories = ("electronics", "apparel", "home")
    years = (2024, 2025, 2026)

    # 1. join_grain_sum_hard
    for yr in years:
        for status in statuses:
            for reg in regions:
                out["join_grain_sum_hard"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="join_grain_sum_hard",
                        question=(
                            f"In the {reg} region for {yr}, compute each channel's total target_revenue, "
                            f"total {status} order count, and total {status} discount_usd (0.0 if NULL) "
                            f"without inflating target_revenue across multiple orders."
                        ),
                        evidence="Aggregate store_targets separately from orders by channel, then LEFT JOIN by channel.",
                        gold_sql=(
                            f"WITH tgt_g AS ("
                            f"  SELECT s.channel, SUM(st.target_revenue) AS total_target "
                            f"  FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                            f"  WHERE s.region = '{reg}' AND st.year = {yr} GROUP BY s.channel"
                            f"), ord_g AS ("
                            f"  SELECT s.channel, COUNT(o.order_id) AS ord_cnt, COALESCE(SUM(o.discount_usd), 0.0) AS tot_disc "
                            f"  FROM stores AS s JOIN orders AS o ON o.store_id = s.store_id "
                            f"  WHERE s.region = '{reg}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"  GROUP BY s.channel"
                            f") "
                            f"SELECT t.channel, t.total_target, COALESCE(o.ord_cnt, 0) AS ord_cnt, COALESCE(o.tot_disc, 0.0) AS tot_disc "
                            f"FROM tgt_g AS t LEFT JOIN ord_g AS o ON o.channel = t.channel"
                        ),
                        ordered=False,
                    )
                )

    # 2. exposure_rate_zero_safe (completed order revenue per traffic_count by region, keeping zero-order stores)
    for yr in years:
        for ch in channels:
            for status in statuses:
                out["exposure_rate_zero_safe"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="exposure_rate_zero_safe",
                        question=(
                            f"For each region in {yr}, compute total {status} item revenue (quantity * unit_price) "
                            f"per visitor (traffic_count) across all {ch} stores, keeping zero-order {ch} stores in traffic_count."
                        ),
                        evidence="Compute ratio of sums: COALESCE(total_revenue, 0.0) / total_traffic per region.",
                        gold_sql=(
                            f"WITH tr_g AS ("
                            f"  SELECT s.region, SUM(st.traffic_count) AS total_traffic "
                            f"  FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                            f"  WHERE s.channel = '{ch}' AND st.year = {yr} GROUP BY s.region"
                            f"), rev_g AS ("
                            f"  SELECT s.region, SUM(oi.quantity * oi.unit_price) AS total_rev "
                            f"  FROM stores AS s JOIN orders AS o ON o.store_id = s.store_id "
                            f"  JOIN order_items AS oi ON oi.order_id = o.order_id "
                            f"  WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"  GROUP BY s.region"
                            f") "
                            f"SELECT t.region, COALESCE(r.total_rev, 0.0) * 1.0 / t.total_traffic AS rev_per_visitor "
                            f"FROM tr_g AS t LEFT JOIN rev_g AS r ON r.region = t.region"
                        ),
                        ordered=False,
                    )
                )

    # 3. multi_metric_left_join
    for yr in years:
        for ch in channels:
            for status in statuses:
                out["multi_metric_left_join"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="multi_metric_left_join",
                        question=(
                            f"For every {ch} store in {yr}, report store_id, count of {status} orders, "
                            f"distinct customers with {status} orders, and total discount_usd on {status} orders (0.0 if NULL or none)."
                        ),
                        evidence="Include all stores of that channel via LEFT JOIN with status and year in ON.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS ord_cnt, "
                            f"COUNT(DISTINCT o.customer_id) AS cust_cnt, "
                            f"COALESCE(SUM(o.discount_usd), 0.0) AS total_disc "
                            f"FROM stores AS s LEFT JOIN orders AS o "
                            f"ON o.store_id = s.store_id AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.channel = '{ch}' GROUP BY s.store_id"
                        ),
                        ordered=False,
                    )
                )

    # 4. conditional_share_ratio
    for yr in years:
        for status in statuses:
            for reg in regions:
                out["conditional_share_ratio"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="conditional_share_ratio",
                        question=(
                            f"In the {reg} region during {yr}, what share of all orders in each channel had status '{status}'?"
                        ),
                        evidence="Return (channel, status_share) as floating-point ratio for channels with >=1 order.",
                        gold_sql=(
                            f"SELECT s.channel, "
                            f"SUM(CASE WHEN o.status = '{status}' THEN 1 ELSE 0 END) * 1.0 / COUNT(o.order_id) AS status_share "
                            f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.region = '{reg}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY s.channel"
                        ),
                        ordered=False,
                    )
                )

    # 5. three_table_distinct_ordered
    for yr in years:
        for cat in categories:
            for k in (2, 3):
                out["three_table_distinct_ordered"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="three_table_distinct_ordered",
                        question=(
                            f"List the top {k} stores in {yr} by distinct customers buying completed '{cat}' items, "
                            f"also returning total units (quantity) sold of '{cat}', ordered by distinct_customers DESC, store_id ASC."
                        ),
                        evidence="Return (store_id, distinct_customers, total_units) for stores with matching sales.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(DISTINCT o.customer_id) AS distinct_customers, "
                            f"SUM(oi.quantity) AS total_units "
                            f"FROM stores AS s JOIN orders AS o ON o.store_id = s.store_id "
                            f"JOIN order_items AS oi ON oi.order_id = o.order_id "
                            f"WHERE o.status = 'completed' AND oi.category = '{cat}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY s.store_id ORDER BY distinct_customers DESC, s.store_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # 6. null_safe_multi_filter_agg
    for yr in years:
        for ch in channels:
            for status in statuses:
                out["null_safe_multi_filter_agg"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="null_safe_multi_filter_agg",
                        question=(
                            f"For every {ch} store in {yr}, report store_id, count of {status} orders, "
                            f"and how many of those {status} orders had a missing (NULL) discount_usd."
                        ),
                        evidence="Do not count unmatched LEFT JOIN rows as NULL discounts; require o.order_id IS NOT NULL AND o.discount_usd IS NULL.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS ord_cnt, "
                            f"SUM(CASE WHEN o.order_id IS NOT NULL AND o.discount_usd IS NULL THEN 1 ELSE 0 END) AS null_disc_cnt "
                            f"FROM stores AS s LEFT JOIN orders AS o "
                            f"ON o.store_id = s.store_id AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.channel = '{ch}' GROUP BY s.store_id"
                        ),
                        ordered=False,
                    )
                )
    return out


def _hard_maintenance_candidates() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    asset_types = ("pump", "hvac", "conveyor")
    zones = ("plant_a", "plant_b", "depot_c")
    priorities = ("critical", "high", "routine")
    part_groups = ("electrical", "mechanical", "hydraulic")
    years = (2024, 2025, 2026)

    # 1. join_grain_sum_hard
    for yr in years:
        for prio in priorities:
            for zn in zones:
                out["join_grain_sum_hard"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="join_grain_sum_hard",
                        question=(
                            f"In {zn} during {yr}, report each asset_type's total operating_hours, "
                            f"total {prio} work order count, and total {prio} labor_cost (0.0 if none) "
                            f"without inflating operating_hours across multiple work orders."
                        ),
                        evidence="Aggregate asset_usage separately from work_orders per asset_type, then LEFT JOIN.",
                        gold_sql=(
                            f"WITH ops_g AS ("
                            f"  SELECT a.asset_type, SUM(au.operating_hours) AS total_hours "
                            f"  FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id "
                            f"  WHERE a.site_zone = '{zn}' AND au.year = {yr} GROUP BY a.asset_type"
                            f"), wo_g AS ("
                            f"  SELECT a.asset_type, COUNT(w.wo_id) AS wo_cnt, SUM(w.labor_cost) AS tot_labor "
                            f"  FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"  WHERE a.site_zone = '{zn}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"  GROUP BY a.asset_type"
                            f") "
                            f"SELECT o.asset_type, o.total_hours, COALESCE(w.wo_cnt, 0) AS wo_cnt, COALESCE(w.tot_labor, 0.0) AS tot_labor "
                            f"FROM ops_g AS o LEFT JOIN wo_g AS w ON w.asset_type = o.asset_type"
                        ),
                        ordered=False,
                    )
                )

    # 2. exposure_rate_zero_safe (labor cost per 100 operating hours by site_zone, keeping zero-WO assets)
    for yr in years:
        for at in asset_types:
            for prio in priorities:
                out["exposure_rate_zero_safe"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="exposure_rate_zero_safe",
                        question=(
                            f"For each site_zone in {yr}, compute {prio} labor_cost per 100 operating_hours "
                            f"across all {at} assets, keeping zero-work-order {at} assets in the denominator."
                        ),
                        evidence="Use ratio of sums: COALESCE(total_labor, 0.0) * 100.0 / total_operating_hours per site_zone.",
                        gold_sql=(
                            f"WITH ops_z AS ("
                            f"  SELECT a.site_zone, SUM(au.operating_hours) AS total_hours "
                            f"  FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND au.year = {yr} GROUP BY a.site_zone"
                            f"), lab_z AS ("
                            f"  SELECT a.site_zone, SUM(w.labor_cost) AS total_labor "
                            f"  FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"  GROUP BY a.site_zone"
                            f") "
                            f"SELECT o.site_zone, COALESCE(l.total_labor, 0.0) * 100.0 / o.total_hours AS labor_per_100h "
                            f"FROM ops_z AS o LEFT JOIN lab_z AS l ON l.site_zone = o.site_zone"
                        ),
                        ordered=False,
                    )
                )

    # 3. multi_metric_left_join
    for yr in years:
        for at in asset_types:
            for prio in priorities:
                out["multi_metric_left_join"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="multi_metric_left_join",
                        question=(
                            f"For every {at} asset in {yr}, report asset_id, count of {prio} work orders, "
                            f"distinct technicians assigned to {prio} work orders, and total downtime_hours (0.0 if NULL or none)."
                        ),
                        evidence="Include all assets of that asset_type via LEFT JOIN with priority and year in ON.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_cnt, "
                            f"COUNT(DISTINCT w.technician_id) AS tech_cnt, "
                            f"COALESCE(SUM(w.downtime_hours), 0.0) AS total_downtime "
                            f"FROM assets AS a LEFT JOIN work_orders AS w "
                            f"ON w.asset_id = a.asset_id AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.asset_type = '{at}' GROUP BY a.asset_id"
                        ),
                        ordered=False,
                    )
                )

    # 4. conditional_share_ratio
    for yr in years:
        for prio in priorities:
            for zn in zones:
                out["conditional_share_ratio"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="conditional_share_ratio",
                        question=(
                            f"In {zn} during {yr}, what fraction of all work orders on each asset_type had priority '{prio}'?"
                        ),
                        evidence="Return (asset_type, prio_share) as floating-point ratio for asset types with >=1 work order.",
                        gold_sql=(
                            f"SELECT a.asset_type, "
                            f"SUM(CASE WHEN w.priority = '{prio}' THEN 1 ELSE 0 END) * 1.0 / COUNT(w.wo_id) AS prio_share "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.site_zone = '{zn}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY a.asset_type"
                        ),
                        ordered=False,
                    )
                )

    # 5. three_table_distinct_ordered
    for yr in years:
        for pg in part_groups:
            for k in (2, 3):
                out["three_table_distinct_ordered"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="three_table_distinct_ordered",
                        question=(
                            f"List the top {k} assets in {yr} by distinct technicians who used '{pg}' parts, "
                            f"also returning total parts spend (qty * unit_cost) on '{pg}', "
                            f"ordered by distinct_techs DESC, asset_id ASC."
                        ),
                        evidence="Return (asset_id, distinct_techs, parts_spend) for assets with matching parts usage.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(DISTINCT w.technician_id) AS distinct_techs, "
                            f"SUM(p.qty * p.unit_cost) AS parts_spend "
                            f"FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"JOIN parts_usage AS p ON p.wo_id = w.wo_id "
                            f"WHERE p.part_group = '{pg}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY a.asset_id ORDER BY distinct_techs DESC, a.asset_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # 6. null_safe_multi_filter_agg
    for yr in years:
        for at in asset_types:
            for prio in priorities:
                out["null_safe_multi_filter_agg"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="null_safe_multi_filter_agg",
                        question=(
                            f"For every {at} asset in {yr}, report asset_id, count of {prio} work orders, "
                            f"and how many of those {prio} work orders had missing (NULL) downtime_hours."
                        ),
                        evidence="Do not count unmatched LEFT JOIN rows as NULL downtime; require w.wo_id IS NOT NULL AND w.downtime_hours IS NULL.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_cnt, "
                            f"SUM(CASE WHEN w.wo_id IS NOT NULL AND w.downtime_hours IS NULL THEN 1 ELSE 0 END) AS null_dt_cnt "
                            f"FROM assets AS a LEFT JOIN work_orders AS w "
                            f"ON w.asset_id = a.asset_id AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.asset_type = '{at}' GROUP BY a.asset_id"
                        ),
                        ordered=False,
                    )
                )
    return out


HARD_BUILDERS = {
    "fleet": _hard_fleet_candidates,
    "retail": _hard_retail_candidates,
    "maintenance": _hard_maintenance_candidates,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate hard training-only 120-prompt RL curriculum.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--controlled-dir", default="data/processed/controlled")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--target", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    ctrl_dir = Path(args.controlled_dir)
    fixture_root = ctrl_dir / "fixtures" / "rl_hard"
    manifest_dir = Path(args.manifest_dir)

    # Load all existing splits to enforce zero overlap
    existing_questions: set[tuple[str, str]] = set()
    existing_sqls: set[tuple[str, str]] = set()
    existing_seeds: set[int] = set()
    existing_fseeds: set[int] = set()
    for fname in ("controlled_sft.jsonl", "controlled_rl_pool.jsonl", "controlled_val.jsonl", "controlled_test_b.jsonl"):
        p = ctrl_dir / fname
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                existing_questions.add((r["schema_family"], r["question"]))
                existing_sqls.add((r["schema_family"], r["gold_sql"]))
                existing_seeds.add(int(r["seed"]))
                for fs in r.get("fixture_seeds", []):
                    existing_fseeds.add(int(fs))

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )

    rng = random.Random(args.seed + 909)
    pools: dict[tuple[str, str], list[TaskCandidate]] = {}
    for sf, builder in HARD_BUILDERS.items():
        assert sf not in HELD_OUT_SCHEMAS
        by_tpl = builder()
        for tpl in HARD_TEMPLATES:
            assert tpl not in UNSEEN_TEMPLATES
            cands = [
                c
                for c in by_tpl[tpl]
                if (c.schema_family, c.question) not in existing_questions
                and (c.schema_family, c.gold_sql) not in existing_sqls
            ]
            rng.shuffle(cands)
            pools[(sf, tpl)] = cands

    selected: list[TaskCandidate] = []
    keys = sorted(pools.keys())
    rng.shuffle(keys)
    while len(selected) < args.target:
        progressed = False
        for k in keys:
            if pools[k]:
                selected.append(pools[k].pop())
                progressed = True
                if len(selected) >= args.target:
                    break
        if not progressed:
            break
    rng.shuffle(selected)
    assert len(selected) == args.target, f"Only built {len(selected)}/{args.target} hard RL tasks"

    prompt_cap_rl = int(model_cfg["prompt_cap_rl"])
    comp_cap = int(model_cfg["completion_cap"])
    schema_text_cache: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    executor = SandboxedExecutor()
    gold_cache = GoldCache()
    try:
        for idx, cand in enumerate(selected, start=1):
            parsed = parse_and_validate_sql(cand.gold_sql, allow_fence=False)
            if not parsed.valid:
                raise RuntimeError(f"Invalid hard RL gold SQL ({parsed.reason_code}): {cand.gold_sql}")

            task_seed = HARD_SEED_BASE + idx
            assert task_seed not in existing_seeds
            task_id = f"{cand.schema_family}_rl_hard_{idx:04d}"

            base_rng = random.Random(task_seed)
            base_profile = "base_clean" if base_rng.random() < 0.65 else "base_mixed"
            profiles = (base_profile,) + TRAIN_VARIANT_PROFILES

            fixture_ids: list[str] = []
            fixture_paths: list[str] = []
            fixture_seeds: list[int] = []
            fixture_specs: list[FixtureSpec] = []

            fix_dir = fixture_root / cand.schema_family
            for v_idx, prof in enumerate(profiles):
                suffix = "base" if v_idx == 0 else f"v{v_idx}"
                fid = f"{task_id}_{suffix}"
                fseed = task_seed * 100 + v_idx
                assert fseed not in existing_fseeds
                fpath = fix_dir / f"{fid}.sqlite"
                build_fixture_db(fpath, cand.schema_family, fseed, prof)
                fixture_ids.append(fid)
                fixture_paths.append(fpath.as_posix())
                fixture_seeds.append(fseed)
                fixture_specs.append(FixtureSpec(fixture_id=fid, db_path=fpath))

            if cand.schema_family not in schema_text_cache:
                schema_text_cache[cand.schema_family] = extract_sqlite_schema(fixture_specs[0].db_path)
            schema_text = schema_text_cache[cand.schema_family]

            prompt_toks, comp_toks = count_task_tokens(
                tokenizer, cand.question, schema_text, cand.evidence, cand.gold_sql
            )
            if prompt_toks > prompt_cap_rl:
                raise RuntimeError(f"Task {task_id} prompt_tokens={prompt_toks} > {prompt_cap_rl}")
            if comp_toks > comp_cap:
                raise RuntimeError(f"Task {task_id} completion_tokens={comp_toks} > {comp_cap}")

            contract = ResultContract.from_dict({"ordered": cand.ordered, "numeric_tolerance": 1e-6})
            gold_cache.verify_repeatability(cand.gold_sql, fixture_specs, executor, contract)

            records.append(
                {
                    "task_id": task_id,
                    "split": "rl_train_hard",
                    "schema_family": cand.schema_family,
                    "template_family": cand.template_family,
                    "generalization_axis": "training_hard_curriculum",
                    "question": cand.question,
                    "schema_text": schema_text,
                    "evidence": cand.evidence,
                    "gold_sql": cand.gold_sql,
                    "fixture_ids": fixture_ids,
                    "fixture_paths": fixture_paths,
                    "fixture_profiles": list(profiles),
                    "result_contract": {"ordered": cand.ordered, "numeric_tolerance": 1e-6},
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "source": "synthetic",
                    "generator_version": GENERATOR_VERSION,
                    "seed": task_seed,
                    "fixture_seeds": fixture_seeds,
                }
            )
    finally:
        executor.close()

    out_jsonl = ctrl_dir / "controlled_rl_hard_120.jsonl"
    sha = _write_jsonl(out_jsonl, records)

    summary = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "dataset_path": out_jsonl.as_posix(),
        "sha256": sha,
        "rows": len(records),
        "fixtures_per_task": 3,
        "schema_counts": dict(sorted(Counter(r["schema_family"] for r in records).items())),
        "template_counts": dict(sorted(Counter(r["template_family"] for r in records).items())),
        "ordered_count": sum(1 for r in records if r["result_contract"]["ordered"]),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in records),
        "max_completion_tokens": max(r["completion_tokens"] for r in records),
        "isolation_verified_against_sft_val_test_b": True,
        "task_ids": [r["task_id"] for r in records],
    }
    summary_path = manifest_dir / "controlled_rl_hard_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "task_ids"}, indent=2))
    print(f"[rl_hard] Wrote {out_jsonl} and {summary_path}")
    print("HARD_RL_CURRICULUM_DONE")


if __name__ == "__main__":
    main()
