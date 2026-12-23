"""Generate controlled synthetic relational schema families, tasks, and perturbed SQLite fixtures.

All generated databases and tasks are 100% synthetic (no proprietary or institutional data).
Four relational schema families are implemented:
  - fleet       (seen in SFT / RL / Val; unseen templates in Test B)
  - retail      (seen in SFT / RL / Val; unseen templates in Test B)
  - maintenance (seen in SFT / RL / Val; unseen templates in Test B)
  - transit     (HELD OUT ENTIRELY for Test B — never appears in SFT, RL, or Val)

Two generalization axes are isolated in Test B:
  1. Held-out schema family (`transit`, both seen and unseen templates)
  2. Held-out template families (`having_ratio_threshold`, `anti_join_missing`,
     `cte_above_family_avg`) evaluated on known schemas (`fleet`, `retail`, `maintenance`).

All splits use strictly disjoint task seeds, disjoint fixture seed ranges, and zero overlap
in `(schema_family, question)` or `(schema_family, gold_sql)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from verified_sql.config import load_model_config
from verified_sql.prompts import count_task_tokens, extract_sqlite_schema
from verified_sql.verifier.compare import ResultContract
from verified_sql.verifier.evaluator import FixtureSpec, GoldCache
from verified_sql.verifier.executor import SandboxedExecutor
from verified_sql.verifier.parser import parse_and_validate_sql

GENERATOR_VERSION = "v0.1"

SEEN_SCHEMAS = ("fleet", "retail", "maintenance")
HELD_OUT_SCHEMAS = ("transit",)

SEEN_TEMPLATES = (
    "left_join_zero_count",
    "filtered_aggregate",
    "temporal_group_by",
    "distinct_entity_count",
    "join_grain_sum",
    "weighted_rate",
    "null_handling",
    "top_k_ordered",
)

UNSEEN_TEMPLATES = (
    "having_ratio_threshold",
    "anti_join_missing",
    "cte_above_family_avg",
)

# Strictly disjoint seed bases per split (no overlap possible).
SPLIT_SEED_BASES = {
    "sft_train": 100_000,
    "rl_train": 200_000,
    "val": 300_000,
    "test_b": 500_000,
}

# Variant seed stride (each variant index k gets task_seed * 100 + k + offset).
TRAIN_VARIANT_PROFILES = ("edge_zero_parent", "edge_fanout_and_weights")
VAL_VARIANT_PROFILES = (
    "edge_zero_parent",
    "edge_fanout_and_weights",
    "edge_nulls_and_dates",
    "edge_ties_and_scale",
)
TEST_VARIANT_PROFILES = (
    "test_zero_and_anti",
    "test_heavy_fanout",
    "test_null_and_skew",
    "test_ties_and_boundary",
    "test_full_adversarial",
)

# ---------------------------------------------------------------------------
# Schema DDLs
# ---------------------------------------------------------------------------

SCHEMA_DDLS: dict[str, list[str]] = {
    "fleet": [
        """CREATE TABLE segments (
            segment_id INTEGER PRIMARY KEY,
            segment_name TEXT NOT NULL,
            road_class TEXT NOT NULL,
            region TEXT NOT NULL,
            length_miles REAL NOT NULL
        );""",
        """CREATE TABLE incidents (
            incident_id INTEGER PRIMARY KEY,
            segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
            severity TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            delay_minutes REAL,
            vehicles_involved INTEGER NOT NULL
        );""",
        """CREATE TABLE exposure (
            segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
            year INTEGER NOT NULL,
            vehicle_miles REAL NOT NULL,
            PRIMARY KEY (segment_id, year)
        );""",
        """CREATE TABLE inspections (
            inspection_id INTEGER PRIMARY KEY,
            segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
            inspected_at TEXT NOT NULL,
            condition_score REAL,
            inspector_team TEXT NOT NULL
        );""",
    ],
    "retail": [
        """CREATE TABLE stores (
            store_id INTEGER PRIMARY KEY,
            store_name TEXT NOT NULL,
            region TEXT NOT NULL,
            channel TEXT NOT NULL,
            floor_sqft REAL NOT NULL
        );""",
        """CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            store_id INTEGER NOT NULL REFERENCES stores(store_id),
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL,
            discount_usd REAL
        );""",
        """CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(order_id),
            category TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL
        );""",
        """CREATE TABLE store_targets (
            store_id INTEGER NOT NULL REFERENCES stores(store_id),
            year INTEGER NOT NULL,
            target_revenue REAL NOT NULL,
            traffic_count REAL NOT NULL,
            PRIMARY KEY (store_id, year)
        );""",
    ],
    "maintenance": [
        """CREATE TABLE assets (
            asset_id INTEGER PRIMARY KEY,
            asset_code TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            site_zone TEXT NOT NULL,
            rated_hours REAL NOT NULL
        );""",
        """CREATE TABLE work_orders (
            wo_id INTEGER PRIMARY KEY,
            asset_id INTEGER NOT NULL REFERENCES assets(asset_id),
            technician_id INTEGER NOT NULL,
            opened_at TEXT NOT NULL,
            priority TEXT NOT NULL,
            downtime_hours REAL,
            labor_cost REAL NOT NULL
        );""",
        """CREATE TABLE parts_usage (
            usage_id INTEGER PRIMARY KEY,
            wo_id INTEGER NOT NULL REFERENCES work_orders(wo_id),
            part_group TEXT NOT NULL,
            qty INTEGER NOT NULL,
            unit_cost REAL NOT NULL
        );""",
        """CREATE TABLE asset_usage (
            asset_id INTEGER NOT NULL REFERENCES assets(asset_id),
            year INTEGER NOT NULL,
            operating_hours REAL NOT NULL,
            PRIMARY KEY (asset_id, year)
        );""",
    ],
    "transit": [
        """CREATE TABLE routes (
            route_id INTEGER PRIMARY KEY,
            route_name TEXT NOT NULL,
            service_type TEXT NOT NULL,
            district TEXT NOT NULL,
            route_miles REAL NOT NULL
        );""",
        """CREATE TABLE trips (
            trip_id INTEGER PRIMARY KEY,
            route_id INTEGER NOT NULL REFERENCES routes(route_id),
            operator_id INTEGER NOT NULL,
            service_date TEXT NOT NULL,
            status TEXT NOT NULL,
            delay_sec REAL,
            boardings INTEGER NOT NULL
        );""",
        """CREATE TABLE route_metrics (
            route_id INTEGER NOT NULL REFERENCES routes(route_id),
            year INTEGER NOT NULL,
            scheduled_miles REAL NOT NULL,
            PRIMARY KEY (route_id, year)
        );""",
        """CREATE TABLE service_alerts (
            alert_id INTEGER PRIMARY KEY,
            route_id INTEGER NOT NULL REFERENCES routes(route_id),
            alert_date TEXT NOT NULL,
            cause TEXT NOT NULL,
            impact_score REAL
        );""",
    ],
}


# ---------------------------------------------------------------------------
# Synthetic Database Populators (Constraint-Valid + Targeted Perturbations)
# ---------------------------------------------------------------------------


def _create_empty_db(db_path: Path, schema_family: str) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA journal_mode = MEMORY;")
    for ddl in SCHEMA_DDLS[schema_family]:
        conn.execute(ddl)
    return conn


def _profile_flags(profile: str) -> dict[str, bool]:
    """Translate a fixture profile into controlled relational data properties.

    `base_clean` generates valid, realistic instances where several subtle bugs
    (INNER JOIN instead of LEFT JOIN, COUNT(*) instead of COUNT(col), uniform
    denominators, non-NULL optional metrics, single-child fan-out) may match
    accidentally on the base snapshot — mirroring the real-world failure mode
    described in Section 4.
    """
    return {
        "guarantee_all_parents_have_qualifying_child": profile == "base_clean",
        "force_zero_match_parents": profile in {
            "edge_zero_parent",
            "test_zero_and_anti",
            "test_full_adversarial",
        },
        "force_heavy_fanout": profile in {
            "edge_fanout_and_weights",
            "test_heavy_fanout",
            "test_full_adversarial",
        },
        "avoid_nulls": profile == "base_clean",
        "force_nulls": profile in {
            "edge_nulls_and_dates",
            "edge_fanout_and_weights",
            "test_null_and_skew",
            "test_full_adversarial",
        },
        "uniform_weights": profile == "base_clean",
        "force_skewed_weights": profile in {
            "edge_fanout_and_weights",
            "test_null_and_skew",
            "test_full_adversarial",
        },
        "force_ties": profile in {
            "edge_ties_and_scale",
            "test_ties_and_boundary",
            "test_full_adversarial",
        },
        "larger_scale": profile in {
            "edge_ties_and_scale",
            "test_heavy_fanout",
            "test_full_adversarial",
        },
    }


def _populate_fleet(conn: sqlite3.Connection, rng: random.Random, profile: str) -> None:
    f = _profile_flags(profile)
    road_classes = ("arterial", "collector", "highway")
    regions = ("north", "south", "east", "west")
    severities = ("severe", "moderate", "minor")
    years = (2024, 2025, 2026)

    n_seg = 18 if f["larger_scale"] else 12
    segments = []
    for sid in range(1, n_seg + 1):
        rc = road_classes[(sid - 1) % len(road_classes)]
        reg = regions[(sid - 1) % len(regions)]
        length = 10.0 if f["uniform_weights"] else round(rng.uniform(2.5, 28.0), 1)
        segments.append((sid, f"SEG-{sid:03d}", rc, reg, length))
    conn.executemany("INSERT INTO segments VALUES (?, ?, ?, ?, ?)", segments)

    # Exposure rows (one per segment x year, strictly positive vehicle_miles)
    exposure = []
    for sid, *_ in segments:
        for yr in years:
            if f["uniform_weights"]:
                vm = 100.0
            elif f["force_skewed_weights"]:
                vm = round(rng.choice([15.0, 40.0, 250.0, 900.0]) * rng.uniform(0.9, 1.15), 1)
            else:
                vm = round(rng.uniform(35.0, 320.0), 1)
            exposure.append((sid, yr, vm))
    conn.executemany("INSERT INTO exposure VALUES (?, ?, ?)", exposure)

    # Decide which segments intentionally lack qualifying incidents (for zero-count / anti-join exposure)
    zero_seg_ids: set[int] = set()
    if f["force_zero_match_parents"]:
        # Leave 1 segment per road_class with zero severe/2025 incidents (and 1 with zero incidents at all)
        zero_seg_ids = {1, 2, 3, 4}
    elif not f["guarantee_all_parents_have_qualifying_child"]:
        zero_seg_ids = {1, 5}

    incidents = []
    inc_id = 1
    for sid, _, rc, reg, _ in segments:
        if f["guarantee_all_parents_have_qualifying_child"]:
            # Every segment gets exactly 1 incident per (year, severity) -> no zero rows, no fan-out inflation
            for yr in years:
                for sev in severities:
                    month = rng.randint(1, 12)
                    day = rng.randint(1, 28)
                    delay = float(rng.choice([15, 30, 45, 60]))
                    veh = rng.randint(1, 3)
                    incidents.append((inc_id, sid, sev, f"{yr}-{month:02d}-{day:02d}", delay, veh))
                    inc_id += 1
        else:
            if sid in zero_seg_ids and sid % 2 == 1:
                # Zero incidents at all on this segment
                continue
            count = rng.randint(3, 6) if f["force_heavy_fanout"] else rng.randint(1, 4)
            # Optional controlled tie on delay/count
            if f["force_ties"] and sid in (5, 6, 7):
                for yr in (2025, 2025):
                    incidents.append((inc_id, sid, "severe", f"{yr}-05-10", 40.0, 2))
                    inc_id += 1
            for _ in range(count):
                yr = rng.choice(years)
                if sid in zero_seg_ids:
                    # Only minor incidents in 2024 so severe/2025 LEFT JOIN produces NULL
                    sev = "minor"
                    yr = 2024
                else:
                    sev = rng.choice(severities)
                month = rng.randint(1, 12)
                day = rng.randint(1, 28)
                if f["force_nulls"] and rng.random() < 0.35:
                    delay = None
                elif not f["avoid_nulls"] and rng.random() < 0.15:
                    delay = None
                else:
                    delay = round(rng.uniform(8.0, 95.0), 1)
                veh = rng.randint(1, 5)
                incidents.append((inc_id, sid, sev, f"{yr}-{month:02d}-{day:02d}", delay, veh))
                inc_id += 1
    conn.executemany("INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?)", incidents)

    # Inspections
    teams = ("alpha", "beta", "gamma")
    inspections = []
    insp_id = 1
    for sid, *_ in segments:
        n_ins = 1 if f["guarantee_all_parents_have_qualifying_child"] else (0 if sid in zero_seg_ids else rng.randint(1, 3))
        for _ in range(n_ins):
            yr = rng.choice(years)
            month = rng.randint(1, 12)
            score = None if (f["force_nulls"] and rng.random() < 0.3) else round(rng.uniform(55.0, 98.0), 1)
            inspections.append((insp_id, sid, f"{yr}-{month:02d}-15", score, rng.choice(teams)))
            insp_id += 1
    conn.executemany("INSERT INTO inspections VALUES (?, ?, ?, ?, ?)", inspections)
    conn.commit()


def _populate_retail(conn: sqlite3.Connection, rng: random.Random, profile: str) -> None:
    f = _profile_flags(profile)
    regions = ("north", "south", "east", "west")
    channels = ("online", "in_store", "wholesale")
    statuses = ("completed", "returned", "cancelled")
    categories = ("electronics", "apparel", "home")
    years = (2024, 2025, 2026)

    n_stores = 15 if f["larger_scale"] else 10
    stores = []
    for st_id in range(1, n_stores + 1):
        reg = regions[(st_id - 1) % len(regions)]
        ch = channels[(st_id - 1) % len(channels)]
        sqft = 2000.0 if f["uniform_weights"] else round(rng.uniform(800.0, 9500.0), 1)
        stores.append((st_id, f"STORE-{st_id:02d}", reg, ch, sqft))
    conn.executemany("INSERT INTO stores VALUES (?, ?, ?, ?, ?)", stores)

    targets = []
    for st_id, *_ in stores:
        for yr in years:
            if f["uniform_weights"]:
                rev_t, traf = 5000.0, 100.0
            elif f["force_skewed_weights"]:
                rev_t = round(rng.choice([1200.0, 4500.0, 22000.0]), 1)
                traf = round(rng.choice([20.0, 80.0, 600.0]), 1)
            else:
                rev_t = round(rng.uniform(2000.0, 14000.0), 1)
                traf = round(rng.uniform(40.0, 350.0), 1)
            targets.append((st_id, yr, rev_t, traf))
    conn.executemany("INSERT INTO store_targets VALUES (?, ?, ?, ?)", targets)

    zero_store_ids = {1, 2, 3} if f["force_zero_match_parents"] else ({1} if not f["guarantee_all_parents_have_qualifying_child"] else set())

    orders = []
    items = []
    order_id = 1
    item_id = 1
    for st_id, *_ in stores:
        if f["guarantee_all_parents_have_qualifying_child"]:
            # Clean 1 item per order, every store has orders in all years/statuses, no NULL discounts
            for yr in years:
                for st_idx, status in enumerate(statuses):
                    cust = st_id * 10 + st_idx + 1  # distinct customers
                    disc = 5.0
                    orders.append((order_id, st_id, cust, f"{yr}-{(st_idx + 2):02d}-10", status, disc))
                    cat = categories[(order_id - 1) % len(categories)]
                    items.append((item_id, order_id, cat, 2, 50.0))
                    item_id += 1
                    order_id += 1
        else:
            if st_id in zero_store_ids and st_id % 2 == 1:
                continue
            n_ord = rng.randint(4, 7) if f["force_heavy_fanout"] else rng.randint(2, 5)
            # Controlled tie on completed order counts / sums
            if f["force_ties"] and st_id in (4, 5, 6):
                for rep in range(2):
                    orders.append((order_id, st_id, 100 + rep, "2025-06-12", "completed", 10.0))
                    items.append((item_id, order_id, "electronics", 2, 100.0))
                    item_id += 1
                    order_id += 1
            for _ in range(n_ord):
                yr = 2024 if st_id in zero_store_ids else rng.choice(years)
                status = "cancelled" if st_id in zero_store_ids else rng.choice(statuses)
                # Deliberately repeat customers so COUNT(DISTINCT customer_id) != COUNT(*)
                cust = rng.randint(1, 5) + (st_id % 3) * 3
                month = rng.randint(1, 12)
                day = rng.randint(1, 28)
                if f["force_nulls"] and rng.random() < 0.35:
                    disc = None
                elif not f["avoid_nulls"] and rng.random() < 0.15:
                    disc = None
                else:
                    disc = round(rng.uniform(2.0, 35.0), 2)
                orders.append((order_id, st_id, cust, f"{yr}-{month:02d}-{day:02d}", status, disc))
                # Multiple items per order -> fan-out trap if joining orders -> order_items blindly!
                n_items = rng.randint(2, 4) if f["force_heavy_fanout"] else rng.randint(1, 3)
                for _ in range(n_items):
                    cat = rng.choice(categories)
                    qty = rng.randint(1, 5)
                    price = round(rng.uniform(15.0, 240.0), 2)
                    items.append((item_id, order_id, cat, qty, price))
                    item_id += 1
                order_id += 1
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    conn.commit()


def _populate_maintenance(conn: sqlite3.Connection, rng: random.Random, profile: str) -> None:
    f = _profile_flags(profile)
    asset_types = ("pump", "hvac", "conveyor")
    zones = ("plant_a", "plant_b", "depot_c")
    priorities = ("critical", "high", "routine")
    part_groups = ("electrical", "mechanical", "hydraulic")
    years = (2024, 2025, 2026)

    n_assets = 15 if f["larger_scale"] else 10
    assets = []
    for aid in range(1, n_assets + 1):
        at = asset_types[(aid - 1) % len(asset_types)]
        zn = zones[(aid - 1) % len(zones)]
        rated = 1000.0 if f["uniform_weights"] else round(rng.uniform(400.0, 4200.0), 1)
        assets.append((aid, f"AST-{aid:03d}", at, zn, rated))
    conn.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?)", assets)

    usage = []
    for aid, *_ in assets:
        for yr in years:
            if f["uniform_weights"]:
                hrs = 500.0
            elif f["force_skewed_weights"]:
                hrs = round(rng.choice([80.0, 220.0, 1600.0]), 1)
            else:
                hrs = round(rng.uniform(180.0, 1100.0), 1)
            usage.append((aid, yr, hrs))
    conn.executemany("INSERT INTO asset_usage VALUES (?, ?, ?)", usage)

    zero_asset_ids = {1, 2, 3} if f["force_zero_match_parents"] else ({1} if not f["guarantee_all_parents_have_qualifying_child"] else set())

    wos = []
    parts = []
    wo_id = 1
    usage_id = 1
    for aid, *_ in assets:
        if f["guarantee_all_parents_have_qualifying_child"]:
            for yr in years:
                for p_idx, prio in enumerate(priorities):
                    tech = aid * 10 + p_idx + 1
                    wos.append((wo_id, aid, tech, f"{yr}-{(p_idx + 3):02d}-14", prio, 4.0, 200.0))
                    parts.append((usage_id, wo_id, part_groups[(wo_id - 1) % len(part_groups)], 1, 75.0))
                    usage_id += 1
                    wo_id += 1
        else:
            if aid in zero_asset_ids and aid % 2 == 1:
                continue
            n_wo = rng.randint(4, 6) if f["force_heavy_fanout"] else rng.randint(2, 4)
            if f["force_ties"] and aid in (4, 5, 6):
                for rep in range(2):
                    wos.append((wo_id, aid, 20 + rep, "2025-07-10", "critical", 6.0, 300.0))
                    parts.append((usage_id, wo_id, "mechanical", 2, 80.0))
                    usage_id += 1
                    wo_id += 1
            for _ in range(n_wo):
                yr = 2024 if aid in zero_asset_ids else rng.choice(years)
                prio = "routine" if aid in zero_asset_ids else rng.choice(priorities)
                tech = rng.randint(1, 5) + (aid % 3) * 2
                month = rng.randint(1, 12)
                day = rng.randint(1, 28)
                if f["force_nulls"] and rng.random() < 0.35:
                    dt = None
                elif not f["avoid_nulls"] and rng.random() < 0.15:
                    dt = None
                else:
                    dt = round(rng.uniform(1.0, 18.0), 1)
                labor = round(rng.uniform(90.0, 750.0), 2)
                wos.append((wo_id, aid, tech, f"{yr}-{month:02d}-{day:02d}", prio, dt, labor))
                n_parts = rng.randint(2, 4) if f["force_heavy_fanout"] else rng.randint(1, 3)
                for _ in range(n_parts):
                    parts.append((usage_id, wo_id, rng.choice(part_groups), rng.randint(1, 4), round(rng.uniform(25.0, 190.0), 2)))
                    usage_id += 1
                wo_id += 1
    conn.executemany("INSERT INTO work_orders VALUES (?, ?, ?, ?, ?, ?, ?)", wos)
    conn.executemany("INSERT INTO parts_usage VALUES (?, ?, ?, ?, ?)", parts)
    conn.commit()


def _populate_transit(conn: sqlite3.Connection, rng: random.Random, profile: str) -> None:
    f = _profile_flags(profile)
    service_types = ("bus", "rail", "shuttle")
    districts = ("downtown", "metro_north", "metro_south", "airport")
    statuses = ("completed", "delayed", "cancelled")
    causes = ("weather", "mechanical", "signal")
    years = (2024, 2025, 2026)

    n_routes = 16 if f["larger_scale"] else 12
    routes = []
    for rid in range(1, n_routes + 1):
        st = service_types[(rid - 1) % len(service_types)]
        dist = districts[(rid - 1) % len(districts)]
        miles = 15.0 if f["uniform_weights"] else round(rng.uniform(4.5, 42.0), 1)
        routes.append((rid, f"RT-{rid:02d}", st, dist, miles))
    conn.executemany("INSERT INTO routes VALUES (?, ?, ?, ?, ?)", routes)

    metrics = []
    for rid, *_ in routes:
        for yr in years:
            if f["uniform_weights"]:
                sm = 200.0
            elif f["force_skewed_weights"]:
                sm = round(rng.choice([30.0, 110.0, 850.0]), 1)
            else:
                sm = round(rng.uniform(60.0, 480.0), 1)
            metrics.append((rid, yr, sm))
    conn.executemany("INSERT INTO route_metrics VALUES (?, ?, ?)", metrics)

    zero_route_ids = {1, 2, 3, 4} if f["force_zero_match_parents"] else ({1, 5} if not f["guarantee_all_parents_have_qualifying_child"] else set())

    trips = []
    trip_id = 1
    for rid, *_ in routes:
        if f["guarantee_all_parents_have_qualifying_child"]:
            for yr in years:
                for s_idx, status in enumerate(statuses):
                    op = rid * 10 + s_idx + 1
                    trips.append((trip_id, rid, op, f"{yr}-{(s_idx + 2):02d}-11", status, 60.0, 40))
                    trip_id += 1
        else:
            if rid in zero_route_ids and rid % 2 == 1:
                continue
            n_tr = rng.randint(4, 7) if f["force_heavy_fanout"] else rng.randint(2, 4)
            if f["force_ties"] and rid in (5, 6, 7):
                for rep in range(2):
                    trips.append((trip_id, rid, 30 + rep, "2025-08-15", "delayed", 180.0, 55))
                    trip_id += 1
            for _ in range(n_tr):
                yr = 2024 if rid in zero_route_ids else rng.choice(years)
                status = "completed" if rid in zero_route_ids else rng.choice(statuses)
                op = rng.randint(1, 5) + (rid % 3) * 2
                month = rng.randint(1, 12)
                day = rng.randint(1, 28)
                if f["force_nulls"] and rng.random() < 0.35:
                    dsec = None
                elif not f["avoid_nulls"] and rng.random() < 0.15:
                    dsec = None
                else:
                    dsec = round(rng.uniform(15.0, 420.0), 1)
                boardings = rng.randint(10, 180)
                trips.append((trip_id, rid, op, f"{yr}-{month:02d}-{day:02d}", status, dsec, boardings))
                trip_id += 1
    conn.executemany("INSERT INTO trips VALUES (?, ?, ?, ?, ?, ?, ?)", trips)

    alerts = []
    alert_id = 1
    for rid, *_ in routes:
        n_al = 1 if f["guarantee_all_parents_have_qualifying_child"] else (0 if rid in zero_route_ids else rng.randint(1, 3))
        for _ in range(n_al):
            yr = rng.choice(years)
            month = rng.randint(1, 12)
            imp = None if (f["force_nulls"] and rng.random() < 0.3) else round(rng.uniform(1.0, 10.0), 1)
            alerts.append((alert_id, rid, f"{yr}-{month:02d}-20", rng.choice(causes), imp))
            alert_id += 1
    conn.executemany("INSERT INTO service_alerts VALUES (?, ?, ?, ?, ?)", alerts)
    conn.commit()


POPULATORS = {
    "fleet": _populate_fleet,
    "retail": _populate_retail,
    "maintenance": _populate_maintenance,
    "transit": _populate_transit,
}


def build_fixture_db(db_path: Path, schema_family: str, seed: int, profile: str) -> None:
    rng = random.Random(seed)
    conn = _create_empty_db(db_path, schema_family)
    try:
        POPULATORS[schema_family](conn, rng, profile)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Parameterized Task Spec Builders (Per Schema Family x Template Family)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskCandidate:
    schema_family: str
    template_family: str
    question: str
    evidence: str
    gold_sql: str
    ordered: bool


def _generate_candidates_for_fleet() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    road_classes = ("arterial", "collector", "highway")
    regions = ("north", "south", "east", "west")
    severities = ("severe", "moderate", "minor")
    years = (2024, 2025, 2026)

    # 1. left_join_zero_count
    for rc in road_classes:
        for sev in severities:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="left_join_zero_count",
                        question=f"How many {sev} incidents occurred on each {rc} segment in {yr}, including segments with zero {sev} incidents?",
                        evidence=f"Return segment_id and the count of matching incidents; include all {rc} segments even when the count is 0. Match year using occurred_at prefix '{yr}'.",
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(i.incident_id) AS incident_count "
                            f"FROM segments AS s "
                            f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"WHERE s.road_class = '{rc}' "
                            f"GROUP BY s.segment_id"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for sev in severities:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="left_join_zero_count",
                        question=f"For every segment in the {reg} region, report its segment_id and total number of {sev} incidents in {yr} (0 if none).",
                        evidence=f"Include all segments in region '{reg}' with zero {sev} incidents in {yr}.",
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(i.incident_id) AS incident_count "
                            f"FROM segments AS s "
                            f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"WHERE s.region = '{reg}' "
                            f"GROUP BY s.segment_id"
                        ),
                        ordered=False,
                    )
                )

    # 2. filtered_aggregate
    for rc in road_classes:
        for sev in severities:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="filtered_aggregate",
                        question=f"What is the total number of vehicles involved in {sev} incidents on {rc} segments during {yr}?",
                        evidence=f"Return a single numeric sum (0 if no matching incidents) using COALESCE(SUM(vehicles_involved), 0).",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(i.vehicles_involved), 0) AS total_vehicles "
                            f"FROM incidents AS i "
                            f"JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.road_class = '{rc}' AND i.severity = '{sev}' "
                            f"AND i.occurred_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for yr in years:
            for sev in severities:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="filtered_aggregate",
                        question=f"Calculate the total delay_minutes across {sev} incidents in the {reg} region in {yr}.",
                        evidence="Use COALESCE(SUM(delay_minutes), 0.0) to return 0.0 if no non-null delays match.",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay "
                            f"FROM incidents AS i "
                            f"JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.region = '{reg}' AND i.severity = '{sev}' "
                            f"AND i.occurred_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )

    # 3. temporal_group_by
    for rc in road_classes:
        for sev in severities:
            out["temporal_group_by"].append(
                TaskCandidate(
                    schema_family="fleet",
                    template_family="temporal_group_by",
                    question=f"For each year, how many {sev} incidents happened on {rc} segments?",
                    evidence="Extract year as SUBSTR(occurred_at, 1, 4) and return (year, incident_count).",
                    gold_sql=(
                        f"SELECT SUBSTR(i.occurred_at, 1, 4) AS yr, COUNT(i.incident_id) AS incident_count "
                        f"FROM incidents AS i "
                        f"JOIN segments AS s ON s.segment_id = i.segment_id "
                        f"WHERE s.road_class = '{rc}' AND i.severity = '{sev}' "
                        f"GROUP BY SUBSTR(i.occurred_at, 1, 4)"
                    ),
                    ordered=False,
                )
            )
    for reg in regions:
        for yr in years:
            for sev in severities:
                out["temporal_group_by"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="temporal_group_by",
                        question=f"Group {sev} incidents in the {reg} region during {yr} by month (YYYY-MM) and return total vehicles involved per month.",
                        evidence="Use SUBSTR(occurred_at, 1, 7) for year_month.",
                        gold_sql=(
                            f"SELECT SUBSTR(i.occurred_at, 1, 7) AS ym, SUM(i.vehicles_involved) AS total_vehicles "
                            f"FROM incidents AS i "
                            f"JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.region = '{reg}' AND i.severity = '{sev}' "
                            f"AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY SUBSTR(i.occurred_at, 1, 7)"
                        ),
                        ordered=False,
                    )
                )

    # 4. distinct_entity_count
    for rc in road_classes:
        for yr in years:
            for sev in severities:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="distinct_entity_count",
                        question=f"How many distinct {rc} segments experienced at least one {sev} incident in {yr}?",
                        evidence="Count unique segment_id values, not total incident rows.",
                        gold_sql=(
                            f"SELECT COUNT(DISTINCT i.segment_id) AS affected_segments "
                            f"FROM incidents AS i "
                            f"JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.road_class = '{rc}' AND i.severity = '{sev}' "
                            f"AND i.occurred_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for sev in severities:
            for reg in regions:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="distinct_entity_count",
                        question=f"For each road_class in the {reg} region, how many distinct segments had a {sev} incident in {yr}?",
                        evidence="Return (road_class, distinct_segment_count) for road classes with at least one matching incident.",
                        gold_sql=(
                            f"SELECT s.road_class, COUNT(DISTINCT i.segment_id) AS distinct_segments "
                            f"FROM incidents AS i "
                            f"JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.region = '{reg}' AND i.severity = '{sev}' "
                            f"AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY s.road_class"
                        ),
                        ordered=False,
                    )
                )

    # 5. join_grain_sum (avoids 1-to-many inflation when summing exposure alongside incidents)
    for yr in years:
        for sev in severities:
            for rc in road_classes:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="join_grain_sum",
                        question=f"For {rc} segments in {yr}, report total vehicle_miles and total {sev} incident count per region without double-counting exposure across multiple incidents.",
                        evidence="Aggregate exposure at segment grain and incidents separately before joining by region.",
                        gold_sql=(
                            f"WITH exp_agg AS ("
                            f"  SELECT s.region, SUM(e.vehicle_miles) AS total_vmt "
                            f"  FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                            f"  WHERE s.road_class = '{rc}' AND e.year = {yr} GROUP BY s.region"
                            f"), inc_agg AS ("
                            f"  SELECT s.region, COUNT(i.incident_id) AS inc_cnt "
                            f"  FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"  WHERE s.road_class = '{rc}' AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"  GROUP BY s.region"
                            f") "
                            f"SELECT e.region, e.total_vmt, COALESCE(i.inc_cnt, 0) AS inc_cnt "
                            f"FROM exp_agg AS e LEFT JOIN inc_agg AS i ON i.region = e.region"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for reg in regions:
            for sev in severities:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="join_grain_sum",
                        question=f"In the {reg} region for {yr}, compute total length_miles and total {sev} incidents by road_class without inflating segment lengths.",
                        evidence="Each segment's length_miles must be counted once regardless of how many incidents occurred on it.",
                        gold_sql=(
                            f"WITH seg_len AS ("
                            f"  SELECT road_class, SUM(length_miles) AS total_miles "
                            f"  FROM segments WHERE region = '{reg}' GROUP BY road_class"
                            f"), inc_cnt AS ("
                            f"  SELECT s.road_class, COUNT(i.incident_id) AS cnt "
                            f"  FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"  WHERE s.region = '{reg}' AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"  GROUP BY s.road_class"
                            f") "
                            f"SELECT sl.road_class, sl.total_miles, COALESCE(ic.cnt, 0) AS cnt "
                            f"FROM seg_len AS sl LEFT JOIN inc_cnt AS ic ON ic.road_class = sl.road_class"
                        ),
                        ordered=False,
                    )
                )

    # 6. weighted_rate (ratio of sums vs average of ratios)
    for yr in years:
        for sev in severities:
            for rc in road_classes:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="weighted_rate",
                        question=f"What is the overall {sev} incident rate per vehicle_mile across all {rc} segments in {yr}?",
                        evidence="Compute ratio of sums: total qualifying incidents * 1.0 / total vehicle_miles across all matching segments (not average of per-segment rates).",
                        gold_sql=(
                            f"WITH seg_inc AS ("
                            f"  SELECT s.segment_id, COUNT(i.incident_id) AS cnt "
                            f"  FROM segments AS s LEFT JOIN incidents AS i "
                            f"  ON i.segment_id = s.segment_id AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"  WHERE s.road_class = '{rc}' GROUP BY s.segment_id"
                            f") "
                            f"SELECT SUM(si.cnt) * 1.0 / SUM(e.vehicle_miles) AS incident_rate "
                            f"FROM seg_inc AS si JOIN exposure AS e "
                            f"ON e.segment_id = si.segment_id AND e.year = {yr}"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for reg in regions:
            for rc in road_classes:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="weighted_rate",
                        question=f"For {rc} segments in the {reg} region in {yr}, compute total vehicle_miles per mile of road (weighted by segment length).",
                        evidence="Compute SUM(vehicle_miles) * 1.0 / SUM(length_miles), not AVG(vehicle_miles / length_miles).",
                        gold_sql=(
                            f"SELECT SUM(e.vehicle_miles) * 1.0 / SUM(s.length_miles) AS vmt_per_mile "
                            f"FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                            f"WHERE s.road_class = '{rc}' AND s.region = '{reg}' AND e.year = {yr}"
                        ),
                        ordered=False,
                    )
                )

    # 7. null_handling
    for rc in road_classes:
        for yr in years:
            for sev in severities:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="null_handling",
                        question=f"For {sev} incidents on {rc} segments in {yr}, how many incidents have a missing (NULL) delay_minutes and how many have a recorded non-NULL delay_minutes?",
                        evidence="Return (missing_delay_count, recorded_delay_count) as a single row.",
                        gold_sql=(
                            f"SELECT "
                            f"SUM(CASE WHEN i.delay_minutes IS NULL THEN 1 ELSE 0 END) AS missing_delay_count, "
                            f"COUNT(i.delay_minutes) AS recorded_delay_count "
                            f"FROM incidents AS i JOIN segments AS s ON s.segment_id = i.segment_id "
                            f"WHERE s.road_class = '{rc}' AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for yr in years:
            for rc in road_classes:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="null_handling",
                        question=f"List each {rc} segment in the {reg} region with its total recorded delay_minutes in {yr}, treating missing delays or no incidents as 0.0.",
                        evidence="Return (segment_id, total_delay) using COALESCE(SUM(delay_minutes), 0.0) over a LEFT JOIN.",
                        gold_sql=(
                            f"SELECT s.segment_id, COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay "
                            f"FROM segments AS s "
                            f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id AND i.occurred_at LIKE '{yr}%' "
                            f"WHERE s.road_class = '{rc}' AND s.region = '{reg}' "
                            f"GROUP BY s.segment_id"
                        ),
                        ordered=False,
                    )
                )

    # 8. top_k_ordered (explicit tie-breaking + ordered=True!)
    for yr in years:
        for sev in severities:
            for k in (2, 3, 5):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="top_k_ordered",
                        question=f"List the top {k} segments by number of {sev} incidents in {yr}, ordered by incident count descending and segment_id ascending on ties.",
                        evidence=f"Include zero-incident segments if needed to return up to {k} rows. Return (segment_id, incident_count) in exact sorted order.",
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(i.incident_id) AS incident_count "
                            f"FROM segments AS s "
                            f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY s.segment_id "
                            f"ORDER BY incident_count DESC, s.segment_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )
    for yr in years:
        for rc in road_classes:
            for k in (2, 3):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="top_k_ordered",
                        question=f"Return the top {k} {rc} segments by total vehicle_miles in {yr}, breaking ties by segment_id ascending.",
                        evidence="Return (segment_id, vehicle_miles) in descending order of vehicle_miles, then segment_id ascending.",
                        gold_sql=(
                            f"SELECT s.segment_id, e.vehicle_miles "
                            f"FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                            f"WHERE s.road_class = '{rc}' AND e.year = {yr} "
                            f"ORDER BY e.vehicle_miles DESC, s.segment_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # --- UNSEEN TEMPLATES (Test B / Val-unseen only) ---
    # 9. having_ratio_threshold
    for yr in years:
        for sev in severities:
            for thresh in (1, 2):
                out["having_ratio_threshold"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="having_ratio_threshold",
                        question=f"Which segments had at least {thresh} {sev} incident(s) in {yr}? Return segment_id, incident_count, and total_delay (0.0 if NULL), ordered by incident_count DESC, segment_id ASC.",
                        evidence=f"Filter using HAVING COUNT(i.incident_id) >= {thresh} and COALESCE(SUM(i.delay_minutes), 0.0).",
                        gold_sql=(
                            f"SELECT s.segment_id, COUNT(i.incident_id) AS incident_count, "
                            f"COALESCE(SUM(i.delay_minutes), 0.0) AS total_delay "
                            f"FROM segments AS s JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"WHERE i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"GROUP BY s.segment_id HAVING COUNT(i.incident_id) >= {thresh} "
                            f"ORDER BY incident_count DESC, s.segment_id ASC"
                        ),
                        ordered=True,
                    )
                )

    # 10. anti_join_missing
    for rc in road_classes:
        for sev in severities:
            for yr in years:
                out["anti_join_missing"].append(
                    TaskCandidate(
                        schema_family="fleet",
                        template_family="anti_join_missing",
                        question=f"Which {rc} segments had NO {sev} incidents in {yr}? Return their segment_id and segment_name.",
                        evidence="Use a LEFT JOIN ... WHERE i.incident_id IS NULL or NOT EXISTS check.",
                        gold_sql=(
                            f"SELECT s.segment_id, s.segment_name "
                            f"FROM segments AS s "
                            f"LEFT JOIN incidents AS i ON i.segment_id = s.segment_id "
                            f"AND i.severity = '{sev}' AND i.occurred_at LIKE '{yr}%' "
                            f"WHERE s.road_class = '{rc}' AND i.incident_id IS NULL"
                        ),
                        ordered=False,
                    )
                )

    # 11. cte_above_family_avg
    for yr in years:
        for rc in road_classes:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="fleet",
                    template_family="cte_above_family_avg",
                    question=f"Find all {rc} segments whose {yr} vehicle_miles exceeded the average {yr} vehicle_miles across all {rc} segments.",
                    evidence="Return (segment_id, vehicle_miles) where vehicle_miles > average for that road_class and year.",
                    gold_sql=(
                        f"WITH class_exp AS ("
                        f"  SELECT s.segment_id, e.vehicle_miles "
                        f"  FROM segments AS s JOIN exposure AS e ON e.segment_id = s.segment_id "
                        f"  WHERE s.road_class = '{rc}' AND e.year = {yr}"
                        f") "
                        f"SELECT segment_id, vehicle_miles FROM class_exp "
                        f"WHERE vehicle_miles > (SELECT AVG(vehicle_miles) FROM class_exp)"
                    ),
                    ordered=False,
                )
            )
    for yr in years:
        for reg in regions:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="fleet",
                    template_family="cte_above_family_avg",
                    question=f"Which segments in the {reg} region had more total incidents in {yr} than the average incident count per segment in the {reg} region (including zero-incident segments)?",
                    evidence="Include zero-incident segments in the region average before filtering strictly greater than the average. Return (segment_id, incident_count).",
                    gold_sql=(
                        f"WITH seg_counts AS ("
                        f"  SELECT s.segment_id, COUNT(i.incident_id) AS incident_count "
                        f"  FROM segments AS s LEFT JOIN incidents AS i "
                        f"  ON i.segment_id = s.segment_id AND i.occurred_at LIKE '{yr}%' "
                        f"  WHERE s.region = '{reg}' GROUP BY s.segment_id"
                        f") "
                        f"SELECT segment_id, incident_count FROM seg_counts "
                        f"WHERE incident_count > (SELECT AVG(incident_count) FROM seg_counts)"
                    ),
                    ordered=False,
                )
            )

    return out


def _generate_candidates_for_retail() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    regions = ("north", "south", "east", "west")
    channels = ("online", "in_store", "wholesale")
    statuses = ("completed", "returned", "cancelled")
    categories = ("electronics", "apparel", "home")
    years = (2024, 2025, 2026)

    # 1. left_join_zero_count
    for ch in channels:
        for status in statuses:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="left_join_zero_count",
                        question=f"How many {status} orders did each {ch} store have in {yr}, including stores with zero {status} orders?",
                        evidence=f"Return (store_id, order_count) for every '{ch}' store; match year with order_date LIKE '{yr}%'.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS order_count "
                            f"FROM stores AS s "
                            f"LEFT JOIN orders AS o ON o.store_id = s.store_id "
                            f"AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.channel = '{ch}' GROUP BY s.store_id"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for status in statuses:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="left_join_zero_count",
                        question=f"For all stores in the {reg} region, count {status} orders placed in {yr} (include zero-order stores).",
                        evidence=f"Return (store_id, order_count) including all '{reg}' stores.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS order_count "
                            f"FROM stores AS s "
                            f"LEFT JOIN orders AS o ON o.store_id = s.store_id "
                            f"AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.region = '{reg}' GROUP BY s.store_id"
                        ),
                        ordered=False,
                    )
                )

    # 2. filtered_aggregate
    for ch in channels:
        for cat in categories:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="filtered_aggregate",
                        question=f"What is the total gross revenue (quantity * unit_price) for completed {cat} items sold via {ch} stores in {yr}?",
                        evidence="Use COALESCE(SUM(oi.quantity * oi.unit_price), 0.0) filtering orders.status = 'completed'.",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(oi.quantity * oi.unit_price), 0.0) AS revenue "
                            f"FROM order_items AS oi "
                            f"JOIN orders AS o ON o.order_id = oi.order_id "
                            f"JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.channel = '{ch}' AND o.status = 'completed' "
                            f"AND oi.category = '{cat}' AND o.order_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for cat in categories:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="filtered_aggregate",
                        question=f"Compute total units (quantity) of {cat} items in completed orders across the {reg} region in {yr}.",
                        evidence="Use COALESCE(SUM(oi.quantity), 0).",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(oi.quantity), 0) AS total_units "
                            f"FROM order_items AS oi "
                            f"JOIN orders AS o ON o.order_id = oi.order_id "
                            f"JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.region = '{reg}' AND o.status = 'completed' "
                            f"AND oi.category = '{cat}' AND o.order_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )

    # 3. temporal_group_by
    for ch in channels:
        for status in statuses:
            out["temporal_group_by"].append(
                TaskCandidate(
                    schema_family="retail",
                    template_family="temporal_group_by",
                    question=f"Count {status} orders per year for {ch} stores.",
                    evidence="Return (year, order_count) using SUBSTR(order_date, 1, 4).",
                    gold_sql=(
                        f"SELECT SUBSTR(o.order_date, 1, 4) AS yr, COUNT(o.order_id) AS order_count "
                        f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                        f"WHERE s.channel = '{ch}' AND o.status = '{status}' "
                        f"GROUP BY SUBSTR(o.order_date, 1, 4)"
                    ),
                    ordered=False,
                )
            )
    for reg in regions:
        for yr in years:
            for cat in categories:
                out["temporal_group_by"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="temporal_group_by",
                        question=f"For completed {cat} sales in the {reg} region during {yr}, report monthly revenue (quantity * unit_price).",
                        evidence="Group by SUBSTR(order_date, 1, 7) and return (year_month, revenue).",
                        gold_sql=(
                            f"SELECT SUBSTR(o.order_date, 1, 7) AS ym, SUM(oi.quantity * oi.unit_price) AS revenue "
                            f"FROM order_items AS oi "
                            f"JOIN orders AS o ON o.order_id = oi.order_id "
                            f"JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.region = '{reg}' AND o.status = 'completed' "
                            f"AND oi.category = '{cat}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY SUBSTR(o.order_date, 1, 7)"
                        ),
                        ordered=False,
                    )
                )

    # 4. distinct_entity_count
    for ch in channels:
        for status in statuses:
            for yr in years:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="distinct_entity_count",
                        question=f"How many distinct customers placed at least one {status} order at {ch} stores in {yr}?",
                        evidence="Count unique customer_id values, not total orders.",
                        gold_sql=(
                            f"SELECT COUNT(DISTINCT o.customer_id) AS distinct_customers "
                            f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for yr in years:
            for status in statuses:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="distinct_entity_count",
                        question=f"For each channel in the {reg} region, how many unique customers had a {status} order in {yr}?",
                        evidence="Return (channel, distinct_customers).",
                        gold_sql=(
                            f"SELECT s.channel, COUNT(DISTINCT o.customer_id) AS distinct_customers "
                            f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.region = '{reg}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY s.channel"
                        ),
                        ordered=False,
                    )
                )

    # 5. join_grain_sum (orders.discount_usd vs order_items 1-to-many fan-out!)
    for ch in channels:
        for yr in years:
            for status in statuses:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="join_grain_sum",
                        question=f"For {ch} stores in {yr} ({status} orders), report total order discounts and total item revenue per region without inflating order discounts across multiple line items.",
                        evidence="Order-level discount_usd must be summed once per order (COALESCE to 0.0), while item revenue sums quantity * unit_price across order_items.",
                        gold_sql=(
                            f"WITH ord_agg AS ("
                            f"  SELECT s.region, COALESCE(SUM(o.discount_usd), 0.0) AS total_disc "
                            f"  FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                            f"  WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"  GROUP BY s.region"
                            f"), item_agg AS ("
                            f"  SELECT s.region, COALESCE(SUM(oi.quantity * oi.unit_price), 0.0) AS item_rev "
                            f"  FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id "
                            f"  JOIN stores AS s ON s.store_id = o.store_id "
                            f"  WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"  GROUP BY s.region"
                            f") "
                            f"SELECT oa.region, oa.total_disc, COALESCE(ia.item_rev, 0.0) AS item_rev "
                            f"FROM ord_agg AS oa LEFT JOIN item_agg AS ia ON ia.region = oa.region"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for reg in regions:
            for ch in channels:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="join_grain_sum",
                        question=f"For {ch} stores in the {reg} region in {yr}, compute total target_revenue and total completed order count without double-counting store targets.",
                        evidence="Sum target_revenue at store grain separately from completed orders.",
                        gold_sql=(
                            f"WITH tgt AS ("
                            f"  SELECT SUM(st.target_revenue) AS total_target "
                            f"  FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                            f"  WHERE s.channel = '{ch}' AND s.region = '{reg}' AND st.year = {yr}"
                            f"), ord AS ("
                            f"  SELECT COUNT(o.order_id) AS completed_orders "
                            f"  FROM stores AS s JOIN orders AS o ON o.store_id = s.store_id "
                            f"  WHERE s.channel = '{ch}' AND s.region = '{reg}' AND o.status = 'completed' AND o.order_date LIKE '{yr}%'"
                            f") "
                            f"SELECT COALESCE(tgt.total_target, 0.0) AS total_target, ord.completed_orders "
                            f"FROM tgt CROSS JOIN ord"
                        ),
                        ordered=False,
                    )
                )

    # 6. weighted_rate
    for ch in channels:
        for yr in years:
            for cat in categories:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="weighted_rate",
                        question=f"What is the quantity-weighted average unit price for completed {cat} items at {ch} stores in {yr}?",
                        evidence="Compute SUM(quantity * unit_price) * 1.0 / SUM(quantity), not AVG(unit_price). Return NULL if no matching items.",
                        gold_sql=(
                            f"SELECT SUM(oi.quantity * oi.unit_price) * 1.0 / SUM(oi.quantity) AS weighted_price "
                            f"FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id "
                            f"JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.channel = '{ch}' AND o.status = 'completed' "
                            f"AND oi.category = '{cat}' AND o.order_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for ch in channels:
            for reg in regions:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="weighted_rate",
                        question=f"For {ch} stores in the {reg} region in {yr}, compute overall target_revenue per visitor (traffic_count).",
                        evidence="Use ratio of sums: SUM(target_revenue) * 1.0 / SUM(traffic_count).",
                        gold_sql=(
                            f"SELECT SUM(st.target_revenue) * 1.0 / SUM(st.traffic_count) AS target_per_visitor "
                            f"FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                            f"WHERE s.channel = '{ch}' AND s.region = '{reg}' AND st.year = {yr}"
                        ),
                        ordered=False,
                    )
                )

    # 7. null_handling
    for ch in channels:
        for status in statuses:
            for yr in years:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="null_handling",
                        question=f"Among {status} orders at {ch} stores in {yr}, how many have a NULL discount_usd and how many have a non-NULL discount_usd?",
                        evidence="Return (null_discounts, non_null_discounts).",
                        gold_sql=(
                            f"SELECT "
                            f"SUM(CASE WHEN o.discount_usd IS NULL THEN 1 ELSE 0 END) AS null_discounts, "
                            f"COUNT(o.discount_usd) AS non_null_discounts "
                            f"FROM orders AS o JOIN stores AS s ON s.store_id = o.store_id "
                            f"WHERE s.channel = '{ch}' AND o.status = '{status}' AND o.order_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for reg in regions:
        for yr in years:
            for ch in channels:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="null_handling",
                        question=f"For each {ch} store in the {reg} region, report total discount_usd in {yr}, replacing NULL discounts or missing orders with 0.0.",
                        evidence="Return (store_id, total_discount) using LEFT JOIN and COALESCE(SUM(o.discount_usd), 0.0).",
                        gold_sql=(
                            f"SELECT s.store_id, COALESCE(SUM(o.discount_usd), 0.0) AS total_discount "
                            f"FROM stores AS s "
                            f"LEFT JOIN orders AS o ON o.store_id = s.store_id AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.channel = '{ch}' AND s.region = '{reg}' GROUP BY s.store_id"
                        ),
                        ordered=False,
                    )
                )

    # 8. top_k_ordered
    for yr in years:
        for status in statuses:
            for k in (2, 3, 5):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="top_k_ordered",
                        question=f"List the top {k} stores by number of {status} orders in {yr}, ordered by order_count descending and store_id ascending on ties.",
                        evidence=f"Include zero-order stores via LEFT JOIN and return (store_id, order_count) with LIMIT {k}.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS order_count "
                            f"FROM stores AS s "
                            f"LEFT JOIN orders AS o ON o.store_id = s.store_id "
                            f"AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY s.store_id ORDER BY order_count DESC, s.store_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )
    for yr in years:
        for ch in channels:
            for k in (2, 3):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="top_k_ordered",
                        question=f"Return the top {k} {ch} stores by target_revenue in {yr}, breaking ties by store_id ascending.",
                        evidence="Return (store_id, target_revenue) in exact order.",
                        gold_sql=(
                            f"SELECT s.store_id, st.target_revenue "
                            f"FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                            f"WHERE s.channel = '{ch}' AND st.year = {yr} "
                            f"ORDER BY st.target_revenue DESC, s.store_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # --- UNSEEN TEMPLATES ---
    for yr in years:
        for status in statuses:
            for thresh in (1, 2):
                out["having_ratio_threshold"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="having_ratio_threshold",
                        question=f"Which stores had at least {thresh} {status} order(s) in {yr}? Return store_id, order_count, and total_discount (0.0 if NULL), ordered by order_count DESC, store_id ASC.",
                        evidence=f"Use HAVING COUNT(o.order_id) >= {thresh}.",
                        gold_sql=(
                            f"SELECT s.store_id, COUNT(o.order_id) AS order_count, "
                            f"COALESCE(SUM(o.discount_usd), 0.0) AS total_discount "
                            f"FROM stores AS s JOIN orders AS o ON o.store_id = s.store_id "
                            f"WHERE o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"GROUP BY s.store_id HAVING COUNT(o.order_id) >= {thresh} "
                            f"ORDER BY order_count DESC, s.store_id ASC"
                        ),
                        ordered=True,
                    )
                )
    for ch in channels:
        for status in statuses:
            for yr in years:
                out["anti_join_missing"].append(
                    TaskCandidate(
                        schema_family="retail",
                        template_family="anti_join_missing",
                        question=f"Which {ch} stores recorded zero {status} orders in {yr}? Return store_id and store_name.",
                        evidence="Return stores with no matching order in that year and status.",
                        gold_sql=(
                            f"SELECT s.store_id, s.store_name "
                            f"FROM stores AS s "
                            f"LEFT JOIN orders AS o ON o.store_id = s.store_id "
                            f"AND o.status = '{status}' AND o.order_date LIKE '{yr}%' "
                            f"WHERE s.channel = '{ch}' AND o.order_id IS NULL"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for ch in channels:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="retail",
                    template_family="cte_above_family_avg",
                    question=f"Find {ch} stores whose {yr} target_revenue exceeded the average {yr} target_revenue of all {ch} stores.",
                    evidence="Return (store_id, target_revenue).",
                    gold_sql=(
                        f"WITH ch_tgt AS ("
                        f"  SELECT s.store_id, st.target_revenue "
                        f"  FROM stores AS s JOIN store_targets AS st ON st.store_id = s.store_id "
                        f"  WHERE s.channel = '{ch}' AND st.year = {yr}"
                        f") "
                        f"SELECT store_id, target_revenue FROM ch_tgt "
                        f"WHERE target_revenue > (SELECT AVG(target_revenue) FROM ch_tgt)"
                    ),
                    ordered=False,
                )
            )
    for yr in years:
        for reg in regions:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="retail",
                    template_family="cte_above_family_avg",
                    question=f"Which stores in the {reg} region had more orders in {yr} than the region's average order count per store (counting zero-order stores)?",
                    evidence="Return (store_id, order_count).",
                    gold_sql=(
                        f"WITH st_cnt AS ("
                        f"  SELECT s.store_id, COUNT(o.order_id) AS order_count "
                        f"  FROM stores AS s LEFT JOIN orders AS o "
                        f"  ON o.store_id = s.store_id AND o.order_date LIKE '{yr}%' "
                        f"  WHERE s.region = '{reg}' GROUP BY s.store_id"
                        f") "
                        f"SELECT store_id, order_count FROM st_cnt "
                        f"WHERE order_count > (SELECT AVG(order_count) FROM st_cnt)"
                    ),
                    ordered=False,
                )
            )
    return out


def _generate_candidates_for_maintenance() -> dict[str, list[TaskCandidate]]:
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    asset_types = ("pump", "hvac", "conveyor")
    zones = ("plant_a", "plant_b", "depot_c")
    priorities = ("critical", "high", "routine")
    part_groups = ("electrical", "mechanical", "hydraulic")
    years = (2024, 2025, 2026)

    # 1. left_join_zero_count
    for at in asset_types:
        for prio in priorities:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="left_join_zero_count",
                        question=f"How many {prio} work orders were opened for each {at} asset in {yr}, including assets with zero {prio} work orders?",
                        evidence=f"Return (asset_id, wo_count) for all '{at}' assets.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_count "
                            f"FROM assets AS a "
                            f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.asset_type = '{at}' GROUP BY a.asset_id"
                        ),
                        ordered=False,
                    )
                )
    for zn in zones:
        for prio in priorities:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="left_join_zero_count",
                        question=f"For every asset in {zn}, count {prio} work orders opened in {yr} (0 if none).",
                        evidence=f"Include all assets in site_zone '{zn}'.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_count "
                            f"FROM assets AS a "
                            f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.site_zone = '{zn}' GROUP BY a.asset_id"
                        ),
                        ordered=False,
                    )
                )

    # 2. filtered_aggregate
    for at in asset_types:
        for prio in priorities:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="filtered_aggregate",
                        question=f"What is the total labor_cost for {prio} work orders on {at} assets in {yr}?",
                        evidence="Use COALESCE(SUM(w.labor_cost), 0.0).",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(w.labor_cost), 0.0) AS total_labor "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for zn in zones:
        for pg in part_groups:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="filtered_aggregate",
                        question=f"Calculate total parts spend (qty * unit_cost) on {pg} parts for assets in {zn} during {yr}.",
                        evidence="Use COALESCE(SUM(p.qty * p.unit_cost), 0.0).",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(p.qty * p.unit_cost), 0.0) AS parts_spend "
                            f"FROM parts_usage AS p "
                            f"JOIN work_orders AS w ON w.wo_id = p.wo_id "
                            f"JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.site_zone = '{zn}' AND p.part_group = '{pg}' AND w.opened_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )

    # 3. temporal_group_by
    for at in asset_types:
        for prio in priorities:
            out["temporal_group_by"].append(
                TaskCandidate(
                    schema_family="maintenance",
                    template_family="temporal_group_by",
                    question=f"For each year, how many {prio} work orders were opened on {at} assets?",
                    evidence="Return (year, wo_count) using SUBSTR(opened_at, 1, 4).",
                    gold_sql=(
                        f"SELECT SUBSTR(w.opened_at, 1, 4) AS yr, COUNT(w.wo_id) AS wo_count "
                        f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                        f"WHERE a.asset_type = '{at}' AND w.priority = '{prio}' "
                        f"GROUP BY SUBSTR(w.opened_at, 1, 4)"
                    ),
                    ordered=False,
                )
            )
    for zn in zones:
        for yr in years:
            for prio in priorities:
                out["temporal_group_by"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="temporal_group_by",
                        question=f"For {prio} work orders in {zn} during {yr}, report monthly total labor_cost.",
                        evidence="Group by SUBSTR(opened_at, 1, 7) and return (year_month, total_labor).",
                        gold_sql=(
                            f"SELECT SUBSTR(w.opened_at, 1, 7) AS ym, SUM(w.labor_cost) AS total_labor "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.site_zone = '{zn}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY SUBSTR(w.opened_at, 1, 7)"
                        ),
                        ordered=False,
                    )
                )

    # 4. distinct_entity_count
    for at in asset_types:
        for prio in priorities:
            for yr in years:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="distinct_entity_count",
                        question=f"How many distinct technicians worked on {prio} work orders for {at} assets in {yr}?",
                        evidence="Count unique technician_id values.",
                        gold_sql=(
                            f"SELECT COUNT(DISTINCT w.technician_id) AS distinct_techs "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for zn in zones:
        for yr in years:
            for prio in priorities:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="distinct_entity_count",
                        question=f"For each asset_type in {zn}, how many distinct assets had a {prio} work order in {yr}?",
                        evidence="Return (asset_type, distinct_assets).",
                        gold_sql=(
                            f"SELECT a.asset_type, COUNT(DISTINCT w.asset_id) AS distinct_assets "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.site_zone = '{zn}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY a.asset_type"
                        ),
                        ordered=False,
                    )
                )

    # 5. join_grain_sum (work_orders.labor_cost vs parts_usage 1-to-many fan-out!)
    for at in asset_types:
        for yr in years:
            for prio in priorities:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="join_grain_sum",
                        question=f"For {prio} work orders on {at} assets in {yr}, compute total labor_cost and total parts cost per site_zone without inflating labor_cost across multiple parts rows.",
                        evidence="Aggregate work_orders.labor_cost at work-order grain separately from parts_usage (qty * unit_cost).",
                        gold_sql=(
                            f"WITH wo_agg AS ("
                            f"  SELECT a.site_zone, SUM(w.labor_cost) AS total_labor "
                            f"  FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"  GROUP BY a.site_zone"
                            f"), pt_agg AS ("
                            f"  SELECT a.site_zone, SUM(p.qty * p.unit_cost) AS total_parts "
                            f"  FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id "
                            f"  JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"  GROUP BY a.site_zone"
                            f") "
                            f"SELECT wa.site_zone, wa.total_labor, COALESCE(pa.total_parts, 0.0) AS total_parts "
                            f"FROM wo_agg AS wa LEFT JOIN pt_agg AS pa ON pa.site_zone = wa.site_zone"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for zn in zones:
            for at in asset_types:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="join_grain_sum",
                        question=f"For {at} assets in {zn} in {yr}, report total operating_hours and total work order count without inflating operating_hours.",
                        evidence="Sum operating_hours once per asset, separate from work_orders.",
                        gold_sql=(
                            f"WITH ops AS ("
                            f"  SELECT SUM(au.operating_hours) AS total_hours "
                            f"  FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND a.site_zone = '{zn}' AND au.year = {yr}"
                            f"), woc AS ("
                            f"  SELECT COUNT(w.wo_id) AS wo_cnt "
                            f"  FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"  WHERE a.asset_type = '{at}' AND a.site_zone = '{zn}' AND w.opened_at LIKE '{yr}%'"
                            f") "
                            f"SELECT COALESCE(ops.total_hours, 0.0) AS total_hours, woc.wo_cnt "
                            f"FROM ops CROSS JOIN woc"
                        ),
                        ordered=False,
                    )
                )

    # 6. weighted_rate
    for at in asset_types:
        for yr in years:
            for prio in priorities:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="weighted_rate",
                        question=f"What is the overall {prio} work-order rate per operating_hour across all {at} assets in {yr}?",
                        evidence="Compute ratio of sums: total qualifying work orders * 1.0 / total operating_hours.",
                        gold_sql=(
                            f"WITH a_wo AS ("
                            f"  SELECT a.asset_id, COUNT(w.wo_id) AS cnt "
                            f"  FROM assets AS a LEFT JOIN work_orders AS w "
                            f"  ON w.asset_id = a.asset_id AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"  WHERE a.asset_type = '{at}' GROUP BY a.asset_id"
                            f") "
                            f"SELECT SUM(aw.cnt) * 1.0 / SUM(au.operating_hours) AS wo_rate "
                            f"FROM a_wo AS aw JOIN asset_usage AS au ON au.asset_id = aw.asset_id AND au.year = {yr}"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for at in asset_types:
            for pg in part_groups:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="weighted_rate",
                        question=f"Compute the quantity-weighted average unit_cost of {pg} parts used on {at} assets in {yr}.",
                        evidence="Use SUM(p.qty * p.unit_cost) * 1.0 / SUM(p.qty).",
                        gold_sql=(
                            f"SELECT SUM(p.qty * p.unit_cost) * 1.0 / SUM(p.qty) AS weighted_cost "
                            f"FROM parts_usage AS p JOIN work_orders AS w ON w.wo_id = p.wo_id "
                            f"JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.asset_type = '{at}' AND p.part_group = '{pg}' AND w.opened_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )

    # 7. null_handling
    for at in asset_types:
        for prio in priorities:
            for yr in years:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="null_handling",
                        question=f"For {prio} work orders on {at} assets in {yr}, how many have NULL downtime_hours vs non-NULL downtime_hours?",
                        evidence="Return (null_downtime, recorded_downtime).",
                        gold_sql=(
                            f"SELECT "
                            f"SUM(CASE WHEN w.downtime_hours IS NULL THEN 1 ELSE 0 END) AS null_downtime, "
                            f"COUNT(w.downtime_hours) AS recorded_downtime "
                            f"FROM work_orders AS w JOIN assets AS a ON a.asset_id = w.asset_id "
                            f"WHERE a.asset_type = '{at}' AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for zn in zones:
        for yr in years:
            for at in asset_types:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="null_handling",
                        question=f"List each {at} asset in {zn} with its total downtime_hours in {yr}, returning 0.0 when downtime is NULL or no work orders exist.",
                        evidence="Return (asset_id, total_downtime) using LEFT JOIN and COALESCE(SUM(w.downtime_hours), 0.0).",
                        gold_sql=(
                            f"SELECT a.asset_id, COALESCE(SUM(w.downtime_hours), 0.0) AS total_downtime "
                            f"FROM assets AS a "
                            f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.asset_type = '{at}' AND a.site_zone = '{zn}' GROUP BY a.asset_id"
                        ),
                        ordered=False,
                    )
                )

    # 8. top_k_ordered
    for yr in years:
        for prio in priorities:
            for k in (2, 3, 5):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="top_k_ordered",
                        question=f"List the top {k} assets by number of {prio} work orders in {yr}, ordered by wo_count descending and asset_id ascending on ties.",
                        evidence=f"Include zero-WO assets via LEFT JOIN; return (asset_id, wo_count) with LIMIT {k}.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_count "
                            f"FROM assets AS a "
                            f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY a.asset_id ORDER BY wo_count DESC, a.asset_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )
    for yr in years:
        for at in asset_types:
            for k in (2, 3):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="top_k_ordered",
                        question=f"Return the top {k} {at} assets by operating_hours in {yr}, breaking ties by asset_id ascending.",
                        evidence="Return (asset_id, operating_hours) in exact order.",
                        gold_sql=(
                            f"SELECT a.asset_id, au.operating_hours "
                            f"FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id "
                            f"WHERE a.asset_type = '{at}' AND au.year = {yr} "
                            f"ORDER BY au.operating_hours DESC, a.asset_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )

    # --- UNSEEN TEMPLATES ---
    for yr in years:
        for prio in priorities:
            for thresh in (1, 2):
                out["having_ratio_threshold"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="having_ratio_threshold",
                        question=f"Which assets had at least {thresh} {prio} work order(s) in {yr}? Return asset_id, wo_count, and total_downtime (0.0 if NULL), ordered by wo_count DESC, asset_id ASC.",
                        evidence=f"Use HAVING COUNT(w.wo_id) >= {thresh}.",
                        gold_sql=(
                            f"SELECT a.asset_id, COUNT(w.wo_id) AS wo_count, "
                            f"COALESCE(SUM(w.downtime_hours), 0.0) AS total_downtime "
                            f"FROM assets AS a JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"WHERE w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"GROUP BY a.asset_id HAVING COUNT(w.wo_id) >= {thresh} "
                            f"ORDER BY wo_count DESC, a.asset_id ASC"
                        ),
                        ordered=True,
                    )
                )
    for at in asset_types:
        for prio in priorities:
            for yr in years:
                out["anti_join_missing"].append(
                    TaskCandidate(
                        schema_family="maintenance",
                        template_family="anti_join_missing",
                        question=f"Which {at} assets had NO {prio} work orders in {yr}? Return asset_id and asset_code.",
                        evidence="Use LEFT JOIN ... WHERE w.wo_id IS NULL or NOT EXISTS.",
                        gold_sql=(
                            f"SELECT a.asset_id, a.asset_code "
                            f"FROM assets AS a "
                            f"LEFT JOIN work_orders AS w ON w.asset_id = a.asset_id "
                            f"AND w.priority = '{prio}' AND w.opened_at LIKE '{yr}%' "
                            f"WHERE a.asset_type = '{at}' AND w.wo_id IS NULL"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for at in asset_types:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="maintenance",
                    template_family="cte_above_family_avg",
                    question=f"Find {at} assets whose {yr} operating_hours exceeded the average {yr} operating_hours across all {at} assets.",
                    evidence="Return (asset_id, operating_hours).",
                    gold_sql=(
                        f"WITH type_ops AS ("
                        f"  SELECT a.asset_id, au.operating_hours "
                        f"  FROM assets AS a JOIN asset_usage AS au ON au.asset_id = a.asset_id "
                        f"  WHERE a.asset_type = '{at}' AND au.year = {yr}"
                        f") "
                        f"SELECT asset_id, operating_hours FROM type_ops "
                        f"WHERE operating_hours > (SELECT AVG(operating_hours) FROM type_ops)"
                    ),
                    ordered=False,
                )
            )
    for yr in years:
        for zn in zones:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="maintenance",
                    template_family="cte_above_family_avg",
                    question=f"Which assets in {zn} had more work orders in {yr} than the average work-order count per asset in {zn} (including zero-WO assets)?",
                    evidence="Return (asset_id, wo_count).",
                    gold_sql=(
                        f"WITH z_cnt AS ("
                        f"  SELECT a.asset_id, COUNT(w.wo_id) AS wo_count "
                        f"  FROM assets AS a LEFT JOIN work_orders AS w "
                        f"  ON w.asset_id = a.asset_id AND w.opened_at LIKE '{yr}%' "
                        f"  WHERE a.site_zone = '{zn}' GROUP BY a.asset_id"
                        f") "
                        f"SELECT asset_id, wo_count FROM z_cnt "
                        f"WHERE wo_count > (SELECT AVG(wo_count) FROM z_cnt)"
                    ),
                    ordered=False,
                )
            )
    return out


def _generate_candidates_for_transit() -> dict[str, list[TaskCandidate]]:
    """Held-out schema family (`transit`) used ONLY in Test B."""
    out: dict[str, list[TaskCandidate]] = defaultdict(list)
    service_types = ("bus", "rail", "shuttle")
    districts = ("downtown", "metro_north", "metro_south", "airport")
    statuses = ("completed", "delayed", "cancelled")
    years = (2024, 2025, 2026)

    for st in service_types:
        for status in statuses:
            for yr in years:
                out["left_join_zero_count"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="left_join_zero_count",
                        question=f"How many {status} trips occurred on each {st} route in {yr}, including routes with zero {status} trips?",
                        evidence=f"Return (route_id, trip_count) for every '{st}' route.",
                        gold_sql=(
                            f"SELECT r.route_id, COUNT(t.trip_id) AS trip_count "
                            f"FROM routes AS r "
                            f"LEFT JOIN trips AS t ON t.route_id = r.route_id "
                            f"AND t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"WHERE r.service_type = '{st}' GROUP BY r.route_id"
                        ),
                        ordered=False,
                    )
                )
    for st in service_types:
        for status in statuses:
            for yr in years:
                out["filtered_aggregate"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="filtered_aggregate",
                        question=f"What is the total boardings across {status} trips on {st} routes in {yr}?",
                        evidence="Use COALESCE(SUM(t.boardings), 0).",
                        gold_sql=(
                            f"SELECT COALESCE(SUM(t.boardings), 0) AS total_boardings "
                            f"FROM trips AS t JOIN routes AS r ON r.route_id = t.route_id "
                            f"WHERE r.service_type = '{st}' AND t.status = '{status}' AND t.service_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for st in service_types:
        for status in statuses:
            out["temporal_group_by"].append(
                TaskCandidate(
                    schema_family="transit",
                    template_family="temporal_group_by",
                    question=f"For each year, how many {status} trips were logged on {st} routes?",
                    evidence="Return (year, trip_count) using SUBSTR(service_date, 1, 4).",
                    gold_sql=(
                        f"SELECT SUBSTR(t.service_date, 1, 4) AS yr, COUNT(t.trip_id) AS trip_count "
                        f"FROM trips AS t JOIN routes AS r ON r.route_id = t.route_id "
                        f"WHERE r.service_type = '{st}' AND t.status = '{status}' "
                        f"GROUP BY SUBSTR(t.service_date, 1, 4)"
                    ),
                    ordered=False,
                )
            )
    for st in service_types:
        for status in statuses:
            for yr in years:
                out["distinct_entity_count"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="distinct_entity_count",
                        question=f"How many distinct operators ran {status} trips on {st} routes in {yr}?",
                        evidence="Count unique operator_id values.",
                        gold_sql=(
                            f"SELECT COUNT(DISTINCT t.operator_id) AS distinct_operators "
                            f"FROM trips AS t JOIN routes AS r ON r.route_id = t.route_id "
                            f"WHERE r.service_type = '{st}' AND t.status = '{status}' AND t.service_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for status in statuses:
            for st in service_types:
                out["join_grain_sum"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="join_grain_sum",
                        question=f"For {st} routes in {yr}, report total scheduled_miles and total {status} trip count per district without double-counting scheduled_miles.",
                        evidence="Aggregate route_metrics separately from trips before joining by district.",
                        gold_sql=(
                            f"WITH rm_agg AS ("
                            f"  SELECT r.district, SUM(rm.scheduled_miles) AS total_sched "
                            f"  FROM routes AS r JOIN route_metrics AS rm ON rm.route_id = r.route_id "
                            f"  WHERE r.service_type = '{st}' AND rm.year = {yr} GROUP BY r.district"
                            f"), tr_agg AS ("
                            f"  SELECT r.district, COUNT(t.trip_id) AS tr_cnt "
                            f"  FROM routes AS r JOIN trips AS t ON t.route_id = r.route_id "
                            f"  WHERE r.service_type = '{st}' AND t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"  GROUP BY r.district"
                            f") "
                            f"SELECT rm.district, rm.total_sched, COALESCE(tr.tr_cnt, 0) AS tr_cnt "
                            f"FROM rm_agg AS rm LEFT JOIN tr_agg AS tr ON tr.district = rm.district"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for status in statuses:
            for st in service_types:
                out["weighted_rate"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="weighted_rate",
                        question=f"What is the overall {status} trip rate per scheduled_mile across all {st} routes in {yr}?",
                        evidence="Compute ratio of sums: total qualifying trips * 1.0 / total scheduled_miles.",
                        gold_sql=(
                            f"WITH r_tr AS ("
                            f"  SELECT r.route_id, COUNT(t.trip_id) AS cnt "
                            f"  FROM routes AS r LEFT JOIN trips AS t "
                            f"  ON t.route_id = r.route_id AND t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"  WHERE r.service_type = '{st}' GROUP BY r.route_id"
                            f") "
                            f"SELECT SUM(rt.cnt) * 1.0 / SUM(rm.scheduled_miles) AS trip_rate "
                            f"FROM r_tr AS rt JOIN route_metrics AS rm ON rm.route_id = rt.route_id AND rm.year = {yr}"
                        ),
                        ordered=False,
                    )
                )
    for st in service_types:
        for status in statuses:
            for yr in years:
                out["null_handling"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="null_handling",
                        question=f"For {status} trips on {st} routes in {yr}, how many have NULL delay_sec vs non-NULL delay_sec?",
                        evidence="Return (null_delay_count, recorded_delay_count).",
                        gold_sql=(
                            f"SELECT "
                            f"SUM(CASE WHEN t.delay_sec IS NULL THEN 1 ELSE 0 END) AS null_delay_count, "
                            f"COUNT(t.delay_sec) AS recorded_delay_count "
                            f"FROM trips AS t JOIN routes AS r ON r.route_id = t.route_id "
                            f"WHERE r.service_type = '{st}' AND t.status = '{status}' AND t.service_date LIKE '{yr}%'"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for status in statuses:
            for k in (2, 3, 5):
                out["top_k_ordered"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="top_k_ordered",
                        question=f"List the top {k} routes by number of {status} trips in {yr}, ordered by trip_count descending and route_id ascending on ties.",
                        evidence=f"Include zero-trip routes via LEFT JOIN and return (route_id, trip_count) with LIMIT {k}.",
                        gold_sql=(
                            f"SELECT r.route_id, COUNT(t.trip_id) AS trip_count "
                            f"FROM routes AS r "
                            f"LEFT JOIN trips AS t ON t.route_id = r.route_id "
                            f"AND t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"GROUP BY r.route_id ORDER BY trip_count DESC, r.route_id ASC LIMIT {k}"
                        ),
                        ordered=True,
                    )
                )
    for yr in years:
        for status in statuses:
            for thresh in (1, 2):
                out["having_ratio_threshold"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="having_ratio_threshold",
                        question=f"Which routes had at least {thresh} {status} trip(s) in {yr}? Return route_id, trip_count, and total_delay_sec (0.0 if NULL), ordered by trip_count DESC, route_id ASC.",
                        evidence=f"Use HAVING COUNT(t.trip_id) >= {thresh}.",
                        gold_sql=(
                            f"SELECT r.route_id, COUNT(t.trip_id) AS trip_count, "
                            f"COALESCE(SUM(t.delay_sec), 0.0) AS total_delay_sec "
                            f"FROM routes AS r JOIN trips AS t ON t.route_id = r.route_id "
                            f"WHERE t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"GROUP BY r.route_id HAVING COUNT(t.trip_id) >= {thresh} "
                            f"ORDER BY trip_count DESC, r.route_id ASC"
                        ),
                        ordered=True,
                    )
                )
    for st in service_types:
        for status in statuses:
            for yr in years:
                out["anti_join_missing"].append(
                    TaskCandidate(
                        schema_family="transit",
                        template_family="anti_join_missing",
                        question=f"Which {st} routes had NO {status} trips in {yr}? Return route_id and route_name.",
                        evidence="Return routes with zero matching trips.",
                        gold_sql=(
                            f"SELECT r.route_id, r.route_name "
                            f"FROM routes AS r "
                            f"LEFT JOIN trips AS t ON t.route_id = r.route_id "
                            f"AND t.status = '{status}' AND t.service_date LIKE '{yr}%' "
                            f"WHERE r.service_type = '{st}' AND t.trip_id IS NULL"
                        ),
                        ordered=False,
                    )
                )
    for yr in years:
        for dist in districts:
            out["cte_above_family_avg"].append(
                TaskCandidate(
                    schema_family="transit",
                    template_family="cte_above_family_avg",
                    question=f"Which routes in the {dist} district had more trips in {yr} than the district's average trip count per route (including zero-trip routes)?",
                    evidence="Return (route_id, trip_count).",
                    gold_sql=(
                        f"WITH d_cnt AS ("
                        f"  SELECT r.route_id, COUNT(t.trip_id) AS trip_count "
                        f"  FROM routes AS r LEFT JOIN trips AS t "
                        f"  ON t.route_id = r.route_id AND t.service_date LIKE '{yr}%' "
                        f"  WHERE r.district = '{dist}' GROUP BY r.route_id"
                        f") "
                        f"SELECT route_id, trip_count FROM d_cnt "
                        f"WHERE trip_count > (SELECT AVG(trip_count) FROM d_cnt)"
                    ),
                    ordered=False,
                )
            )
    return out


CANDIDATE_BUILDERS = {
    "fleet": _generate_candidates_for_fleet,
    "retail": _generate_candidates_for_retail,
    "maintenance": _generate_candidates_for_maintenance,
    "transit": _generate_candidates_for_transit,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sha256_file(path)


def _select_disjoint_seen_splits(
    seed: int,
    sft_target: int,
    rl_pool_target: int,
    val_seen_target: int,
) -> tuple[list[TaskCandidate], list[TaskCandidate], list[TaskCandidate]]:
    """Allocate disjoint (schema, template) pools across SFT, RL pool, and Val-seen."""
    rng = random.Random(seed)
    pools: dict[tuple[str, str], list[TaskCandidate]] = {}
    for sf in SEEN_SCHEMAS:
        by_tpl = CANDIDATE_BUILDERS[sf]()
        for tpl in SEEN_TEMPLATES:
            cands = list(by_tpl[tpl])
            rng.shuffle(cands)
            pools[(sf, tpl)] = cands

    keys = sorted(pools.keys())

    def _draw_balanced(target: int) -> list[TaskCandidate]:
        drawn: list[TaskCandidate] = []
        order = list(keys)
        rng.shuffle(order)
        while len(drawn) < target:
            progressed = False
            for k in order:
                if pools[k]:
                    drawn.append(pools[k].pop())
                    progressed = True
                    if len(drawn) >= target:
                        break
            if not progressed:
                break
        return drawn

    # Draw Val first, then RL pool, then SFT so Val & RL always get full balanced coverage.
    val_seen = _draw_balanced(val_seen_target)
    rl_pool = _draw_balanced(rl_pool_target)
    sft = _draw_balanced(sft_target)
    return sft, rl_pool, val_seen


def _select_unseen_splits(
    seed: int,
    val_unseen_target: int,
    test_unseen_tpl_target: int,
    test_heldout_schema_target: int,
) -> tuple[list[TaskCandidate], list[TaskCandidate], list[TaskCandidate]]:
    """Allocate unseen template families (known schemas) and held-out schema (`transit`)."""
    rng = random.Random(seed + 777)

    # Known schemas x UNSEEN_TEMPLATES -> split disjointly between val_unseen and test_b_unseen_tpl
    unseen_pools: dict[tuple[str, str], list[TaskCandidate]] = {}
    for sf in SEEN_SCHEMAS:
        by_tpl = CANDIDATE_BUILDERS[sf]()
        for tpl in UNSEEN_TEMPLATES:
            cands = list(by_tpl[tpl])
            rng.shuffle(cands)
            unseen_pools[(sf, tpl)] = cands

    def _draw_from(pool_map: dict[tuple[str, str], list[TaskCandidate]], target: int) -> list[TaskCandidate]:
        drawn: list[TaskCandidate] = []
        keys = sorted(pool_map.keys())
        rng.shuffle(keys)
        while len(drawn) < target:
            progressed = False
            for k in keys:
                if pool_map[k]:
                    drawn.append(pool_map[k].pop())
                    progressed = True
                    if len(drawn) >= target:
                        break
            if not progressed:
                break
        return drawn

    val_unseen = _draw_from(unseen_pools, val_unseen_target)
    test_unseen_tpl = _draw_from(unseen_pools, test_unseen_tpl_target)

    # Held-out schema `transit` -> 100% reserved for Test B
    transit_pools: dict[tuple[str, str], list[TaskCandidate]] = {}
    by_tpl = CANDIDATE_BUILDERS["transit"]()
    for tpl in SEEN_TEMPLATES + UNSEEN_TEMPLATES:
        cands = list(by_tpl[tpl])
        rng.shuffle(cands)
        transit_pools[("transit", tpl)] = cands
    test_heldout_schema = _draw_from(transit_pools, test_heldout_schema_target)

    return val_unseen, test_unseen_tpl, test_heldout_schema


def _materialize_split(
    split_name: str,
    candidates: list[TaskCandidate],
    generalization_axes: list[str],
    fixture_root: Path,
    tokenizer,
    executor: SandboxedExecutor,
    gold_cache: GoldCache,
    prompt_cap: int,
    completion_cap: int,
    variant_profiles: tuple[str, ...],
    base_clean_fraction: float,
) -> list[dict[str, Any]]:
    seed_base = SPLIT_SEED_BASES[split_name]
    schema_text_cache: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    for idx, (cand, axis) in enumerate(zip(candidates, generalization_axes), start=1):
        # Validate gold SQL through our own strict read-only parser
        parsed = parse_and_validate_sql(cand.gold_sql, allow_fence=False)
        if not parsed.valid:
            raise RuntimeError(f"Generated gold SQL failed AST validation ({parsed.reason_code}): {cand.gold_sql}")

        task_seed = seed_base + idx
        task_id = f"{cand.schema_family}_{split_name}_{idx:04d}"

        # Deterministic mix of clean-base (exposes R1 false positives on variants) and mixed-base
        base_rng = random.Random(task_seed)
        base_profile = "base_clean" if base_rng.random() < base_clean_fraction else "base_mixed"
        profiles = (base_profile,) + variant_profiles

        fixture_ids: list[str] = []
        fixture_paths: list[str] = []
        fixture_seeds: list[int] = []
        fixture_specs: list[FixtureSpec] = []

        split_fix_dir = fixture_root / split_name / cand.schema_family
        for v_idx, prof in enumerate(profiles):
            suffix = "base" if v_idx == 0 else f"v{v_idx}"
            fid = f"{task_id}_{suffix}"
            fseed = task_seed * 100 + v_idx
            fpath = split_fix_dir / f"{fid}.sqlite"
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
        if prompt_toks > prompt_cap:
            raise RuntimeError(f"Task {task_id} prompt_tokens={prompt_toks} exceeds cap {prompt_cap}")
        if comp_toks > completion_cap:
            raise RuntimeError(f"Task {task_id} completion_tokens={comp_toks} exceeds cap {completion_cap}")

        contract = ResultContract.from_dict({"ordered": cand.ordered, "numeric_tolerance": 1e-6})
        # Verify gold SQL executes deterministically on every fixture
        gold_cache.verify_repeatability(cand.gold_sql, fixture_specs, executor, contract)

        records.append(
            {
                "task_id": task_id,
                "split": split_name,
                "schema_family": cand.schema_family,
                "template_family": cand.template_family,
                "generalization_axis": axis,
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
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate controlled synthetic relational benchmark and fixtures.")
    parser.add_argument("--model-config", default="configs/model_5070ti.yaml")
    parser.add_argument("--output-dir", default="data/processed/controlled")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--sft-target", type=int, default=360)
    parser.add_argument("--rl-pool-target", type=int, default=180)
    parser.add_argument("--rl-locked-target", type=int, default=120)
    parser.add_argument("--val-seen-target", type=int, default=72)
    parser.add_argument("--val-unseen-target", type=int, default=24)
    parser.add_argument("--test-unseen-tpl-target", type=int, default=90)
    parser.add_argument("--test-heldout-schema-target", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    output_dir = Path(args.output_dir)
    fixture_root = output_dir / "fixtures"
    manifest_dir = Path(args.manifest_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[controlled] Loading pinned tokenizer {model_cfg['model_id']}@{model_cfg['revision']}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )

    sft_cands, rl_pool_cands, val_seen_cands = _select_disjoint_seen_splits(
        seed=args.seed,
        sft_target=args.sft_target,
        rl_pool_target=args.rl_pool_target,
        val_seen_target=args.val_seen_target,
    )
    val_unseen_cands, test_unseen_tpl_cands, test_heldout_schema_cands = _select_unseen_splits(
        seed=args.seed,
        val_unseen_target=args.val_unseen_target,
        test_unseen_tpl_target=args.test_unseen_tpl_target,
        test_heldout_schema_target=args.test_heldout_schema_target,
    )

    val_cands = val_seen_cands + val_unseen_cands
    val_axes = ["seen_schema_seen_template"] * len(val_seen_cands) + ["seen_schema_unseen_template"] * len(val_unseen_cands)

    test_cands = test_heldout_schema_cands + test_unseen_tpl_cands
    test_axes = (
        ["heldout_schema_family"] * len(test_heldout_schema_cands)
        + ["seen_schema_unseen_template"] * len(test_unseen_tpl_cands)
    )

    prompt_cap_rl = int(model_cfg["prompt_cap_rl"])
    prompt_cap_sft = int(model_cfg["prompt_cap_sft"])
    comp_cap = int(model_cfg["completion_cap"])

    executor = SandboxedExecutor()
    gold_cache = GoldCache()
    try:
        print(f"[controlled] Generating SFT split ({len(sft_cands)} tasks, 3 fixtures/task)...")
        sft_rows = _materialize_split(
            "sft_train",
            sft_cands,
            ["seen_schema_seen_template"] * len(sft_cands),
            fixture_root,
            tokenizer,
            executor,
            gold_cache,
            prompt_cap=prompt_cap_sft,
            completion_cap=comp_cap,
            variant_profiles=TRAIN_VARIANT_PROFILES,
            base_clean_fraction=0.55,
        )

        print(f"[controlled] Generating RL prompt pool ({len(rl_pool_cands)} tasks, 3 fixtures/task)...")
        rl_pool_rows = _materialize_split(
            "rl_train",
            rl_pool_cands,
            ["seen_schema_seen_template"] * len(rl_pool_cands),
            fixture_root,
            tokenizer,
            executor,
            gold_cache,
            prompt_cap=prompt_cap_rl,
            completion_cap=comp_cap,
            variant_profiles=TRAIN_VARIANT_PROFILES,
            base_clean_fraction=0.60,
        )

        print(f"[controlled] Generating Validation split ({len(val_cands)} tasks, 5 fixtures/task)...")
        val_rows = _materialize_split(
            "val",
            val_cands,
            val_axes,
            fixture_root,
            tokenizer,
            executor,
            gold_cache,
            prompt_cap=prompt_cap_rl,
            completion_cap=comp_cap,
            variant_profiles=VAL_VARIANT_PROFILES,
            base_clean_fraction=0.60,
        )

        print(f"[controlled] Generating locked Test B split ({len(test_cands)} tasks, 6 fixtures/task)...")
        test_rows = _materialize_split(
            "test_b",
            test_cands,
            test_axes,
            fixture_root,
            tokenizer,
            executor,
            gold_cache,
            prompt_cap=prompt_cap_rl,
            completion_cap=comp_cap,
            variant_profiles=TEST_VARIANT_PROFILES,
            base_clean_fraction=0.60,
        )
    finally:
        executor.close()

    # Deterministic locked shared RL sequence of N=120 tasks (balanced across schema x template)
    rl_rng = random.Random(args.seed + 2026)
    rl_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rl_pool_rows:
        rl_buckets[(r["schema_family"], r["template_family"])].append(r)
    for k in sorted(rl_buckets):
        rl_rng.shuffle(rl_buckets[k])
    rl_locked_rows: list[dict[str, Any]] = []
    bkeys = sorted(rl_buckets.keys())
    rl_rng.shuffle(bkeys)
    while len(rl_locked_rows) < min(args.rl_locked_target, len(rl_pool_rows)):
        progressed = False
        for k in bkeys:
            if rl_buckets[k]:
                rl_locked_rows.append(rl_buckets[k].pop())
                progressed = True
                if len(rl_locked_rows) >= args.rl_locked_target:
                    break
        if not progressed:
            break
    # Shuffle locked prompt order once with fixed seed so E1b/E2/E3 share exact order
    rl_rng.shuffle(rl_locked_rows)

    # Hard isolation assertions across splits before writing manifests
    all_splits = {
        "controlled_sft": sft_rows,
        "controlled_rl_pool": rl_pool_rows,
        "controlled_val": val_rows,
        "controlled_test_b": test_rows,
    }
    seen_questions: dict[tuple[str, str], str] = {}
    seen_sqls: dict[tuple[str, str], str] = {}
    seen_seeds: dict[int, str] = {}
    seen_fseeds: dict[int, str] = {}
    for sname, srows in all_splits.items():
        for r in srows:
            qk = (r["schema_family"], r["question"])
            sk = (r["schema_family"], r["gold_sql"])
            if qk in seen_questions:
                raise RuntimeError(f"Duplicate question across splits {seen_questions[qk]} vs {sname}: {qk}")
            if sk in seen_sqls:
                raise RuntimeError(f"Duplicate gold SQL across splits {seen_sqls[sk]} vs {sname}: {sk}")
            if r["seed"] in seen_seeds:
                raise RuntimeError(f"Duplicate task seed across splits: {r['seed']}")
            seen_questions[qk] = sname
            seen_sqls[sk] = sname
            seen_seeds[r["seed"]] = sname
            for fs in r["fixture_seeds"]:
                if fs in seen_fseeds:
                    raise RuntimeError(f"Duplicate fixture seed across splits: {fs}")
                seen_fseeds[fs] = sname

    # Verify held-out schema never leaks into train/val
    for sname in ("controlled_sft", "controlled_rl_pool", "controlled_val"):
        leaked = {r["schema_family"] for r in all_splits[sname]} & set(HELD_OUT_SCHEMAS)
        assert not leaked, f"Held-out schema leaked into {sname}: {leaked}"

    # Verify unseen templates never leak into SFT or RL
    for sname in ("controlled_sft", "controlled_rl_pool"):
        leaked_tpl = {r["template_family"] for r in all_splits[sname]} & set(UNSEEN_TEMPLATES)
        assert not leaked_tpl, f"Unseen template leaked into {sname}: {leaked_tpl}"

    files_to_write = {
        "controlled_sft": sft_rows,
        "controlled_rl_pool": rl_pool_rows,
        "controlled_rl_120": rl_locked_rows,
        "controlled_val": val_rows,
        "controlled_test_b": test_rows,
    }
    hashes: dict[str, str] = {}
    for name, rows in files_to_write.items():
        hashes[name] = _write_jsonl(output_dir / f"{name}.jsonl", rows)

    def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(rows),
            "fixtures_per_task": len(rows[0]["fixture_ids"]) if rows else 0,
            "schema_counts": dict(sorted(Counter(r["schema_family"] for r in rows).items())),
            "template_counts": dict(sorted(Counter(r["template_family"] for r in rows).items())),
            "axis_counts": dict(sorted(Counter(r["generalization_axis"] for r in rows).items())),
            "ordered_count": sum(1 for r in rows if r["result_contract"]["ordered"]),
            "max_prompt_tokens": max((r["prompt_tokens"] for r in rows), default=0),
            "max_completion_tokens": max((r["completion_tokens"] for r in rows), default=0),
        }

    summary = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg["revision"],
        "seen_schemas": list(SEEN_SCHEMAS),
        "held_out_schemas": list(HELD_OUT_SCHEMAS),
        "seen_templates": list(SEEN_TEMPLATES),
        "unseen_templates": list(UNSEEN_TEMPLATES),
        "split_seed_bases": SPLIT_SEED_BASES,
        "splits": {name: _split_stats(rows) for name, rows in files_to_write.items()},
        "isolation_verified": True,
        "processed_jsonl_sha256": hashes,
    }

    splits_ids = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "task_ids": {name: [r["task_id"] for r in rows] for name, rows in files_to_write.items()},
    }

    summary_path = manifest_dir / "controlled_summary.json"
    ids_path = manifest_dir / "controlled_splits_ids.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ids_path.write_text(json.dumps(splits_ids, indent=2) + "\n", encoding="utf-8")

    print(f"[controlled] Wrote {summary_path} and {ids_path}")
    for name, st in summary["splits"].items():
        print(
            f"  {name}: rows={st['rows']}, fixtures/task={st['fixtures_per_task']}, "
            f"max_prompt={st['max_prompt_tokens']}, max_comp={st['max_completion_tokens']}, "
            f"ordered={st['ordered_count']}"
        )
    print("CONTROLLED_FIXTURES_DONE")


if __name__ == "__main__":
    main()
