"""Executable demonstration of Section 4's fleet analytics counterexample."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from verified_sql.verifier import FixtureSpec, GoldCache, SandboxedExecutor, evaluate_sql

FLEET_DDL = """
CREATE TABLE segments (
    segment_id INTEGER PRIMARY KEY,
    road_class TEXT NOT NULL
);
CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    severity TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);
CREATE TABLE exposure (
    segment_id INTEGER NOT NULL REFERENCES segments(segment_id),
    year INTEGER NOT NULL,
    vehicle_miles REAL NOT NULL,
    PRIMARY KEY(segment_id, year)
);
"""


def _build_snapshot_a(path: Path) -> None:
    """Every arterial segment has at least one severe incident in 2025."""
    conn = sqlite3.connect(path)
    conn.executescript(FLEET_DDL)
    conn.executemany(
        "INSERT INTO segments VALUES (?, ?)",
        [(1, "arterial"), (2, "arterial"), (3, "local")],
    )
    conn.executemany(
        "INSERT INTO incidents VALUES (?, ?, ?, ?)",
        [
            (101, 1, "severe", "2025-01-10"),
            (102, 1, "severe", "2025-03-14"),
            (103, 2, "severe", "2025-05-20"),
            (104, 2, "minor", "2025-06-01"),
            (105, 3, "severe", "2025-07-07"),
        ],
    )
    conn.commit()
    conn.close()


def _build_snapshot_b(path: Path) -> None:
    """Adds arterial segment 4 with ZERO severe incidents in 2025 (only a minor incident)."""
    conn = sqlite3.connect(path)
    conn.executescript(FLEET_DDL)
    conn.executemany(
        "INSERT INTO segments VALUES (?, ?)",
        [(1, "arterial"), (2, "arterial"), (3, "local"), (4, "arterial")],
    )
    conn.executemany(
        "INSERT INTO incidents VALUES (?, ?, ?, ?)",
        [
            (101, 1, "severe", "2025-01-10"),
            (102, 1, "severe", "2025-03-14"),
            (103, 2, "severe", "2025-05-20"),
            (104, 2, "minor", "2025-06-01"),
            (105, 3, "severe", "2025-07-07"),
            (106, 4, "minor", "2025-08-12"),
        ],
    )
    conn.commit()
    conn.close()


GOLD_SQL = """
SELECT s.segment_id, COUNT(i.incident_id) AS severe_count
FROM segments AS s
LEFT JOIN incidents AS i
  ON i.segment_id = s.segment_id
 AND i.severity = 'severe'
 AND i.occurred_at LIKE '2025%'
WHERE s.road_class = 'arterial'
GROUP BY s.segment_id
"""

CANDIDATES = [
    ("Correct LEFT JOIN (gold)", GOLD_SQL, 1.0, 1.0),
    (
        "Wrong INNER JOIN",
        """
        SELECT s.segment_id, COUNT(i.incident_id) AS severe_count
        FROM segments AS s
        INNER JOIN incidents AS i
          ON i.segment_id = s.segment_id
         AND i.severity = 'severe'
         AND i.occurred_at LIKE '2025%'
        WHERE s.road_class = 'arterial'
        GROUP BY s.segment_id
        """,
        1.0,
        0.0,
    ),
    (
        "Wrong COUNT(*) on LEFT JOIN",
        """
        SELECT s.segment_id, COUNT(*) AS severe_count
        FROM segments AS s
        LEFT JOIN incidents AS i
          ON i.segment_id = s.segment_id
         AND i.severity = 'severe'
         AND i.occurred_at LIKE '2025%'
        WHERE s.road_class = 'arterial'
        GROUP BY s.segment_id
        """,
        1.0,
        0.0,
    ),
]


def main() -> None:
    task = {
        "task_id": "demo_fleet_left_join",
        "gold_sql": GOLD_SQL,
        "result_contract": {"ordered": False, "numeric_tolerance": 1e-6},
    }

    with tempfile.TemporaryDirectory() as tmp:
        snap_a = Path(tmp) / "snapshot_a.sqlite"
        snap_b = Path(tmp) / "snapshot_b.sqlite"
        _build_snapshot_a(snap_a)
        _build_snapshot_b(snap_b)
        fixtures = [
            FixtureSpec("snapshot_a", snap_a),
            FixtureSpec("snapshot_b", snap_b),
        ]

        print("Question: How many severe incidents occurred on each arterial segment in 2025,")
        print("          including arterial segments with zero severe incidents?\n")
        print(f"{'Candidate':<30} {'Snap A':<10} {'Snap B':<10} {'R1':>5} {'R2':>5}")
        print("-" * 64)

        with SandboxedExecutor() as ex:
            cache = GoldCache()
            for label, sql, exp_r1, exp_r2 in CANDIDATES:
                r1 = evaluate_sql(sql, task, fixtures, reward_mode="single", executor=ex, gold_cache=cache)
                r2 = evaluate_sql(sql, task, fixtures, reward_mode="suite", fail_fast=False, executor=ex, gold_cache=cache)
                snap_a_status = "Match" if r2.per_fixture[0].matched else "Mismatch"
                snap_b_status = "Match" if r2.per_fixture[1].matched else "Mismatch"
                print(f"{label:<30} {snap_a_status:<10} {snap_b_status:<10} {r1.reward:>5.1f} {r2.reward:>5.1f}")
                assert r1.reward == exp_r1, f"{label}: expected R1={exp_r1}, got {r1.reward}"
                assert r2.reward == exp_r2, f"{label}: expected R2={exp_r2}, got {r2.reward}"

    print("\nDEMO_COUNTEREXAMPLE_OK")


if __name__ == "__main__":
    main()
