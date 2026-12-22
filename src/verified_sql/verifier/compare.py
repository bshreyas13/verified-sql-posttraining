"""Contract-aware SQL result comparison (ordered, multiset, NULL, numeric tolerance)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

_MAX_BIPARTITE_RESIDUAL = 500


@dataclass(frozen=True)
class ResultContract:
    ordered: bool = False
    abs_tol: float = 1e-6
    rel_tol: float = 1e-6
    check_column_names: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ResultContract:
        if not data:
            return cls()
        tol = float(data.get("numeric_tolerance", data.get("abs_tol", 1e-6)))
        abs_tol = float(data.get("abs_tol", tol))
        rel_tol = float(data.get("rel_tol", tol))
        return cls(
            ordered=bool(data.get("ordered", False)),
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            check_column_names=bool(data.get("check_column_names", False)),
        )


@dataclass(frozen=True)
class CompareResult:
    matched: bool
    reason_code: str
    detail: str = ""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def cells_equal(a: Any, b: Any, *, abs_tol: float, rel_tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_number(a) and _is_number(b):
        if isinstance(a, int) and isinstance(b, int):
            if abs(a) > (1 << 53) or abs(b) > (1 << 53):
                return a == b
        fa = float(a)
        fb = float(b)
        if math.isnan(fa) or math.isnan(fb):
            return False
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if type(a) is not type(b):
        return False
    return a == b


def rows_equal(
    row_a: tuple[Any, ...],
    row_b: tuple[Any, ...],
    *,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(cells_equal(a, b, abs_tol=abs_tol, rel_tol=rel_tol) for a, b in zip(row_a, row_b))


def _canonical_cell(val: Any) -> tuple[str, Any] | None:
    if val is None:
        return ("null", None)
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        if abs(val) > (1 << 53):
            return ("bigint", val)
        f = float(val)
        return ("num", 0.0 if f == 0.0 else f)
    if isinstance(val, float):
        if math.isnan(val):
            return None  # NaN never matches anything
        if math.isinf(val):
            return ("inf", 1 if val > 0 else -1)
        return ("num", 0.0 if val == 0.0 else val)
    if isinstance(val, bytes):
        return ("bytes", val)
    if isinstance(val, str):
        return ("str", val)
    return ("other", repr(val))


def _canonical_row(row: tuple[Any, ...]) -> tuple[tuple[str, Any], ...] | None:
    out: list[tuple[str, Any]] = []
    for val in row:
        ck = _canonical_cell(val)
        if ck is None:
            return None
        out.append(ck)
    return tuple(out)


def _bipartite_match(
    left: list[tuple[Any, ...]],
    right: list[tuple[Any, ...]],
    *,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    n = len(left)
    adj: list[list[int]] = []
    for row_l in left:
        neighbors = [
            j for j, row_r in enumerate(right)
            if rows_equal(row_l, row_r, abs_tol=abs_tol, rel_tol=rel_tol)
        ]
        if not neighbors:
            return False
        adj.append(neighbors)

    match_r = [-1] * n

    def _augment(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_r[v] == -1 or _augment(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    for u in range(n):
        if not _augment(u, [False] * n):
            return False
    return True


def compare_results(
    cand_columns: tuple[str, ...],
    cand_rows: list[tuple[Any, ...]],
    gold_columns: tuple[str, ...],
    gold_rows: list[tuple[Any, ...]],
    contract: ResultContract | None = None,
) -> CompareResult:
    c = contract or ResultContract()

    if len(cand_columns) != len(gold_columns):
        return CompareResult(
            matched=False,
            reason_code="shape_mismatch",
            detail=f"Column count mismatch: got {len(cand_columns)}, expected {len(gold_columns)}",
        )

    if c.check_column_names:
        cand_names = [col.lower() for col in cand_columns]
        gold_names = [col.lower() for col in gold_columns]
        if cand_names != gold_names:
            return CompareResult(
                matched=False,
                reason_code="column_name_mismatch",
                detail=f"Columns got {cand_names}, expected {gold_names}",
            )

    if len(cand_rows) != len(gold_rows):
        return CompareResult(
            matched=False,
            reason_code="shape_mismatch",
            detail=f"Row count mismatch: got {len(cand_rows)}, expected {len(gold_rows)}",
        )

    if not cand_rows:
        return CompareResult(matched=True, reason_code="ok")

    if c.ordered:
        for idx, (rc, rg) in enumerate(zip(cand_rows, gold_rows)):
            if not rows_equal(rc, rg, abs_tol=c.abs_tol, rel_tol=c.rel_tol):
                return CompareResult(
                    matched=False,
                    reason_code="value_mismatch",
                    detail=f"Row {idx} mismatch under ordered contract",
                )
        return CompareResult(matched=True, reason_code="ok")

    # Unordered multiset comparison: cancel out exact canonical matches first.
    gold_counter: Counter[tuple[tuple[str, Any], ...]] = Counter()
    gold_nan_rows = 0
    for row in gold_rows:
        ck = _canonical_row(row)
        if ck is None:
            gold_nan_rows += 1
        else:
            gold_counter[ck] += 1

    if gold_nan_rows > 0:
        return CompareResult(
            matched=False,
            reason_code="value_mismatch",
            detail="Result contains NaN (never matches)",
        )

    rem_cand: list[tuple[Any, ...]] = []
    for row in cand_rows:
        ck = _canonical_row(row)
        if ck is None:
            return CompareResult(
                matched=False,
                reason_code="value_mismatch",
                detail="Candidate contains NaN (never matches)",
            )
        if gold_counter[ck] > 0:
            gold_counter[ck] -= 1
        else:
            rem_cand.append(row)

    if not rem_cand:
        return CompareResult(matched=True, reason_code="ok")

    # Expand remaining unmatched gold rows.
    rem_gold: list[tuple[Any, ...]] = []
    for ck, count in gold_counter.items():
        if count <= 0:
            continue
        raw_row = tuple(v for _tag, v in ck)
        rem_gold.extend([raw_row] * count)

    if len(rem_cand) != len(rem_gold):
        return CompareResult(matched=False, reason_code="value_mismatch", detail="Multiset size mismatch")

    if c.abs_tol == 0.0 and c.rel_tol == 0.0:
        return CompareResult(matched=False, reason_code="value_mismatch", detail="Exact multiset mismatch")

    if len(rem_cand) > _MAX_BIPARTITE_RESIDUAL:
        return CompareResult(
            matched=False,
            reason_code="value_mismatch",
            detail=f"Residual unmatched rows ({len(rem_cand)}) exceed bipartite matching cap",
        )

    if _bipartite_match(rem_cand, rem_gold, abs_tol=c.abs_tol, rel_tol=c.rel_tol):
        return CompareResult(matched=True, reason_code="ok")

    return CompareResult(matched=False, reason_code="value_mismatch", detail="Multiset mismatch")
