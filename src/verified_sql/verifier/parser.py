"""Strict read-only SQLite SQL extraction and AST validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

# NOTE: Do NOT add "Replace" here — in sqlglot SQLite dialect, exp.Replace is the
# read-only string function REPLACE(s, from, to). DML `REPLACE INTO` parses as exp.Command.
_FORBIDDEN_EXP_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
)
FORBIDDEN_EXP_TYPES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_EXP_NAMES if hasattr(exp, name)
)
ALLOWED_ROOT_TYPES = tuple(
    getattr(exp, name) for name in ("Select", "Union", "Intersect", "Except") if hasattr(exp, name)
)
FORBIDDEN_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer"})

_FENCE_FULL_RE = re.compile(r"^```(?:sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParseResult:
    valid: bool
    sql: str | None
    reason_code: str
    detail: str = ""


def extract_sql_candidate(raw: str, allow_fence: bool = True) -> tuple[str | None, str]:
    if not isinstance(raw, str):
        return None, "empty_candidate"
    text = raw.strip()
    if not text:
        return None, "empty_candidate"

    if "```" in text:
        if not allow_fence:
            return None, "wrapper_invalid"
        if text.count("```") != 2:
            return None, "wrapper_invalid"
        match = _FENCE_FULL_RE.match(text)
        if not match:
            return None, "wrapper_invalid"
        inner = match.group(1).strip()
        if not inner:
            return None, "empty_candidate"
        return inner, "ok"

    return text, "ok"


def _forbidden_function_name(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Anonymous):
        name = (node.name or "").strip().lower()
        if name in FORBIDDEN_FUNCTIONS:
            return name
    elif isinstance(node, exp.Func):
        sql_name = getattr(node, "sql_name", None)
        if callable(sql_name):
            name = (sql_name() or "").strip().lower()
            if name in FORBIDDEN_FUNCTIONS:
                return name
    return None


def parse_and_validate_sql(raw: str, allow_fence: bool = True) -> ParseResult:
    sql, extract_reason = extract_sql_candidate(raw, allow_fence=allow_fence)
    if sql is None:
        return ParseResult(valid=False, sql=None, reason_code=extract_reason)

    try:
        statements = [stmt for stmt in sqlglot.parse(sql, read="sqlite") if stmt is not None]
    except Exception as exc:
        return ParseResult(valid=False, sql=None, reason_code="parse_error", detail=str(exc)[:240])

    if len(statements) == 0:
        return ParseResult(valid=False, sql=None, reason_code="parse_error", detail="No statement parsed")
    if len(statements) > 1:
        return ParseResult(
            valid=False,
            sql=None,
            reason_code="multi_statement",
            detail=f"Expected 1 statement, found {len(statements)}",
        )

    root = statements[0]
    if not isinstance(root, ALLOWED_ROOT_TYPES):
        return ParseResult(
            valid=False,
            sql=None,
            reason_code="non_select",
            detail=f"Disallowed root statement: {type(root).__name__}",
        )

    for node in root.walk():
        if isinstance(node, FORBIDDEN_EXP_TYPES):
            return ParseResult(
                valid=False,
                sql=None,
                reason_code=f"forbidden_{type(node).__name__.lower()}",
                detail=f"Disallowed AST node: {type(node).__name__}",
            )
        bad_fn = _forbidden_function_name(node)
        if bad_fn is not None:
            return ParseResult(
                valid=False,
                sql=None,
                reason_code="forbidden_function",
                detail=f"Disallowed function: {bad_fn}",
            )

    return ParseResult(valid=True, sql=sql, reason_code="ok")
