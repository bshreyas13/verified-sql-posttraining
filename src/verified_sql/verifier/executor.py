"""Defense-in-depth read-only SQLite execution inside an isolated spawn subprocess."""

from __future__ import annotations

import multiprocessing
import sqlite3
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any
from urllib.parse import quote

FORBIDDEN_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer"})

_ALLOWED_AUTH_ACTIONS = frozenset(
    code
    for name in ("SQLITE_SELECT", "SQLITE_READ", "SQLITE_RECURSIVE")
    if (code := getattr(sqlite3, name, None)) is not None
)
_SQLITE_FUNCTION = getattr(sqlite3, "SQLITE_FUNCTION", None)


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    elapsed_sec: float
    reason_code: str
    detail: str = ""


def _sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    if action in _ALLOWED_AUTH_ACTIONS:
        return sqlite3.SQLITE_OK
    if _SQLITE_FUNCTION is not None and action == _SQLITE_FUNCTION:
        fn_name = (arg2 or "").strip().lower()
        if fn_name in FORBIDDEN_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _execute_in_worker(
    db_path: str,
    sql: str,
    timeout_sec: float,
    max_rows: int,
) -> ExecutionResult:
    t0 = time.perf_counter()
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return ExecutionResult(
            ok=False,
            columns=(),
            rows=[],
            elapsed_sec=time.perf_counter() - t0,
            reason_code="db_missing",
            detail=str(resolved),
        )

    uri = f"file:{quote(str(resolved))}?mode=ro&immutable=1"
    deadline = time.monotonic() + timeout_sec
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.set_authorizer(_sqlite_authorizer)

        def _progress() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress, 5000)

        cur = conn.execute(sql)
        columns = tuple(d[0] for d in cur.description) if cur.description else ()
        rows = cur.fetchmany(max_rows + 1)
        elapsed = time.perf_counter() - t0
        if len(rows) > max_rows:
            return ExecutionResult(
                ok=False,
                columns=columns,
                rows=[],
                elapsed_sec=elapsed,
                reason_code="row_limit_exceeded",
                detail=f"Result exceeded max_rows={max_rows}",
            )
        return ExecutionResult(
            ok=True,
            columns=columns,
            rows=[tuple(r) for r in rows],
            elapsed_sec=elapsed,
            reason_code="ok",
        )
    except sqlite3.DatabaseError as exc:
        elapsed = time.perf_counter() - t0
        msg = str(exc)
        low = msg.lower()
        if "not authorized" in low or "authorizer" in low:
            reason = "auth_denied"
        elif "interrupted" in low:
            reason = "timeout"
        else:
            reason = "exec_error"
        return ExecutionResult(
            ok=False,
            columns=(),
            rows=[],
            elapsed_sec=elapsed,
            reason_code=reason,
            detail=msg[:240],
        )
    except Exception as exc:
        return ExecutionResult(
            ok=False,
            columns=(),
            rows=[],
            elapsed_sec=time.perf_counter() - t0,
            reason_code="exec_error",
            detail=str(exc)[:240],
        )
    finally:
        if conn is not None:
            conn.close()


def _worker_loop(pipe: Connection) -> None:
    try:
        while True:
            try:
                msg = pipe.recv()
            except EOFError:
                break
            if msg is None:
                break
            db_path, sql, timeout_sec, max_rows = msg
            result = _execute_in_worker(db_path, sql, timeout_sec, max_rows)
            pipe.send(result)
    finally:
        pipe.close()


class SandboxedExecutor:
    """Reusable read-only SQLite executor backed by a spawn-context subprocess."""

    def __init__(self, grace_sec: float = 0.5) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._grace_sec = float(grace_sec)
        self._proc: multiprocessing.Process | None = None
        self._pipe: Connection | None = None

    def _ensure_worker(self) -> tuple[multiprocessing.Process, Connection]:
        if self._proc is not None and self._proc.is_alive() and self._pipe is not None:
            return self._proc, self._pipe
        self._kill_worker()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(target=_worker_loop, args=(child_conn,), daemon=True)
        proc.start()
        child_conn.close()
        self._proc = proc
        self._pipe = parent_conn
        return proc, parent_conn

    def _kill_worker(self) -> None:
        if self._pipe is not None:
            try:
                self._pipe.close()
            except Exception:
                pass
            self._pipe = None
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=0.5)
                if self._proc.is_alive():
                    self._proc.kill()
                    self._proc.join(timeout=1.0)
            else:
                self._proc.join(timeout=0.1)
            self._proc = None

    def execute(
        self,
        db_path: str | Path,
        sql: str,
        *,
        timeout_sec: float = 2.0,
        max_rows: int = 10_000,
    ) -> ExecutionResult:
        t0 = time.perf_counter()
        proc, pipe = self._ensure_worker()
        try:
            pipe.send((str(db_path), sql, float(timeout_sec), int(max_rows)))
        except Exception as exc:
            self._kill_worker()
            return ExecutionResult(
                ok=False,
                columns=(),
                rows=[],
                elapsed_sec=time.perf_counter() - t0,
                reason_code="worker_crashed",
                detail=str(exc)[:240],
            )

        wait_sec = float(timeout_sec) + self._grace_sec
        if not pipe.poll(wait_sec):
            self._kill_worker()
            return ExecutionResult(
                ok=False,
                columns=(),
                rows=[],
                elapsed_sec=time.perf_counter() - t0,
                reason_code="timeout",
                detail=f"Worker killed after {wait_sec:.2f}s",
            )

        try:
            result = pipe.recv()
        except EOFError:
            self._kill_worker()
            return ExecutionResult(
                ok=False,
                columns=(),
                rows=[],
                elapsed_sec=time.perf_counter() - t0,
                reason_code="worker_crashed",
                detail="Worker exited unexpectedly",
            )

        if not proc.is_alive():
            self._kill_worker()
        return result

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive() and self._pipe is not None:
            try:
                self._pipe.send(None)
                self._proc.join(timeout=1.0)
            except Exception:
                pass
        self._kill_worker()

    def __enter__(self) -> SandboxedExecutor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
