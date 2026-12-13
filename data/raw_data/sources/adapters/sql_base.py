"""Shared SQL-over-PostgreSQL execution for the RAW and OMOP adapters."""
from __future__ import annotations

import re

from configs.experiment import MAX_RESULT_ROWS
from sources.adapters.base import FormatAdapter, ExecResult

_READONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


class SqlAdapter(FormatAdapter):
    """Runs agent-issued SQL against a cohort-scoped PostgreSQL database (read-only)."""

    query_hint = ('For "query", provide a single read-only PostgreSQL SQL string, '
                  'e.g. "SELECT gender FROM patients WHERE subject_id = 10000032".')

    def __init__(self, conn):
        self.conn = conn
        self.conn.autocommit = True
        with self.conn.cursor() as cur:
            cur.execute("SET statement_timeout = 15000")  # 15s guard against runaway queries

    def execute(self, query) -> ExecResult:
        if not isinstance(query, str):
            return ExecResult(False, None, f"query must be a SQL string, got {type(query).__name__}")
        if not _READONLY.match(query):
            return ExecResult(False, None, "only read-only SELECT/WITH queries are allowed")
        try:
            with self.conn.cursor() as cur:
                cur.execute(query)
                cols = [d[0] for d in cur.description] if cur.description else []
                fetched = cur.fetchmany(MAX_RESULT_ROWS + 1)
                truncated = len(fetched) > MAX_RESULT_ROWS
                rows = [dict(zip(cols, r)) for r in fetched[:MAX_RESULT_ROWS]]
            return ExecResult(True, rows, None, n_rows=len(rows), truncated=truncated)
        except Exception as e:
            # rollback the aborted transaction so the connection stays usable
            try:
                self.conn.rollback()
            except Exception:
                pass
            return ExecResult(False, None, f"{type(e).__name__}: {e}")

    def execute_full(self, query):
        """Uncapped execution for a committed workflow `final_query`: returns ALL rows as ordered
        tuples (the extracted answer set). Read-only guarded."""
        if not isinstance(query, str):
            return ExecResult(False, None, f"query must be a SQL string, got {type(query).__name__}")
        if not _READONLY.match(query):
            return ExecResult(False, None, "only read-only SELECT/WITH queries are allowed")
        try:
            with self.conn.cursor() as cur:
                cur.execute(query)
                rows = [tuple(r) for r in cur.fetchall()]
            return ExecResult(True, rows, None, n_rows=len(rows))
        except Exception as e:
            try:
                self.conn.rollback()
            except Exception:
                pass
            return ExecResult(False, None, f"{type(e).__name__}: {e}")

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass
