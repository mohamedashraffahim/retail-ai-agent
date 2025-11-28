# agent/tools/sqlite_tool.py
from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional, Tuple


class SQLiteTool:
    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_schema(self) -> str:
        """Return a compact text description of tables and columns."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row["name"] for row in cur.fetchall()]
            schema_parts = []
            for t in tables:
                cur.execute(f"PRAGMA table_info('{t}')")
                cols = [f"{r['name']} ({r['type']})" for r in cur.fetchall()]
                schema_parts.append(f"{t}: " + ", ".join(cols))
            return "\n".join(schema_parts)
        finally:
            conn.close()

    def execute(self, sql: str) -> Dict[str, Any]:
        """Execute SQL and return columns, rows, and potential error."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql)
            rows_list = cur.fetchall()
            columns = [d[0] for d in cur.description] if cur.description else []
            rows = [tuple(r[c] for c in columns) for r in rows_list]
            return {
                "columns": columns,
                "rows": rows,
                "error": None,
            }
        except Exception as e:
            return {
                "columns": [],
                "rows": [],
                "error": str(e),
            }
        finally:
            conn.close()
