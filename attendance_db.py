"""Local SQLite storage for user consent and attendance records."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "facevista.db"


class AttendanceStore:
    """Manages local SQLite consent settings and attendance logs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_consent (
                    person_name TEXT PRIMARY KEY,
                    consented INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_name TEXT NOT NULL,
                    confidence REAL,
                    track_id INTEGER,
                    source TEXT NOT NULL DEFAULT 'streamlit',
                    recorded_at TEXT NOT NULL,
                    recorded_date TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_attendance_person_time
                ON attendance_logs (person_name, recorded_at DESC)
                """
            )

    def sync_registered_users(self, names: Iterable[str]) -> None:
        """Ensure every registered dataset name has a consent record (opt-in by default)."""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            for name in names:
                cleaned = name.strip()
                if not cleaned:
                    continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_consent (person_name, consented, updated_at)
                    VALUES (?, 0, ?)
                    """,
                    (cleaned, now_iso),
                )

    def set_user_consent(self, person_name: str, consented: bool) -> None:
        """Persist attendance logging consent for a registered user."""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_consent (person_name, consented, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(person_name) DO UPDATE SET
                    consented = excluded.consented,
                    updated_at = excluded.updated_at
                """,
                (person_name, int(bool(consented)), now_iso),
            )

    def get_user_consent(self, person_name: str) -> bool:
        """Return True only if the registered user has explicitly consented."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT consented FROM user_consent WHERE person_name = ?",
                (person_name,),
            ).fetchone()
        return bool(row and row["consented"] == 1)

    def list_user_consents(self) -> Dict[str, bool]:
        """Return mapping of person_name -> consent status."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT person_name, consented FROM user_consent ORDER BY LOWER(person_name)"
            ).fetchall()
        return {row["person_name"]: bool(row["consented"] == 1) for row in rows}

    def log_attendance(
        self,
        person_name: str,
        confidence: Optional[float] = None,
        track_id: Optional[int] = None,
        source: str = "streamlit",
        cooldown_seconds: int = 60,
        timestamp: Optional[datetime] = None,
    ) -> bool:
        """Record attendance only if the user is registered and has consented.

        Returns True if a new record was inserted, False if skipped (no consent,
        Unknown identity, or within cooldown window).
        """
        if not person_name or person_name == "Unknown":
            return False
        if not self.get_user_consent(person_name):
            return False

        now = timestamp or datetime.now()
        now_iso = now.strftime("%Y-%m-%d %H:%M:%S")
        date_str = now.strftime("%Y-%m-%d")

        with self._connect() as conn:
            if cooldown_seconds > 0:
                cutoff_iso = (now - timedelta(seconds=cooldown_seconds)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                recent = conn.execute(
                    """
                    SELECT 1 FROM attendance_logs
                    WHERE person_name = ? AND recorded_at >= ?
                    LIMIT 1
                    """,
                    (person_name, cutoff_iso),
                ).fetchone()
                if recent is not None:
                    return False

            conn.execute(
                """
                INSERT INTO attendance_logs
                    (person_name, confidence, track_id, source, recorded_at, recorded_date)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (person_name, confidence, track_id, source, now_iso, date_str),
            )
        return True

    def get_attendance_records(
        self,
        person_name: Optional[str] = None,
        date_filter: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Query local attendance records ordered newest-first."""
        clauses: List[str] = []
        params: List[Any] = []

        if person_name and person_name != "All":
            clauses.append("person_name = ?")
            params.append(person_name)
        if date_filter:
            clauses.append("recorded_date = ?")
            params.append(date_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, person_name, confidence, track_id, source, recorded_at, recorded_date
            FROM attendance_logs
            {where_sql}
            ORDER BY recorded_at DESC, id DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_summary(self) -> Dict[str, int]:
        """Return aggregate local attendance statistics."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            total_logs = conn.execute("SELECT COUNT(*) FROM attendance_logs").fetchone()[0]
            today_logs = conn.execute(
                "SELECT COUNT(*) FROM attendance_logs WHERE recorded_date = ?",
                (today_str,),
            ).fetchone()[0]
            today_unique = conn.execute(
                "SELECT COUNT(DISTINCT person_name) FROM attendance_logs WHERE recorded_date = ?",
                (today_str,),
            ).fetchone()[0]
            consented_users = conn.execute(
                "SELECT COUNT(*) FROM user_consent WHERE consented = 1"
            ).fetchone()[0]
        return {
            "total_logs": int(total_logs),
            "today_logs": int(today_logs),
            "today_unique_users": int(today_unique),
            "consented_users": int(consented_users),
        }
