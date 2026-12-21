"""SQLite canonical store for criminal, civil, and family statute sections + mappings."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.models import LawSection, LawType


class SQLiteLawStore:
    """Stores one canonical record per statutory section in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sections (
                    act TEXT NOT NULL,
                    section TEXT NOT NULL,
                    law_type TEXT NOT NULL DEFAULT 'criminal',
                    title TEXT NOT NULL,
                    chapter TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    exceptions TEXT NOT NULL DEFAULT '',
                    punishment TEXT NOT NULL DEFAULT '',
                    effective_from TEXT,
                    effective_to TEXT,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    status_note TEXT NOT NULL DEFAULT '',
                    categories_json TEXT NOT NULL DEFAULT '[]',
                    related_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (act, section)
                )
                """
            )
            # Migrate existing tables safely if columns were added in updated plan
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sections)").fetchall()
            }
            if "law_type" not in existing_cols:
                conn.execute("ALTER TABLE sections ADD COLUMN law_type TEXT NOT NULL DEFAULT 'criminal'")
            if "is_active" not in existing_cols:
                conn.execute("ALTER TABLE sections ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
            if "status_note" not in existing_cols:
                conn.execute("ALTER TABLE sections ADD COLUMN status_note TEXT NOT NULL DEFAULT ''")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS section_mappings (
                    source_act TEXT NOT NULL,
                    source_section TEXT NOT NULL,
                    target_act TEXT NOT NULL,
                    target_section TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (source_act, source_section, target_act, target_section)
                )
                """
            )

    def upsert_sections(self, sections: list[LawSection]) -> int:
        """Insert or update canonical LawSection records."""
        rows = [
            (
                s.act.upper(),
                s.section,
                s.law_type,
                s.title,
                s.chapter,
                s.text,
                s.exceptions,
                s.punishment,
                s.effective_from,
                s.effective_to,
                1 if s.is_active else 0,
                s.status_note,
                json.dumps(s.categories),
                json.dumps(s.related),
            )
            for s in sections
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO sections (
                    act, section, law_type, title, chapter, text, exceptions, punishment,
                    effective_from, effective_to, is_active, status_note, categories_json, related_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(act, section) DO UPDATE SET
                    law_type = excluded.law_type,
                    title = excluded.title,
                    chapter = excluded.chapter,
                    text = excluded.text,
                    exceptions = excluded.exceptions,
                    punishment = excluded.punishment,
                    effective_from = excluded.effective_from,
                    effective_to = excluded.effective_to,
                    is_active = excluded.is_active,
                    status_note = excluded.status_note,
                    categories_json = excluded.categories_json,
                    related_json = excluded.related_json
                """,
                rows,
            )
        return len(rows)

    def get_section(self, act: str, section: str) -> LawSection | None:
        """Fetch canonical section text straight from the database."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sections WHERE act = ? AND section = ?",
                (act.upper(), section.strip()),
            ).fetchone()
        return self._row_to_section(row) if row else None

    def get_sections_by_act(self, act: str) -> list[LawSection]:
        """Return all sections belonging to an act."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sections WHERE act = ? ORDER BY section",
                (act.upper(),),
            ).fetchall()
        return [self._row_to_section(r) for r in rows]

    def get_sections_by_numbers(self, act: str, section_numbers: list[str]) -> dict[str, LawSection]:
        """Batch fetch canonical sections by section numbers."""
        if not section_numbers:
            return {}
        placeholders = ",".join("?" for _ in section_numbers)
        params = [act.upper(), *[s.strip() for s in section_numbers]]
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM sections WHERE act = ? AND section IN ({placeholders})",
                params,
            ).fetchall()
        return {r["section"]: self._row_to_section(r) for r in rows}

    def count_sections(self, act: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM sections WHERE act = ?", (act.upper(),)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def upsert_mappings(self, mappings: list[tuple[str, str, str, str, str]]) -> int:
        """Store (source_act, source_section, target_act, target_section, notes) pairs."""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO section_mappings (
                    source_act, source_section, target_act, target_section, notes
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_act, source_section, target_act, target_section)
                DO UPDATE SET notes = excluded.notes
                """,
                mappings,
            )
        return len(mappings)

    def get_equivalent_sections(self, act: str, section: str) -> list[dict[str, str]]:
        """Look up matching sections in the other code (e.g., BNS <-> IPC)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT target_act, target_section, notes
                FROM section_mappings
                WHERE source_act = ? AND source_section = ?
                """,
                (act.upper(), section.strip()),
            ).fetchall()
        return [
            {
                "act": r["target_act"],
                "section": r["target_section"],
                "notes": r["notes"],
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_section(row: sqlite3.Row) -> LawSection:
        raw_lt = str(row["law_type"]).lower()
        law_type: LawType = "civil" if raw_lt == "civil" else "criminal"
        return LawSection(
            act=row["act"],
            section=row["section"],
            law_type=law_type,
            title=row["title"],
            chapter=row["chapter"],
            text=row["text"],
            exceptions=row["exceptions"],
            punishment=row["punishment"],
            effective_from=row["effective_from"],
            effective_to=row["effective_to"],
            is_active=bool(row["is_active"]),
            status_note=row["status_note"],
            categories=json.loads(row["categories_json"]),
            related=json.loads(row["related_json"]),
        )
