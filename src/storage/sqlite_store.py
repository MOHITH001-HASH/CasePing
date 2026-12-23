"""SQLite canonical store with WAL mode and thread-safe O(1) in-memory read cache."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.models import LawSection, LawType


class SQLiteLawStore:
    """Stores one canonical record per statutory section in SQLite, backed by an O(1) memory cache."""

    def __init__(self, db_path: Path, *, preload: bool = False) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache_loaded = False
        self._sections_cache: dict[tuple[str, str], LawSection] = {}
        self._by_act_cache: dict[str, list[LawSection]] = {}
        self._mappings_cache: dict[tuple[str, str], list[dict[str, str]]] = {}
        self._init_schema()
        if preload:
            self.preload_cache()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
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

    def _ensure_cache(self) -> None:
        if self._cache_loaded:
            return
        with self._lock:
            if self._cache_loaded:
                return
            sec_map: dict[tuple[str, str], LawSection] = {}
            by_act: dict[str, list[LawSection]] = defaultdict(list)
            mappings: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
            with self._connect() as conn:
                for row in conn.execute("SELECT * FROM sections ORDER BY act, section").fetchall():
                    sec = self._row_to_section(row)
                    sec_map[(sec.act, sec.section)] = sec
                    by_act[sec.act].append(sec)
                for row in conn.execute(
                    "SELECT source_act, source_section, target_act, target_section, notes FROM section_mappings"
                ).fetchall():
                    mappings[(row["source_act"].upper(), row["source_section"])].append(
                        {
                            "act": row["target_act"],
                            "section": row["target_section"],
                            "notes": row["notes"],
                        }
                    )
            self._sections_cache = sec_map
            self._by_act_cache = dict(by_act)
            self._mappings_cache = dict(mappings)
            self._cache_loaded = True

    def preload_cache(self) -> None:
        """Load the full statute catalog and mappings into memory for O(1) lookups."""
        self._ensure_cache()

    def _invalidate_cache(self) -> None:
        with self._lock:
            self._cache_loaded = False
            self._sections_cache.clear()
            self._by_act_cache.clear()
            self._mappings_cache.clear()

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
        self._invalidate_cache()
        return len(rows)

    def get_section(self, act: str, section: str) -> LawSection | None:
        """Fetch canonical section text via O(1) in-memory cache."""
        self._ensure_cache()
        return self._sections_cache.get((act.upper(), section.strip()))

    def get_sections_by_act(self, act: str) -> list[LawSection]:
        """Return all sections belonging to an act."""
        self._ensure_cache()
        return list(self._by_act_cache.get(act.upper(), []))

    def get_sections_by_numbers(self, act: str, section_numbers: list[str]) -> dict[str, LawSection]:
        """Batch fetch canonical sections by section numbers in O(K)."""
        if not section_numbers:
            return {}
        self._ensure_cache()
        act_up = act.upper()
        out: dict[str, LawSection] = {}
        for num in section_numbers:
            key = num.strip()
            sec = self._sections_cache.get((act_up, key))
            if sec is not None:
                out[key] = sec
        return out

    def count_sections(self, act: str) -> int:
        self._ensure_cache()
        return len(self._by_act_cache.get(act.upper(), []))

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
        self._invalidate_cache()
        return len(mappings)

    def get_equivalent_sections(self, act: str, section: str) -> list[dict[str, str]]:
        """Look up matching sections in the other code (e.g., BNS <-> IPC) in O(1)."""
        self._ensure_cache()
        return list(self._mappings_cache.get((act.upper(), section.strip()), []))

    @staticmethod
    def _row_to_section(row: sqlite3.Row) -> LawSection:
        law_type: LawType = "civil" if row["law_type"] == "civil" else "criminal"
        return LawSection(
            act=row["act"],
            law_type=law_type,
            section=row["section"],
            title=row["title"],
            chapter=row["chapter"],
            text=row["text"],
            exceptions=row["exceptions"],
            punishment=row["punishment"],
            effective_from=row["effective_from"],
            effective_to=row["effective_to"],
            is_active=bool(row["is_active"]),
            status_note=row["status_note"] or "",
            categories=json.loads(row["categories_json"]),
            related=json.loads(row["related_json"]),
        )
