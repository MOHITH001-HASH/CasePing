"""IPC <-> BNS mapping dataset loader."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.storage.sqlite_store import SQLiteLawStore


def load_mapping_file(path: Path, store: SQLiteLawStore) -> int:
    """
    Load bidirectional IPC <-> BNS mappings from JSON or CSV into SQLite.

    Expected JSON items or CSV columns:
      ipc_section, bns_section, notes (optional)
    """
    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {path}")

    pairs: list[tuple[str, str, str, str, str]] = []
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data:
            ipc = str(row["ipc_section"]).strip()
            bns = str(row["bns_section"]).strip()
            notes = str(row.get("notes", "")).strip()
            pairs.append(("IPC", ipc, "BNS", bns, notes))
            pairs.append(("BNS", bns, "IPC", ipc, notes))
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ipc = str(row.get("ipc_section", "")).strip()
                bns = str(row.get("bns_section", "")).strip()
                notes = str(row.get("notes", "")).strip()
                if ipc and bns:
                    pairs.append(("IPC", ipc, "BNS", bns, notes))
                    pairs.append(("BNS", bns, "IPC", ipc, notes))
    else:
        raise ValueError(f"Unsupported mapping file format: {path.suffix}")

    return store.upsert_mappings(pairs)
