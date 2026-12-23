"""CLI to ingest canonical multi-Act JSONL or raw statute files into SQLite, BM25, and Chroma."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.ingest.bns_parser import IndianStatuteLoader
from src.ingest.chunker import chunk_sections
from src.mapping import load_mapping_file
from src.models import LawSection
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore
from src.storage.vector_store import ChromaVectorStore


def _ingest_act_sections(
    *,
    act: str,
    sections: list[LawSection],
    settings: Settings,
    store: SQLiteLawStore,
    vector_store: ChromaVectorStore | None,
    write_jsonl: bool = True,
) -> None:
    stored_count = store.upsert_sections(sections)
    chunks = chunk_sections(sections, max_chunk_chars=settings.max_chunk_chars)
    bm25 = BM25Index(chunks)
    bm25_path = settings.processed_dir / f"bm25_{act.lower()}.json"
    bm25.save(bm25_path)

    if write_jsonl:
        jsonl_path = settings.processed_dir / f"{act.lower()}_sections.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for sec in sections:
                fh.write(json.dumps(sec.to_dict(), ensure_ascii=False) + "\n")

    active_count = sum(1 for s in sections if s.is_active)
    print(
        f"[{act}] {stored_count} total ({active_count} active) -> SQLite | "
        f"{len(chunks)} chunks -> {bm25_path.name}"
    )

    if vector_store is not None:
        vector_store.index_chunks(act, chunks)
        print(f"[{act}] Indexed {len(chunks)} chunks in Chroma using {settings.embedding_model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest statute sections into CasePing storage.")
    parser.add_argument(
        "--act",
        default=None,
        help="Single statute code (e.g. BNS, IPC, SYNTHETIC). Omit with --all-acts.",
    )
    parser.add_argument(
        "--all-acts",
        action="store_true",
        help="Ingest a multi-Act canonical JSONL (e.g. data/sections_all_8_acts.jsonl) grouped by act.",
    )
    parser.add_argument("--law-type", choices=["criminal", "civil"], default=None, help="Override law_type")
    parser.add_argument(
        "--input",
        default=Path("data/sections_all_8_acts.jsonl"),
        type=Path,
        help="Path to canonical JSONL or raw statute file/folder",
    )
    parser.add_argument("--mapping", type=Path, default=None, help="Optional IPC<->BNS mapping CSV/JSON")
    parser.add_argument("--skip-vectors", action="store_true", help="Skip building Chroma vector embeddings")
    args = parser.parse_args()

    if not args.all_acts and not args.act:
        parser.error("Specify either --act <ACT> or --all-acts.")

    settings = Settings()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    store = SQLiteLawStore(settings.sqlite_path)
    vector_store = (
        None if args.skip_vectors else ChromaVectorStore(settings.chroma_dir, settings.embedding_model)
    )

    if args.all_acts:
        if not args.input.exists():
            print(f"Canonical corpus not found: {args.input}")
            sys.exit(1)
        by_act: dict[str, list[LawSection]] = defaultdict(list)
        with args.input.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                sec = LawSection.from_dict(json.loads(line))
                by_act[sec.act].append(sec)

        for act, secs in sorted(by_act.items()):
            _ingest_act_sections(
                act=act,
                sections=secs,
                settings=settings,
                store=store,
                vector_store=vector_store,
                write_jsonl=False,
            )
    else:
        act = args.act.upper()
        effective_from = "2024-07-01" if act == "BNS" else None
        effective_to = "2024-06-30" if act == "IPC" else None
        loader = IndianStatuteLoader(
            act=act,
            law_type=args.law_type,
            effective_from=effective_from,
            effective_to=effective_to,
        )
        sections = loader.load(args.input)
        if not sections:
            print(f"No sections parsed from {args.input}")
            sys.exit(1)
        _ingest_act_sections(
            act=act,
            sections=sections,
            settings=settings,
            store=store,
            vector_store=vector_store,
            write_jsonl=True,
        )

    mapping_path = args.mapping
    if mapping_path is None:
        default_mapping = settings.data_dir / "mappings_ipc_bns.json"
        if default_mapping.exists():
            mapping_path = default_mapping

    if mapping_path:
        mapped_rows = load_mapping_file(mapping_path, store)
        print(f"Loaded {mapped_rows} bidirectional mapping entries from {mapping_path}")


if __name__ == "__main__":
    main()
