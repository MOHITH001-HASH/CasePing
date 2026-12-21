"""CLI to run CasePing on a single case file and optionally export a PDF case note."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.export_pdf import export_case_note_pdf, render_case_note_markdown, save_debug_log
from src.llm.client import GeminiAndGroqClient
from src.pipeline import CasePingPipeline
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CasePing on a case file.")
    parser.add_argument("--case", required=True, type=Path, help="Path to case .json or .txt file")
    parser.add_argument("--output", type=Path, default=None, help="Optional output PDF path")
    parser.add_argument("--act", default=None, help="Optional statute override (e.g. SYNTHETIC)")
    parser.add_argument("--no-vectors", action="store_true", help="Run BM25-only without Chroma vectors")
    parser.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder reranker")
    parser.add_argument("--provider", choices=["gemini", "groq"], default=None, help="Override LLM_PROVIDER")
    parser.add_argument(
        "--include-illustrations",
        action="store_true",
        help="Include statutory Illustrations in the exported note",
    )
    args = parser.parse_args()

    settings = Settings()
    if args.provider:
        settings.llm_provider = args.provider
    if args.case.suffix.lower() == ".json":
        payload = json.loads(args.case.read_text(encoding="utf-8"))
        case_id = str(payload.get("case_id", args.case.stem))
        case_text = str(payload["text"])
    else:
        case_id = args.case.stem
        case_text = args.case.read_text(encoding="utf-8")

    store = SQLiteLawStore(settings.sqlite_path)
    bm25_indexes: dict[str, BM25Index] = {}
    for pkl_path in settings.processed_dir.glob("bm25_*.pkl"):
        act_name = pkl_path.stem.replace("bm25_", "").upper()
        bm25_indexes[act_name] = BM25Index.load(pkl_path)

    vector_store = None
    if not args.no_vectors:
        from src.storage.vector_store import ChromaVectorStore

        vector_store = ChromaVectorStore(settings.chroma_dir, settings.embedding_model)

    reranker = None
    if not args.no_reranker and settings.use_reranker:
        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker(settings.reranker_model)

    pipeline = CasePingPipeline(
        settings=settings,
        store=store,
        bm25_indexes=bm25_indexes,
        llm=GeminiAndGroqClient(settings),
        vector_store=vector_store,
        reranker=reranker,
    )

    note, _ = pipeline.run(case_id=case_id, case_text=case_text, custom_act=args.act)
    md_text = render_case_note_markdown(note, include_illustrations=args.include_illustrations)
    print(md_text)

    if args.output:
        pdf_path = export_case_note_pdf(
            note,
            args.output,
            include_illustrations=args.include_illustrations,
        )
        note_path = args.output.with_name(f"{args.output.stem}_note.md")
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text(md_text, encoding="utf-8")
        debug_path = save_debug_log(note, args.output.with_name(f"{args.output.stem}_debug.json"))
        print(f"\nPDF case note saved to: {pdf_path}")
        print(f"Markdown note saved to: {note_path}")
        print(f"Debug log saved to: {debug_path}")


if __name__ == "__main__":
    main()
