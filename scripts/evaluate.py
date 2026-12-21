"""Stage 4 evaluation harness: computes separate criminal, civil, family, and mixed metrics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.export_pdf import export_case_note_pdf, render_case_note_markdown, save_debug_log
from src.llm.client import GeminiAndGroqClient
from src.pipeline import CasePingPipeline
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore


@dataclass
class CaseMetrics:
    case_id: str
    domain: str
    retrieval_recall: float
    final_precision: float
    final_recall: float
    missed_sections: list[str]
    false_positives: list[str]
    failure_stage: str


def score_case(
    *,
    case_id: str,
    domain: str,
    expected_sections: set[str],
    retrieved_sections: set[str],
    returned_sections: set[str],
) -> CaseMetrics:
    """Compute Stage 4 metrics and identify the failing stage for any missed section."""
    ret_hits = expected_sections & retrieved_sections
    final_hits = expected_sections & returned_sections

    retrieval_recall = (len(ret_hits) / len(expected_sections)) if expected_sections else 1.0
    final_precision = (
        (len(final_hits) / len(returned_sections))
        if returned_sections
        else (1.0 if not expected_sections else 0.0)
    )
    final_recall = (len(final_hits) / len(expected_sections)) if expected_sections else 1.0

    missed = sorted(expected_sections - returned_sections)
    false_pos = sorted(returned_sections - expected_sections)

    if not missed and not false_pos:
        stage = "pass"
    elif expected_sections - retrieved_sections:
        stage = "retrieval_or_extraction"
    elif missed:
        stage = "verification_or_ranking"
    else:
        stage = "verification_false_positive"

    return CaseMetrics(
        case_id=case_id,
        domain=domain,
        retrieval_recall=retrieval_recall,
        final_precision=final_precision,
        final_recall=final_recall,
        missed_sections=missed,
        false_positives=false_pos,
        failure_stage=stage,
    )


def _print_summary(label: str, items: list[CaseMetrics]) -> None:
    if not items:
        return
    n = len(items)
    print(
        f"  {label:<10} (n={n}): "
        f"ret_recall={sum(m.retrieval_recall for m in items) / n:.3f}, "
        f"precision={sum(m.final_precision for m in items) / n:.3f}, "
        f"recall={sum(m.final_recall for m in items) / n:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CasePing on labeled cases.")
    parser.add_argument("--cases-dir", type=Path, default=Path("data/cases"))
    parser.add_argument("--split", choices=["all", "tune", "unseen"], default="all")
    parser.add_argument("--act", default=None, help="Optional custom act override (e.g. SYNTHETIC)")
    parser.add_argument("--no-vectors", action="store_true")
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--provider", choices=["gemini", "groq"], default=None, help="Override LLM_PROVIDER")
    parser.add_argument("--export-dir", type=Path, default=None, help="Optional folder to save PDF & debug logs")
    parser.add_argument("--case-glob", default="*.json", help="Filename glob inside --cases-dir")
    args = parser.parse_args()

    settings = Settings()
    if args.provider:
        settings.llm_provider = args.provider
    store = SQLiteLawStore(settings.sqlite_path)
    bm25_indexes = {
        p.stem.replace("bm25_", "").upper(): BM25Index.load(p)
        for p in settings.processed_dir.glob("bm25_*.pkl")
    }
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

    case_files = sorted(args.cases_dir.glob(args.case_glob))
    all_metrics: list[CaseMetrics] = []
    by_domain: dict[str, list[CaseMetrics]] = defaultdict(list)

    for cf in case_files:
        data = json.loads(cf.read_text(encoding="utf-8"))
        split = data.get("split", "tune")
        if args.split != "all" and split != args.split:
            continue

        domain = str(data.get("domain", "criminal")).lower()
        note, candidates = pipeline.run(
            case_id=data["case_id"],
            case_text=data["text"],
            custom_act=args.act,
        )
        expected = {str(s) for s in data.get("expected_sections", [])}
        retrieved = {c.section for c in candidates}
        # Evaluate substantive returned sections (excluding 'background' definitions and 'does_not_apply')
        returned = {
            v.section
            for v in note.verified_sections
            if v.status in {"applies", "needs_more_information"}
        }
        background_secs = sorted(
            v.section for v in note.verified_sections if v.status == "background"
        )
        if args.export_dir:
            export_case_note_pdf(note, args.export_dir / f"{data['case_id']}.pdf")
            (args.export_dir / f"{data['case_id']}_note.md").write_text(
                render_case_note_markdown(note), encoding="utf-8"
            )
            save_debug_log(note, args.export_dir / f"{data['case_id']}_debug.json")

        m = score_case(
            case_id=data["case_id"],
            domain=domain,
            expected_sections=expected,
            retrieved_sections=retrieved,
            returned_sections=returned,
        )
        all_metrics.append(m)
        by_domain[domain].append(m)
        print(
            f"[{m.domain}] {m.case_id}: ret_recall={m.retrieval_recall:.2f}, "
            f"precision={m.final_precision:.2f}, recall={m.final_recall:.2f}, "
            f"returned={sorted(returned)}, background={background_secs}, "
            f"expected={sorted(expected)}, missed={m.missed_sections}, extra={m.false_positives}",
            flush=True,
        )

    if all_metrics:
        print("\n--- Summary by Domain ---")
        for dom in ("criminal", "civil", "family", "mixed"):
            _print_summary(dom, by_domain.get(dom, []))
        _print_summary("OVERALL", all_metrics)


if __name__ == "__main__":
    main()
