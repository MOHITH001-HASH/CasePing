"""Flexible statute cleaner & loader for criminal, civil, family, and synthetic Acts."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.categories import BNS_RELATED_SEEDS, IPC_STATUS_NOTES, assign_categories
from src.config import STATUTE_REGISTRY
from src.ingest.base import StatuteLoader
from src.models import LawSection, LawType

# Matches headings like:
#   303. Theft.— Whoever...
#   Section 303. Theft
#   3(5). Common intention.— ...
_SECTION_HEADING_RE = re.compile(
    r"(?m)^(?:Section\s+)?(\d+[A-Z]?(?:\(\d+\))?)\.\s+([^\n.—–-]+?)(?:[.—–-]+\s*|\n)"
)

_EXCEPTION_SPLIT_RE = re.compile(
    r"(?is)\b(Exceptions?|Explanations?|Illustrations?)\b\s*[:.—–-]?\s*(.+)"
)
_PUNISHMENT_RE = re.compile(
    r"(?is)((?:shall\s+be\s+punished|punishable\s+with)[^.]*\.)"
)
_REPEALED_RE = re.compile(
    r"(?i)(?:^|\b)(?:\[?\s*repealed\s*\]?|\[?\s*omitted\s*\]?|rep\.\s+by\s+act)\b"
)

# PDF noise patterns (Page 4: remove page headers, footnotes, Hindi text, side headings, contents)
_DEVANAGARI_LINE_RE = re.compile(r"[\u0900-\u097F]")
_NOISE_LINE_RE = re.compile(
    r"(?im)^(?:"
    r"\s*(?:THE\s+GAZETTE\s+OF\s+INDIA|EXTRAORDINARY|PART\s+[IVX]+|SEC\.\s*\d+)\b.*|"
    r"\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+\s*$)|"
    r"\s*\d+\.\s+(?:Subs\.|Ins\.|Omitted|Rep\.|w\.e\.f\.).*"
    r")$"
)


def clean_statute_text(raw_text: str) -> str:
    """
    Strip Gazette/IndiaCode noise before section splitting:
    - Contents / Arrangement of Sections preamble (if followed by enacting clause / Chapter I)
    - Devanagari / Hindi lines
    - Page headers, standalone page numbers, and amendment footnotes
    """
    text = raw_text.replace("\r\n", "\n")

    # Strip "ARRANGEMENT OF SECTIONS" / TOC preamble if enacting clause or CHAPTER I follows
    toc_match = re.search(r"(?im)^\s*(?:ARRANGEMENT\s+OF\s+SECTIONS|CONTENTS)\b", text)
    if toc_match:
        body_start = re.search(
            r"(?im)^\s*(?:BE\s+it\s+enacted|An\s+Act\s+to|CHAPTER\s+I\b)",
            text[toc_match.end() :],
        )
        if body_start:
            text = text[toc_match.end() + body_start.start() :]

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _DEVANAGARI_LINE_RE.search(stripped):
            continue
        if _NOISE_LINE_RE.match(stripped):
            continue
        cleaned_lines.append(line)

    # Collapse excessive blank lines
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to parse PDF statute files. Install with `pip install pypdf`."
        ) from exc

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _split_exceptions_and_punishment(body: str) -> tuple[str, str, str]:
    """Extract punishment sentence and keep Exception/Explanation/Illustration blocks attached."""
    exceptions = ""
    main_text = body.strip()

    exc_match = _EXCEPTION_SPLIT_RE.search(main_text)
    if exc_match:
        exceptions = main_text[exc_match.start() :].strip()
        main_text = main_text[: exc_match.start()].strip()

    pun_matches = _PUNISHMENT_RE.findall(main_text)
    punishment = " ".join(m.strip() for m in pun_matches)
    return main_text, exceptions, punishment


def _build_section(
    *,
    act: str,
    law_type: LawType,
    section: str,
    title: str,
    raw_body: str,
    chapter: str = "",
    effective_from: str | None = None,
    effective_to: str | None = None,
    categories: list[str] | None = None,
    related: list[str] | None = None,
) -> LawSection:
    main_text, exceptions, punishment = _split_exceptions_and_punishment(raw_body)
    sec_num = section.strip()
    is_active = not bool(_REPEALED_RE.search(f"{title} {raw_body[:160]}"))
    status_note = ""
    if not is_active:
        status_note = "Section marked repealed or omitted in statute text."
    if act.upper() == "IPC" and sec_num in IPC_STATUS_NOTES:
        status_note = IPC_STATUS_NOTES[sec_num]

    cats = (
        categories
        if categories
        else assign_categories(
            title,
            f"{main_text} {exceptions}",
            chapter,
            act=act,
            law_type=law_type,
        )
    )
    rel = related if related is not None else (BNS_RELATED_SEEDS.get(sec_num, []) if act.upper() == "BNS" else [])

    return LawSection(
        act=act.upper(),
        law_type=law_type,
        section=sec_num,
        title=title.strip(),
        text=main_text or raw_body.strip(),
        exceptions=exceptions,
        punishment=punishment,
        chapter=chapter.strip(),
        effective_from=effective_from,
        effective_to=effective_to,
        is_active=is_active,
        status_note=status_note,
        categories=cats,
        related=rel,
    )


class IndianStatuteLoader(StatuteLoader):
    """
    Loads statutory sections from a directory or file (criminal, civil, family, or synthetic).
    """

    def __init__(
        self,
        act: str = "BNS",
        law_type: LawType | None = None,
        effective_from: str | None = None,
        effective_to: str | None = None,
    ) -> None:
        self.act = act.upper()
        reg = STATUTE_REGISTRY.get(self.act, {"law_type": "criminal"})
        inferred_type: LawType = "civil" if reg["law_type"] == "civil" else "criminal"
        self.law_type: LawType = law_type or inferred_type
        self.effective_from = effective_from
        self.effective_to = effective_to

    def load(self, source_path: Path) -> list[LawSection]:
        if not source_path.exists():
            raise FileNotFoundError(f"Statute path does not exist: {source_path}")

        files = (
            [source_path]
            if source_path.is_file()
            else sorted(
                p
                for p in source_path.rglob("*")
                if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".txt", ".md", ".pdf"}
            )
        )

        sections_by_num: dict[str, LawSection] = {}
        for file_path in files:
            for sec in self._load_single_file(file_path):
                sections_by_num[sec.section] = sec

        return list(sections_by_num.values())

    def _load_single_file(self, file_path: Path) -> list[LawSection]:
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            data = json.loads(file_path.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else [data]
            return [self._normalize_dict(item) for item in items]

        if suffix == ".jsonl":
            results: list[LawSection] = []
            for line in file_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    results.append(self._normalize_dict(json.loads(line)))
            return results

        raw_text = (
            _extract_pdf_text(file_path)
            if suffix == ".pdf"
            else file_path.read_text(encoding="utf-8")
        )
        cleaned = clean_statute_text(raw_text)
        return self._parse_text_sections(cleaned, file_path)

    def _normalize_dict(self, item: dict) -> LawSection:
        sec = LawSection.from_dict(
            {
                "act": item.get("act", self.act),
                "law_type": item.get("law_type", self.law_type),
                "effective_from": item.get("effective_from", self.effective_from),
                "effective_to": item.get("effective_to", self.effective_to),
                **item,
            }
        )
        if sec.act == "IPC" and sec.section in IPC_STATUS_NOTES and not sec.status_note:
            sec.status_note = IPC_STATUS_NOTES[sec.section]
        if not sec.categories:
            sec.categories = assign_categories(
                sec.title,
                f"{sec.text} {sec.exceptions}",
                sec.chapter,
                act=sec.act,
                law_type=sec.law_type,
            )
        if not sec.related and sec.act == "BNS":
            sec.related = BNS_RELATED_SEEDS.get(sec.section, [])
        return sec

    def _parse_text_sections(self, raw_text: str, file_path: Path) -> list[LawSection]:
        matches = list(_SECTION_HEADING_RE.finditer(raw_text))
        if len(matches) >= 2:
            parsed: list[LawSection] = []
            for idx, match in enumerate(matches):
                sec_num = match.group(1)
                title = match.group(2).strip(" .:-—–")
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
                body = raw_text[start:end].strip()
                parsed.append(
                    _build_section(
                        act=self.act,
                        law_type=self.law_type,
                        section=sec_num,
                        title=title,
                        raw_body=body,
                        effective_from=self.effective_from,
                        effective_to=self.effective_to,
                    )
                )
            return parsed

        sec_match = re.search(r"(\d+[A-Z]?)", file_path.stem)
        if matches:
            sec_num = matches[0].group(1)
            title = matches[0].group(2).strip(" .:-—–")
            body = raw_text[matches[0].end() :].strip()
        elif sec_match:
            sec_num = sec_match.group(1)
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            title = lines[0][:120] if lines else f"Section {sec_num}"
            body = "\n".join(lines[1:]) if len(lines) > 1 else raw_text.strip()
        else:
            return []

        return [
            _build_section(
                act=self.act,
                law_type=self.law_type,
                section=sec_num,
                title=title,
                raw_body=body,
                effective_from=self.effective_from,
                effective_to=self.effective_to,
            )
        ]
