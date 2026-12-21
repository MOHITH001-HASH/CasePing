"""Section chunking: 1 chunk per section, splitting very long sections by sub-section."""

from __future__ import annotations

import re

from src.models import LawChunk, LawSection

_SUBSECTION_SPLIT_RE = re.compile(r"(?m)(?=^\s*\(\d+\)\s+)")


def chunk_section(section: LawSection, max_chunk_chars: int = 1800) -> list[LawChunk]:
    """
    Create one chunk for normal-length sections; split very long sections by sub-section
    while keeping the parent section number, law_type, and category tags on every chunk.
    Skip repealed/inactive sections from retrieval indexing.
    """
    if not section.is_active:
        return []

    full_body = "\n".join(
        part
        for part in [
            f"[{section.act} ({section.law_type}) Section {section.section}] {section.title}",
            section.text,
            f"Exceptions/Explanations/Illustrations: {section.exceptions}" if section.exceptions else "",
            f"Punishment: {section.punishment}" if section.punishment else "",
        ]
        if part
    )

    if len(full_body) <= max_chunk_chars:
        return [
            LawChunk(
                chunk_id=f"{section.act}:{section.section}:0",
                act=section.act,
                law_type=section.law_type,
                parent_section=section.section,
                subsection_label="full",
                title=section.title,
                text=full_body,
                categories=list(section.categories),
                related=list(section.related),
            )
        ]

    parts = [p.strip() for p in _SUBSECTION_SPLIT_RE.split(section.text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in section.text.split("\n\n") if p.strip()]
    if len(parts) <= 1:
        parts = [section.text[i : i + max_chunk_chars] for i in range(0, len(section.text), max_chunk_chars)]

    chunks: list[LawChunk] = []
    for idx, part in enumerate(parts):
        sub_match = re.match(r"^\((\d+)\)", part)
        sub_label = f"({sub_match.group(1)})" if sub_match else f"part-{idx + 1}"
        chunk_text = f"[{section.act} ({section.law_type}) Section {section.section} {sub_label}] {section.title}\n{part}"
        if idx == len(parts) - 1 and (section.exceptions or section.punishment):
            extras = "\n".join(
                x
                for x in [
                    f"Exceptions/Explanations/Illustrations: {section.exceptions}" if section.exceptions else "",
                    f"Punishment: {section.punishment}" if section.punishment else "",
                ]
                if x
            )
            chunk_text = f"{chunk_text}\n{extras}"

        chunks.append(
            LawChunk(
                chunk_id=f"{section.act}:{section.section}:{idx}",
                act=section.act,
                law_type=section.law_type,
                parent_section=section.section,
                subsection_label=sub_label,
                title=section.title,
                text=chunk_text,
                categories=list(section.categories),
                related=list(section.related),
            )
        )
    return chunks


def chunk_sections(sections: list[LawSection], max_chunk_chars: int = 1800) -> list[LawChunk]:
    """Chunk an entire list of LawSection records."""
    all_chunks: list[LawChunk] = []
    for sec in sections:
        all_chunks.extend(chunk_section(sec, max_chunk_chars=max_chunk_chars))
    return all_chunks
