"""Step 8: Export concise, lawyer-ready CaseNote to PDF/Markdown + separate debug log."""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path

from src.models import CaseNote, VerifiedSection

_STATUS_ORDER = {"applies": 0, "needs_more_information": 1, "background": 2, "does_not_apply": 3}

_ILLUST_BLOCK_RE = re.compile(
    r"(?ims)(?:^|\n)\s*Illustrations?\.?\s*\n.*?(?=\n\s*(?:\(\d+[A-Z]?\)|Explanation\b|Provided\b)|\Z)"
)
_NL_COLLAPSE_RE = re.compile(r"\n{3,}")
_LEADIN_NL_RE = re.compile(r"\s*\n\s*")
_PAREN_SUB_RE = re.compile(r"\((\d+[A-Z]?)\)")
_BARE_SUB_RE = re.compile(r"^\s*(\d+[A-Z]?)\s*$", re.IGNORECASE)
_CLAUSE_FIND_RE = re.compile(r"\(([a-z]{1,3})\)")
_FIRST_CLAUSE_RE = re.compile(r"(?m)^[ \t]*(?:\d+\[)?\([a-z]{1,3}\)\s+")
_JOIN_INLINE_NL_RE = re.compile(r"(?<!\n)\n(?!\n|\(\d+|\([a-z]+|\d+\[\(|Explanation|Provided)")


@functools.lru_cache(maxsize=128)
def _compiled_sub_re(sub_num: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?ms)(?:^|\n)[ \t]*(?:\d+[A-Z]?\.\s*(?:[^\n]{{0,120}}?[—–-]\s*)?)?(?:\d+\[)?(?P<blk>\({re.escape(sub_num)}\)\s+.*?)(?=\n[ \t]*(?:\d+\[)?\(\d+[A-Z]?\)\s+|\Z)"
    )


@functools.lru_cache(maxsize=128)
def _compiled_clause_re(cl: str, is_roman: bool) -> re.Pattern[str]:
    stop_pat = r"\([a-z]{1,3}\)" if is_roman else r"\((?!i+\)|iv\)|v\)|vi+\))[a-z]{1,3}\)"
    return re.compile(
        rf"(?ms)^[ \t]*(?:\d+\[)?\({re.escape(cl)}\)\s+.*?(?=\n[ \t]*(?:\d+\[)?{stop_pat}\s+|\n[ \t]*(?:Explanation|Provided)\b|\Z)"
    )

_FONT_CANDIDATES = (
    (
        "CaseFont",
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\segoeuii.ttf"),
    ),
    (
        "CaseFont",
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\ariali.ttf"),
    ),
    (
        "CaseFont",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
    ),
)


def _strip_illustrations(text: str) -> str:
    """Remove Illustrations blocks inside a section/excerpt without eating subsequent numbered sub-sections."""
    cleaned = _ILLUST_BLOCK_RE.sub("\n", text)
    return _NL_COLLAPSE_RE.sub("\n\n", cleaned).strip()


def _clean_lead_in(text: str) -> str:
    return _LEADIN_NL_RE.sub(" ", text).strip()


def extract_relevant_excerpt(
    section_text: str,
    relevant_subsection: str = "",
    *,
    include_illustrations: bool = False,
) -> str:
    """
    Extract the cited sub-section/clause with its FULL lead-in
    (e.g. '351(3)', '5', '305(a)', '309(6)', '13(1)(ia)', '16(c)', '35(1)(a)'),
    splitting ONLY on line-start boundaries so mid-sentence references like
    'sub-section (1) of section 122' never truncate the text.
    """
    raw = section_text.strip()
    sub_num: str | None = None
    clauses: list[str] = []

    if relevant_subsection:
        m_paren = _PAREN_SUB_RE.search(relevant_subsection)
        if m_paren:
            sub_num = m_paren.group(1)
        elif _BARE_SUB_RE.match(relevant_subsection):
            sub_num = relevant_subsection.strip()
        clauses = list(dict.fromkeys(_CLAUSE_FIND_RE.findall(relevant_subsection)))

    excerpt = raw
    if sub_num:
        match = _compiled_sub_re(sub_num).search(raw)
        if match:
            excerpt = match.group("blk").strip()

    # Narrow to cited letter/roman clause(s) while ALWAYS preserving the full lead-in
    if clauses:
        first_cl = _FIRST_CLAUSE_RE.search(excerpt)
        if first_cl:
            lead_in = _clean_lead_in(excerpt[: first_cl.start()])
            extracted_clauses: list[str] = []
            for cl in clauses:
                # If single letter clause contains nested roman sub-clauses (e.g. 35(1)(a) -> (i), (ii)),
                # stop only at the next letter clause (not nested (i)/(ii)/(iii)/(iv)/(v)), unless cl itself is roman.
                is_roman = cl in {"i", "ii", "iii", "iv", "v", "vi", "vii", "ia", "ib", "ic", "iia", "iiia"}
                cl_match = _compiled_clause_re(cl, is_roman).search(excerpt[first_cl.start() :])
                if cl_match:
                    extracted_clauses.append(cl_match.group(0).strip())
            if extracted_clauses:
                excerpt = "\n".join(part for part in [lead_in, *extracted_clauses] if part)

    final_text = excerpt if include_illustrations else _strip_illustrations(excerpt)
    return _JOIN_INLINE_NL_RE.sub(" ", final_text).strip()


def _safe_latin1(text: str) -> str:
    """Fallback sanitizer only when no system Unicode TTF font is available."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
        "\u20b9": "Rs. ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _group_visible_sections_by_module(
    sections: list[VerifiedSection],
) -> list[tuple[str, list[VerifiedSection]]]:
    """Return only lawyer-facing sections (hide 'does_not_apply' from the note)."""
    groups: list[tuple[str, list[VerifiedSection]]] = []
    for module_key, heading in (
        ("criminal", "Criminal Sections"),
        ("civil", "Civil Sections"),
        ("family", "Family / Divorce Sections"),
    ):
        items = [s for s in sections if s.module == module_key and s.status != "does_not_apply"]
        if items:
            items.sort(key=lambda s: _STATUS_ORDER.get(s.status, 9))
            groups.append((heading, items))
    return groups


def render_case_note_markdown(
    note: CaseNote,
    *,
    include_illustrations: bool = False,
) -> str:
    """Render a concise lawyer-review CaseNote (omitting does_not_apply noise)."""
    acts_str = ", ".join(p.act for p in note.law_selection.selected_acts) or "NONE SELECTED"
    lines: list[str] = [
        f"# CasePing Case Note: {note.case_id}",
        "",
        f"> **{note.disclaimer}**",
    ]
    if note.civil_disclaimer:
        lines.extend(["", f"> **{note.civil_disclaimer}**"])

    lines.extend(
        [
            "",
            "## 1. Governing Statutes & Review Flags",
            f"- **Selected Acts:** {acts_str}",
            f"- **Human Review Flagged:** {'YES' if note.law_selection.needs_human_review else 'No'}",
        ]
    )
    for plan in note.law_selection.selected_acts:
        lines.append(f"- **{plan.act} ({plan.module}):** {plan.reason}")
        for w in plan.warnings:
            lines.append(f"  - **Coverage / Notice:** {w}")
    for r in note.law_selection.review_reasons:
        lines.append(f"- **Review Flag:** {r}")
    if note.law_selection.missing_info_questions:
        lines.append("- **Clarifying Questions Needed Before Searching:**")
        for q in note.law_selection.missing_info_questions:
            lines.append(f"  - {q}")

    lines.extend(
        [
            "",
            "## 2. Case Summary",
            note.extraction.summary or "(No summary extracted)",
            f"- **People:** {', '.join(note.extraction.people) or 'N/A'}",
            f"- **Dates:** {', '.join(note.extraction.dates) or 'N/A'}",
            f"- **Places:** {', '.join(note.extraction.places) or 'N/A'}",
            f"- **Keywords:** {', '.join(note.extraction.keywords) or 'N/A'}",
            f"- **Relief Sought:** {', '.join(note.extraction.relief_sought) or 'N/A'}",
            "",
            "## 3. Applicable & Review Sections",
        ]
    )

    visible_groups = _group_visible_sections_by_module(note.verified_sections)
    if not visible_groups:
        lines.append("_No applicable sections confirmed._")

    for heading, items in visible_groups:
        lines.append(f"### {heading}")
        for sec in items:
            sub_label = f" ({sec.relevant_subsection})" if sec.relevant_subsection else ""
            lines.append(
                f"#### {sec.act} Section {sec.section}{sub_label} — {sec.title} [{sec.status.upper()}]"
            )
            if sec.supporting_quote and (sec.quote_verified or sec.status != "background"):
                lines.append(
                    f'- **Supporting Quote ({"verified" if sec.quote_verified else "unverified"}):** "{sec.supporting_quote}"'
                )
            lines.append(f"- **Reasoning:** {sec.reason}")
            if sec.status_note:
                lines.append(f"- **Status Warning:** {sec.status_note}")
            if sec.equivalent_other_act:
                eq_str = ", ".join(
                    f"{e['act']} {e['section']}" + (f" ({e['notes']})" if e.get("notes") else "")
                    for e in sec.equivalent_other_act
                )
                lines.append(f"- **Corresponding Section (Other Code):** {eq_str}")
            if sec.ingredients and sec.status != "background":
                lines.append("- **Ingredients:**")
                for ing in sec.ingredients:
                    lines.append(f"  - [{ing.status}] {ing.ingredient} — {ing.evidence}")
            excerpt = extract_relevant_excerpt(
                sec.section_text,
                sec.relevant_subsection,
                include_illustrations=include_illustrations,
            )
            if sec.status == "background" and len(excerpt) > 350:
                excerpt = excerpt[:350].rsplit(" ", 1)[0] + "..."
            lines.append(f"- **Relevant Statutory Text (from DB):** {excerpt}")
            if sec.exceptions:
                lines.append(f"- **Exceptions:** {sec.exceptions}")
            if sec.guardrail_notes:
                lines.append(f"- **Guardrail Notes:** {'; '.join(sec.guardrail_notes)}")
            lines.append("")

    excluded_count = sum(1 for s in note.verified_sections if s.status == "does_not_apply")
    if excluded_count:
        lines.append(
            f"_({excluded_count} non-applicable candidate sections were excluded from this note and saved to the debug log.)_"
        )

    return "\n".join(lines)


def save_debug_log(note: CaseNote, debug_path: Path) -> Path:
    """Save excluded ('does_not_apply') and flagged sections to a separate JSON debug log."""
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": note.case_id,
        "selected_acts": [p.act for p in note.law_selection.selected_acts],
        "review_reasons": note.law_selection.review_reasons,
        "guardrail_rejected_or_flagged": note.rejected_or_flagged,
        "does_not_apply_sections": [
            {
                "act": s.act,
                "section": s.section,
                "title": s.title,
                "reason": s.reason,
            }
            for s in note.verified_sections
            if s.status == "does_not_apply"
        ],
    }
    debug_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return debug_path


def _configure_unicode_font(pdf) -> tuple[str, bool]:
    """Register a Windows Unicode TTF font so ₹ and em-dashes render natively; return (family, is_unicode)."""
    for family, reg, bold, ital in _FONT_CANDIDATES:
        if reg.exists() and bold.exists() and ital.exists():
            pdf.add_font(family, "", str(reg))
            pdf.add_font(family, "B", str(bold))
            pdf.add_font(family, "I", str(ital))
            return family, True
    return "Helvetica", False


def _pdf_block(
    pdf,
    height: float,
    text: str,
    *,
    is_unicode: bool,
    border: int = 0,
    fill: bool = False,
) -> None:
    """Write word-wrapped paragraphs at left margin across full effective page width (no mid-word splits)."""
    pdf.set_x(pdf.l_margin)
    clean_text = text if is_unicode else _safe_latin1(text)
    # Break only oversized unbroken tokens > 60 chars so normal words never split mid-word
    pdf.multi_cell(
        pdf.epw,
        height,
        clean_text,
        border=border,
        fill=fill,
    )


def export_case_note_pdf(
    note: CaseNote,
    output_path: Path,
    *,
    include_illustrations: bool = False,
) -> Path:
    """Write a concise, word-wrapped, Unicode-capable PDF case note for lawyer review."""
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise ImportError(
            "fpdf2 is required for PDF export. Install with `pip install fpdf2`."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    font_family, is_unicode = _configure_unicode_font(pdf)
    pdf.add_page()

    pdf.set_font(font_family, "B", 15)
    _pdf_block(pdf, 9, f"CasePing Case Note: {note.case_id}", is_unicode=is_unicode)

    pdf.set_fill_color(255, 243, 205)
    pdf.set_font(font_family, "B", 9.5)
    _pdf_block(pdf, 5.5, note.disclaimer, is_unicode=is_unicode, border=1, fill=True)
    if note.civil_disclaimer:
        pdf.ln(2)
        pdf.set_fill_color(224, 242, 254)
        _pdf_block(pdf, 5, note.civil_disclaimer, is_unicode=is_unicode, border=1, fill=True)
    pdf.ln(3)

    pdf.set_font(font_family, "B", 12)
    _pdf_block(pdf, 7, "1. Governing Law Selection", is_unicode=is_unicode)
    pdf.set_font(font_family, "", 9.5)
    acts_str = ", ".join(p.act for p in note.law_selection.selected_acts) or "UNDECIDED"
    _pdf_block(
        pdf,
        5,
        f"Acts: {acts_str} | Human Review Required: {'YES' if note.law_selection.needs_human_review else 'No'}",
        is_unicode=is_unicode,
    )
    for plan in note.law_selection.selected_acts:
        _pdf_block(pdf, 5, f"- {plan.act} ({plan.module}): {plan.reason}", is_unicode=is_unicode)
        for w in plan.warnings:
            _pdf_block(pdf, 4.8, f"  Note: {w}", is_unicode=is_unicode)
    for reason in note.law_selection.review_reasons:
        _pdf_block(pdf, 5, f"- Review Flag: {reason}", is_unicode=is_unicode)
    for q in note.law_selection.missing_info_questions:
        _pdf_block(pdf, 5, f"- Missing Info Question: {q}", is_unicode=is_unicode)
    pdf.ln(2.5)

    pdf.set_font(font_family, "B", 12)
    _pdf_block(pdf, 7, "2. Case Summary", is_unicode=is_unicode)
    pdf.set_font(font_family, "", 9.5)
    _pdf_block(pdf, 5, note.extraction.summary or "(No summary)", is_unicode=is_unicode)
    _pdf_block(
        pdf,
        5,
        f"People: {', '.join(note.extraction.people) or 'N/A'}\n"
        f"Dates: {', '.join(note.extraction.dates) or 'N/A'}\n"
        f"Places: {', '.join(note.extraction.places) or 'N/A'}\n"
        f"Keywords: {', '.join(note.extraction.keywords) or 'N/A'}\n"
        f"Relief Sought: {', '.join(note.extraction.relief_sought) or 'N/A'}",
        is_unicode=is_unicode,
    )
    pdf.ln(2.5)

    pdf.set_font(font_family, "B", 12)
    _pdf_block(pdf, 7, "3. Applicable & Review Sections", is_unicode=is_unicode)

    for heading, items in _group_visible_sections_by_module(note.verified_sections):
        pdf.set_font(font_family, "B", 11)
        _pdf_block(pdf, 6.5, heading, is_unicode=is_unicode)
        for sec in items:
            sub_label = f" ({sec.relevant_subsection})" if sec.relevant_subsection else ""
            pdf.set_font(font_family, "B", 10)
            _pdf_block(
                pdf,
                5.5,
                f"{sec.act} Section {sec.section}{sub_label} — {sec.title} [{sec.status.upper()}]",
                is_unicode=is_unicode,
            )
            pdf.set_font(font_family, "", 9.5)
            if sec.supporting_quote and (sec.quote_verified or sec.status != "background"):
                q_flag = "VERIFIED" if sec.quote_verified else "UNVERIFIED"
                _pdf_block(
                    pdf,
                    5,
                    f'Supporting Quote ({q_flag}): "{sec.supporting_quote}"',
                    is_unicode=is_unicode,
                )
            _pdf_block(pdf, 5, f"Reason: {sec.reason}", is_unicode=is_unicode)
            if sec.status_note:
                pdf.set_font(font_family, "B", 9)
                _pdf_block(pdf, 4.5, f"Status Warning: {sec.status_note}", is_unicode=is_unicode)
                pdf.set_font(font_family, "", 9.5)
            if sec.equivalent_other_act:
                eq_str = ", ".join(f"{e['act']} {e['section']}" for e in sec.equivalent_other_act)
                _pdf_block(pdf, 5, f"Other Code Reference: {eq_str}", is_unicode=is_unicode)
            if sec.ingredients and sec.status != "background":
                ing_lines = "; ".join(f"[{i.status}] {i.ingredient}" for i in sec.ingredients)
                _pdf_block(pdf, 4.8, f"Ingredients: {ing_lines}", is_unicode=is_unicode)

            excerpt = extract_relevant_excerpt(
                sec.section_text,
                sec.relevant_subsection,
                include_illustrations=include_illustrations,
            )
            if sec.status == "background" and len(excerpt) > 350:
                excerpt = excerpt[:350].rsplit(" ", 1)[0] + "..."
            pdf.set_font(font_family, "I", 8.8)
            _pdf_block(pdf, 4.4, f"Statutory Text (DB): {excerpt}", is_unicode=is_unicode)
            if sec.exceptions:
                _pdf_block(pdf, 4.4, f"Exceptions: {sec.exceptions}", is_unicode=is_unicode)
            pdf.ln(2)

    excluded_count = sum(1 for s in note.verified_sections if s.status == "does_not_apply")
    if excluded_count:
        pdf.set_font(font_family, "I", 8.5)
        _pdf_block(
            pdf,
            4.5,
            f"Note: {excluded_count} non-applicable candidate sections were omitted from this lawyer note (saved to debug log).",
            is_unicode=is_unicode,
        )

    pdf.output(str(output_path))
    return output_path
