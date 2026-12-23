"""Second-pass corpus cleaner for data/sections_all_8_acts.jsonl:
- Fixes BNS 318 ('Cheating') vs BNS 319 ('Cheating by personation') and truncated BNS/SRA titles
- Strips remaining single-line BNS margin headings ('Assault.', 'Criminal force.', 'Forgery.', 'Of ...')
- Strips IndiaCode footnotes ('2. Cf. s. 238, infra.', '1. As to suits by minors...') and inline superscripts ('agent2', 'speak3')
- Strips trailing chapter/sub-headings (e.g. 'RECTIFICATION OF INSTRUMENTS' in SRA 25)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "sections_all_8_acts.jsonl"
BNS_TXT_PATH = ROOT / "data" / "criminal" / "bns_2023.txt"
CONS_TXT_PATH = ROOT / "data" / "civil" / "consumer_protection_2019.txt"
LOG_PATH = ROOT / "data" / "cleaning_log_v2.txt"

CONSUMER_34_CURRENCY_NOTE = (
    "DATA CURRENCY NOTE: Section 34(1) of the 2019 Gazette text states Rs. 1 crore, "
    "but under the Consumer Protection (Jurisdiction of the District Commission, the State Commission "
    "and the National Commission) Rules, 2021 (notified 30 Dec 2021), District Commission pecuniary "
    "jurisdiction was revised to value of goods/services paid as consideration not exceeding Rs. 50 lakh."
)

_SMA_OCR_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("T he ", "The "),
    ("Su bject", "Subject"),
    ("lit e", "lite"),
    ("I t ", "It "),
    ("I n ", "In "),
    ("I ndia", "India"),
    ("Marri age", "Marriage"),
    ("Pow ers", "Powers"),
    ("sect ion", "section"),
    ("L a ws", "Laws"),
    ("s avings", "savings"),
    ("Procee dings", "Proceedings"),
    ("procee dings", "proceedings"),
    ("inspecti on", "inspection"),
    ("with in", "within"),
    ("P art", "Part"),
    ("Spe cial", "Special"),
    ("S ubs.", "Subs."),
    ("S o ", "So "),
    ("bet ween", "between"),
    ("ent er", "enter"),
    ("hav ing", "having"),
    ("int erim", "interim"),
    ("m ade", "made"),
    ("fr om", "from"),
    ("f or ", "for "),
    ("a nd ", "and "),
    ("o f ", "of "),
    ("b y ", "by "),
    ("i n ", "in "),
    ("i t ", "it "),
    ("h er ", "her "),
    ("h is ", "his "),
    ("o ne ", "one "),
    ("a t ", "at "),
    ("a n ", "an "),
    ("n ot ", "not "),
    ("Re - marriage", "Re-marriage"),
    (" . ―", ".—"),
    (". ―", ".—"),
    (" .―", ".—"),
    (" , ", ", "),
    ("( ", "("),
    (" )", ")"),
)

_FOOTER_LINE_RE = re.compile(
    r"^(?:\d{1,3}|Sec\.\s*\d+\]|THE\s+GAZETTE\s+OF\s+INDIA.*|\[Part\s+II.*|_+|"
    r"\d+\s+of\s+\d{4}\.|CG-DL-.*|[\u0900-\u097F].*|"
    r"(?:vlk/kkj\.k|EXTRAORDINARY|Hkkx\s+II.*|izkf/kdkj.*|lañ\s+\d+.*|bl\s+Hkkx.*|xxxGID.*|jftLVªh.*))$"
)

_FOOTNOTE_LINE_RE = re.compile(
    r"^(?:"
    r"appointed\s+to\s+prepare\s+a\s+body\s+of\s+substantive\s+law|"
    r"the\s+Report\s+of\s+the\s+Select\s+Committee|"
    r"Supplement,\s+p\.\s*\d+|"
    r"The\s+Tarai\s+of\s+the\s+Province|"
    r"see\s+Gazette\s+of\s+India|"
    r"Scheduled\s+Districts,\s+namely:|"
    r"Pargana\s+Dhalbhum\s+and\s+the\s+Kolhan|"
    r"It\s+has\s+been\s+(?:declared|extended)\s+(?:under|to\s+State\s+of)|"
    r"The\s+Act\s+has\s+been\s+extended\s+to\s+State\s+of|"
    r"Extraordinary,\s+(?:Part|P\s*ar\s*t)\s+II|"
    r"Sikkim\s+on\s+\d+\.\d+\.\d+\s+vide\s+Notification|"
    r"Presidency\s+Small\s+Cause\s+Courts|"
    r"\d+\s*\.\s*(?:1\s*st|Subs\.|Ins\.|Rep\.|Omitted|The\s+words|Cf\.\s*s\.|As\s+to\s+suits\s+by\s+minors|See\s+also)\b"
    r")",
    re.IGNORECASE,
)

# Exact authoritative BNS titles (fixing truncations and BNS 318/319 collision)
_BNS_TITLE_OVERRIDES: dict[str, str] = {
    "3": "General explanations",
    "9": "Limit of punishment of offence made up of several offences",
    "20": "Act of a child under seven years of age",
    "21": "Act of a child above seven and under twelve years of age of immature understanding",
    "25": "Act not intended and not known to be likely to cause death or grievous hurt, done by consent",
    "26": "Act not intended to cause death, done by consent in good faith for person's benefit",
    "55": "Abetment of offence punishable with death or imprisonment for life",
    "56": "Abetment of offence punishable with imprisonment",
    "64": "Punishment for rape",
    "65": "Punishment for rape in certain cases",
    "103": "Punishment for murder",
    "104": "Punishment for murder by life-convict",
    "105": "Punishment for culpable homicide not amounting to murder",
    "107": "Abetment of suicide of child or person of unsound mind",
    "108": "Abetment of suicide",
    "85": "Husband or relative of husband of a woman subjecting her to cruelty",
    "115": "Voluntarily causing hurt",
    "117": "Voluntarily causing grievous hurt",
    "119": "Voluntarily causing hurt or grievous hurt to extort property, or to constrain to an illegal act",
    "120": "Voluntarily causing hurt or grievous hurt to extort confession, or to compel restoration of property",
    "121": "Voluntarily causing hurt or grievous hurt to deter public servant from his duty",
    "122": "Voluntarily causing hurt or grievous hurt on provocation",
    "132": "Assault or criminal force to deter public servant from discharge of his duty",
    "133": "Assault or criminal force with intent to dishonour person, otherwise than on grave provocation",
    "134": "Assault or criminal force in attempt to commit theft of property carried by a person",
    "135": "Assault or criminal force in attempt to wrongfully confine a person",
    "179": "Using as genuine, forged or counterfeit coin, Government stamp, currency-notes or bank-notes",
    "236": "False statement made in declaration which is by law receivable as evidence",
    "305": "Theft in a dwelling house, or means of transportation or place of worship, etc.",
    "315": "Dishonest misappropriation of property possessed by deceased person at the time of his death",
    "316": "Criminal breach of trust",
    "318": "Cheating",
    "319": "Cheating by personation",
    "329": "Criminal trespass and house-trespass",
    "330": "House-trespass and house-breaking",
    "332": "House-trespass in order to commit offence",
    "333": "House-trespass after preparation for hurt, assault or wrongful restraint",
    "334": "Dishonestly breaking open receptacle containing property",
    "337": "Forgery of record of Court or of public register, etc.",
    "339": "Having possession of document described in section 337 or section 338, knowing it to be forged and intending to use it as genuine",
    "340": "Forged document or electronic record and using it as genuine",
    "342": "Counterfeiting device or mark used for authenticating documents described in section 338, or possessing counterfeit marked material",
    "352": "Intentional insult with intent to provoke breach of peace",
    "358": "Repeal and savings",
}

_SRA_TITLE_OVERRIDES: dict[str, str] = {
    "25": "Application of preceding sections to certain awards and testamentary directions to execute settlements",
}

_SINGLE_LINE_MARGIN_NOISE = {
    "Criminal force.",
    "Assault.",
    "Forgery.",
    "Robbery.",
    "Theft.",
    "Cheating.",
    "RECTIFICATION OF INSTRUMENTS",
}


def _extract_bns_margin_phrases(bns_text: str) -> tuple[list[str], list[list[str]]]:
    """Extract raw margin-note blocks and reconstructed full titles from bns_2023.txt."""
    pages = re.split(r"===== SOURCE PAGE \d+ =====", bns_text)[1:]
    raw_blocks: list[list[str]] = []
    titles: list[str] = []

    for p_idx, page in enumerate(pages, 1):
        lines = [ln.rstrip() for ln in page.splitlines()]
        while lines and (not lines[0].strip() or lines[0].strip().isdigit()):
            lines.pop(0)
        while lines and (not lines[-1].strip() or _FOOTER_LINE_RE.match(lines[-1].strip())):
            lines.pop()

        if p_idx == 1:
            cut = next((i for i, ln in enumerate(lines) if "vlk/kkj.k" in ln or "EXTRAORDINARY" in ln), len(lines))
            lines = lines[:cut]

        i = len(lines) - 1
        while i >= 0:
            s = lines[i].strip()
            if not s or len(s) > 45:
                break
            if re.match(r"^(?:\d+\.|CHAPTER\b|Of\s+[a-z]|Explanation|Illustration|Provided\b|\(\d+\)|\([a-z]+\))", s):
                break
            i -= 1

        margin_start = i + 1
        while 0 < margin_start < len(lines):
            prev = lines[margin_start - 1].strip()
            curr = lines[margin_start].strip()
            if (prev and prev[-1] not in ".:;—–" and len(prev) > 45) or (curr and curr[0].islower()):
                margin_start += 1
            else:
                break

        margin = [ln.strip() for ln in lines[margin_start:] if ln.strip() and not ln.strip().startswith("CG-DL")]
        if not margin:
            continue
        raw_blocks.append(margin)

        buf: list[str] = []
        for m in margin:
            if m.endswith("-") and not m.endswith("—"):
                if m.lower().startswith(("house-", "sub-", "co-", "non-", "re-", "self-", "semi-", "ex-")):
                    buf.append(m)
                else:
                    buf.append(m[:-1])
            else:
                buf.append(m + " ")
            if m.endswith("."):
                title = re.sub(r"\s+", " ", "".join(buf)).strip().rstrip(".")
                if title:
                    titles.append(title)
                buf = []

    return titles, raw_blocks


def _strip_margin_blocks_from_text(text: str, raw_blocks: list[list[str]]) -> tuple[str, bool]:
    """Remove contiguous margin-note line blocks embedded inside BNS section text."""
    lines = text.splitlines()
    changed = False

    phrases: list[list[str]] = []
    for block in raw_blocks:
        cur: list[str] = []
        for line in block:
            cur.append(line.strip())
            if line.strip().endswith("."):
                if len(cur) >= 2:
                    phrases.append(cur)
                cur = []
        if len(cur) >= 2:
            phrases.append(cur)

    phrases.sort(key=len, reverse=True)
    stripped_lines = [ln.strip() for ln in lines]

    keep = [True] * len(lines)
    for phrase in phrases:
        plen = len(phrase)
        for idx in range(0, len(lines) - plen + 1):
            if not all(keep[idx : idx + plen]):
                continue
            if stripped_lines[idx : idx + plen] == phrase:
                for k in range(idx, idx + plen):
                    keep[k] = False
                changed = True

    new_lines = [ln for ln, k in zip(lines, keep) if k]
    return "\n".join(new_lines), changed


_TRUNCATED_SINGLE_WORDS = {
    "Criminal",
    "Sexual",
    "Culpable",
    "Causing",
    "Concealing",
    "Abetment",
    "Punishment",
    "Central",
    "Proceedings",
    "Designation",
    "Appeal",
    "Establishment",
    "Appointment",
    "Investigation",
    "Communication",
    "Harbouring",
    "Preparation",
    "Counterfeiting",
    "Resistance",
    "Sale",
    "Illegal",
    "Wearing",
    "Public servant",
}


def _is_trailing_all_caps_heading(line: str) -> bool:
    s = line.strip()
    if len(s) < 6:
        return False
    if "SCHEDULE" in s and len(s) <= 20:
        return False
    if not any(c.isalpha() for c in s):
        return False
    # Handle OCR-spaced uppercase headings like 'R ESTITUTION OF CONJUGAL RIGHTS'
    return s == s.upper() and not s.endswith((";", "—", "–"))


def _clean_record_text(rec: dict, bns_blocks: list[list[str]], cons_blocks: list[list[str]]) -> tuple[str, bool]:
    text = rec["text"]
    orig = text

    if rec["act"] == "BNS" and bns_blocks:
        text, _ = _strip_margin_blocks_from_text(text, bns_blocks)
    elif rec["act"] == "CONSUMER_2019" and cons_blocks:
        text, _ = _strip_margin_blocks_from_text(text, cons_blocks)

    kept: list[str] = []
    skip_presidency_cont = False
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            skip_presidency_cont = False
            kept.append("")
            continue
        if skip_presidency_cont:
            if s.endswith(("s. 32.", "infra.")) or "Presidency Small Cause" in s:
                continue
            skip_presidency_cont = False
        if _FOOTER_LINE_RE.match(s):
            continue
        if re.match(r"^\d{1,2}-\d{1,2}-\d{4}\)\.?$", s):
            continue
        if _FOOTNOTE_LINE_RE.match(s):
            if "As to suits by minors" in s:
                skip_presidency_cont = True
            continue
        if s in _SINGLE_LINE_MARGIN_NOISE:
            continue
        if re.match(r"^Of\s{1,3}[a-z].*property$", s) and rec["act"] == "BNS":
            continue
        # Remove inline trailing single-line margin labels stuck on the end of a sentence
        ln = re.sub(r"\s+(?:Criminal\s+force\.\s*Assault\.|Assault\.|Forgery\.)$", "", ln)
        kept.append(ln)

    # Strip trailing ALL-CAPS chapter/part headings and printer footers across all 8 Acts
    while kept:
        last = kept[-1].strip()
        if not last:
            kept.pop()
            continue
        if _is_trailing_all_caps_heading(last):
            kept.pop()
            continue
        break

    cleaned = "\n".join(kept)

    if rec["act"] == "SMA_1954":
        for src, dst in _SMA_OCR_REPLACEMENTS:
            cleaned = cleaned.replace(src, dst)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

    # Clean IndiaCode inline superscript footnote markers in Contract Act s. 17
    if rec["act"] == "CONTRACT_1872" and rec["section"] == "17":
        cleaned = cleaned.replace("by his agent2,", "by his agent,").replace("to speak3,", "to speak,")

    # Clean trailing repealed-partnership stubs stuck on CONTRACT_1872 238
    if rec["act"] == "CONTRACT_1872" and rec["section"] == "238":
        cut = cleaned.find("239. [")
        if cut != -1:
            cleaned = cleaned[:cut].strip()

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, (cleaned != orig)


def _is_truncated_title(title: str) -> bool:
    t = title.strip()
    if not t:
        return False
    tl = t.lower()
    if tl.endswith((" of", " or", " in", " as", " to", " by", " for", " and", " the", " a", ",")):
        return True
    return t in _TRUNCATED_SINGLE_WORDS


def _resolve_truncated_title(old_title: str, rec_text: str, titles_by_word: dict[str, list[str]]) -> str | None:
    first_word = old_title.split()[0].lower()
    prefix = old_title.lower().rstrip(".,")
    candidates = list(
        dict.fromkeys(
            cand
            for cand in titles_by_word.get(first_word, [])
            if cand.lower().startswith(prefix) and len(cand) > len(old_title)
        )
    )
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    if not _is_truncated_title(old_title):
        return None
    body_words = set(re.findall(r"[a-z]{3,}", rec_text[:550].lower()))
    return max(candidates, key=lambda c: len(set(re.findall(r"[a-z]{3,}", c.lower())) & body_words))


def main() -> None:
    bns_txt = BNS_TXT_PATH.read_text(encoding="utf-8")
    bns_titles, bns_blocks = _extract_bns_margin_phrases(bns_txt)
    cons_txt = CONS_TXT_PATH.read_text(encoding="utf-8")
    cons_titles, cons_blocks = _extract_bns_margin_phrases(cons_txt)

    bns_by_word: dict[str, list[str]] = {}
    for t in bns_titles:
        if t.split():
            bns_by_word.setdefault(t.split()[0].lower(), []).append(t)

    cons_by_word: dict[str, list[str]] = {}
    for t in cons_titles:
        if t.split():
            cons_by_word.setdefault(t.split()[0].lower(), []).append(t)

    records = [json.loads(line) for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    logs: list[str] = []

    for rec in records:
        act = rec["act"]
        sec = rec["section"]

        new_text, text_changed = _clean_record_text(rec, bns_blocks, cons_blocks)
        if text_changed:
            rec["text"] = new_text
            logs.append(f"{act} {sec}: cleaned margin/footer/OCR/heading noise from text")

        if act == "BNS":
            old_title = (rec.get("title") or "").strip()
            if sec in _BNS_TITLE_OVERRIDES:
                new_title = _BNS_TITLE_OVERRIDES[sec]
                if new_title != old_title:
                    rec["title"] = new_title
                    logs.append(f"BNS {sec}: title '{old_title}' -> '{new_title}'")
            elif old_title:
                resolved = _resolve_truncated_title(old_title, rec["text"], bns_by_word)
                if resolved and resolved != old_title:
                    rec["title"] = resolved
                    logs.append(f"BNS {sec}: title '{old_title}' -> '{resolved}'")
        elif act == "CONSUMER_2019":
            old_title = (rec.get("title") or "").strip()
            if old_title:
                resolved = _resolve_truncated_title(old_title, rec["text"], cons_by_word)
                if resolved and resolved != old_title:
                    rec["title"] = resolved
                    logs.append(f"CONSUMER_2019 {sec}: title '{old_title}' -> '{resolved}'")
            if sec == "34" and rec.get("status_note") != CONSUMER_34_CURRENCY_NOTE:
                rec["status_note"] = CONSUMER_34_CURRENCY_NOTE
                logs.append("CONSUMER_2019 34: added 2021 Rules pecuniary jurisdiction note")
        elif act == "SMA_1954":
            old_title = (rec.get("title") or "").strip()
            m_hdr = re.match(r"^\s*\d+[A-Z]?\.\s*(.+?)\s*\.\s*[―—-]", rec["text"])
            if m_hdr:
                new_title = re.sub(r"\s+", " ", m_hdr.group(1)).strip()
                if new_title and new_title != old_title:
                    rec["title"] = new_title
                    logs.append(f"SMA_1954 {sec}: title '{old_title}' -> '{new_title}'")
        elif act == "SPECIFIC_RELIEF_1963" and sec in _SRA_TITLE_OVERRIDES:
            old_title = (rec.get("title") or "").strip()
            new_title = _SRA_TITLE_OVERRIDES[sec]
            if new_title != old_title:
                rec["title"] = new_title
                logs.append(f"SPECIFIC_RELIEF_1963 {sec}: title '{old_title}' -> '{new_title}'")

        exc = (rec.get("exceptions") or "").strip()
        if exc:
            probe = re.sub(r"\s+", " ", exc)[:50]
            norm_text = re.sub(r"\s+", " ", rec["text"])
            if probe and probe in norm_text:
                rec["exceptions"] = ""
                logs.append(f"{act} {sec}: cleared duplicate exceptions overlapping text")

        if rec.get("punishment"):
            rec["punishment"] = ""
            logs.append(f"{act} {sec}: cleared stitched punishment field")

    with CORPUS_PATH.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    LOG_PATH.write_text(f"Total records: {len(records)}, cleaning actions: {len(logs)}\n" + "\n".join(logs) + "\n", encoding="utf-8")
    print(f"Re-cleaned {len(records)} records with {len(logs)} updates. Log -> {LOG_PATH}")


if __name__ == "__main__":
    main()
