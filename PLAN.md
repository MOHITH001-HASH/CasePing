# CasePing: Full Engineering Plan & Setup Guide (Criminal, Civil & Family Law)

> **Goal:** Build a modular, replaceable-law RAG system covering **criminal**, **civil**, and **family** case files that returns applicable sections with verbatim supporting quotes, ingredient checks, IPC↔BNS cross-references, and a lawyer-review PDF case note.

---

## 1. Scope & Statutes (First Version)

### Criminal Law (`law_type = "criminal"`)
- **Indian Penal Code, 1860 (`IPC`)** — Sections 1–511; applies to offences **before 1 July 2024**.
  - **IPC status notes:** Code automatically attaches a judicial status flag to **IPC 497** (adultery, struck down by Supreme Court in 2018) and **IPC 377** (limited by Supreme Court in 2018).
- **Bharatiya Nyaya Sanhita, 2023 (`BNS`)** — 358 sections; applies to offences **on or after 1 July 2024**.
- Unclear dates or continuing offences spanning `2024-07-01` are flagged for human review.

### Civil Law (`law_type = "civil"`)
Build Contract and Specific Relief first, then Consumer Protection and Transfer of Property:
1. **Indian Contract Act, 1872 (`CONTRACT_1872`)** — Breach, validity of agreements, damages (mark repealed sections `is_active = false`).
2. **Specific Relief Act, 1963 (`SPECIFIC_RELIEF_1963`)** — Specific performance, injunctions (amended from **1 October 2018**; flag pre-`2018-10-01` contracts for review).
3. **Consumer Protection Act, 2019 (`CONSUMER_2019`)** — Defective goods, poor service, unfair trade practice (in force from **20 July 2020**; flag earlier disputes for review).
4. **Transfer of Property Act, 1882 (`TPA_1882`)** — Sale, mortgage, lease, gift.

> **Mandatory Civil Disclaimer:** Limitation and procedure are **not** checked (Limitation Act, Code of Civil Procedure). Every civil case note must state this explicitly.

### Family Law Module (`law_type = "civil"`, `module = "family"`)
- **Hindu Marriage Act, 1955 (`HMA_1955`)** — Hindu, Buddhist, Jain, and Sikh marriages.
- **Special Marriage Act, 1954 (`SMA_1954`)** — Civil registration marriages, including interfaith.
- **Strict rules:**
  - Extract `marriage_type`, `religion` (where relevant), `state`, `marriage_date`, and `grounds` **before searching**.
  - If required details are missing, **ask the user — never guess from names**.
  - Flag **Uttarakhand** (own code) and uncovered personal/special laws (**Divorce Act 1869**, **Parsi**, **Muslim** personal laws, state codes).
  - If cruelty under **BNS 85 / IPC 498A** appears in a divorce file, show it separately as a **criminal** section alongside civil divorce grounds.

---

## 2. Architecture Overview (8-Step Pipeline)

1. **Case file or record**
2. **Summarise facts, parties, key dates, relief sought, and family metadata (LLM)**
3. **Mark law type (`criminal`, `civil`, `family`, or mix); pick Acts and apply date rules (Code)**
4. **Search each fact:** its predicted categories + `general` + smaller global search across all sections (BM25 + Dense Embeddings)
5. **Merge, rerank (`bge-reranker-v2-m3`), and follow `related` links**
6. **LLM checks each candidate** (with exceptions/illustrations/explanations & ingredient check)
7. **Deterministic Code Guardrails:** reject unretrieved section numbers, verify verbatim quotes exist in the case file, pull canonical text straight from SQLite, attach IPC/BNS status notes & IPC↔BNS mapping, and attach civil limitation/CPC notice
8. **PDF Case Note** — Separate criminal, civil, and family sections, marked **"For Lawyer Review — Not Legal Advice"**

---

## 3. Data Folder Layout

```text
data/
├── sections_all_8_acts.jsonl          # single corrected section corpus; topic categories are tags
├── cleaning_log.txt                   # recorded cleanup history
├── criminal/                          # IPC, BNS, and BNS handbook reference
├── civil/                             # Contract, Specific Relief, TPA, Consumer Protection, CPC reference
├── family/                            # HMA, SMA, Divorce Act, Shariat Act
├── extra/                              # Uttarakhand code and reference materials
├── cases/                              # criminal, civil, family, and mixed case fixtures
├── synthetic_law/                     # invented law sections for retrieval guardrail checks
└── processed/                         # generated JSONL, SQLite DB, BM25 pickles, Chroma store
```

### Canonical Section Record Schema

```json
{
  "act": "BNS",
  "law_type": "criminal",
  "section": "309",
  "title": "Robbery",
  "text": "...",
  "exceptions": "...",
  "punishment": "...",
  "effective_from": "2024-07-01",
  "effective_to": null,
  "is_active": true,
  "status_note": "",
  "categories": ["theft_robbery", "hurt_assault"],
  "related": ["303", "308", "115"]
}
```

---

## 4. Four-Stage Build Plan & Exit Criteria

Build a thin end-to-end version first using **5 property-offence cases**, then add **Contract + Specific Relief**, then **Consumer Protection + Transfer of Property**, and **Family Law** last.

- **Stage 1 (Data):** Load IPC & BNS first (clean headers, footnotes, Hindi text, side headings, contents lists before splitting; keep explanations/illustrations/exceptions with their section). Done when all 358 BNS sections are loaded and 20 spot-checked IPC & BNS sections match the PDFs.
- **Stage 2 (Storage):** 1 chunk per section (split only long sections by sub-section keeping parent number). Store in SQLite + Chroma + BM25. Done when `"dishonestly taking movable property"` returns theft near the top.
- **Stage 3 (Answer):** Extract facts, law types, dates; run hybrid search + rerank + graph expand + verification + code guardrails + PDF export. Done when a mixed case (break-in, theft, assault, threat) produces a verified PDF case note.
- **Stage 4 (Testing):** Split cases 2/3 tuning, 1/3 unseen. Report **criminal, civil, and family scores separately** (Retrieval Recall, Final Precision, Final Recall) plus mixed cases and the made-up law test.

