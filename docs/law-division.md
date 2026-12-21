# CasePing data organization

The searchable legal corpus is `data/sections_all_8_acts.jsonl`; each section is stored once, with topic categories as tags. Use this as the canonical section dataset. The old `data/subdivided/` tree contained duplicate per-Act JSONL files and full-text topic/section copies and is being retired.

Source PDFs and page-preserving text extracts are grouped by legal area under `data/civil/`, `data/criminal/`, `data/family/`, and `data/extra/`. Extra sources include CPC, Divorce Act, Shariat Act, Uttarakhand code, and the BNS handbook. The Uttarakhand extraction is incomplete. `data/cleaning_log.txt` documents data corrections. The corpus remains a draft for human legal review.
