# CasePing legal data

`sections_all_8_acts.jsonl` is the single canonical section corpus: 1,570 unique records across eight Acts, with 1,482 active sections. Section categories are tags in the records. Do not ingest the old duplicate per-Act JSONL or topic text outputs from the former `subdivided/` directory.

The statutory source PDFs and their page-preserving `.txt` extractions are grouped in `civil/`, `criminal/`, `family/`, and `extra/`. The CPC, Divorce Act, Shariat Act, Uttarakhand code, and BNS handbook are reference sources in `extra/`. `cases/` and `synthetic_law/` are separate project fixtures. `processed/` contains rebuildable runtime indexes/storage.

`cleaning_log.txt` records the 77 corrections applied to the section corpus, including the recovered IPC boundaries and IPC 17, corrected active flags, removed page/chapter material, and the Special Marriage First Schedule record. The corpus is still a draft for human legal review; OCR spacing may remain. The embedding and reranker have not been run against it here.
