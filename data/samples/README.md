# Sample Case Files for Manual Testing

Use these plain `.txt` files to test **CasePing** via the CLI (`scripts/run_case.py`) or the Web UI (`src/web/app.py`).

| File | Scenario | What to Verify |
| --- | --- | --- |
| `sample_01_bns_robbery_housebreak.txt` | Night break-in, jewellery theft, beating, death threat by two men (Sep 2024) | Picks **BNS**; catches `330`/`329`/`331`, `303`/`305`, `309`, `115`, `351(3)`, `3(5)`; verified quotes; concise PDF |
| `sample_02_ipc_pre_july_2024_trespass_mischief.txt` | Pre-July 2024 trespass & pump damage (May 2024) | Picks **IPC** (before `2024-07-01`); catches `425`, `427`, `447` |
| `sample_03_mixed_civil_contract_and_cheating.txt` | Forged dealership advance payment & non-delivery (Oct 2024) | Separates **Criminal** (`BNS 318`, `340`) and **Civil** (`CONTRACT_1872 73`, `17`) + shows Limitation/CPC disclaimer |
| `sample_04_family_divorce_and_dowry_cruelty.txt` | Hindu marriage divorce + dowry cruelty from August 2024 onwards | Parses `"From August 2024 onwards"` -> **BNS 85** + **HMA 13(1)(ia)** & **24** (not HMA 25) |
| `sample_05_family_missing_details_ask_dont_guess.txt` | Divorce file with names only (no religion/marriage type/state/date) | Flags **Human Review** and asks clarifying questions instead of guessing from names |
