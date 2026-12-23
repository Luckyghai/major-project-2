# Knowledge Base Provenance (No-Leakage Log)

This directory stores `kb.jsonl` (one JSON object per line) and the built FAISS index.

## Leakage Prevention Policy
- **Allowed sources:**
  - Official runbook documentation (Docker, PostgreSQL, Linux OOM killer, disk troubleshooting)
  - Sandbox **development runs 0 to 4** (`<fault>_00` through `<fault>_04`)
- **Strictly prohibited before evaluation:**
  - Sandbox **test runs 5 to 9** (`<fault>_05` through `<fault>_09`)

## Runs Included in KB
- Initial runbook seeds: `KB-001` through `KB-035` (7 runbook entries per fault category x 5 categories = 35 records, written strictly from documentation and fault definitions; 0 test runs included).
- Development runs added: (none yet — ready to ingest dev runs `00–04` after sandbox execution)
