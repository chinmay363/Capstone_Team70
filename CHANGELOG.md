# Changelog

## 2026-08-24 — OpenABE Linux/WSL dispatch verification

- Fixed `OpenABECommandProvider` so Windows-hosted Python dispatches through
  `wsl.exe`, while Linux/WSL-hosted Python invokes native `bash` directly.
- Added host-dispatch tests and verified the real Ubuntu/WSL OpenABE suite:
  5 passed.
- Recorded the independent WSL full-suite dependency gap for TenSEAL, OpenDP,
  and FAISS.

## 2026-08-24 — Phases 7–12 security remediation

- Added signed PEP authorization capabilities and made KMA reject raw policy
  decisions.
- Added deterministic HP-RAG-to-CP-ABE translation, mandatory CP-ABE protected
  mode, MinIO encrypted-record repository, and protected runtime composition.
- Added adaptive OpenDP parameter handling, pure-Laplace delta accounting, and
  privacy-service DP embedding attestations verified by FAISS.
- Added secure FAISS-to-TenSEAL CKKS retrieval orchestration and lifecycle
  synchronization.
- Added PEP/KMA, storage, DP/FAISS/CKKS, MinIO serialization, composition, and
  optional real Ollama integration tests.
- Recorded Phase 7 and Phase 8 as externally blocked rather than complete.
