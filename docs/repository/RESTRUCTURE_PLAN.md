# Repository Restructure Plan

## Starting point

- Starting commit: `4b4c33372e0ab7386b017450a3e154974f7ffa9e`
- Starting worktree: clean.
- Starting local regression: `154 passed, 8 skipped` with external provider
  integrations opt-in. The OpenABE-specific tests were skipped because
  `HP_RAG_OPENABE_IMAGE` was not exported in that shell; the previous verified
  configured run was `159 passed, 3 skipped` and its focused envelope suite was
  `5 passed`.

## Current structure and findings

The repository currently has a preserved plaintext Enron implementation in
`enron_rag/`, a protected implementation in `hp_rag/`, a flat `tests/` tree,
the Next.js frontend, and documentation spread across the repository root.

`hp_rag/` has useful boundaries already, but several sibling packages overlap:

- `encryption/`, `he/`, and `kma/` jointly implement cryptographic access.
- `retrieval/`, `vector_index/`, `query_protection/`, `reranking/`, and
  `embeddings/` jointly implement the protected retrieval path.
- `continual/` and `deletion/` are lifecycle operations.
- `domain/`, `interfaces/`, `exceptions.py`, `application.py`, and
  `composition.py` are cross-cutting core/orchestration code.
- FinanceBench evaluation is inside `hp_rag.experiments`, while other Enron
  evaluation helpers are mixed into the baseline package.
- Root documentation is comprehensive but makes source, runtime configuration,
  and project material difficult to distinguish at first glance.

No tracked generated data, indexes, logs, runtime state, raw datasets, or
secrets were found. Existing `.gitignore` rules cover `data/`, `index/`,
`results/`, `var/`, Python virtual environments, Node output, and secret files.

## Proposed layout

```text
baselines/common/              shared plaintext baseline mechanics
baselines/enron/               plaintext Enron reference RAG
baselines/financebench/        FinanceBench plaintext adapter/runner
evaluation/enron/             baseline evaluation and scoring
evaluation/financebench/      FinanceBench evaluation runner
experiments/hp_rag/           ablation and performance experiment harnesses
hp_rag/
  core/                       models, exceptions, protocols
  ingestion/                  chunking and classification
  datasets/                   normalized Enron and FinanceBench adapters
  retrieval/                  dense, lexical, hybrid, index, query and rerank
  generation/                 answer generation and safe calculation
  identity/                   IAM credentials and users
  policy/                     PIP, PDP, PEP, assignments and capabilities
  key_management/             KMA and master/key repositories
  security/                   ABE storage/encryption and CKKS provider
  privacy/                    OpenDP, budgets, PPRG and attestations
  storage/                    intentionally absent: current encrypted storage
                              remains with security because it owns key release
  audit/                      integrity, monitoring, and authorized reads
  lifecycle/                  continual update and deletion
  orchestration/              application and runtime composition
  api/                        backend boundary and local demo launcher
  config/                     typed runtime configuration
docs/{architecture,datasets,evaluation,security,development,project,repository}/
tests/{unit,integration,security,datasets,evaluation,regression}/
frontend/                     independent Next.js UI
```

The project will retain `hp_rag/` at repository root. Moving to `src/` would
add packaging risk without improving the architectural boundary.

## Significant path moves

| Current path | Proposed path | Reason |
| --- | --- | --- |
| `enron_rag/` | `baselines/enron/` | Make the plaintext control explicit under an Enron adapter. |
| `hp_rag/domain/` and `exceptions.py` | `hp_rag/core/` | Collect shared types only. |
| `hp_rag/interfaces/providers.py` | `hp_rag/core/protocols.py` | Remove the generic interfaces bucket. |
| `hp_rag/classification/` | `hp_rag/ingestion/classification/` | Classification is performed during ingestion. |
| `hp_rag/embeddings/` | `hp_rag/retrieval/dense/` | Embeddings support protected dense retrieval. |
| `hp_rag/vector_index/` | `hp_rag/retrieval/vector_index/` | Make FAISS ownership explicit. |
| `hp_rag/query_protection/` | `hp_rag/retrieval/query_protection/` | Keep protected query handling with retrieval. |
| `hp_rag/reranking/` | `hp_rag/retrieval/reranking/` | Keep post-authorization ranking with retrieval. |
| `hp_rag/kma/` | `hp_rag/key_management/` | KMA is a first-class authority. |
| `hp_rag/encryption/` | `hp_rag/security/encryption/` | Separate cryptography from policy and storage. |
| `hp_rag/he/` | `hp_rag/security/homomorphic/` | Make CKKS ownership explicit. |
| `hp_rag/continual/`, `deletion/` | `hp_rag/lifecycle/{continual,deletion}/` | Group lifecycle operations. |
| `application.py`, `composition.py` | `hp_rag/orchestration/` | Make runtime wiring explicit. |
| `hp_rag/experiments/{ablations,performance}.py` | `experiments/hp_rag/` | Keep exploratory runners outside production. |
| `hp_rag/experiments/financebench.py` | `evaluation/financebench/runner.py` | Put benchmark scoring under evaluation. |
| baseline scoring/evaluation helpers | `evaluation/enron/` | Put benchmark formulas under evaluation. |
| root Markdown (except `README.md`) | appropriate `docs/` area | Clean root and make documentation discoverable. |

## Modules intentionally retained in place

- `hp_rag/datasets/` remains the single adapter location; it already separates
  common registry/ingestion behavior from Enron and FinanceBench adapters.
- `hp_rag/policy/`, `hp_rag/identity/`, `hp_rag/privacy/`, `hp_rag/audit/`,
  `hp_rag/api/`, and `hp_rag/config/` already match coherent responsibilities.
- `.env.example`, `pyproject.toml`, dependency manifests, `README.md`, and
  `frontend/` remain root-level conventions.
- Encrypted object persistence stays below `security/encryption/`: it obtains
  per-chunk DEKs only through KMA and must not become a generic storage bypass.

## Import, packaging, test, and documentation migration

All production and test imports will be updated to stable package paths. The
baseline will become an importable package, removing its current test-only
`sys.path` insertion. Baseline commands will use `python -m
baselines.enron...`; evaluation commands will use `python -m evaluation...`.
`pyproject.toml` will keep root package discovery and expand test discovery only
as needed for nested tests. No `src/` migration and no `sys.path` workaround
will be introduced.

Tests will be placed under responsibility-specific subdirectories while
remaining under the existing `tests` root. Provider integration tests will stay
opt-in. Documentation links and command examples will be updated in the same
incremental move that changes their paths.

## Compatibility and rollback

The refactor uses `git mv` for tracked moves, enabling Git rename detection and
straightforward rollback with a normal revert. The public command entry points
will be replaced with documented module commands, not symlinked or silently
redirected. Any compatibility module retained will be explicit, minimal, and
documented in `RESTRUCTURE_MIGRATION.md`.

Primary risks are package-relative imports in the baseline, stale documentation
links, and external invocations using old module paths. Each move is followed
by focused tests and import compilation. Security-focused tests plus the full
suite and the live OpenABE envelope suite are the final gates.
