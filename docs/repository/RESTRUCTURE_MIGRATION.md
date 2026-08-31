# Restructure Migration Map

| Old | New | Reason |
| --- | --- | --- |
| `baselines/enron_rag/` | `baselines/enron/` | Keep the historical plaintext Enron control under its dataset adapter/configuration. |
| n/a | `baselines/common/` | Share plaintext pipeline contracts and retrieval helpers without duplicating them per dataset. |
| n/a | `baselines/financebench/` | Isolate FinanceBench adaptation and its complete plaintext FAISS/BM25/Ollama baseline from scoring-only evaluation. |
| `hp_rag/domain/` | `hp_rag/core/` | Shared protected domain types. |
| `hp_rag/exceptions.py` | `hp_rag/core/exceptions.py` | Core error taxonomy. |
| `hp_rag/interfaces/providers.py` | `hp_rag/core/protocols.py` | Shared provider contracts. |
| `hp_rag/classification/` | `hp_rag/ingestion/classification/` | Ingestion-time classification. |
| `hp_rag/embeddings/` | `hp_rag/retrieval/dense/` | Dense retrieval support. |
| `hp_rag/vector_index/` | `hp_rag/retrieval/vector_index/` | Protected FAISS ownership. |
| `hp_rag/query_protection/` | `hp_rag/retrieval/query_protection/` | Retrieval-facing protected query gate. |
| `hp_rag/reranking/` | `hp_rag/retrieval/reranking/` | Post-authorization ranking. |
| `hp_rag/kma/` | `hp_rag/key_management/` | First-class KMA boundary. |
| `hp_rag/encryption/` | `hp_rag/security/encryption/` | Cryptographic enforcement. |
| `hp_rag/he/` | `hp_rag/security/homomorphic/` | CKKS provider boundary. |
| `hp_rag/{continual,deletion}/` | `hp_rag/lifecycle/{continual,deletion}/` | Lifecycle ownership. |
| `hp_rag/{application,composition}.py` | `hp_rag/orchestration/` | Runtime assembly. |
| `hp_rag/experiments/financebench.py` | `evaluation/financebench/runner.py` | Benchmark evaluation is not production code. |
| `hp_rag/experiments/{ablations,performance,workload}.py` | `experiments/hp_rag/` | Keep exploratory runners outside HP-RAG runtime. |
| root Markdown | `docs/<topic>/` | Clean root and make documentation discoverable. |

`hp_rag.__init__` retains a minimal compatibility alias layer for the former
Python import namespaces. New production code uses the new paths. The aliases
will remain until external consumers have migrated; they do not alter runtime
providers, policy decisions, cryptographic operations, or privacy behavior.
