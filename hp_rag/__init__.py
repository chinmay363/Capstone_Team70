"""Protected HP-RAG package with explicit architectural subpackages.

The aliases preserve the documented pre-restructure Python import paths for
external callers. Production code imports the new responsibility-oriented
paths directly.
"""

import sys

from hp_rag import core
from hp_rag.core import exceptions, protocols
from hp_rag.config.settings import Settings
from hp_rag.orchestration.application import HP_RAGApplication
sys.modules.setdefault("hp_rag.domain", core)
sys.modules.setdefault("hp_rag.domain.models", core.models)
sys.modules.setdefault("hp_rag.exceptions", exceptions)
sys.modules.setdefault("hp_rag.interfaces", core)
sys.modules.setdefault("hp_rag.interfaces.providers", protocols)

from hp_rag import ingestion, lifecycle, retrieval, security
from hp_rag import key_management
from hp_rag.ingestion import classification
from hp_rag.lifecycle import continual, deletion
from hp_rag.retrieval import dense, query_protection, reranking, vector_index
from hp_rag.security import encryption, homomorphic

sys.modules.setdefault("hp_rag.classification", classification)
sys.modules.setdefault("hp_rag.embeddings", dense)
sys.modules.setdefault("hp_rag.vector_index", vector_index)
sys.modules.setdefault("hp_rag.query_protection", query_protection)
sys.modules.setdefault("hp_rag.reranking", reranking)
sys.modules.setdefault("hp_rag.kma", key_management)
sys.modules.setdefault("hp_rag.encryption", encryption)
sys.modules.setdefault("hp_rag.he", homomorphic)
sys.modules.setdefault("hp_rag.continual", continual)
sys.modules.setdefault("hp_rag.deletion", deletion)
sys.modules.setdefault("hp_rag.application", sys.modules["hp_rag.orchestration.application"])

from hp_rag.orchestration import composition

sys.modules.setdefault("hp_rag.composition", composition)

__all__ = ["HP_RAGApplication", "Settings"]
