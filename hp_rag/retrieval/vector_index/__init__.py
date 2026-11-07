"""DP-protected FAISS vector indexing boundary."""

from hp_rag.retrieval.vector_index.faiss_index import FaissProtectedVectorIndex, IndexedVectorMetadata
from hp_rag.retrieval.vector_index.encrypted_index import CKKSEncryptedVectorIndex, synchronize_encrypted_index

__all__ = ["CKKSEncryptedVectorIndex", "FaissProtectedVectorIndex", "IndexedVectorMetadata", "synchronize_encrypted_index"]
