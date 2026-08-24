"""Exceptions that express HP-RAG boundary and policy failures."""


class HPRAGError(Exception):
    """Base error for expected HP-RAG failures."""


class ConfigurationError(HPRAGError):
    """Raised when runtime configuration is missing or invalid."""


class AuthenticationError(HPRAGError):
    """Raised when a credential cannot be authenticated."""


class InactiveUserError(AuthenticationError):
    """Raised when an otherwise valid identity is inactive."""


class AuthorizationDeniedError(HPRAGError):
    """Raised when policy evaluation denies a protected operation."""


class PolicyEvaluationError(HPRAGError):
    """Raised when a policy decision cannot be reached safely."""


class KeyManagementError(HPRAGError):
    """Base error for key-management operations."""


class KeyUnavailableError(KeyManagementError):
    """Raised when key material is unavailable, revoked, or destroyed."""


class EncryptionError(HPRAGError):
    """Raised for encryption or authenticated decryption failures."""


class PrivacyBudgetExhaustedError(HPRAGError):
    """Raised when a privacy operation would exceed its allocated budget."""


class OutputPrivacyError(HPRAGError):
    """Raised when generated text cannot safely pass output privacy controls."""


class AuditIntegrityError(HPRAGError):
    """Raised when privacy-minimized audit evidence cannot be safely recorded or verified."""


class DatasetError(HPRAGError):
    """Raised when a configured dataset cannot be read or normalized."""


class ResourceNotFoundError(HPRAGError):
    """Raised when a requested protected resource is absent."""


class ResourceDeletedError(HPRAGError):
    """Raised when a deleted resource is requested."""


class DeletionVerificationError(HPRAGError):
    """Raised when a deletion workflow cannot be verified."""


class ExternalServiceError(HPRAGError):
    """Raised when a required external service cannot safely be used."""
