"""Domain errors raised by the document service."""


class VaultdocsError(Exception):
    """Base class for expected service failures."""


class ValidationError(VaultdocsError):
    """A request contains an invalid value or unsupported shape."""


class NotFoundError(VaultdocsError):
    """A document, folder, user, or group does not exist."""


class ConflictError(VaultdocsError):
    """A write conflicts with the current version or an existing identity."""


class WorkspaceMismatchError(VaultdocsError):
    """Related objects do not belong to the same workspace."""


class BatchLimitError(ValidationError):
    """A batch exceeds the service's supported request count."""
