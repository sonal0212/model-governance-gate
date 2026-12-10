"""Domain errors. The API layer maps each one to an HTTP status code."""


class GovernanceError(Exception):
    """Base class for every rule the governance layer enforces."""


class NotFoundError(GovernanceError):
    """A referenced model version, run or report does not exist."""


class ConfigError(GovernanceError):
    """A policy file, eval suite or registration request is invalid."""


class IllegalTransitionError(GovernanceError):
    """The lifecycle state machine does not allow the requested transition."""


class FourEyesViolationError(GovernanceError):
    """An approval breaks the separation-of-duties rule."""


class GateNotPassedError(GovernanceError):
    """An action requires a passing evaluation gate that does not exist."""


class ArtifactIntegrityError(GovernanceError):
    """The model artifact in the registry does not match the governed configuration."""
