class InjuryAnalysisError(Exception):
    """A user-facing pipeline failure with a message that is safe to print."""


class RunStopped(InjuryAnalysisError):
    """A validation retry cannot fix a budget, transport, or provenance failure."""
