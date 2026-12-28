class InjuryAnalysisError(Exception):
    """A user-facing pipeline failure with a message that is safe to print."""


class RunStopped(InjuryAnalysisError):
    """A validation retry cannot fix a budget, transport, or provenance failure."""


def safe_error(exc: Exception) -> str:
    """Persist categories only. Exception bodies can contain credentials, paths or model output."""
    kind = type(exc).__name__
    if isinstance(exc, RunStopped) and "budget" in str(exc).lower():
        return f"{kind}: budget stop"
    return kind
