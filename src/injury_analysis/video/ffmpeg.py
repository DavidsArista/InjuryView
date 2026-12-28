from __future__ import annotations

import shutil
import subprocess
from threading import Timer

from injury_analysis.errors import InjuryAnalysisError


def require_ffmpeg() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        joined = " and ".join(missing)
        raise InjuryAnalysisError(
            f"{joined} must be installed and available on PATH. "
            "On macOS, install them with: brew install ffmpeg"
        )


COMMAND_TIMEOUT_S = 120
MAX_OUTPUT_BYTES = 32 * 1024**2


def run_command(args: list[str]) -> str:
    """Bound both the runtime and captured output. Keep paths and media errors out of logs."""
    try:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise InjuryAnalysisError(f"Required executable '{args[0]}' was not found on PATH.") from exc

    timed_out = False

    def expire() -> None:
        nonlocal timed_out
        timed_out = True
        child.kill()

    with child:
        timer = Timer(COMMAND_TIMEOUT_S, expire)
        timer.start()
        try:
            assert child.stdout is not None
            result = child.stdout.read(MAX_OUTPUT_BYTES + 1)
            if len(result) > MAX_OUTPUT_BYTES:
                child.kill()
                raise InjuryAnalysisError(f"{args[0]} exceeded the output limit.")
            status = child.wait()
        finally:
            timer.cancel()
            timer.join()
    if timed_out:
        raise InjuryAnalysisError(f"{args[0]} timed out after {COMMAND_TIMEOUT_S} seconds.")
    if status:
        raise InjuryAnalysisError(f"{args[0]} failed with exit code {status}. Check the input and options.")
    return result.decode("utf-8", errors="replace")
