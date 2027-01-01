# Contributing to InjuryView

Start with the [offline demo](README.md#try-it-offline) and [architecture notes](docs/architecture.md). The core workflow can be tested without sharing footage or making paid requests.

## Report a problem

[Open an issue](https://github.com/DavidsArista/InjuryView/issues) with the command, expected behavior, observed behavior, operating system, Python version and FFmpeg version. Use a synthetic example whenever possible. Remove local paths, credentials and identifying details. Keep real footage, private health information and raw model responses out of issues.

For evaluation feedback, distinguish a missed frame, an incorrect observation, a ranking disagreement and a missing reference label. These problems have different causes.

## Check a change

Use the activated virtual environment from the quickstart. From the repository root, install the locked dependencies and run the same checks as CI.

```bash
python -m pip install uv==0.11.21
uv sync --locked --extra dev --inexact
ruff check src tests eval/*.py
mypy src eval/*.py
python -m pytest -q
```

When changing dependencies in `pyproject.toml`, run `uv lock` and review the changes to `uv.lock`. The quickstart uses `--inexact` to keep uv itself installed in the virtual environment. CI starts with a fresh environment.

The suite uses FFmpeg and ffprobe. Tests isolate provider credentials and block network connections. Add a focused test for a behavior change, especially changes to timestamps, frame selection, judge inputs or budget checks. For documentation changes, check relative links and run the offline demo.

Keep pull requests focused. Explain what changed and which tests you ran. Check the staged diff for credentials, local footage and generated output before publishing. No paid replay is required.
