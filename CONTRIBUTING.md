# Contributing to InjuryView

Start with the [offline demo](README.md#try-it-offline) and [architecture notes](docs/architecture.md). The core workflow can be tested without sharing footage or making paid requests.

## Report a problem

[Open an issue](https://github.com/DavidsArista/InjuryView/issues) with the command, expected behavior, observed behavior, operating system, Python version and FFmpeg version. Use a synthetic example whenever possible. Remove local paths, credentials and identifying details. Keep real footage, private health information and raw model responses out of issues.

For evaluation feedback, distinguish a missed frame, an incorrect observation, a ranking disagreement and a missing reference label. These problems have different causes.

## Check a change

Install the development dependencies from the repository root and run the offline suite.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The suite uses FFmpeg and ffprobe. Tests isolate provider credentials and block network connections. Add a focused test for a behavior change, especially changes to timestamps, frame selection, judge inputs or budget checks. For documentation changes, check relative links and run the offline demo.

Keep pull requests focused. Explain what changed and which tests you ran. Check the staged diff for credentials, local footage and generated output before publishing. No paid replay is required.
