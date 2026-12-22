# Security Policy

## Supported versions

NeuroWeave is pre-alpha. Only the latest commit on `main` receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Report vulnerabilities privately through GitHub's
"Report a vulnerability" feature (Security tab → Advisories). Include a description, the
affected component, and reproduction steps. You should receive an acknowledgement within
7 days.

## Security-relevant design decisions

* **Model files never execute code.** `neuroweave.load_state` reads `.npz` archives with
  `allow_pickle=False` and rejects object arrays, so loading an untrusted model file cannot
  run arbitrary code. Metadata is stored as JSON.
* **No network access in the engine.** The core package makes no network calls. Dataset
  downloads happen only in examples and experiments, through the dataset library.
* **Planned local API (Phase 5).** The API will bind to `127.0.0.1` by default and will
  not be intended for exposure to untrusted networks.
* **Dependencies** are locked (`engine/uv.lock`, `studio/package-lock.json`), audited in CI
  (`pip-audit`, `npm audit`), and updated through Dependabot.
* **No secrets** are stored in the repository. `.env` files are git-ignored.
