# Security policy

## Reporting a vulnerability

Please do not open a public issue, discussion or pull request for a security problem. Report it privately with GitHub's
[Report a vulnerability](https://github.com/Matlan1/localm/security/advisories/new) form (on the repository page:
**Security > Advisories**).

Please include:

- the LocaLM version (`localm --version`) and your operating system,
- steps to reproduce it, or a proof of concept,
- what an attacker could do with it, as you understand it.

We will acknowledge the report and work with you on a fix and a disclosure timeline.

## Supported versions

LocaLM is pre-1.0. Security fixes land on the latest `master`.

## Using LocaLM safely

- By default LocaLM listens only on this computer. Set an API key before you make it reachable from your network.
- A key with a privileged scope gives access to your computer. Give it only to people and programs you trust.
- Third-party plugins run unsandboxed in-process, so install only code you trust.
- Download models from sources you trust, and keep LocaLM up to date.

[docs/security.md](docs/security.md) explains keys and scopes, what models and plugins may do, updates, and how to verify a
release.
