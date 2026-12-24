## Summary

<!-- What does this change, and why? -->

## Checks

<!-- How to run them: docs/development.md -->

- [ ] The tests for the changed area pass. `python scripts/affected_tests.py --why` lists them; run them with `-m "not integration"`.
- [ ] A bug fix has a test that fails without the fix.
- [ ] `python scripts/check_hygiene.py`, `ruff check .` and `basedpyright` pass.
- [ ] `npm test` passes, if the change touches the web page or `tests-js`.
- [ ] The docs match, if behavior, a command or the plugin contract changed.
- [ ] `CHANGELOG.md` has a line under `## [Unreleased]`, if users will notice the change. No other line there was lost or doubled.
- [ ] No absolute paths, user names, email addresses, host names or secrets in the changed files.

## Feature checks

<!-- CI does not catch these. Delete the lines that do not apply.
     Plugins: see also "Before you ship a plugin" in docs/plugins.md. -->

- [ ] New HTTP routes need a scope (`host.mount_router` or `require_scope`).
- [ ] What a session writes to disk depends on `effective_mode()`, so privacy mode leaves nothing behind.
- [ ] No personal model, encoder or workflow choice is committed as a default.
- [ ] A new or changed plugin can be turned on and off without a server restart.
