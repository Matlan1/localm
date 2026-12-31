# Development

How to set up a checkout, check a change, and which rules a change has to follow. What to report where and what a pull request needs
is in [CONTRIBUTING.md](https://github.com/Matlan1/localm/blob/master/.github/CONTRIBUTING.md). How the code is organised is in
[Architecture](architecture.md).

## Set up a checkout

Linux and macOS:

```bash
git clone https://github.com/Matlan1/localm.git
cd localm
bash setup.sh
./.uv/uv pip install -p .venv -e ".[dev]"
source .venv/bin/activate
```

Windows:

```bat
git clone https://github.com/Matlan1/localm.git
cd localm
setup.bat
.uv\uv.exe pip install -p .venv -e ".[dev]"
.venv\Scripts\activate
```

Setup creates `.venv` with its own Python 3.12, so the Python on your computer does not matter. The `dev` extra adds pytest, ruff
and basedpyright. If you answered Shared instead of Portable during setup, use `uv` in place of `.uv/uv`.

For changes to the web page, install Node.js and run `npm ci` once.

To try your change without touching your own models and chats, set `LOCALM_HOME` to an empty folder first.

## Check a change

Run the tests of the part you changed. The whole suite takes long, and CI runs it regularly:

```bash
python scripts/affected_tests.py --why
pytest tests/test_some_module.py -m "not integration"
```

The first command lists the test files your change affects, committed or not, and why. If a change touches a module that most tests
import, it says so instead of listing them. Then test the nearest files and leave the rest to CI.

To run all listed files at once, in bash or PowerShell:

```bash
pytest $(python scripts/affected_tests.py) -m "not integration"
```

Before you push:

```bash
python scripts/check_hygiene.py
ruff check .
basedpyright
npm test
```

- `check_hygiene.py` checks rules 1 to 3 below, the layering, and that released changelog entries are unchanged. A warning that
  `scripts/check_manifest.py` is missing is normal in a public clone.
- With `python scripts/check_hygiene.py --install-hook` the check runs before every push, on what your branch changed, and looks
  for secrets in the files and messages of every commit you push. You then do not need to run it by hand.
- `basedpyright` fails on type errors that are not in `.github/basedpyright-baseline.json`. If it rewrites that file because you
  fixed some, commit it.
- `npm test` is needed only for changes to the web page or `tests-js`. `npm run test:e2e` opens the page in a real browser;
  [its README](https://github.com/Matlan1/localm/blob/master/tests-e2e/README.md) says what it needs.

## Rules for every change

1. **No em-dashes or en-dashes** (U+2014, U+2013) in any file. Use a hyphen, comma, colon, period or parentheses.
2. **No paths of your own computer** in code or defaults. Paths are relative to the project or come from the settings. A placeholder
   such as `/path/to/model.gguf` in the docs is fine.
3. **Nothing personal** in tracked files: user names, host names, email addresses, secrets. The hygiene check finds common tokens
   and keys. Check the rest yourself.
4. **Do not hide problems.** Do not swallow an error or silence a warning unless it is harmless. A privacy or security step that
   fails must never report success.
5. **Comments say what the code does.** Reasons and background belong in the pull request.
6. **Tests run the real code**, with its errors and edge cases, and mock as little as possible. A bug fix needs a test that fails
   without the fix.

## Layering

[layering.toml](https://github.com/Matlan1/localm/blob/master/docs/layering.toml) lists the tiers of the `localm` package from top
to bottom. Each module or folder directly under `localm/` is in exactly one tier.

- An import at the top of a file may only reach a lower tier. Units in the same tier do not import each other.
- An import inside a function may break a cycle. Those that reach a higher or the same tier are counted in
  `.github/hygiene-import-baseline.json`, and the count may only go down. If your change removes one, run
  `python scripts/check_hygiene.py --write-import-baseline` and commit the file.
- Put a new module in the lowest tier whose role fits and that is above everything the module imports.
- Moving a module to another tier is a design change. Say why in the pull request.

## Remove or rename a setting, route or response field

A setting can appear in a response under another name, and a test may know only that one. So:

1. Search for the old name, and for every field name that routes derive from it. Include `docs/` and `localm/plugins/gui/static/`.
2. Run `python scripts/check_hygiene.py`. It fails if a test reads a top-level field that the route no longer returns.
3. Run the affected tests.

The hygiene check cannot see everything. It misses nested fields, responses built in another module, and what the page's JavaScript
reads.

## Change dependencies or pinned versions

After a change to the dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`. CI fails if the two do not match.

Programs that LocaLM downloads, such as llama.cpp, stable-diffusion.cpp and ComfyUI, are pinned to one tested version. Each has a
`scripts/bump_*_pin.py`, which changes the version and its checksums and prints the steps that are left. It writes only with the
result of the matching `scripts/confirm_*_runtime.py`. For llama.cpp, see
[Move to a newer llama.cpp](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md#move-to-a-newer-llamacpp).

## What CI does with a pull request

| Check | Runs |
|---|---|
| `mutation-scope` | Decides which of the jobs below the change needs. A job it does not need does not start |
| `Python PR gate, plan` | The hygiene check, ruff, zizmor and the lock file check if the change has files for them, then the selection of the affected tests |
| `Python PR gate, tests` | The affected tests on Linux and on Windows, split into up to five jobs for each |
| `lint` | ruff and basedpyright, if the change touches the program's Python files |
| `window-tests` | The Linux app window, if the change touches it |
| `gui-tests` | `npm test`, if the change touches the web page, its tests or a file they read |
| `proxy-tests`, `voice-stack`, `optional-stacks` | The update proxy, the speech tests, and the tests that need PyTorch or another optional package, each if the change touches its files |
| `real-update` | Installs the last release, packed from its tag, with its own setup, runs `localm update` to this build, starts it, asks a small model something, and goes back. On Windows and on Linux, if the change touches the packages or the updater |
| `mutation-test` | Mutation tests of the security modules, only with the label `mutation-test` |
| `merge-policy` | The summary of the checks above. If a test job failed, its first line names the system, the job and the failed tests |

A change of nothing but the pictures in `.github/images/` starts none of these but `mutation-scope`, which runs the hygiene check on
it, and `merge-policy`. `scripts/ci_scope.py` holds the list of files for each job.

A later push runs only the tests affected since the last finished run, those that failed, and those that have not passed yet. A
change to a module that most tests import runs all tests that import it. The other jobs in the table stay green after a later push
that changes none of the files they look at, and do not start again.

A change that touches only the project's own tools (`.github/` and the scripts that are not part of a release) or the docs runs their
tests on Linux only.

If a change affects every test file, for example a pytest hook in `tests/conftest.py`, `Python PR gate, plan` fails and no
test runs. The pull request then needs the label `full-ci`; ask a maintainer for it.

Other jobs run for certain files, for example the install test on macOS or `native-decode`, which runs a real model. They do not block a
merge, but fix what they find.

### Merge policy

`master` accepts only pull requests whose `merge-policy` check has passed. An approving review is not required, and force pushes are
blocked. The rules are in `.github/rulesets/master.json` and `scripts/merge_policy.py`.

- Without a label, `mutation-scope` and every check of the table it asked for must pass.
- With the label `full-ci`, the whole suite runs on Linux and Windows and must pass. A pull request that sets a final version in
  `VERSION` needs it. A beta does not.
- With the label `mutation-test`, the mutation tests of the changed security modules must pass as well.

Only maintainers can add labels.

### Runs on master

Every night the whole suite runs on both systems, together with the tests that need a real model, PyTorch or the speech packages. A
night is skipped if nothing changed since the last green run. Once a week the mutation tests and the check against the newest
llama.cpp are added.

### Mutation tests

Mutation testing changes the code in small ways and checks that some test fails. It covers eight modules on the trust boundary,
listed under `[tool.mutmut]` in `pyproject.toml`: `auth`, `bindhost`, `config`, `netpolicy`, `pathsafe`, `portmux`, `scopes` and
`tls`.

`scripts/mutation_baseline.json` holds the known result of each mutant and a minimum score per module. The check fails if:

- a score falls below its minimum,
- a mutant that was caught before now survives,
- changed code has mutants without a recorded result,
- one of the marked security mutants (`controls`) survives,
- the run did not finish,
- a test file that covers one of the modules is missing from `scripts/mutation_test_map.json`.

The job uploads a proposed baseline and test map. Look through the new entries and commit the files with your change. `mutmut` runs
on Linux only.
