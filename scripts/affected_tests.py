#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select the test files a change affects, so a targeted run is computed rather
than guessed.

A test file is selected when any of these holds:
  - it changed itself;
  - it imports a changed module directly (with --depth N, also a module that
    imports the changed one, up to N hops; when that selection would exceed
    --max-share, the importer that the most test files import directly (a
    hub such as the app factory or the config module) is not followed, then
    the next, until it fits; nothing is left out when the selection exceeds
    --max-share even at depth 0, and a changed module is never left out);
  - it names a route path a changed module registers, or a module that
    imports a changed module directly registers, at every depth (the static
    prefix of the path, so a test that calls the route by URL is found even
    when it never imports the module; a prefix cut by a placeholder after its
    first segment, such as `/api/` of `/api/{media}/workflows`, names no
    route);
  - it names a changed module by its dotted name (a monkeypatch target, an
    import written as a string), a changed script by file name, or a changed
    non-Python file by file name (the whole name: `es.json` is not named by
    `modules.json`);
  - a change to a module inside a package listed in _REEXPORT_FACADES also
    counts as a change to that package, and a change to a module inside a
    package mapped in _REEXPORT_MODULE_FACADES also counts as a change to the
    module it is mapped from, for both rules above, and that module counts as
    importing every module the package's modules import;
  - it is listed in _TREE_SCANNERS with a pattern a changed path matches (it
    lists a folder of the checkout instead of importing the changed file); when
    nothing else selects it, its reason opens with SCAN_ONLY. A change made
    only of internal tools, docs pages and their tests (tool_change()) leaves
    out most of these, and every reason opens with LINUX_ONLY;
  - it imports a changed dependency, names it in a string literal, imports a
    module that imports it (a function-local import and a literal
    import_module() target count; with --depth N, also that module's
    importers, up to N hops), or sits under the folder of a conftest.py that
    imports it. A changed dependency is a distribution whose requirement in
    pyproject.toml or whose entry in uv.lock differs (an added and a removed
    package included), and every package in uv.lock that depends on one,
    transitively, on either side of the change;
  - a changed dependency the project declares outside the dev extra that the
    rule above reaches no test file from selects the test files reaching a
    module that uses it another way: one that spells it in a string literal
    (alone or opening a requirement), or one in a plugin whose plugin.toml
    requires_extras names an extra that declares it; with --depth N, also
    that module's importers. When none of those is reached within N hops, the
    test files importing the nearest importers any test file imports stand
    in, with the ones naming such a module; when no module uses it, the test
    files that name pyproject.toml or uv.lock, which read the dependency set.

Of the test files that only changed modules of localm select, those stay that are
about the definitions the change touches (code_units.py: functions, methods,
classes, constants and the entries of a table, followed through the ones that
use them); a module stands for all of its definitions when the change touches
other statements at its top level. The scans of _TREE_SCANNERS stay. This adds
only one kind of test file: of a changed tool of the coder (tool_NAME in
localm/plugins/coder/tools/), or of what such a tool uses in its module, the
test files that spell the tool's name in quotes, as a call of the agent does.

A version bump selects the tests that read the version instead of every test
file: the files that spell the project version (VERSION, localm/__init__.py
when only its __version__ string differs, the [project] version of
pyproject.toml, the version of the project's own editable entry in uv.lock)
select the test files that reference __version__, name the VERSION, pyproject.toml,
uv.lock or CHANGELOG.md files, or spell the old or the new version.

A change to localm/config.py that only adds keys to DEFAULT_CONFIG (new key
lines and their comment lines inserted inside the table, each new value a
literal, every existing key kept with its value and its place in the order,
nothing else in the file changed) selects the tests that read the default
table instead of every importer of the module: the test files named
test_config*.py or test_settings*.py, the ones that name DEFAULT_CONFIG,
validate_update or settings_schema, and the ones that name a new key. They are
added after the importers of the other changed modules are followed, so they
never make --max-share leave one of those out. The tree scanners that read
localm/*.py stay selected. Any other change to localm/config.py counts as a
change to the module. The addition is read against the base like a version
bump: with --files the base is HEAD, so a committed change to the file is not
seen.

A change to tests/conftest.py is read by top-level definition, against the
base, and selects what each added, changed or removed definition can reach:
  - a fixture that is not automatic, a helper function, a class or a constant:
    the test files that name it, or name a definition that uses it (through
    other definitions, transitively), the test files under a conftest.py that
    names one of them, and the importers of a tests/ helper module that does;
  - an automatic fixture whose body only imports modules of the checkout,
    calls monkeypatch.setattr or delattr on them, calls them, and reads or
    assigns their attributes: the same as a change to those modules, with the
    same --depth and --max-share as any changed module;
  - comments, docstrings and blank lines only: the test files that spell
    conftest.py in a string literal other than a docstring (they read it), which every one of the outcomes above also selects;
  - a definition listed in _REFUSING_GUARDS (what a guard that only refuses a
    command reads it with): the test files that prove the guard and the ones
    whose text spells what the guard refuses. A change to the function that arms
    the guard, or to module-level code, is read by the rules above.
It stays every test file, the reason naming the definition, for a pytest hook
or plugin setting, a name pytest itself provides, a decorator, option or scope
other than a function-scoped `@pytest.fixture` with `autouse`, an automatic
fixture that does more than the list above (the environment, sys, files,
sockets, threads, time, `request`, `tmp_path`, a name it cannot place) or that
uses a changed definition, a changed definition used by an automatic fixture, a
hook or module-level code, a change to module-level code or an import, a name
defined twice, a file that does not parse on either side, is missing on one,
or does not differ from the base (a committed change named with --files).

A change to pyproject.toml or uv.lock affects every test file in these cases: a
change outside the [project] requirement lists, the
[tool.ruff], [tool.basedpyright], [tool.mutmut] and [tool.uv] tables (a
change to [tool.mutmut] selects the tests listed in _TOOL_TABLE_READERS), the lock's
resolution-markers and supported-markers and the locked packages, a change to
the project's own locked entry outside its dependency declarations, either
file missing or unparsable on either side, a listed pyproject.toml or uv.lock
that does not differ from the base (a committed change named with --files),
and a changed dependency the project declares outside the dev extra that the
rules above reach no test file from even through the test files naming
pyproject.toml or uv.lock (a checkout where none does). A changed dependency
declared only in the dev extra, or only locked as another package's
dependency, selects only the test files the import and name rules reach,
possibly none: such a package reaches the code through a declared package
that depends on it, which the rules above follow as well. A dependency
change wider than --max-share names on stderr the distributions that select
the most test files.

Changes are read from git: the diff from the merge base with --base (default
origin/master) to HEAD, plus staged, unstaged and untracked work. --files takes
an explicit list instead.

    python scripts/affected_tests.py                   list the selection
    python scripts/affected_tests.py --why             list with the reasons
    python scripts/affected_tests.py --files a.py b.py
    pytest $(python scripts/affected_tests.py) -m "not integration"

The selection is printed one path per line so it can be substituted into a
pytest command line; the summary goes to stderr. Stdout never leaves pytest
with an empty or a whole-suite argument list: when nothing is affected the one
line printed is tests/NO_TEST_FILE_IS_AFFECTED; when the selection is wider
than --max-share of all test files (the change touches a module most tests
import, so a run that wide is not a targeted run) the one line printed is
tests/SELECTION_TOO_WIDE_FOR_A_TARGETED_RUN_SEE_STDERR and the exit status is
3, with --list-wide printing the selection instead; when the script itself
fails the one line printed is tests/AFFECTED_TESTS_FAILED_SEE_STDERR and the
exit status is 1. None of those paths exists, so pytest refuses each one.

Stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import fnmatch
import functools
import json
import os
import re
import subprocess
import sys
import tomllib
import traceback
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_units  # noqa: E402
import judging_tests  # noqa: E402
import page_tests  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
_ROUTE_METHODS = {"get", "post", "put", "delete", "patch", "websocket", "api_route"}
_CONFTEST = "tests/conftest.py"
# The file name a test spells in a string when it reads a conftest.py itself.
_CONFTEST_READER = re.compile(r"conftest\.py")
class _RefusingGuard(NamedTuple):
    """A guard of tests/conftest.py, armed at import by *armed_by*, that does nothing but
    refuse a command. A change inside *definitions* reaches the test files of *proved_by*
    and the ones whose text matches *spelled*, the programs whose start it judges."""
    definitions: frozenset
    armed_by: str
    proved_by: tuple
    spelled: re.Pattern


_REFUSING_GUARDS = {
    "installer": _RefusingGuard(
        definitions=frozenset({"_installs_into_this_interpreter", "_installer_argv"}),
        armed_by="_arm_installer_guard",
        proved_by=("tests/test_conftest_installer_guard.py",),
        spelled=re.compile(r"(?<![A-Za-z0-9])(?:pip[0-9.]*|uv|venv|deps|model_packages"
                           r"|managed_comfy_provision)(?![A-Za-z0-9])")),
}
# Fixtures pytest and its plugins provide; a conftest definition under one of
# these names replaces it for every test and every fixture that asks for it.
_PYTEST_OWN_FIXTURES = frozenset({
    "cache", "capfd", "capfdbinary", "caplog", "capsys", "capsysbinary", "capteesys",
    "doctest_namespace", "monkeypatch", "pytestconfig", "pytester", "record_property",
    "record_testsuite_property", "record_xml_attribute", "recwarn", "request", "testdir",
    "tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory", "worker_id", "testrun_uid",
})
# Names pytest itself reads from a conftest.py.
_PYTEST_READS = frozenset({"collect_ignore", "collect_ignore_glob"})
# Calls that build a constant from constants.
_PURE_CALLS = frozenset({"frozenset", "set", "tuple", "list", "dict"})
# Module roots an automatic fixture may import and touch.
_FIXTURE_ROOTS = ("localm", "tests")
# Packages whose callers import and patch the package itself, which re-exports
# its submodules' names. Each counts as importing every module its own modules
# import.
_REEXPORT_FACADES = ("localm.setup_llama", "localm.bugreport", "localm.plugins.coder.languages")
_DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")
_UNREAD_TOOL_TABLES = ("ruff", "basedpyright")
_RESOLVER_TOOL_TABLES = ("uv",)
# Tool tables of pyproject.toml that only the listed test files read. A change
# confined to one selects those tests instead of every test file.
_TOOL_TABLE_READERS = {
    "mutmut": ("tests/test_check_mutation_floors.py", "tests/test_mutation_scope.py"),
}
_LOCK_FORK_KEYS = ("resolution-markers", "supported-markers")
_VERSION_FILE = "VERSION"
_PACKAGE_INIT = "localm/__init__.py"
_PROJECT_LOCK_SOURCE = {"editable": "."}
_VERSION_FILE_NAMES = ("pyproject.toml", "uv.lock", "CHANGELOG.md")
_VERSION_FILE_WORD = re.compile(r"(?<![A-Za-z0-9_])VERSION(?![A-Za-z0-9_])")
_CONFIG_MODULE = "localm/config.py"
_CONFIG_TABLE = "DEFAULT_CONFIG"
_SCHEMA_MODULE = "localm/settings_schema.py"
_SCHEMA_TABLE = "CORE_FIELDS"
_SCHEMA_ENTRY = "SettingField"
_SCHEMA_LABEL = "localm/settings_schema.py adds SettingField entries only"
# A test file whose name marks it as a test of the config or the settings.
_CONFIG_TEST_NAME = re.compile(r"(^|/)test_(?:config|settings)[^/]*\.py$")
# The default table, the settings-write validator that checks a write against
# it, and the settings schema module that every key needs a field in.
_CONFIG_TABLE_READER = re.compile(r"(?<!\w)(?:DEFAULT_CONFIG|validate_update|settings_schema)(?!\w)")
_DEV_EXTRA = "dev"
_REQUIREMENT_KEYS = ("dependencies", "optional-dependencies")
# Modules whose callers import and patch the module itself, which re-exports the
# names of the modules in the package mapped to it.
_REEXPORT_MODULE_FACADES = {"localm.rag.store": "localm.rag._store"}
# Test files that list a folder of the checkout instead of importing the module
# that changed, so neither the import graph nor a file-name match reaches a file
# added there. Each maps to the fnmatch patterns of the repository-relative
# paths it reads (`*` also matches `/`) and what it does with them. A file
# added, changed or deleted at a matching path selects the test.
# tests/test_tree_scanners_registered.py fails when a test file walks a folder
# of the checkout and is in neither this table nor _NOT_TREE_SCANNERS.
_PY = ("localm/*.py", "tests/*.py", "scripts/*.py")
_LOCALM_PY = ("localm/*.py",)
_TESTS_PY = ("tests/*.py",)
_GUI_STATIC = "localm/plugins/gui/static/"
_PLUGIN_STATIC = "localm/plugins/builtin/*/static/*"
_GUI_JS = (_GUI_STATIC + "*.js",)
_BUILTIN_PLUGINS = ("localm/plugins/builtin/*.toml",)
_WORKFLOWS = (".github/workflows/*",)
_RERANK_CORPUS = ("tests/fixtures/rag_rerank_eval/*",)
_TREE_SCANNERS: dict[str, tuple[tuple[str, ...], str]] = {
    "tests/test_routes_tell_no_owner_words.py": (
        ("localm/*.py", "localm/plugins/builtin/*"),
        "asks every route of the app with keys that are not the owner's"),
    "tests/plugins/coder/test_questions_need_a_console.py": (
        ("localm/plugins/coder/cli/*.py",), "reads every module of the coder CLI for its terminal checks"),
    "tests/plugins/coder/test_providers.py": (
        ("localm/plugins/*.py",), "reads every plugin module for base URLs and default models"),
    "tests/test_amx_weights_windows.py": (_LOCALM_PY, "reads every localm/*.py for direct model loads"),
    "tests/test_measured_sizing.py": (
        ("localm/inference/backends/llamacpp/*.py",), "parses the llama.cpp binding's modules"),
    "tests/test_acestep_v1_runner.py": (
        ("localm/media/acestep_v1/*.py",),
        "parses every module of the ACE-Step engine for the packages it imports"),
    "tests/test_gui_link_colours.py": (
        ("localm/plugins/gui/static/*", "localm/plugins/builtin/*/static/*"),
        "reads every GUI script and stylesheet for link classes and their colours"),
    "tests/test_update_gate.py": (
        ("localm/update_mechanism/*.py", "*.bat", "*.sh", "launcher.pyw", "installer/gui.py"),
        "builds its install from the update mechanism and reads every launch script"),
    "tests/test_filetimes.py": (
        ("localm/update_mechanism/*.py", "localm/_apply_update.py", "localm/update_package.py",
         "localm/updater_components.py", "localm/procs.py", "localm/_home_cfg.py", "localm/filetimes.py"),
        "copies the update program with the modules it takes along and starts the copy"),
    "tests/plugins/coder/test_run_nothing.py": (
        ("localm/plugins/coder/*.py",), "parses every module of the coder for the places that start a process"),
    "tests/plugins/coder/test_agent_stand_ins.py": (
        ("localm/plugins/coder/*.py", *_TESTS_PY),
        "parses every coder module for those that keep the agent and searches the tests for stand-ins of it"),
    "tests/plugins/coder/test_child_environment.py": (
        ("localm/plugins/coder/*.py",),
        "parses every coder module for program starts that pass no environment"),
    "tests/plugins/coder/test_language_table.py": (
        ("localm/plugins/coder/*.py",),
        "searches every module of the coder for a second list of languages"),
    "tests/plugins/coder/test_test_tool_table.py": (
        ("localm/plugins/coder/*.py",),
        "searches every module of the coder for a second list of test tools"),
    "tests/test_saving_is_safe.py": (
        ("localm/*.py", "localm/*.pyw", "installer/*.py", "installer/*.pyw", "scripts/*.py",
         "scripts/*.pyw", "docker/*.py"),
        "searches all product and script code for unsafe saves and names made from the time alone"),
    "tests/test_commands_are_not_glued.py": (
        ("localm/*.py", "localm/*.pyw", "installer/*.py", "installer/*.pyw", "scripts/*.py",
         "scripts/*.pyw", "docker/*.py", "launcher.pyw", "localm.py", "hatch_build.py"),
        "searches all product and script code for commands put together or split by hand"),
    "tests/test_coder_patterns_stay_fast.py": (
        ("localm/plugins/coder/*.py",),
        "looks at every search pattern in the modules of the coder"),
    "tests/plugins/coder/test_step_outcomes.py": (
        ("localm/plugins/coder/agent/*.py",),
        "searches the coding agent's modules for the calls that tell the page of a tool call"),
    "tests/plugins/coder/test_step_table.py": (
        ("localm/plugins/coder/*.py",),
        "searches every module of the coder for the reasons it gives the page"),
    "tests/plugins/coder/test_write_tool_callers.py": (
        _LOCALM_PY, "reads every localm/*.py for callers of the coder's write tools"),
    "tests/test_old_second_card.py": (_LOCALM_PY, "parses every localm/*.py for callers of vram_capacity"),
    "tests/test_torch_chat_on_chosen_cards.py": (_LOCALM_PY, "reads every localm/*.py for the engine processes it starts"),
    "tests/test_check_pins.py": (_LOCALM_PY, "greps every tracked localm/*.py for pin-shaped constants"),
    "tests/test_selfcmd.py": (_LOCALM_PY, "runs the hygiene gate's launch check over every shipped file"),
    "tests/test_host_weight_pinning.py": (_LOCALM_PY, "reads every localm/*.py for the no_host load parameter"),
    "tests/test_memory_priority_every_process.py": (
        _LOCALM_PY, "parses every localm/*.py for the process spawns that must lower memory priority"),
    "tests/test_no_job_objects.py": (_PY, "greps every .py under localm, scripts and tests for job-object calls"),
    "tests/test_update_old_code_is_gone.py": (
        _LOCALM_PY, "scans every localm module for the names of the old update swap"),
    "tests/test_procs_repair.py": (
        ("localm/__main__.py", "localm/cli/__init__.py", "localm/cli/_core.py", "localm/cli/doctor.py", "localm/procs*.py",
         "localm/updater*.py", "localm/update_mechanism/*"),
        "copies the localm package into an install of its own and starts its repair there"),
    "tests/test_embedding_model_writers_refuse_a_chat_model.py": (
        _LOCALM_PY, "reads every localm/*.py for embedding_model config writers"),
    "tests/test_streaming_response_closes_body.py": (_LOCALM_PY, "reads every localm/*.py for StreamingResponse uses"),
    "tests/test_install_start_folder.py": (_LOCALM_PY, "walks the AST of every localm .py for pip install commands"),
    "tests/test_process_start_sites.py": (
        ("localm/*.py", "installer/*.py", "runtime/*.py", "launcher.pyw", "hatch_build.py",
         "localm.py", "scripts/crash_recovery_watchdog.py", "scripts/report_issue.py",
         "scripts/rollback_update.py", "scripts/update_gate.pyw", "scripts/update_watchdog.py",
         "scripts/verify_release.py"),
        "walks the AST of every shipped Python file for process starts"),
    "tests/test_process_tree_guard.py": (
        _LOCALM_PY, "scans every localm module that lists processes for a parent pid read"),
    "tests/test_crash_watchdog_coder_jobs.py": (
        _LOCALM_PY, "scans every localm module for a uvicorn server served outside run_server"),
    "tests/test_amd_windows_torch_pin_one_source.py": (
        ("localm/*", "docs/*", "scripts/*", "installer/*", "docker/*", "README.md", "pyproject.toml",
         "uv.lock", "setup.bat", "setup.sh", "setup-gui.bat", "setup-gui.sh"),
        "greps the checkout for AMD ROCm torch builds"),
    "tests/test_no_gitignored_path_leak.py": (_PY, "scans the string literals of every tracked .py"),
    "tests/test_no_stray_encoding_cookie.py": (_PY, "reads the first lines of every .py"),
    "tests/test_bump_uv_pin.py": (("*",), "lists every tracked file outside tests/ and scripts/ that pins uv"),
    "tests/test_bump_koboldcpp_pin.py": (("*",), "greps every tracked file for the koboldcpp pin"),
    "tests/test_bump_sdcpp_pin.py": (("*",), "lists every tracked file for the sd.cpp pin"),
    "tests/test_bump_tts_bundle.py": (("localm/plugins/builtin/tts/static/vendor/*",),
                                      "lists the vendored TTS runtime"),
    "tests/test_bump_vendored_js.py": ((_GUI_STATIC + "vendor/*",), "copies the vendored GUI libraries"),
    "tests/test_merge_policy.py": (("*",), "checks every merge-policy pattern against the tracked files"),
    "tests/test_update_mechanism.py": (
        ("localm/update_mechanism/*", "localm/_apply_update.py", "localm/update_package.py",
         "localm/updater_components.py"),
        "runs a copy of the update mechanism and of the modules it loads by file path"),
    "tests/test_update_launchers.py": (("*",), "reads the git mode of every tracked file for the executable list"),
    "tests/test_native_stderr_redirect_scope.py": (_LOCALM_PY, "walks the AST of every localm .py for stderr redirects"),
    "tests/test_terminal_control_safety.py": (_LOCALM_PY, "walks the AST of every localm .py for rich Console imports"),
    "tests/test_model_name_gate.py": (_LOCALM_PY, "reads every localm .py for trust_remote_code=True"),
    "tests/test_no_unguarded_json_parse.py": (_LOCALM_PY, "walks the AST of every localm .py for unguarded JSON parses"),
    "tests/test_owner_predicate_single_owner.py": (_LOCALM_PY, "walks the AST of every localm .py for inline owner checks"),
    "tests/test_no_bare_secret_chmod.py": (_LOCALM_PY, "walks the AST of every localm .py for chmod 0o600 calls"),
    "tests/test_private_write_survives_a_reader.py": (
        _LOCALM_PY, "walks the AST of every localm .py for owner-only store writes"),
    "tests/test_no_untracked_authorization_header_writes.py": (
        _LOCALM_PY, "walks the AST of every localm .py for Authorization header writes"),
    "tests/test_hwdetect_recommended_is_legacy.py": (_LOCALM_PY, "walks the AST of every localm .py for .recommended reads"),
    "tests/test_install_manifest.py": (_LOCALM_PY, "walks the AST of every localm .py for data-dir children"),
    "tests/test_gui_js_route_contract.py": (_LOCALM_PY + _GUI_JS,
                                            "reads every localm .py for declared routes and every GUI script"),
    "tests/test_ctrlc_clean_stop.py": (_LOCALM_PY, "reads every localm .py for parent-death watchdog installs"),
    "tests/test_residency.py": (_LOCALM_PY, "greps every localm .py for active_requests mutations"),
    "tests/test_discover.py": (_LOCALM_PY, "walks the AST of every localm .py for calls to the discovery helpers"),
    "tests/test_outbound_call_sites_contract.py": (_LOCALM_PY, "classifies every outbound call site under localm/"),
    "tests/test_own_server_without_proxy.py": (_LOCALM_PY, "checks every localm .py for requests calls that may take a proxy to this machine"),
    "tests/test_one_server_switch_path.py": (_LOCALM_PY, "checks every localm module for a second server switch path"),
    "tests/test_session_mode_sentinel.py": (_LOCALM_PY, "scans every localm .py for session-mode writes"),
    "tests/test_settings_place_names.py": (_LOCALM_PY + ("docs/*", "README.md", "scripts/*.py",
                                           "localm/plugins/builtin/*/static/*.js",
                                           "localm/plugins/gui/static/app/remedies.js"),
                                           "checks the Settings places every localm .py, script, page script and docs page names"),
    "tests/test_fault_trace_threads.py": (_LOCALM_PY, "walks the AST of every localm .py for faulthandler calls"),
    "tests/test_media_backend_capabilities.py": (_LOCALM_PY, "checks which localm modules reach the media generators"),
    "tests/test_no_bare_uv_command.py": (_LOCALM_PY, "scans every localm .py for a bare uv command"),
    "tests/test_config_read_at_the_call.py": (_LOCALM_PY,
                                              "scans every localm .py for a config function imported by name"),
    "tests/test_package_folders.py": (_LOCALM_PY, "scans every localm .py for a search for packages as folders"),
    "tests/test_media_delete_outputs_setting.py": (_LOCALM_PY,
                                                   "checks every media call site under localm/ for delete_outputs"),
    "tests/test_sysprog.py": (_LOCALM_PY, "walks the AST of every localm .py for system program calls"),
    "tests/test_speech_engine.py": (_LOCALM_PY, "walks the AST of every localm .py for speech engine calls"),
    "tests/test_remote_backend_gate.py": (_LOCALM_PY, "scans every localm .py for remote backend calls"),
    "tests/test_event_loop_offload.py": (_LOCALM_PY, "runs the event-loop offload sweep over localm/"),
    "tests/test_config_reads_off_the_loop.py": (_LOCALM_PY,
                                                "walks the AST of every localm .py for store writes in async functions"),
    "tests/test_mtp_arch_allowlist.py": (_LOCALM_PY, "runs the MTP architecture gate over localm/"),
    "tests/test_config_write.py": (("localm/plugins/*.py",), "scans every plugin module for direct config writes"),
    "tests/test_rag_save_is_one_change.py": (
        ("localm/rag/store.py", "localm/rag/_store/*.py"), "reads every module of the RAG store for file writes"),
    "tests/test_rag_store_live_lookups.py": (("localm/rag/_store/*.py",), "reads every module of the RAG store"),
    "tests/test_setup_llama_live_lookups.py": (("localm/setup_llama/*.py",), "reads every module of setup_llama"),
    "tests/test_vc_runtime.py": (("localm/setup_llama/*.py", "localm/media/sdcpp/*.py",
                                  "setup.bat", "installer/gui.py"),
                                 "reads setup_llama, sdcpp, setup.bat and the GUI installer for the Visual C++ offer"),
    "tests/test_docs_reaudit_enumerations.py": (
        ("localm/inference/routes/*.py", "localm/inference/backends/llamacpp/*.py"),
        "compares the documented route and backend modules with the folders"),
    "tests/test_pretokenizer_guard.py": (("localm/inference/routes/*.py",), "reads every inference route module"),
    "tests/test_models_page.py": (("localm/plugins/builtin/*",) + ("localm/media/*", "localm/inference/backends/*.py"),
                                  "lists every plugin, media runtime and backend"),
    "tests/test_builtin_manifests.py": ((*_BUILTIN_PLUGINS, "localm/plugins/builtin/*/plug.py"),
                                        "reads every built-in plugin manifest and looks for the module it names"),
    "tests/test_builtin_plugins_contract.py": ((*_BUILTIN_PLUGINS, _PLUGIN_STATIC),
                                               "reads every built-in plugin manifest and the page file it names"),
    "tests/test_scopes.py": (_BUILTIN_PLUGINS, "reads every built-in plugin manifest"),
    "tests/test_gui.py": (_GUI_JS, "serves one discovered GUI script"),
    "tests/test_gui_esm_integrity.py": (_GUI_JS, "parses every GUI app and page module"),
    "tests/test_gui_no_import_reassignment.py": (_GUI_JS, "parses every GUI app and page module"),
    "tests/test_gui_render_loop.py": (_GUI_JS, "reads every GUI script"),
    "tests/test_gui_slash_menu.py": (_GUI_JS, "reads every GUI script"),
    "tests/test_gui_no_native_dialogs.py": ((_GUI_STATIC + "*", "localm/plugins/builtin/*/static/*"),
                                            "reads every GUI script and page for native browser dialogs"),
    "tests/test_page_texts_name_no_command.py": ((_GUI_STATIC + "*", "localm/plugins/builtin/*/static/*"),
                                                 "reads every text of the GUI for commands of the terminal"),
    "tests/test_server_texts_have_a_remedy.py": (("localm/*.py", _GUI_STATIC + "*", "tests/data/server_texts_open.json"),
                                                 "sends every string of the server through the GUI's list of remedies"),
    "tests/test_server_texts_name_no_switch.py": (("localm/*.py", _GUI_STATIC + "app/remedies.js",
                                                   "tests/data/server_switches_terminal.json"),
                                                  "looks for switches of the terminal in every string of the server"),
    "tests/test_server_texts_are_swapped_whole.py": (("localm/*.py", _GUI_STATIC + "app/remedies.js"),
                                                     "holds the GUI's list of remedies against every sentence of the server"),
    "tests/test_static_cache.py": (_GUI_JS, "checks the cache headers of every GUI script"),
    "tests/test_i18n_language_setting.py": ((_GUI_STATIC + "i18n/*",), "lists the GUI translation catalogs"),
    "tests/test_protocol.py": ((_GUI_STATIC + "i18n/*",), "reads every GUI translation catalog"),
    "tests/test_third_party_notices.py": (
        (_GUI_STATIC + "vendor/*", "localm/plugins/builtin/tts/static/vendor/*"),
        "lists the licence files of the vendored libraries"),
    "tests/test_bugreport.py": (("docs/*",), "reads every docs page"),
    "tests/test_docs_cli_examples_use_real_flags.py": (("docs/*", "README.md"),
                                                       "checks every command line in the docs"),
    "tests/test_export_openapi.py": (("docs/*",), "lists every docs page against the site navigation"),
    "tests/test_docs_pages.py": (
        ("docs/*", "README.md", "localm/*.py", "localm/*.js", "localm/*.json", "localm/*.html", "installer/*",
         "setup.sh", "setup.bat", "install.sh"),
        "checks the links and paragraphs of every docs page, and every page the program names"),
    "tests/test_settings_page.py": (
        ("docs/settings.md", "localm/*.py", "launcher.pyw", "localm.bat", "docker/*.sh"),
        "searches the program for every environment variable on the settings page"),
    "tests/test_ci_schedule_split.py": (_WORKFLOWS, "reads every workflow"),
    "tests/test_schedule_gate.py": (_WORKFLOWS, "reads every workflow"),
    "tests/test_supply_chain_workflows.py": (_WORKFLOWS, "checks the action pins of every workflow"),
    "tests/test_workflow_pip_installs_are_hash_pinned.py": (
        _WORKFLOWS + (".github/requirements/*",), "checks every workflow and requirement set"),
    "tests/test_installer_batch.py": (("*.bat",), "checks every batch file at the repository root"),
    "tests/test_rag_store_contract.py": (("tests/fixtures/rag_store_v1/*",), "lists the stored collections"),
    "tests/test_qwen4_support.py": (("tests/fixtures/gemma4_chat_templates/*",
                                     "tests/fixtures/harmony_chat_templates/*"),
                                    "checks every other family's template fixture"),
    "tests/test_routing_reading_pinned.py": (("tests/*.py",),
                                            "greps every test file for a direct routing reading override"),
    "tests/test_rag_rerank_gate_real.py": (_RERANK_CORPUS, "ingests the evaluation corpus"),
    "tests/test_rag_rerank_replay.py": (
        (*_RERANK_CORPUS, "localm/rag/*.py"),
        "replays the search gates over the evaluation corpus"),
    "tests/test_rag_rerank_stage.py": (_RERANK_CORPUS, "ingests the evaluation corpus"),
    "tests/test_page_tests.py": (("tests-js/*.test.mjs",), "chooses among every tests-js test for a changed word"),
    "tests/test_gui_tests_scope.py": (("tests-js/*", "localm/plugins/builtin/*"),
                                      "resolves the files every tests-js source reads"),
    "tests/test_tree_scanners_registered.py": (("tests/*.py", "scripts/*.py"), "finds the folder walks of every test and script"),
    "tests/test_native_fault_debug_log_hint.py": (("localm/inference/*.py",), "scans every localm/inference .py"),
    "tests/test_debug_scrub.py": (_TESTS_PY, "walks the AST of every test file for delenv of LOCALM_DEBUG"),
    "tests/test_real_gguf_gate.py": (_TESTS_PY, "scans every test file for broad skips around model loads"),
    "tests/test_time_sleep_replacements_are_thread_scoped.py": (
        _TESTS_PY, "walks the AST of every test file for replacements of time.sleep"),
    "tests/test_tk_root.py": (_TESTS_PY,"scans every test file that builds Tk windows"),
    "tests/test_bugreport_live_lookups.py": (_TESTS_PY + ("localm/bugreport/*.py",),
                                             "scans every test file that mentions bugreport"),
    "tests/test_no_console_window.py": (_TESTS_PY, "scans every test file for window-opening calls"),
    "tests/test_ci_runner_files.py": (("scripts/*.py",), "reads every scripts/*.py for runner-file variable reads"),
    "tests/test_bugreport_network_off.py": (_LOCALM_PY,
                                            "scans the string literals of every localm module for a "
                                            "net-off refusal not taken from config"),
    "tests/test_doctor_exit_and_findings.py": (_LOCALM_PY,
                                               "reads every localm module for test-only "
                                               "environment switches"),
    "tests/test_store_lock_create_refused.py": (_LOCALM_PY,
                                                "walks the AST of every localm .py for O_EXCL lock-file creates"),
    "tests/test_check_llama_abi.py": (_LOCALM_PY,
                                      "walks the AST of every localm .py for the native functions it binds"),
    "tests/plugins/coder/test_no_hardcoded_call_examples.py": (
        ("localm/plugins/coder/*.py",),
        "walks the AST of every coder .py for hard-coded tool-call examples"),
    "tests/test_debug_content_in_reports.py": (
        _LOCALM_PY, "walks the AST of every localm .py for log calls behind the content gate"),
    "tests/test_watch_route.py": (
        ("localm/plugins/*.py", _GUI_STATIC + "app/watch.js"),
        "reads every plugin module for routes that answer with an event stream"),
}
# Test files that walk a folder of the checkout, or load a module that does,
# while their result does not depend on what that folder holds, or is looked at another
# way (the hygiene step of the pull request, the night), with how.
_NOT_TREE_SCANNERS: dict[str, str] = {
    "tests/test_ci_scope.py": "tries the choice of jobs; who names a file nothing reads is looked at in the night",
    "tests/test_affected_tests.py": "tries the choice of tests, partly on the checkout: what it finds there is looked at in the night",
    "tests/test_affected_tests_indirect_reach.py": "tries the choice of tests, partly on the checkout: what it finds there is looked at in the night",
    "tests/test_check_hygiene.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_check_hygiene_import_baseline.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_check_hygiene_import_cycles.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_check_hygiene_layering.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_check_hygiene_response_keys.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_check_hygiene_sw_cache.py": "tries the hygiene check, which itself runs over every file on every pull request",
    "tests/test_info_unusable_temp_and_home_cfg.py": "starts `localm info` of the checkout and looks through none of its folders",
    "tests/test_acestep_v1_parts.py": "lays the official part files out in a models folder in tmp_path",
    "tests/test_check_hygiene_non_ascii_paths.py": "runs the hygiene file list on a repository in tmp_path",
    "tests/test_check_hygiene_no_child_console_print.py": "reads the fixed module list check_hygiene names",
    "tests/test_check_hygiene_push.py": "copies scripts/check_hygiene.py into repositories in tmp_path",
    "tests/test_conftest_isolation_guards.py": "runs one named test file",
    "tests/test_config_reading.py": "loads scripts.report_issue, whose log glob reads the data folder, not the checkout",
    "tests/test_report_setup_failure.py":
        "loads scripts.report_issue, whose log glob reads the data folder, not the checkout",
    "tests/test_confirm_sdcpp_runtime.py": "reads the sd.cpp pin file only",
    "tests/test_confirm_comfyui_runtime.py": "writes a source record into a ComfyUI tree in tmp_path",
    "tests/test_comfy_torch_choice.py": "writes a source record into a ComfyUI tree in tmp_path; of the "
                                        "checkout it uses fixed files and the running code",
    "tests/test_bump_gguf_node_pin.py": "runs the pin scan on a copy in tmp_path",
    "tests/test_dependabot_groups.py": "uses the selector's requirement parsing only",
    "tests/test_restart_record.py": "puts the checkout on the path of the server it starts; reads none of it",
    "tests/test_run_affected_tests.py": "runs the selector with a stand-in or for one named file",
    "tests/test_affected_tests_conftest.py": "runs the selector on a repository in tmp_path",
    "tests/test_shard.py": "lists the test files of a folder in tmp_path",
    "tests/test_tests_since.py": "reads run results with tests/_shard.py, which lists no folder for that",
    "tests/test_rollback_standalone.py": "lists the update backup folder of an install in tmp_path",
    "tests/test_update_records_survive_a_cut_write.py": "loads scripts.rollback_update, whose listing reads the updates folder in tmp_path",
    "tests/test_update_watchdog.py": "lists the update backup folder of an install in tmp_path",
    "tests/test_update_all_or_nothing.py": "lists the update backup folder of an install in tmp_path",
    "tests/test_bugreport_email_redaction.py": "the report script lists home/logs, which is not tracked",
    "tests/test_bugreport_host_redaction.py": "the report script lists home/logs, which is not tracked",
    "tests/test_bugreport_scrub_parity.py": "the report script lists home/logs, which is not tracked",
    "tests/test_standalone_reporters_known_keys.py": "the report script lists home/logs, which is not tracked",
    "tests/test_report_issue_net_mode.py": "lists the bug-reports folder of a clone in tmp_path",
    "tests/test_bugreport_stdin_interactive.py": "the report script lists home/logs, which is not tracked",
    "tests/test_report_gaps.py": "loads scripts.report_issue for its scrubber only",
    "tests/test_report_issue_standalone.py": "the report script lists home/logs, which is not tracked",
    "tests/test_report_issue_url.py": "the report script lists home/logs, which is not tracked",
    "tests/test_report_issue_blank_url.py": "the report script lists home/logs, which is not tracked",
    "tests/test_installer_gui_journal.py": "reads the install journal of a root in tmp_path",
    "tests/test_launcher_console_hold.py": "names scripts/report_issue.py in a command line and starts nothing",
    "tests/test_installer_gui.py": "loads scripts.report_issue to read one constant; it calls nothing that lists a folder",
    "tests/test_docker_image_files.py": "puts the checkout path into an environment mapping",
    "tests/test_update_components.py": "reads named pin and archive files",
    "tests/test_update_steps_packages.py": "reads the checkout's pyproject.toml only",
    "tests/test_update_steps_run.py": "starts the app of the checkout and asks it for its version",
    "tests/test_update_old_clients.py": "starts the app of the checkout and asks it for its version",
    "tests/test_uv_tool.py": "reads the uv pin file",
    "tests/test_uv_lock_platform_forks.py": "reads uv.lock and named pages of the docs",
    "tests/test_shell_entrypoints_executable.py": "reads the index mode of a fixed list of files",
    "tests/test_llama_pin_constant_and_currency.py": "names check_llama_abi.py as a workflow step without running it",
}
# {test file of _TREE_SCANNERS: how its tests that read the checkout depend on
# nothing but the text and the names of tracked files}. When only the scan
# selects such a file, these tests run on Linux alone. Any other file runs them
# on both systems. test_the_registry_matches_the_walks_of_the_checkout refuses a
# file whose reading tests touch the system (tests/_tree_walks.py system_signs).
_TEXT_SCANS: dict[str, str] = {
    "tests/test_config_read_at_the_call.py": "parses the text of localm/*.py",
    "tests/test_merge_policy.py": "reads the text of every tracked file",
    "tests/test_no_gitignored_path_leak.py": "reads the text of localm/*.py, tests/*.py, scripts/*.py",
    "tests/plugins/coder/test_child_environment.py": "reads the text of localm/plugins/coder/*.py",
    "tests/plugins/coder/test_language_table.py": "reads the text of localm/plugins/coder/*.py",
    "tests/plugins/coder/test_run_nothing.py": "reads the text of localm/plugins/coder/*.py",
    "tests/plugins/coder/test_step_table.py": "reads the text of localm/plugins/coder/*.py",
    "tests/test_bump_koboldcpp_pin.py": "reads the text of every tracked file",
    "tests/test_bump_sdcpp_pin.py": "reads the text of every tracked file",
    "tests/test_ci_schedule_split.py": "reads the text of .github/workflows/*",
    "tests/test_crash_watchdog_coder_jobs.py": "reads the text of localm/*.py",
    "tests/test_ctrlc_clean_stop.py": "reads the text of localm/*.py",
    "tests/test_debug_content_in_reports.py": "reads the text of localm/*.py",
    "tests/test_debug_scrub.py": "reads the text of tests/*.py",
    "tests/test_discover.py": "reads the text of localm/*.py",
    "tests/test_docs_cli_examples_use_real_flags.py": "reads the text of docs/*, README.md",
    "tests/test_docs_pages.py": "reads the text of docs/*, README.md, localm/*.py",
    "tests/test_embedding_model_writers_refuse_a_chat_model.py": "reads the text of localm/*.py",
    "tests/test_export_openapi.py": "reads the text of docs/*",
    "tests/test_fault_trace_threads.py": "reads the text of localm/*.py",
    "tests/test_gui_esm_integrity.py": "reads the text of localm/plugins/gui/static/*.js",
    "tests/test_gui_js_route_contract.py": "reads the text of localm/*.py, localm/plugins/gui/static/*.js",
    "tests/test_media_backend_capabilities.py": "reads the text of localm/*.py",
    "tests/test_models_page.py": "reads the text of localm/plugins/builtin/*, localm/media/*, localm/inference/backends/*.py",
    "tests/test_mtp_arch_allowlist.py": "reads the text of localm/*.py",
    "tests/test_old_second_card.py": "reads the text of localm/*.py",
    "tests/test_package_folders.py": "reads the text of localm/*.py",
    "tests/test_process_tree_guard.py": "reads the text of localm/*.py",
    "tests/test_rag_store_live_lookups.py": "reads the text of localm/rag/_store/*.py",
    "tests/test_real_gguf_gate.py": "reads the text of tests/*.py",
    "tests/test_selfcmd.py": "reads the text of localm/*.py",
    "tests/test_settings_page.py": "reads the text of docs/settings.md, localm/*.py, launcher.pyw",
    "tests/test_setup_llama_live_lookups.py": "reads the text of localm/setup_llama/*.py",
    "tests/test_store_lock_create_refused.py": "reads the text of localm/*.py",
    "tests/test_tk_root.py": "reads the text of tests/*.py",
    "tests/test_torch_chat_on_chosen_cards.py": "reads the text of localm/*.py",
    "tests/test_tree_scanners_registered.py": "reads the text of localm/*.py, tests/*.py, scripts/*.py",
    "tests/test_update_old_code_is_gone.py": "reads the text of localm/*.py",
    "tests/test_watch_route.py": "reads the text of localm/plugins/*.py, localm/plugins/gui/static/app/watch.js",
    "tests/test_workflow_pip_installs_are_hash_pinned.py": "reads the text of .github/workflows/*, .github/requirements/*",
    "tests/plugins/coder/test_no_hardcoded_call_examples.py": "parses the text of localm/plugins/coder/*.py",
    "tests/plugins/coder/test_providers.py": "searches the text of localm/plugins/*.py",
    "tests/plugins/coder/test_write_tool_callers.py": "searches the text of localm/*.py",
    "tests/test_amx_weights_windows.py": "searches the text of localm/*.py",
    "tests/test_bugreport.py": "searches the text of docs/*",
    "tests/test_bugreport_live_lookups.py": "parses the text of tests/*.py and localm/bugreport/*.py",
    "tests/test_config_reads_off_the_loop.py": "parses the text of localm/*.py",
    "tests/test_config_write.py": "parses the text of localm/plugins/*.py",
    "tests/test_doctor_exit_and_findings.py": "searches the text of localm/*.py",
    "tests/test_event_loop_offload.py": "parses the text of localm/*.py",
    "tests/test_gui_link_colours.py": "searches the text of the GUI/* and localm/plugins/builtin/*/static/*",
    "tests/test_gui_no_import_reassignment.py": "searches the text of the GUI/*.js",
    "tests/test_gui_render_loop.py": "searches the text of the GUI/*.js",
    "tests/test_gui_slash_menu.py": "searches the text of the GUI/*.js",
    "tests/test_hwdetect_recommended_is_legacy.py": "parses the text of localm/*.py",
    "tests/test_i18n_language_setting.py": "compares the names of tracked files with a text",
    "tests/test_installer_batch.py": "searches the text of *.bat",
    "tests/test_media_delete_outputs_setting.py": "parses the text of localm/*.py",
    "tests/test_native_fault_debug_log_hint.py": "parses the text of localm/inference/*.py",
    "tests/test_native_stderr_redirect_scope.py": "parses the text of localm/*.py",
    "tests/test_no_bare_secret_chmod.py": "parses the text of localm/*.py",
    "tests/test_no_bare_uv_command.py": "parses the text of localm/*.py",
    "tests/test_no_job_objects.py": "searches the text of localm/*.py, tests/*.py and others",
    "tests/test_no_unguarded_json_parse.py": "parses the text of localm/*.py",
    "tests/test_no_untracked_authorization_header_writes.py": "parses the text of localm/*.py",
    "tests/test_one_server_switch_path.py": "parses the text of localm/*.py",
    "tests/test_outbound_call_sites_contract.py": "parses the text of localm/*.py",
    "tests/test_own_server_without_proxy.py": "parses the text of localm/*.py",
    "tests/test_owner_predicate_single_owner.py": "parses the text of localm/*.py",
    "tests/test_page_texts_name_no_command.py": "searches the text of the GUI/* and localm/plugins/builtin/*/static/*",
    "tests/test_private_write_survives_a_reader.py": "parses the text of localm/*.py",
    "tests/test_process_start_sites.py": "parses the text of localm/*.py, installer/*.py and others",
    "tests/test_protocol.py": "searches the text of the GUI/i18n/*",
    "tests/test_remote_backend_gate.py": "parses the text of localm/*.py",
    "tests/test_residency.py": "searches the text of localm/*.py",
    "tests/test_schedule_gate.py": "parses the text of .github/workflows/*",
    "tests/test_scopes.py": "parses the text of localm/plugins/builtin/*",
    "tests/test_session_mode_sentinel.py": "parses the text of localm/*.py",
    "tests/test_speech_engine.py": "parses the text of localm/*.py",
    "tests/test_streaming_response_closes_body.py": "parses the text of localm/*.py",
    "tests/test_supply_chain_workflows.py": "parses the text of .github/workflows/*",
    "tests/test_sysprog.py": "parses the text of localm/*.py",
    "tests/test_terminal_control_safety.py": "parses the text of localm/*.py",
    "tests/test_third_party_notices.py": "searches the text of the GUI/vendor/* and localm/plugins/builtin/tts/static/vendor/*",
    "tests/test_time_sleep_replacements_are_thread_scoped.py": "parses the text of tests/*.py",
}
#: The files of scripts/ a release ships. Every other one is an internal tool.
SHIPPED_SCRIPTS = frozenset(f"scripts/{name}" for name in (
    "crash_recovery_watchdog.py", "report_issue.ps1", "report_issue.py", "rollback_update.py",
    "setup_failure.py", "update_gate.bat", "update_gate.pyw", "update_gate.sh", "update_watchdog.py",
    "verify_release.py"))
#: The files of tests/ that belong to the internal tools.
_TOOL_HELPERS = ("tests/_shard.py", "tests/_text_answers.py", "tests/_tree_walks.py")
#: The scans a tool_change() keeps: the registry of these scans, and the check of how
#: scripts write to the files of the CI runner.
_TOOL_SCANS = frozenset({"tests/test_tree_scanners_registered.py", "tests/test_ci_runner_files.py"})
#: Opens the reason of a test file selected by a change that tool_change() accepts:
#: it runs on Linux only.
LINUX_ONLY = "[linux] "
#: The test files that try the choice of tests and the checks of the pull request itself.
#: A change outside TOOL_FOLDERS does not select them, whatever they name or import: the
#: names of localm's files in them are samples.
TOOL_TESTS = frozenset(f"tests/test_{name}.py" for name in (
    "affected_tests", "affected_tests_conftest", "affected_tests_indirect_reach", "check_hygiene",
    "check_hygiene_import_baseline", "check_hygiene_import_cycles", "check_hygiene_layering",
    "check_hygiene_non_ascii_paths", "check_hygiene_push", "check_hygiene_response_keys", "check_hygiene_sw_cache",
    "ci_scope", "merge_policy", "run_affected_tests", "tests_since"))
TOOL_FOLDERS = ("scripts/", "tests/", ".github/workflows/", ".github/rulesets/")
#: The files of the checkout whose name is a common sample in tests, with the test files that
#: read them. A test file that only spells such a name is not selected for it.
#: tests/test_affected_tests.py refuses one that names the file in the checkout and is not here.
_READ_BY: dict[str, tuple[str, ...]] = {
    "README.md": ("tests/test_readme_claims.py", "tests/test_readme_license.py",
                  "tests/test_security_doc_enumerations.py", "tests/test_uv_installer_pin.py"),
    ".github/requirements/README.md": (),
    "CHANGELOG.md": ("tests/test_changelog_endpoint.py", "tests/test_docs_site_version_line.py", "tests/test_version.py"),
    "LICENSE": ("tests/test_docker_image_files.py",),
    ".gitattributes": ("tests/plugins/coder/test_restricted_git_paths.py",),
    ".gitignore": ("tests/test_install_manifest.py", "tests/test_procs.py", "tests/test_update_mechanism.py"),
    "package.json": ("tests/test_ci_scope.py", "tests/test_server_switch_entry_points.py"),
    "package-lock.json": (),
}
#: Opens the reason of a scanning test file that also reads the changed file by its name.
_BY_NAME = "reads by its name "
#: The modules whose functions tool_NAME the coder's agent calls by NAME, and what opens the
#: reason of a test file that spells one.
_CODER_TOOLS = "localm/plugins/coder/tools/"
_CALLS_TOOL = "calls the coder's tool "
#: Opens the reason of a test file that only _TREE_SCANNERS selects (--why).
SCAN_ONLY = "[scan] "
_ROOT_DECLARATIONS = ("dependencies", "optional-dependencies", "dev-dependencies")
_ROOT_METADATA_DECLARATIONS = ("requires-dist", "requires-dev", "provides-extras")
_SOURCE_ROOTS = ("localm", "scripts", "tests")
_TESTS_ROOT = "tests"
# Folders whose files import each other by the bare name.
_BARE_ROOTS = ("scripts/", _TESTS_ROOT + "/")
_TEST_FILE = re.compile(r"(^|/)test_[^/]*\.py$")
# A string literal that is a distribution or import name, alone or opening a
# requirement (an extras list, a version specifier, a marker, a direct reference).
_NAME_LITERAL = re.compile(
    r"\s*([A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*?)\s*"
    r"(?:\[[^\]]*\]\s*)?(?:$|[<>=!~;@])")
# A plugin manifest of the package: the modules under its folder use every
# distribution of each extra its [plugin] requires_extras names.
_PLUGIN_MANIFEST = re.compile(r"^localm/(?:.+/)?plugin\.toml$")
# The dependency files a test names when it reads the declared or locked set.
_DEPENDENCY_SET_NAMES = ("pyproject.toml", "uv.lock")
_WIDE_EXIT = 3
# How many of the distributions selecting the most test files a wide selection names.
_WIDE_DEPENDENCIES = 5
_NOTHING_AFFECTED = "tests/NO_TEST_FILE_IS_AFFECTED"
_TOO_WIDE = "tests/SELECTION_TOO_WIDE_FOR_A_TARGETED_RUN_SEE_STDERR"
_FAILED = "tests/AFFECTED_TESTS_FAILED_SEE_STDERR"


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=True).stdout


def _tracked(prefix: str) -> list[str]:
    """Tracked plus untracked, not ignored, files under *prefix*."""
    files: list[str] = []
    for extra in ((), ("--others", "--exclude-standard")):
        out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", *extra, "--", prefix],
                             capture_output=True, check=True).stdout
        files.extend(p for p in out.decode("utf-8").split("\0") if p)
    return files


def module_name(rel: str) -> str:
    """The dotted module name of a repository-relative .py path."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _import_statements(tree: ast.AST):
    """The import statements of *tree*, wherever a statement can stand."""
    blocks = [tree]
    while blocks:
        block = blocks.pop()
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            inner = getattr(block, field, None)
            if isinstance(inner, list):
                blocks += inner
                yield from (node for node in inner if isinstance(node, (ast.Import, ast.ImportFrom)))


def imported_names(source: str, own: str, is_package: bool) -> set[str]:
    """Every dotted name *source* imports: plain and from-imports (each
    imported attribute also as `module.attr`, so a submodule import resolves),
    relative imports made absolute against *own*, and a literal
    `import_module("x")` target."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out: set[str] = set()
    for node in ast.walk(tree) if "import_module" in source else _import_statements(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = own.split(".") if is_package else own.split(".")[:-1]
                base = base[:len(base) - node.level + 1]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in node.names)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "import_module" and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            out.add(node.args[0].value)
    return out


def _top_levels(names: set[str]) -> set[str]:
    """The first component of each dotted name in *names*."""
    return {n.split(".", 1)[0] for n in names if n}


def named_distributions(source: str) -> set[str]:
    """The normalized names *source* spells as a whole string literal (`"librosa"`,
    `"open-clip-torch"`) or as the name opening a requirement literal
    (`"librosa>=0.11"`, `"mir_eval; sys_platform != 'win32'"`, `"uv[extra]"`)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _NAME_LITERAL.match(node.value)
            if m:
                out.add(dist_key(m.group(1)))
    return out


def plugin_extras(manifest: str) -> list[str]:
    """The extras the [plugin] requires_extras list of a plugin.toml text names;
    empty when the text does not parse or the key is not a list of strings."""
    try:
        extras = tomllib.loads(manifest).get("plugin", {}).get("requires_extras", [])
    except tomllib.TOMLDecodeError:
        return []
    if not isinstance(extras, list):
        return []
    return [e for e in extras if isinstance(e, str)]


@functools.cache
def route_prefixes(source: str) -> frozenset[str]:
    """The static prefix of every literal or f-string route path a decorated
    handler in *source* registers. A prefix cut short by a placeholder that
    keeps fewer than two path segments (`/api/` of `/api/{media}/workflows`)
    is left out."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return frozenset()
    out: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr in _ROUTE_METHODS and dec.args):
                continue
            arg = dec.args[0]
            text = None
            cut = False
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                text = arg.value
            elif isinstance(arg, ast.JoinedStr) and arg.values \
                    and isinstance(arg.values[0], ast.Constant):
                text = str(arg.values[0].value)
                cut = len(arg.values) > 1
            if text and text.startswith("/"):
                prefix = text.split("{", 1)[0]
                cut = cut or prefix != text
                if cut and len([seg for seg in prefix.split("/") if seg]) < 2:
                    continue
                if len(prefix) > 1:
                    out.add(prefix)
    return frozenset(out)


#: Scripts a script starts from a table: script -> the started ones.
_STARTED_FROM_A_TABLE: dict[str, tuple[str, ...]] = {
    "scripts/check_pins.py": ("scripts/check_llama_pin.py", "scripts/check_llama_rocm_pin.py",
                              "scripts/check_comfyui_pin.py", "scripts/check_amd_rocm_wheels_pin.py"),
}


def joined_files(source: str) -> set[str]:
    """The Python files *source* joins a path to: `x.py` in `folder / "x.py"`."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    return {node.right.value.rsplit("/", 1)[-1] for node in ast.walk(tree)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant) and str(node.right.value).endswith(".py")}


def lending_tests(names: set[str]) -> set[str]:
    """The test files among the dotted *names* a test file imports, as test_module() writes them."""
    found = set()
    for parts in (name.split(".") for name in names):
        at = next((i for i, part in enumerate(parts) if part.startswith("test_")), None)
        if at is not None and parts[0] not in ("localm", "scripts"):
            found.add(".".join(parts[:at + 1]).removeprefix("tests."))
    return found


def test_module(rel: str) -> str:
    """The dotted name of the test file *rel* below tests/."""
    return module_name(rel).removeprefix("tests.")


def _whole_file_name(name: str) -> re.Pattern[str]:
    """*name* where it is not part of a longer name: `es.json` in `docs/es.json`
    and after a written escape (`\\nes.json`), not in `modules.json`, and `app.js`
    not in `app.json`."""
    return re.compile(r"(?:(?<![\w-])|(?<=\\[abfnrtv]))" + re.escape(name) + r"(?!\w)")


def _spelled(rel: str) -> re.Pattern[str]:
    """The file name of *rel*, a Python file outside localm/, or its name without the
    ending as a whole string: `_load("merge_policy")` loads scripts/merge_policy.py."""
    path = Path(rel)
    return re.compile(_whole_file_name(path.name).pattern + r"""|(["'])""" + re.escape(path.stem) + r"\1")


class _Needle(NamedTuple):
    """What a test file has to name for a change to select it. Every match of
    *pattern* contains *part*."""
    label: str
    part: str
    pattern: re.Pattern[str]

    def found_in(self, text: str) -> bool:
        return self.part in text and self.pattern.search(text) is not None


class Graph:
    """Import edges over the tracked source files (localm/, scripts/, and the
    helper modules under tests/) and the test files (tests/**/test_*.py)."""

    def __init__(self) -> None:
        self.sources: dict[str, str] = {}          # module name -> relative path
        self.aliases: dict[str, str] = {}          # importable spelling -> module name
        self.reverse: dict[str, set[str]] = {}     # module -> modules importing it
        self.test_files: list[str] = []
        self.test_imports: dict[str, set[str]] = {}
        self.borrowers: dict[str, set[str]] = {}   # test_module() -> test files importing that test file
        self.source_top: dict[str, set[str]] = {}  # module name -> top-level names it imports
        self.test_top: dict[str, set[str]] = {}    # test file -> top-level names it imports
        self.source_named: dict[str, set[str]] = {}  # module name -> names its string literals spell
        self.extra_users: dict[str, set[str]] = {}   # extra -> modules of a plugin that requires it
        self.by_definition: dict[tuple, tuple[dict[str, str], dict[str, str]]] = {}   # what _by_definition found
        manifests: list[str] = []
        for root in _SOURCE_ROOTS:
            for rel in _tracked(root):
                if _PLUGIN_MANIFEST.match(rel):
                    manifests.append(rel)
                if not rel.endswith(".py"):
                    continue
                if _TEST_FILE.search(rel):
                    self.test_files.append(rel)
                    continue
                mod = module_name(rel)
                self.sources[mod] = rel
                self.aliases[mod] = mod
                if rel.startswith(_BARE_ROOTS) and "." in mod:
                    self.aliases.setdefault(mod.split(".", 1)[1], mod)
        self.test_files.sort()
        for mod, rel in self.sources.items():
            text = _read(rel)
            names = imported_names(text, mod, rel.endswith("__init__.py"))
            self.source_top[mod] = _top_levels(names)
            self.source_named[mod] = named_distributions(text)
            used = self.resolve(names)
            if rel.startswith("scripts/"):
                started = {f"scripts/{name}" for name in joined_files(text)} | set(_STARTED_FROM_A_TABLE.get(rel, ()))
                used |= {m for m in map(module_name, started) if m in self.sources}
            for dep in used:
                if dep != mod:
                    self.reverse.setdefault(dep, set()).add(mod)
        for facade, pkg in _REEXPORT_MODULE_FACADES.items():
            if facade not in self.sources:
                continue
            inside = {m for m in self.sources if m == pkg or m.startswith(pkg + ".")}
            for dep, users in self.reverse.items():
                if dep != facade and dep not in inside and users & inside:
                    users.add(facade)
        for rel in self.test_files:
            names = imported_names(_read(rel), module_name(rel), False)
            self.test_top[rel] = _top_levels(names)
            self.test_imports[rel] = self.resolve(names)
            for lender in lending_tests(names) - {test_module(rel)}:
                self.borrowers.setdefault(lender, set()).add(rel)
        for facade in _REEXPORT_FACADES:
            if facade not in self.sources:
                continue
            for dep, users in self.reverse.items():
                inside = dep == facade or dep.startswith(facade + ".")
                if not inside and any(u.startswith(facade + ".") for u in users):
                    users.add(facade)
        for rel in manifests:
            folder = rel.rsplit("/", 1)[0] + "/"
            inside = {m for m, path in self.sources.items() if path.startswith(folder)}
            for extra in plugin_extras(_read(rel)):
                self.extra_users.setdefault(dist_key(extra), set()).update(inside)

    def resolve(self, names: set[str]) -> set[str]:
        """The known modules the dotted *names* refer to, by longest prefix."""
        found: set[str] = set()
        for name in names:
            parts = name.split(".")
            while parts:
                candidate = self.aliases.get(".".join(parts))
                if candidate:
                    found.add(candidate)
                    break
                parts.pop()
        return found

    def tests_importing(self, modules: set[str] | dict[str, int]) -> set[str]:
        """The test files that import any of *modules* directly."""
        if not hasattr(self, "_importing"):
            self._importing: dict[str, set[str]] = {}
            for t, mods in self.test_imports.items():
                for m in mods:
                    self._importing.setdefault(m, set()).add(t)
        out: set[str] = set()
        for m in modules:
            out |= self._importing.get(m, set())
        return out

    def borrowing(self, lenders: set[str]) -> dict[str, str]:
        """{test file: the one it imports} for the test files that import one of the test
        files *lenders*, directly or through another test file."""
        found: dict[str, str] = {}
        todo = sorted(lenders)
        while todo:
            lender = todo.pop()
            for t in sorted(self.borrowers.get(test_module(lender), set()) - lenders - found.keys()):
                found[t] = lender
                todo.append(t)
        return found

    def importers(self, modules: set[str], depth: int) -> dict[str, int]:
        """{module: hops} for *modules* (0 hops) and everything that imports
        them within *depth* hops."""
        hops = {m: 0 for m in modules}
        frontier = set(modules)
        for hop in range(1, depth + 1):
            nxt: set[str] = set()
            for m in frontier:
                for importer in self.reverse.get(m, ()):
                    if importer not in hops:
                        hops[importer] = hop
                        nxt.add(importer)
            frontier = nxt
        return hops


def _read(rel: str) -> str:
    """The text of the repository file *rel*; empty for a path outside the
    repository, an unreadable file, or non-UTF-8 content."""
    root = os.path.normpath(str(REPO))
    full = os.path.normpath(os.path.join(root, rel))
    if not full.startswith(root + os.sep):
        return ""
    try:
        with open(full, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return ""


def _read_at(ref: str, rel: str) -> str:
    try:
        return _git("show", f"{ref}:{rel}")
    except subprocess.CalledProcessError:
        return ""


def dist_key(name: str) -> str:
    """The normalized (PEP 503) form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirements(pyproject: dict) -> dict[str, list[tuple[str, str]]] | None:
    """{distribution: sorted (extra, requirement) pairs} over [project]
    dependencies (extra "") and optional-dependencies; None when a
    requirement does not start with a distribution name."""
    project = pyproject.get("project", {})
    sections = [("", project.get("dependencies", []))]
    sections += sorted(project.get("optional-dependencies", {}).items())
    out: dict[str, list[tuple[str, str]]] = {}
    for extra, reqs in sections:
        for req in reqs:
            m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req) if isinstance(req, str) else None
            if not m:
                return None
            out.setdefault(dist_key(m.group(1)), []).append((extra, req))
    return {name: sorted(pairs) for name, pairs in out.items()}


def _pyproject_rest(pyproject: dict) -> dict:
    """*pyproject* without the [project] requirement lists, the tool tables no
    test reads, the tool tables in _TOOL_TABLE_READERS, which
    changed_tool_table_readers() handles, the [project] version, which
    project_versions() handles, and the [tool.uv] table, whose effect on the locked packages
    dependency_change() reads from the lock instead."""
    project = {k: v for k, v in pyproject.get("project", {}).items()
               if k not in _REQUIREMENT_KEYS and k != "version"}
    skipped = _UNREAD_TOOL_TABLES + _RESOLVER_TOOL_TABLES + tuple(_TOOL_TABLE_READERS)
    tool = {k: v for k, v in pyproject.get("tool", {}).items() if k not in skipped}
    return {**pyproject, "project": project, "tool": tool}


def changed_tool_table_readers(old_pyproject: str, new_pyproject: str) -> dict[str, list[str]]:
    """{test file: reasons} for the test files that read a [tool.*] table of
    _TOOL_TABLE_READERS that differs between the two pyproject.toml texts.
    Empty when either side is empty or does not parse."""
    try:
        old, new = tomllib.loads(old_pyproject), tomllib.loads(new_pyproject)
    except tomllib.TOMLDecodeError:
        return {}
    out: dict[str, list[str]] = {}
    for table, readers in _TOOL_TABLE_READERS.items():
        if old.get("tool", {}).get(table) != new.get("tool", {}).get(table):
            for t in readers:
                out.setdefault(t, []).append(f"reads pyproject.toml [tool.{table}]: it changed")
    return out


def _lock_packages(lock: dict, project: str) -> dict[str, list[str]]:
    """{distribution: the canonical JSON of each of its uv.lock entries}, with
    the dependency declarations left out of *project*'s own entry, and the
    version too when that entry is the project's editable one."""
    out: dict[str, list[str]] = {}
    for entry in lock.get("package", []):
        name = dist_key(str(entry.get("name", "")))
        if name == project:
            meta = {k: v for k, v in entry.get("metadata", {}).items()
                    if k not in _ROOT_METADATA_DECLARATIONS}
            skipped = _ROOT_DECLARATIONS + (("version",) if entry.get("source") == _PROJECT_LOCK_SOURCE
                                            else ())
            entry = {**{k: v for k, v in entry.items() if k not in skipped},
                     "metadata": meta}
        out.setdefault(name, []).append(json.dumps(entry, sort_keys=True))
    return {name: sorted(entries) for name, entries in out.items()}


def _lock_dependents(lock: dict) -> dict[str, set[str]]:
    """{distribution: the uv.lock packages that depend on it}."""
    out: dict[str, set[str]] = {}
    for entry in lock.get("package", []):
        groups = [entry.get("dependencies", [])]
        for key in ("optional-dependencies", "dev-dependencies"):
            groups.extend(entry.get(key, {}).values())
        for group in groups:
            for dep in group:
                out.setdefault(dist_key(str(dep.get("name", ""))), set()).add(
                    dist_key(str(entry.get("name", ""))))
    return out


def _project_version_pair(pyproject: dict, lock: dict, project: str) -> tuple[object, object, bool]:
    """(the [project] version, the version of the project's editable entry in
    *lock*, whether such an entry exists)."""
    for entry in lock.get("package", []):
        if dist_key(str(entry.get("name", ""))) == project and entry.get("source") == _PROJECT_LOCK_SOURCE:
            return pyproject.get("project", {}).get("version"), entry.get("version"), True
    return pyproject.get("project", {}).get("version"), None, False


def _differing_project_versions(py_old: dict, py_new: dict, lock_old: dict, lock_new: dict,
                                project: str) -> set[str] | None:
    """The project version strings, old and new, of each of pyproject.toml and
    the lock's editable entry whose version differs between the two sides; None
    when a version is not a string on a side or the entry exists on one side
    only."""
    pv_old, lv_old, has_old = _project_version_pair(py_old, lock_old, project)
    pv_new, lv_new, has_new = _project_version_pair(py_new, lock_new, project)
    pairs = [(pv_old, pv_new)] + ([(lv_old, lv_new)] if has_old and has_new else [])
    if has_old != has_new or not all(isinstance(v, str) for pair in pairs for v in pair):
        return None
    return {v for old, new in pairs if old != new for v in (old, new)}


def project_versions(old_pyproject: str, new_pyproject: str, old_lock: str,
                     new_lock: str) -> set[str]:
    """The project version strings, old and new, that pyproject.toml and the
    lock's editable entry for the project change. Empty when neither changes
    its version, a side is empty or does not parse, or a version is not a
    string."""
    if not (old_pyproject and new_pyproject and old_lock and new_lock):
        return set()
    try:
        py_old, py_new = tomllib.loads(old_pyproject), tomllib.loads(new_pyproject)
        lock_old, lock_new = tomllib.loads(old_lock), tomllib.loads(new_lock)
    except tomllib.TOMLDecodeError:
        return set()
    project = dist_key(str(py_new.get("project", {}).get("name", "")))
    return _differing_project_versions(py_old, py_new, lock_old, lock_new, project) or set()


def init_version_change(old_source: str, new_source: str) -> tuple[str, str] | None:
    """(old, new) version when the two texts of localm/__init__.py differ only
    in the string assigned to the module-level `__version__`; None otherwise."""
    versions: list[str] = []
    dumps: list[str] = []
    for source in (old_source, new_source):
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return None
        found = [node for node in tree.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "__version__"
                 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)]
        if len(found) != 1:
            return None
        versions.append(found[0].value.value)
        found[0].value = ast.Constant("")
        dumps.append(ast.dump(tree))
    if versions[0] == versions[1] or dumps[0] != dumps[1]:
        return None
    return versions[0], versions[1]


def version_bump(changed: list[str], base_ref: str) -> tuple[set[str], set[str]]:
    """(the changed files that are only a version bump, the old and new project
    versions): VERSION when its text differs from *base_ref*'s, and
    localm/__init__.py when only its __version__ string differs."""
    files: set[str] = set()
    versions: set[str] = set()
    if _VERSION_FILE in changed:
        old, new = _read_at(base_ref, _VERSION_FILE).strip(), _read(_VERSION_FILE).strip()
        if old and new and old != new:
            files.add(_VERSION_FILE)
            versions.update((old, new))
    if _PACKAGE_INIT in changed:
        pair = init_version_change(_read_at(base_ref, _PACKAGE_INIT), _read(_PACKAGE_INIT))
        if pair:
            files.add(_PACKAGE_INIT)
            versions.update(pair)
    return files, versions


def _references_version(source: str) -> bool:
    """Whether *source* reads or names `__version__`."""
    if "__version__" not in source:
        return False
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return any((isinstance(n, ast.Name) and n.id == "__version__")
               or (isinstance(n, ast.Attribute) and n.attr == "__version__")
               or (isinstance(n, ast.ImportFrom) and any(a.name == "__version__" for a in n.names))
               or (isinstance(n, ast.Constant) and n.value == "__version__")
               for n in ast.walk(tree))


def version_readers(graph: Graph, versions: set[str], test_text) -> dict[str, list[str]]:
    """{test file: reasons} for the test files that read the project version: one
    that references `__version__`, names the VERSION, pyproject.toml, uv.lock or
    CHANGELOG.md file, or spells one of *versions*. *test_text* reads a test
    file."""
    spelled = [(v, re.compile(r"(?<![\w.])v?" + re.escape(v) + r"(?!\w|\.\d)")) for v in sorted(versions)]
    out: dict[str, list[str]] = {}
    for t in graph.test_files:
        text = test_text(t)
        why: list[str] = []
        if _references_version(text):
            why.append("reads __version__: the project version changed")
        if _VERSION_FILE_WORD.search(text):
            why.append("names VERSION: the project version changed")
        why += [f"names {name}: the project version changed"
                for name in _VERSION_FILE_NAMES if name in text]
        why += [f"spells {v}: the project version changed" for v, rx in spelled if v in text and rx.search(text)]
        if why:
            out[t] = why
    return out


def _module_literal(tree: ast.Module, name: str, kind: type) -> ast.AST | None:
    """The *kind* literal (ast.Dict or ast.List) the one module-level statement
    assigning *name* assigns; None when no statement or more than one assigns
    it, or the value is not such a literal."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            found.append(node)
    if len(found) != 1 or not isinstance(found[0].value, kind):
        return None
    return found[0].value


def _config_table(tree: ast.Module) -> ast.Dict | None:
    """The dict literal the one module-level statement assigning
    DEFAULT_CONFIG assigns; None otherwise."""
    table = _module_literal(tree, _CONFIG_TABLE, ast.Dict)
    return table if isinstance(table, ast.Dict) else None


def _table_keys(table: ast.Dict) -> list[str] | None:
    """The keys of *table* in order; None when a key is not a string literal
    (a `**` spread included) or a key repeats."""
    keys: list[str] = []
    for key in table.keys:
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return None
        keys.append(key.value)
    return keys if len(set(keys)) == len(keys) else None


def _config_items(tree: ast.Module) -> tuple[ast.AST, list[tuple[str, ast.AST]]] | None:
    """DEFAULT_CONFIG as (its dict, [(key, value node)]); None when it is not
    a dict literal with unique string keys."""
    table = _config_table(tree)
    keys = _table_keys(table) if table is not None else None
    if table is None or keys is None:
        return None
    return table, list(zip(keys, table.values, strict=True))


def _config_value_is_literal(node: ast.AST) -> bool:
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


# Nodes that run code when a new settings entry is built; an entry holding one
# is not a plain declaration.
_SCHEMA_ACTIVE_NODES = (ast.Call, ast.Lambda, ast.NamedExpr, ast.ListComp, ast.SetComp,
                        ast.DictComp, ast.GeneratorExp, ast.Await, ast.Yield, ast.YieldFrom)


def _schema_entry_key(node: ast.AST) -> str | None:
    """The key of a `SettingField("key", ...)` call whose key is a string
    literal, given first or as `key=`; None for anything else."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == _SCHEMA_ENTRY):
        return None
    arg = node.args[0] if node.args else next(
        (kw.value for kw in node.keywords if kw.arg == "key"), None)
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _schema_items(tree: ast.Module) -> tuple[ast.AST, list[tuple[str, ast.AST]]] | None:
    """CORE_FIELDS as (its list, [(key, entry node)]); None when it is not a
    list literal of SettingField calls with unique string-literal keys."""
    table = _module_literal(tree, _SCHEMA_TABLE, ast.List)
    if not isinstance(table, ast.List):
        return None
    items = []
    for elt in table.elts:
        key = _schema_entry_key(elt)
        if key is None:
            return None
        items.append((key, elt))
    if len({k for k, _ in items}) != len(items):
        return None
    return table, items


def _schema_entry_is_declaration(node: ast.AST) -> bool:
    """True when *node*, a SettingField call, runs no code in its arguments:
    names, attributes, literals and containers of them only."""
    if not isinstance(node, ast.Call):
        return False
    inner = [*node.args, *(kw.value for kw in node.keywords)]
    return not any(isinstance(n, _SCHEMA_ACTIVE_NODES) for a in inner for n in ast.walk(a))


def _table_additions(old_source: str, new_source: str, items_of, accepts) -> set[str] | None:
    """The keys *new_source* adds to a module-level table when that is all
    that differs from *old_source*: every line the new text adds lies between
    the table's opening and closing lines, no line is removed or changed,
    every old entry keeps its text and its place in the order, every new entry
    passes *accepts*, and the module is otherwise the same. *items_of* maps a
    parsed module to (table node, [(key, entry node)]) or None. None
    otherwise, when nothing is added, or when either text does not parse or
    has no such table."""
    try:
        old_tree, new_tree = ast.parse(old_source), ast.parse(new_source)
    except (SyntaxError, ValueError):
        return None
    old_found, new_found = items_of(old_tree), items_of(new_tree)
    if old_found is None or new_found is None:
        return None
    (old_table, old_items), (new_table, new_items) = old_found, new_found
    old_keys, new_keys = [k for k, _ in old_items], [k for k, _ in new_items]
    added = set(new_keys) - set(old_keys)
    if not added or [k for k in new_keys if k not in added] != old_keys:
        return None
    old_values = {k: ast.dump(v) for k, v in old_items}
    for k, v in new_items:
        if k in added:
            if not accepts(v):
                return None
        elif ast.dump(v) != old_values[k]:
            return None
    # 0-based indices of the new text's lines strictly between the table's
    # opening line and its closing line.
    inside = range(new_table.lineno, (new_table.end_lineno or 0) - 1)
    matcher = difflib.SequenceMatcher(None, old_source.splitlines(), new_source.splitlines(),
                                      autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert" or j1 < inside.start or j2 > inside.stop:
            return None
    for table in (old_table, new_table):
        if isinstance(table, ast.Dict):
            table.keys, table.values = [], []
        else:
            table.elts = []
    if ast.dump(old_tree) != ast.dump(new_tree):
        return None
    return added


def config_key_additions(old_source: str, new_source: str) -> set[str] | None:
    """The keys *new_source* adds to DEFAULT_CONFIG when that is all that
    differs from *old_source* (two texts of localm/config.py), and every new
    value is a literal (ast.literal_eval reads it, so it names, calls and
    assigns nothing). None otherwise; see _table_additions."""
    return _table_additions(old_source, new_source, _config_items, _config_value_is_literal)


def schema_entry_additions(old_source: str, new_source: str) -> set[str] | None:
    """The keys of the SettingField entries *new_source* adds to CORE_FIELDS
    when that is all that differs from *old_source* (two texts of
    localm/settings_schema.py), and no new entry runs code in its arguments.
    None otherwise; see _table_additions."""
    return _table_additions(old_source, new_source, _schema_items, _schema_entry_is_declaration)


def config_key_readers(graph: Graph, keys: set[str], test_text,
                       label: str = "localm/config.py adds DEFAULT_CONFIG keys only"
                       ) -> dict[str, list[str]]:
    """{test file: reasons} for the test files that read the default config
    table when localm/config.py adds only the DEFAULT_CONFIG *keys* (or
    localm/settings_schema.py only entries for them; *label* names which): a
    file named test_config*.py or test_settings*.py, one that names
    DEFAULT_CONFIG, validate_update or settings_schema, and one that names a
    key of *keys* as a whole word. *test_text* reads a test file."""
    spelled = [(k, re.compile(r"(?<!\w)" + re.escape(k) + r"(?!\w)")) for k in sorted(keys)]
    out: dict[str, list[str]] = {}
    for t in graph.test_files:
        text = test_text(t)
        why: list[str] = []
        if _CONFIG_TEST_NAME.search(t):
            why.append(f"a config or settings test: {label}")
        why += [f"names {name}: {label}"
                for name in sorted(set(_CONFIG_TABLE_READER.findall(text)))]
        why += [f"names the new key {k}: {label}" for k, rx in spelled if k in text and rx.search(text)]
        if why:
            out[t] = why
    return out


def dependency_change(old_pyproject: str, new_pyproject: str, old_lock: str,
                      new_lock: str) -> tuple[set[str], set[str], set[str]] | None:
    """(changed, affected, runtime) for a change to pyproject.toml and uv.lock,
    as normalized distribution names: the distributions whose requirement or
    locked entry differs; those plus every locked package that depends on one
    of them, transitively; and the distributions the project requires outside
    the dev extra, on either side. None when either file differs in anything
    besides the [project] requirement lists and the locked packages (the
    project's own locked entry counts only for its dependency declarations),
    or when a side is empty or does not parse."""
    if not (old_pyproject and new_pyproject and old_lock and new_lock):
        return None
    try:
        py_old, py_new = tomllib.loads(old_pyproject), tomllib.loads(new_pyproject)
        lock_old, lock_new = tomllib.loads(old_lock), tomllib.loads(new_lock)
    except tomllib.TOMLDecodeError:
        return None
    req_old, req_new = _requirements(py_old), _requirements(py_new)
    if req_old is None or req_new is None or _pyproject_rest(py_old) != _pyproject_rest(py_new):
        return None
    project = dist_key(str(py_new.get("project", {}).get("name", "")))
    if _differing_project_versions(py_old, py_new, lock_old, lock_new, project) is None:
        return None
    if ({k: v for k, v in lock_old.items() if k != "package" and k not in _LOCK_FORK_KEYS}
            != {k: v for k, v in lock_new.items() if k != "package" and k not in _LOCK_FORK_KEYS}):
        return None
    pkg_old, pkg_new = _lock_packages(lock_old, project), _lock_packages(lock_new, project)
    if pkg_old.get(project) != pkg_new.get(project):
        return None
    changed = {n for n in req_old.keys() | req_new.keys() if req_old.get(n) != req_new.get(n)}
    changed |= {n for n in pkg_old.keys() | pkg_new.keys() if pkg_old.get(n) != pkg_new.get(n)}
    dependents = _lock_dependents(lock_old)
    for name, parents in _lock_dependents(lock_new).items():
        dependents.setdefault(name, set()).update(parents)
    affected, frontier = set(changed), list(changed)
    while frontier:
        for parent in dependents.get(frontier.pop(), ()):
            if parent != project and parent not in affected:
                affected.add(parent)
                frontier.append(parent)
    runtime = {n for reqs in (req_old, req_new) for n, pairs in reqs.items()
               if any(extra != _DEV_EXTRA for extra, _ in pairs)}
    return changed, affected, runtime


@functools.cache
def _installed() -> dict[str, list[str]]:
    """{top-level import name: the installed distributions providing it}."""
    return metadata.packages_distributions()


def import_names(dist: str) -> set[str]:
    """The top-level names the distribution *dist* can be imported under: its
    name with separators as underscores, and the names its installed files
    provide."""
    names = {dist.replace("-", "_")}
    names.update(top for top, dists in _installed().items()
                 if any(d and dist_key(d) == dist for d in dists))
    return names


def _names_in_a_string(names: set[str]) -> re.Pattern[str]:
    """Matches any of *names* opening a string literal, as a whole name."""
    alternatives = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    return re.compile(r"""["'](?:""" + alternatives + r""")(?=["'.\[<>=!~;\s])""", re.IGNORECASE)


def _declared_extras(old_pyproject: str, new_pyproject: str) -> dict[str, set[str]]:
    """{distribution: the normalized extras that declare it} over both
    pyproject.toml texts; the main dependency list is no extra."""
    out: dict[str, set[str]] = {}
    for text in (old_pyproject, new_pyproject):
        try:
            reqs = _requirements(tomllib.loads(text)) or {}
        except tomllib.TOMLDecodeError:
            continue
        for name, pairs in reqs.items():
            out.setdefault(name, set()).update(dist_key(extra) for extra, _ in pairs if extra)
    return out


def _users(graph: Graph, dist: str, names: set[str], extras: set[str]) -> dict[str, str]:
    """{module: how it uses *dist*} for the source modules that import one of
    its import *names* (a function-local import and a literal import_module()
    target included), spell it or one of *names* in a string literal, or sit in
    a plugin whose manifest requires one of the *extras* that declare it."""
    keys = {dist} | {dist_key(n) for n in names}
    how: dict[str, str] = {}
    for extra in sorted(extras):
        for m in graph.extra_users.get(extra, ()):
            how[m] = f"is in a plugin that requires the {extra} extra, which declares {dist}"
    for m, named in graph.source_named.items():
        if named & keys:
            how[m] = f"names {dist} in a string literal"
    for m, top in graph.source_top.items():
        if top & names:
            how[m] = f"imports {dist}"
    return how


def _reach(graph: Graph, users: set[str], depth: int | None) -> dict[str, tuple[int, str]]:
    """{module: (hops, the user it was reached from)} for *users* and their
    importers within *depth* hops. With *depth* None, only the modules of the
    nearest hop that a test file imports directly; empty when none does."""
    reached = {m: (0, m) for m in sorted(users)}
    frontier = sorted(users)
    hop = 0
    while frontier:
        if depth is None:
            tested = {m: reached[m] for m in frontier if graph.tests_importing({m})}
            if tested:
                return tested
        elif hop == depth:
            break
        hop += 1
        nxt: list[str] = []
        for m in frontier:
            for importer in sorted(graph.reverse.get(m, ())):
                if importer not in reached:
                    reached[importer] = (hop, reached[m][1])
                    nxt.append(importer)
        frontier = nxt
    return {} if depth is None else reached


def _unreached_dependency(graph: Graph, dist: str, names: set[str], extras: set[str], depth: int,
                          label: str, test_text) -> dict[str, list[str]]:
    """{test file: reasons} for a distribution *dist* that no test imports or
    names and no module a test reaches imports: the test files that import,
    within *depth* hops, a module using it (see _users); when none does, the
    ones importing the nearest importers of those modules that any test file
    imports, and the ones naming one of those modules (a localm module by its
    dotted name, any other by its file name); when no module uses it, the
    test files that name pyproject.toml or uv.lock, which read the declared or
    the locked dependency set. Empty when none of those exists."""
    how = _users(graph, dist, names, extras)

    def via(mod: str, hop: int, origin: str) -> str:
        if hop == 0:
            return f"imports {mod}, which {how[mod]}: {label}"
        return f"imports {mod} ({hop} hop(s) from {origin}, which {how[origin]}): {label}"

    hits: dict[str, list[str]] = {}
    if how:
        hops = _reach(graph, set(how), depth)
        for t in graph.test_files:
            why = [via(mod, *hops[mod]) for mod in sorted(graph.test_imports[t] & set(hops),
                                                          key=lambda m: (hops[m][0], m))]
            if why:
                hits[t] = why
    if how and not hits:
        nearest = _reach(graph, set(how), None)
        spelled = {m: re.escape(m) + r"\b" if graph.sources[m].startswith("localm/")
                   else re.escape(Path(graph.sources[m]).name) for m in sorted(how)}
        anyone = re.compile("|".join(f"(?:{rx})" for rx in spelled.values()))
        for t in graph.test_files:
            why = [via(mod, *nearest[mod]) for mod in sorted(graph.test_imports[t] & set(nearest))]
            if anyone.search(test_text(t)):
                why += [f"names {m}, which {how[m]}: {label}" for m, rx in spelled.items()
                        if re.search(rx, test_text(t))]
            if why:
                hits[t] = why
    if not hits:
        for t in graph.test_files:
            why = [f"names {name}, which declares or locks {dist}: no module a test reaches "
                   f"uses {dist}: {label}" for name in _DEPENDENCY_SET_NAMES if name in test_text(t)]
            if why:
                hits[t] = why
    return hits


def _dependency_reasons(graph: Graph, base_ref: str, listed: list[str], depth: int,
                        test_text, reach: dict[str, int] | None = None) -> dict[str, list[str]] | None:
    """{test file: reasons} for the test files a change to the *listed*
    dependency files reaches, per affected distribution: a test that imports
    it, names it in a string literal, or imports (within *depth* hops) a module
    that imports it, and every test file under the folder of a conftest.py
    that imports it. A distribution the project requires outside the dev extra
    that none of those reaches selects what _unreached_dependency finds. None
    when every test file is affected: dependency_change() returned None, a
    listed file does not differ from *base_ref*, or such a distribution
    reaches nothing even so. *test_text* reads a test file. *reach*, when
    passed, gets {distribution: the number of test files it selects}."""
    texts = {rel: (_read_at(base_ref, rel), _read(rel)) for rel in _DEPENDENCY_FILES}
    if any(texts[rel][0] == texts[rel][1] for rel in listed):
        return None
    change = dependency_change(*texts["pyproject.toml"], *texts["uv.lock"])
    if change is None:
        return None
    changed, affected, runtime = change
    extras = _declared_extras(*texts["pyproject.toml"])
    reasons: dict[str, list[str]] = {}
    folded = {t: test_text(t).casefold() for t in graph.test_files}
    for dist in sorted(affected):
        names = import_names(dist)
        parts = {name.casefold() for name in names | {dist}}
        importers = {m for m, top in graph.source_top.items() if top & names}
        named = _names_in_a_string(names | {dist})
        folders = sorted(graph.sources[m].rsplit("/", 1)[0] + "/" for m in importers
                         if graph.sources[m].endswith("/conftest.py"))
        label = f"changed dependency {dist}" if dist in changed else \
            f"dependency {dist} (it depends on a changed package)"
        hops = graph.importers(importers, depth)
        hits: dict[str, list[str]] = {}
        for t in graph.test_files:
            why = [f"every test file under {folder}: its conftest.py imports {dist}: {label}"
                   for folder in folders if t.startswith(folder)]
            why += [f"imports {name}: {label}" for name in sorted(graph.test_top[t] & names)]
            for mod in sorted(graph.test_imports[t] & set(hops), key=lambda m: (hops[m], m)):
                why.append(f"imports {mod}, which imports {dist}: {label}" if hops[mod] == 0
                           else f"imports {mod} ({hops[mod]} hop(s) from a module importing "
                                f"{dist}): {label}")
            if any(part in folded[t] for part in parts) and named.search(test_text(t)):
                why.append(f"names {dist}: {label}")
            if why:
                hits[t] = why
        if not hits and dist in runtime:
            hits = _unreached_dependency(graph, dist, names, extras.get(dist, set()), depth,
                                         label, test_text)
            if not hits:
                return None
        if reach is not None:
            reach[dist] = len(hits)
        for t, why in hits.items():
            reasons.setdefault(t, []).extend(why)
    return reasons


def changed_files(base: str) -> tuple[list[str], str]:
    """Repository-relative paths changed since the merge base with *base*,
    plus staged, unstaged and untracked files; and the merge-base ref the
    committed half was diffed against (HEAD when *base* cannot be resolved)."""
    try:
        merge_base = _git("merge-base", base, "HEAD").strip()
    except subprocess.CalledProcessError:
        merge_base = "HEAD"
    files: set[str] = set()
    files.update(_git("diff", "--name-only", merge_base, "HEAD").splitlines())
    files.update(_git("diff", "--name-only", "HEAD").splitlines())
    files.update(_git("ls-files", "--others", "--exclude-standard").splitlines())
    return sorted(f.replace("\\", "/") for f in files if f), merge_base


def follow(graph: Graph, modules: set[str], depth: int, max_share: float | None = None,
           others: set[str] | frozenset[str] = frozenset()) -> tuple[dict[str, int], dict[str, float]]:
    """{module: hops} for *modules* and their importers within *depth* hops,
    and {module: share} for the importers left out.

    With *max_share*, while the test files importing a followed module plus
    *others* (the test files other rules select) exceed that share of all test
    files, the followed importer that the most test files import directly (a
    hub, ties broken by name) is left out with every module reached only
    through it, until the selection fits or only *modules* remain. *modules*
    themselves are never left out, and nothing is left out when the selection
    exceeds the share even at depth 0. The share recorded for a left-out
    importer is the share of the test files importing it directly."""
    held: dict[str, float] = {}
    total = len(graph.test_files)

    def reach() -> dict[str, int]:
        hops = {m: 0 for m in modules}
        frontier = set(modules)
        for hop in range(1, depth + 1):
            nxt: set[str] = set()
            for m in frontier:
                for importer in graph.reverse.get(m, ()):
                    if importer not in hops and importer not in held:
                        hops[importer] = hop
                        nxt.add(importer)
            frontier = nxt
        return hops

    hops = reach()
    if not (depth and max_share is not None and total):
        return hops, held
    if len(set(others) | graph.tests_importing(modules)) > max_share * total:
        return hops, held
    direct: dict[str, int] = {}
    while len(set(others) | graph.tests_importing(hops)) > max_share * total:
        free = [m for m, hop in hops.items() if hop]
        if not free:
            break
        for m in free:
            if m not in direct:
                direct[m] = len(graph.tests_importing({m}))
        hub = min(free, key=lambda m: (-direct[m], m))
        held[hub] = direct[hub] / total
        hops = reach()
    return hops, held


class _Doubt(Exception):
    """A definition of tests/conftest.py the reader cannot place; the message
    says why."""


def _without_docstring(node: ast.AST) -> ast.AST:
    """*node* with its docstring left out."""
    body = getattr(node, "body", None)
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        node = copy.copy(node)
        node.body = body[1:] or [ast.Pass()]
    return node


def _pure(node: ast.AST) -> bool:
    """Whether *node* is a constant built from literals only."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_pure(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and _pure(k) for k in node.keys) and all(_pure(v) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        return _pure(node.operand)
    if isinstance(node, ast.BinOp):
        return _pure(node.left) and _pure(node.right)
    if isinstance(node, ast.Call):
        return (isinstance(node.func, ast.Name) and node.func.id in _PURE_CALLS
                and all(_pure(a) for a in node.args)
                and all(kw.arg is not None and _pure(kw.value) for kw in node.keywords))
    return False


@functools.cache
def _reads_conftest(text: str) -> bool:
    """Whether the test file *text* spells conftest.py in a string literal that
    is not a docstring (a path it reads or loads); a comment or a docstring
    does not count. A text that does not parse counts when it names the file
    anywhere."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return bool(_CONFTEST_READER.search(text))
    docs = set()
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)):
            docs.add(id(node.body[0].value))
    return any(isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
               and _CONFTEST_READER.search(n.value) for n in ast.walk(tree))


def _mutable(value: ast.AST | None) -> bool:
    """Whether the constant *value* builds a list, dict or set."""
    return (isinstance(value, (ast.List, ast.Dict, ast.Set))
            or (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id in ("list", "dict", "set")))


def _unit_name(stmt: ast.stmt) -> str | None:
    """The name a top-level definition of a conftest.py defines: a function, a
    class, or a name assigned a constant; None for any other statement."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return stmt.name
    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and _pure(stmt.value)):
        return stmt.targets[0].id
    if (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            and stmt.value is not None and _pure(stmt.value)):
        return stmt.target.id
    return None


def _names_in(node: ast.AST) -> set[str]:
    """Every name *node* spells: names in any context, global declarations,
    parameters, and string constants that are identifiers (a fixture asked for
    by name)."""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
            out.add(n.value)
    return out


def _conftest_parts(source: str) -> tuple[dict[str, ast.stmt], list[tuple[str, set[str], ast.stmt]]]:
    """(the definitions of a conftest.py by name, its other top-level
    statements in order as (dump, the definitions it names that precede it,
    statement)). Raises _Doubt when a name is defined twice."""
    units: dict[str, ast.stmt] = {}
    code: list[tuple[str, set[str], ast.stmt]] = []
    body = ast.parse(source).body
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    for stmt in body:
        name = _unit_name(stmt)
        if name is None:
            code.append((ast.dump(stmt), _names_in(stmt) & units.keys(), stmt))
        elif name in units:
            raise _Doubt(f"{name} is defined twice")
        else:
            units[name] = stmt
    return units, code


def _fixture_kind(node: ast.stmt) -> str:
    """"plain" for a constant, a class or an undecorated function, "fixture" or
    "auto" for a function-scoped `@pytest.fixture` (`autouse=True` for "auto").
    Raises _Doubt for any other decorator, option or scope."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return "plain"
    if not node.decorator_list:
        return "plain"
    deco = node.decorator_list[0]
    call = deco if isinstance(deco, ast.Call) else None
    func = call.func if call else deco
    if not (isinstance(node, ast.FunctionDef) and len(node.decorator_list) == 1
            and isinstance(func, ast.Attribute) and func.attr == "fixture"
            and isinstance(func.value, ast.Name) and func.value.id == "pytest"
            and not (call and call.args)):
        raise _Doubt(f"decorated with {ast.unparse(deco)}")
    auto = False
    for kw in (call.keywords if call else []):
        if kw.arg == "autouse" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            auto = kw.value.value
        elif kw.arg == "scope" and isinstance(kw.value, ast.Constant) and kw.value.value == "function":
            continue
        elif kw.arg == "scope":
            raise _Doubt(f"fixture scope {ast.unparse(kw.value)}")
        else:
            raise _Doubt(f"fixture option {kw.arg}")
    return "auto" if auto else "fixture"


def _local_module(graph: Graph, dotted: str) -> str | None:
    """The module of the checkout a dotted name is exactly, if it is one the
    automatic fixtures may touch."""
    if dotted.split(".", 1)[0] not in _FIXTURE_ROOTS:
        return None
    mod = graph.aliases.get(dotted)
    return None if mod in (None, "localm", "tests", "tests.conftest") else mod


def _module_imports(graph: Graph, mod: str) -> set[str]:
    """The names the source of module *mod* binds by an import, anywhere in it."""
    names: set[str] = set()
    try:
        tree = ast.parse(_read(graph.sources[mod]))
    except (SyntaxError, ValueError):
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.asname or a.name.split(".", 1)[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    return names


def _autouse_modules(fn: ast.stmt, graph: Graph) -> set[str]:
    """The modules of the checkout the automatic fixture *fn* touches, when its
    body does nothing else: imports of those modules, `monkeypatch.setattr` and
    `delattr` on them, calls on them, reads and assignments of their
    attributes, local names for those, and a bare `yield`. Raises _Doubt with
    the first thing it does that is not on that list."""
    if not isinstance(fn, ast.FunctionDef):
        raise _Doubt("an async automatic fixture")
    spec = fn.args
    if spec.vararg or spec.kwarg or spec.kwonlyargs or spec.posonlyargs or spec.defaults:
        raise _Doubt("it takes parameters beyond fixtures")
    for arg in spec.args:
        if arg.arg != "monkeypatch":
            raise _Doubt(f"it asks for {arg.arg}")
    patcher = bool(spec.args)
    modules: set[str] = set()
    bound: dict[str, str] = {}
    dotted: dict[str, str] = {}
    local: set[str] = set()

    def reach(name: str, parts: list[str]) -> None:
        path = dotted[name]
        for part in parts:
            mod = graph.aliases.get(path)
            if mod is None:
                return
            if part in _module_imports(graph, mod):
                raise _Doubt(f"it reaches {part}, which {path} imports")
            path = f"{path}.{part}"
            sub = _local_module(graph, path)
            if sub:
                modules.add(sub)

    def known(node: ast.AST) -> bool:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return False
        if node.id in bound:
            reach(node.id, parts[::-1])
        return node.id in bound or node.id in local

    def expr(node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            return
        if isinstance(node, (ast.Name, ast.Attribute)):
            if not known(node):
                raise _Doubt(f"it uses {ast.unparse(node)}")
        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for e in node.elts:
                expr(e)
        elif isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                raise _Doubt("it spreads a mapping")
            for e in (*node.keys, *node.values):
                expr(e)
        elif isinstance(node, ast.Lambda):
            if not (_pure(node.body) and all(_pure(d) for d in node.args.defaults + node.args.kw_defaults
                                             if d is not None)):
                raise _Doubt(f"it installs {ast.unparse(node)}")
        elif isinstance(node, ast.Call):
            call(node)
        else:
            raise _Doubt(f"it evaluates {ast.unparse(node)}")

    def call(node: ast.Call) -> None:
        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
            raise _Doubt(f"it calls {ast.unparse(node.func)} with unpacked arguments")
        for a in (*node.args, *(kw.value for kw in node.keywords)):
            expr(a)
        func = node.func
        if patcher and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) \
                and func.value.id == "monkeypatch":
            target = node.args[0] if node.args else None
            while isinstance(target, ast.Attribute):
                target = target.value
            if func.attr not in ("setattr", "delattr") or not (
                    isinstance(target, ast.Name) and target.id in bound):
                raise _Doubt(f"it calls {ast.unparse(func)}")
        elif not known(func):
            raise _Doubt(f"it calls {ast.unparse(func)}")

    def bind(name: str, mod: str | None, what: str) -> None:
        if mod is None:
            raise _Doubt(f"it imports {what}")
        modules.add(mod)
        bound[name] = mod
        dotted[name] = what

    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    for stmt in body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if "." in alias.name and not alias.asname:
                    raise _Doubt(f"it imports {alias.name} without a name of its own")
                bind(alias.asname or alias.name, _local_module(graph, alias.name), alias.name)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level or not stmt.module or any(a.name == "*" for a in stmt.names):
                raise _Doubt(f"it imports from {'.' * stmt.level}{stmt.module or ''}")
            base = graph.aliases.get(stmt.module) if stmt.module.split(".", 1)[0] in _FIXTURE_ROOTS else None
            if base is None:
                raise _Doubt(f"it imports {stmt.module}")
            for alias in stmt.names:
                mod = _local_module(graph, f"{stmt.module}.{alias.name}") or _local_module(graph, base)
                bind(alias.asname or alias.name, mod, f"{stmt.module}.{alias.name}")
        elif isinstance(stmt, ast.Pass):
            continue
        elif isinstance(stmt, ast.Expr):
            if not (isinstance(stmt.value, ast.Yield) and stmt.value.value is None):
                expr(stmt.value)
        elif isinstance(stmt, ast.Assign):
            expr(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id not in bound:
                    local.add(target.id)
                elif not (isinstance(target, ast.Attribute) and known(target)):
                    raise _Doubt(f"it assigns {ast.unparse(target)}")
        else:
            raise _Doubt(f"it runs a {type(stmt).__name__} statement")
    return modules


def conftest_reading(old_source: str, new_source: str, graph: Graph, test_text
                     ) -> tuple[str | None, dict[str, list[str]], set[str]]:
    """See _read_conftest; a file nested deeper than the reader follows is every
    test file."""
    try:
        return _read_conftest(old_source, new_source, graph, test_text)
    except RecursionError:
        return "it nests deeper than the reader follows", {}, set()


def _read_conftest(old_source: str, new_source: str, graph: Graph, test_text
                   ) -> tuple[str | None, dict[str, list[str]], set[str]]:
    """What a change to the root tests/conftest.py reaches, read by top-level
    definition: (why it is every test file or None, {test file: reasons}, the
    modules an automatic fixture touches that the change added, changed or
    removed). The two texts are the base's and the checkout's.

    A definition added, changed or removed selects the test files that name it
    and the ones that name a definition using it, transitively, plus the files
    under a conftest.py or the modules of tests/ that name one of those; an
    automatic fixture that only imports, patches and calls the modules of the
    checkout also counts as a change to those modules. Only comments,
    docstrings and blank lines select the test files that name conftest.py.
    It is every test file when the file is missing on either side, does not
    differ from the base, does not parse, defines a name twice, or when a
    changed definition is a pytest hook or plugin setting, replaces a fixture
    pytest provides, has a decorator, option or scope other than a
    function-scoped `@pytest.fixture` with `autouse`, is an automatic fixture
    that does anything beyond the list above, or is used by one, by a hook or
    by module-level code; and when module-level code or an import changed."""
    if not old_source or not new_source:
        return "the file is empty or missing on one side", {}, set()
    if old_source == new_source:
        return "it does not differ from the base, so the change cannot be read", {}, set()
    try:
        old_units, old_code = _conftest_parts(old_source)
        new_units, new_code = _conftest_parts(new_source)
    except (SyntaxError, ValueError):
        return "it does not parse on one side", {}, set()
    except _Doubt as why:
        return str(why), {}, set()
    old_shape, new_shape = [c[:2] for c in old_code], [c[:2] for c in new_code]
    if old_shape != new_shape:
        at = next((i for i, pair in enumerate(zip(old_shape, new_shape, strict=False)) if pair[0] != pair[1]),
                  min(len(old_shape), len(new_shape)))
        verb, stmt = (("added", new_code[at][2]) if len(new_code) > len(old_code) else
                      ("removed", old_code[at][2]) if len(new_code) < len(old_code) else
                      ("changed", new_code[at][2]))
        return f"module-level code {verb}: {ast.unparse(stmt).splitlines()[0][:60]}", {}, set()

    def shape(unit: ast.stmt | None) -> str | None:
        return None if unit is None else ast.dump(_without_docstring(unit))

    changed = {name: ("added" if name not in old_units else "removed" if name not in new_units
                      else "changed")
               for name in sorted(old_units.keys() | new_units.keys())
               if shape(old_units.get(name)) != shape(new_units.get(name))}
    users = {name: f"{name}, which {_CONFTEST} {how}" for name, how in changed.items()}
    guards = {name: guard for guard in _REFUSING_GUARDS.values() for name in guard.definitions
              if changed.get(name) == "changed"}
    mutable = {n for units in (old_units, new_units) for n, u in units.items()
               if isinstance(u, (ast.Assign, ast.AnnAssign)) and _mutable(u.value)}
    modules: set[str] = set()
    for name in changed:
        try:
            if name.startswith("pytest_") or name in _PYTEST_READS:
                raise _Doubt("it is a pytest hook or a setting pytest reads")
            if name in _PYTEST_OWN_FIXTURES:
                raise _Doubt("it replaces the fixture pytest provides under that name")
            for unit in (old_units.get(name), new_units.get(name)):
                if unit is None:
                    continue
                if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(unit)):
                    raise _Doubt("it assigns state shared through a global declaration")
                shared = sorted(_names_in(unit) & mutable - {name})
                if shared:
                    raise _Doubt(f"it uses {shared[0]}, a mutable constant other definitions read")
                if _fixture_kind(unit) == "auto":
                    modules |= _autouse_modules(unit, graph)
        except _Doubt as why:
            return f"{name}: {why}", {}, set()
    every = old_units.keys() | new_units.keys()
    named = {n: set().union(*(_names_in(u) for u in (old_units.get(n), new_units.get(n))
                              if u is not None)) & every for n in every}
    grown = True
    while grown:
        grown = False
        for name in sorted(every - users.keys()):
            used = sorted(n for n in named[name] & users.keys()
                          if not (n in guards and guards[n].armed_by == name))
            if not used:
                continue
            try:
                kinds = {_fixture_kind(u) for u in (old_units.get(name), new_units.get(name))
                         if u is not None}
            except _Doubt as why:
                return f"{name}: {why}", {}, set()
            if name.startswith("pytest_") or "auto" in kinds:
                return f"{used[0]}: used by {name}, which runs around every test", {}, set()
            users[name] = f"{name}, which uses {used[0]}"
            grown = True
    for _, _, stmt in (*old_code, *new_code):
        hit = sorted(_names_in(stmt) & users.keys())
        if hit:
            return f"{hit[0]}: used by module-level code", {}, set()

    spelled = {n: re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)") for n in users}
    seen: set[str] = set()
    tests: dict[str, list[str]] = {}
    for t in graph.test_files:
        text = test_text(t)
        why = [f"names {label}" for n, label in users.items() if spelled[n].search(text)]
        seen.update(n for n in users if spelled[n].search(text))
        for name, guard in guards.items():
            if t in guard.proved_by:
                why.append(f"proves the guard {name} belongs to")
            elif guard.spelled.search(text):
                why.append(f"spells a program whose start {name} judges")
        if _reads_conftest(text):
            why.append("names conftest.py, which changed")
        if why:
            tests[t] = why
    for mod, rel in graph.sources.items():
        if not rel.startswith("tests/") or rel == _CONFTEST:
            continue
        text = test_text(rel)
        hit = [label for n, label in users.items() if spelled[n].search(text)]
        seen.update(n for n in users if spelled[n].search(text))
        if not hit:
            continue
        if rel.endswith("/conftest.py"):
            folder = rel.rsplit("/", 1)[0] + "/"
            for t in graph.test_files:
                if t.startswith(folder):
                    tests.setdefault(t, []).append(f"every test file under {folder}: its conftest.py names {hit[0]}")
        else:
            modules.add(mod)
    for name in changed:
        if not any(_fixture_kind(u) == "fixture" for u in (old_units.get(name), new_units.get(name))
                   if u is not None):
            continue
        reach_of = {name}
        grown = True
        while grown:
            grown = False
            for other, uses in named.items():
                if other not in reach_of and uses & reach_of:
                    reach_of.add(other)
                    grown = True
        if not reach_of & seen:
            return (f"{name}: no test file or tests/ module names it, so it may replace a fixture a "
                    "plugin provides"), {}, set()
    return None, tests, modules


def _by_definition(changed: list[str], graph: Graph, base_ref: str) -> tuple[dict[str, str], dict[str, str]]:
    """``{file: module}`` of the localm modules in *changed* whose change code_units can read by definition, and
    ``{test file: reason}`` of the test files that are about those definitions. No depth changes it: *graph* keeps it for
    the next selection of the same change."""
    key = (base_ref, *((rel, _read_at(base_ref, rel), _read(rel)) for rel in changed if rel.startswith("localm/") and rel.endswith(".py")))
    if key not in graph.by_definition:
        graph.by_definition[key] = _read_by_definition(changed, graph, base_ref)
    return graph.by_definition[key]


def _read_by_definition(changed: list[str], graph: Graph, base_ref: str) -> tuple[dict[str, str], dict[str, str]]:
    """See _by_definition."""
    def inside(mods) -> dict[str, str]:
        return {m: graph.sources[m] for m in mods if graph.sources[m].startswith("localm/")}
    read = functools.cache(_read)
    found: dict[str, tuple[str, set[str]]] = {}
    before: dict[str, str] = {}
    own = version_bump(changed, base_ref)[0]
    for rel, additions in ((_CONFIG_MODULE, config_key_additions), (_SCHEMA_MODULE, schema_entry_additions)):
        if rel in changed and additions(_read_at(base_ref, rel), read(rel)):
            own.add(rel)
    for rel in (rel for rel in changed if rel not in own):
        mod = module_name(rel) if rel.startswith("localm/") and rel.endswith(".py") else ""
        old = _read_at(base_ref, rel) if mod in graph.sources else ""
        if old != read(rel) and (units := code_units.changed_units(old, read(rel))) is not None:
            found[rel], before[mod] = (mod, units), old
    about: dict[str, str] = {}
    if found:
        reader = code_units.Reader(inside(graph.sources), read, lambda mod: set(inside(graph.reverse.get(mod, ()))),
                                   code_units.Tests(graph.test_files, read, graph.test_imports), before)
        for mod, units in found.values():
            for unit in sorted(units) if graph.sources[mod].startswith(_CODER_TOOLS) else ():
                about.update(_tests_calling_the_tools(reader, graph, mod, unit, read))
        for mod, units in found.values():
            for unit in sorted(units):
                for test, why in reader.reach(mod, unit).items():
                    about.setdefault(test, why)
            keys = {unit.split('["', 1)[1][:-2] for unit in units if unit.endswith('"]')}
            if keys and graph.sources[mod] in (_CONFIG_MODULE, _SCHEMA_MODULE):
                for test, whys in config_key_readers(graph, keys, read, f"{graph.sources[mod]} changes these entries").items():
                    about.setdefault(test, whys[0])
    return {rel: mod for rel, (mod, _) in found.items()}, about


def _tests_calling_the_tools(reader: code_units.Reader, graph: Graph, mod: str, unit: str, read) -> dict[str, str]:
    """``{test file: reason}`` of the test files that spell, in quotes, the name of a tool of the coder that *unit* of
    *mod* is or that uses it inside *mod*. Of more than code_units.HUB, those about what changed."""
    found: dict[str, str] = {}
    seen, open_ = {unit}, [unit]
    while open_:
        name = open_.pop()
        if name.startswith("tool_") and "." not in name:
            tool = name.removeprefix("tool_")
            said = re.compile(rf"""(["']){re.escape(tool)}\1""")
            tests = {t: _CALLS_TOOL + tool for t in graph.test_files if said.search(read(t))}
            found.update(reader.about(tests, mod, unit))
            continue
        above = {user for home, user in reader.users(mod, name) if home == mod and user} - seen
        seen |= above
        open_ += above
    return found


def select(changed: list[str], graph: Graph, depth: int = 0, base_ref: str = "HEAD",
           max_share: float | None = None,
           held: dict[str, float] | None = None,
           reach: dict[str, int] | None = None,
           forced: list[str] | None = None,
           scanned: set[str] | None = None) -> dict[str, list[str]]:
    """{test file: reasons} for the test files *changed* affects, as _by_file finds them. Of the test files that only
    localm modules select whose change can be read by definition (_by_definition), those about the changed definitions,
    and the scans. A file of TOOL_TESTS stays when what changed in TOOL_FOLDERS or in the dependency files selects it."""
    scans: set[str] = set() if scanned is None else scanned
    reasons = _by_file(changed, graph, depth, base_ref, max_share, held, reach, forced, scans)
    if len(reasons) < len(graph.test_files) and TOOL_TESTS & set(reasons):
        tools = [rel for rel in changed if rel.startswith(TOOL_FOLDERS) or rel in _DEPENDENCY_FILES]
        needed = set(_by_file(tools, graph, depth, base_ref, max_share)) if tools else set()
        reasons = {t: why for t, why in reasons.items() if t not in TOOL_TESTS or t in needed or t in scans}
    known, about = _by_definition(changed, graph, base_ref)
    if not known or len(reasons) == len(graph.test_files):
        return reasons
    for t, why in about.items():
        if why.startswith(_CALLS_TOOL):
            reasons.setdefault(t, [])
    others = [rel for rel in changed if rel not in known]
    kept = set(_by_file(others, graph, depth, base_ref, max_share)) if others else set()
    helpers = {user for mod in known.values() for user in graph.reverse.get(mod, ()) if not graph.sources[user].startswith("localm/")}
    kept |= graph.tests_importing(helpers)
    reading = {t for t, (patterns, _) in _TREE_SCANNERS.items() for rel in known if any(fnmatch.fnmatchcase(rel, p) for p in patterns)}
    alone = {t for t, whys in reasons.items() if t in reading and t not in kept and t not in about
             and not any(why.startswith(_BY_NAME) for why in whys)}
    scans |= alone
    return {t: [about[t], *whys] if t in about else [why for why in whys if " under " in why] if t in alone else whys
            for t, whys in reasons.items() if t in kept or t in about or t in reading}


def _by_file(changed: list[str], graph: Graph, depth: int = 0, base_ref: str = "HEAD",
           max_share: float | None = None,
           held: dict[str, float] | None = None,
           reach: dict[str, int] | None = None,
           forced: list[str] | None = None,
           scanned: set[str] | None = None) -> dict[str, list[str]]:
    """{test file: reasons} for the test files *changed* affects. With
    *max_share*, the importers of the changed modules that the most test files
    import are left out until the selection fits that share of the test
    files, as `follow` describes; the left-out importers and their shares go
    into *held* when a dict is passed, and the number of test files each
    changed or affected distribution selects into *reach*; when tests/conftest.py
    makes the selection every test file, what forces it goes into *forced*. The
    test files only _TREE_SCANNERS selects go into *scanned*."""
    reasons: dict[str, list[str]] = {}

    def add(test: str, why: str) -> None:
        reasons.setdefault(test, []).append(why)

    test_text = functools.cache(_read)
    whole: list[str] = []
    conftest_tests: dict[str, list[str]] = {}
    conftest_modules: set[str] = set()
    forcing: list[str] = []
    if _CONFTEST in changed:
        why_every, conftest_tests, conftest_modules = conftest_reading(
            _read_at(base_ref, _CONFTEST), _read(_CONFTEST), graph, test_text)
        if why_every:
            forcing.append(f"{_CONFTEST} changed: {why_every}")
    listed = [c for c in changed if c in _DEPENDENCY_FILES]
    dependency_reasons: dict[str, list[str]] = {}
    if listed:
        found = _dependency_reasons(graph, base_ref, listed, depth, test_text, reach)
        if found is None:
            whole += listed
            if reach is not None:
                reach.clear()
        else:
            dependency_reasons = found
    if whole or forcing:
        which = ", ".join([f"{w} changed" for w in sorted(whole)] + forcing)
        for t in graph.test_files:
            add(t, f"every test file: {which}")
        if forced is not None:
            forced.extend(forcing)
        return reasons

    bump_files, versions = version_bump(changed, base_ref)
    if listed:
        versions |= project_versions(_read_at(base_ref, "pyproject.toml"), _read("pyproject.toml"),
                                     _read_at(base_ref, "uv.lock"), _read("uv.lock"))
    if versions:
        for t, whys in version_readers(graph, versions, test_text).items():
            for why in whys:
                add(t, why)

    config_keys = None
    if _CONFIG_MODULE in changed:
        config_keys = config_key_additions(_read_at(base_ref, _CONFIG_MODULE), _read(_CONFIG_MODULE))
    schema_keys = None
    if _SCHEMA_MODULE in changed:
        schema_keys = schema_entry_additions(_read_at(base_ref, _SCHEMA_MODULE),
                                             _read(_SCHEMA_MODULE))

    if "pyproject.toml" in listed:
        readers = changed_tool_table_readers(_read_at(base_ref, "pyproject.toml"),
                                             _read("pyproject.toml"))
        for t, whys in readers.items():
            if t in graph.test_imports:
                for why in whys:
                    add(t, why)

    words = {rel: found for rel in changed if rel.startswith(_GUI_STATIC)
             and (found := page_tests.words_of(rel, _read_at(base_ref, rel), _read(rel))) and found.keys}
    for t in graph.test_files if words else ():
        named_here = [rel for rel in words if t in page_tests.PYTHON_WORD_CHECKS or Path(rel).name in test_text(t)
                      or (rel.endswith(".json") and "i18n" in test_text(t))]
        for rel in named_here:
            if why := page_tests.words_a_python_test_reads(t, test_text(t), words[rel]):
                add(t, f"{why}: words of {rel} changed")

    scans: dict[str, int] = {}
    for rel in changed:
        if rel in words:
            continue
        for t, (patterns, why) in _TREE_SCANNERS.items():
            under = [p for p in patterns if fnmatch.fnmatchcase(rel, p)]
            if under and t in graph.test_imports:
                add(t, f"{why} under {under[0]}: {rel} changed")
                scans[t] = scans.get(t, 0) + 1
                if t in judging_tests.JUDGES and (rel in judging_tests.ALSO_READS.get(t, ())
                                                  or rel not in _READ_BY and _whole_file_name(Path(rel).name).search(test_text(t))):
                    add(t, f"{_BY_NAME}{rel}, which changed")

    changed_modules: set[str] = set()
    facades: set[str] = set()
    needles: list[_Needle] = []
    routes: set[str] = set()
    for t, whys in conftest_tests.items():
        for why in whys:
            add(t, why)
    for rel in [*(c for c in changed if c != _CONFTEST),
                *(graph.sources[m] for m in sorted(conftest_modules)
                  if graph.sources[m] not in changed)]:
        if rel in graph.test_imports:
            add(rel, "changed")
            continue
        if (rel in bump_files or rel in words or (rel == _CONFIG_MODULE and config_keys)
                or (rel == _SCHEMA_MODULE and schema_keys)):
            continue
        if rel.endswith("/conftest.py"):
            folder = rel.rsplit("/", 1)[0] + "/"
            for t in graph.test_files:
                if t.startswith(folder):
                    add(t, f"every test file under {folder}: its conftest.py changed")
            continue
        under_source = rel.split("/", 1)[0] in _SOURCE_ROOTS
        if rel.endswith(".py") and under_source:
            mod = module_name(rel)
            changed_modules.add(mod)
            facades.update(f for f in _REEXPORT_FACADES
                           if mod.startswith(f + ".") and f in graph.sources)
            facades.update(f for f, pkg in _REEXPORT_MODULE_FACADES.items()
                           if (mod == pkg or mod.startswith(pkg + "."))
                           and f in graph.sources)
            text = _read(rel) + "\n" + _read_at(base_ref, rel)
            for prefix in sorted(route_prefixes(text) - routes):
                routes.add(prefix)
                needles.append(_Needle(f"names route {prefix}", prefix, re.compile(re.escape(prefix))))
            if rel.startswith("localm/"):
                needles.append(_Needle(f"names {mod}", mod, re.compile(re.escape(mod) + r"\b")))
            else:
                needles.append(_Needle(f"names {Path(rel).name}", Path(rel).stem, _spelled(rel)))
        else:
            name = Path(rel).name
            if rel in _READ_BY:
                for t in _READ_BY[rel]:
                    if t in graph.test_imports:
                        add(t, f"reads {rel}, which changed")
            elif name:
                needles.append(_Needle(f"names {name}", name, _whole_file_name(name)))
    scripts = {m for m in changed_modules if graph.sources.get(m, "").startswith("scripts/")}
    for user, hop in sorted(graph.importers(scripts, depth).items()):
        rel = graph.sources[user]
        if hop and rel.startswith("scripts/"):
            needles.append(_Needle(f"names {Path(rel).name}, which uses a changed script", Path(rel).stem, _spelled(rel)))
    script_labels = {f"names {Path(rel).name}" for rel in changed if rel.startswith("scripts/")}
    script_labels |= {needle.label for needle in needles if needle.label.endswith(", which uses a changed script")}
    for facade in sorted(facades - changed_modules):
        changed_modules.add(facade)
        needles.append(_Needle(f"names {facade}", facade, re.compile(re.escape(facade) + r"\b")))
    for mod in sorted(changed_modules):
        for user in sorted(graph.reverse.get(mod, set()) - changed_modules):
            for prefix in sorted(route_prefixes(_read(graph.sources[user])) - routes):
                routes.add(prefix)
                needles.append(_Needle(f"names route {prefix} of {user}, which imports {mod}",
                                       prefix, re.compile(re.escape(prefix))))

    named = {t: [needle.label for needle in needles if needle.found_in(test_text(t))]
             for t in graph.test_files} if needles else {}
    others = set(reasons) | set(dependency_reasons) | {t for t, labels in named.items() if labels}
    hops, held_here = follow(graph, changed_modules, depth, max_share, others)
    if held is not None:
        held.update(held_here)
    for t in graph.test_files:
        hit = graph.test_imports[t] & set(hops)
        for mod in sorted(hit, key=lambda m: (hops[m], m)):
            add(t, f"imports {mod}" if hops[mod] == 0 else f"imports {mod} ({hops[mod]} hop(s) from a change)")
        for label in named.get(t, ()):
            add(t, label)
        for why in dependency_reasons.get(t, []):
            add(t, why)
    if config_keys:
        for t, whys in config_key_readers(graph, config_keys, test_text).items():
            for why in whys:
                add(t, why)
    if schema_keys:
        for t, whys in config_key_readers(graph, schema_keys, test_text, _SCHEMA_LABEL).items():
            for why in whys:
                add(t, why)
    if scanned is not None:
        scanned.update(t for t, count in scans.items() if len(reasons[t]) == count)
    lenders = {rel for rel in changed if _TEST_FILE.search(rel)}
    lenders |= {t for t in graph.test_files if graph.test_imports[t] & scripts or script_labels & {*named.get(t, ())}}
    for t, lender in graph.borrowing(lenders).items():
        add(t, f"imports {lender}, which {'changed' if lender in changed else 'a change reaches'}")
        if scanned is not None:
            scanned.discard(t)
    return reasons


def _is_doc(rel: str) -> bool:
    return rel.startswith("docs/") or rel in ("mkdocs.yml", "LICENSE") or ("/" not in rel and rel.endswith(".md"))


def tool_change(changed: list[str], graph: Graph) -> bool:
    """Whether *changed* is made only of internal tools (scripts/ without
    SHIPPED_SCRIPTS, _TOOL_HELPERS, .github/, the recorded test times), docs
    pages, files of the page and its tests, and the tests of internal tools: a test file that names or imports a
    tool and imports nothing of localm, or names or imports one of *changed*."""
    page = [rel for rel in changed if rel.startswith((_GUI_STATIC, "tests-js/")) or fnmatch.fnmatchcase(rel, _PLUGIN_STATIC)]
    tools = [rel for rel in _tracked("scripts") if rel not in SHIPPED_SCRIPTS] + list(_TOOL_HELPERS)

    def tests_a_tool(test: str) -> bool:
        text = _read(test)
        used = {rel for rel in tools if rel in {graph.sources.get(m) for m in graph.test_imports[test]}
                or (Path(rel).stem in text and _spelled(rel).search(text))}
        used |= {rel for rel in page if _whole_file_name(Path(rel).name).search(text)}
        product = any(m.split(".", 1)[0] == "localm" for m in graph.test_imports[test])
        return bool(used & set(changed) if product else used)

    def belongs(rel: str) -> bool:
        if rel.startswith("scripts/"):
            return rel not in SHIPPED_SCRIPTS
        return (_is_doc(rel) or rel in page or rel.startswith(".github/") or rel in _TOOL_HELPERS
                or fnmatch.fnmatchcase(rel, "tests/shard_durations_*.json")
                or (rel in graph.test_imports and tests_a_tool(rel)))
    return bool(changed) and all(map(belongs, changed))


def _without_scans(reasons: dict[str, list[str]], scanned: set[str], changed: list[str]) -> dict[str, list[str]]:
    """*reasons* of a tool_change() without the test files that only read through
    the changed .py files or through every tracked file. A scan of the folder of
    a changed page, workflow or data file stays."""
    text = [rel for rel in changed if not rel.endswith(".py")]
    return {t: why for t, why in reasons.items() if t not in scanned or t in _TOOL_SCANS
            or any(p != "*" and fnmatch.fnmatchcase(rel, p) for rel in text for p in _TREE_SCANNERS[t][0])}


def main(argv: list[str], graph=Graph) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--base", default="origin/master",
                    help="ref the committed changes are diffed from (via merge-base)")
    ap.add_argument("--files", nargs="*", help="use these changed paths instead of git")
    ap.add_argument("--only", nargs="*", metavar="FILE",
                    help="take exactly these paths as changed, each compared with --base")
    ap.add_argument("--depth", type=int, default=0,
                    help="follow importers of a changed module this many hops (default 0)")
    ap.add_argument("--why", action="store_true", help="print the reason next to each file")
    ap.add_argument("--max-share", type=float, default=0.25,
                    help="exit 3 when the selection exceeds this share of all test files")
    ap.add_argument("--list-wide", action="store_true",
                    help="print a selection wider than --max-share instead of the sentinel")
    args = ap.parse_args(argv)

    # Every line is LF-terminated on every platform.
    sys.stdout.reconfigure(newline="\n")
    try:
        return _run(args, graph())
    except Exception:
        print(_FAILED)
        traceback.print_exc()
        return 1


def _run(args, graph: Graph) -> int:
    if args.files is not None:
        changed, base_ref = sorted(f.replace("\\", "/") for f in args.files), "HEAD"
    elif args.only is not None:
        changed, base_ref = sorted(f.replace("\\", "/") for f in args.only), args.base
    else:
        changed, base_ref = changed_files(args.base)
    held: dict[str, float] = {}
    reach: dict[str, int] = {}
    forced: list[str] = []
    scanned: set[str] = set()
    reasons = select(changed, graph, depth=args.depth, base_ref=base_ref, max_share=args.max_share,
                     held=held, reach=reach, forced=forced, scanned=scanned)
    linux = tool_change(changed, graph)
    if linux:
        reasons = _without_scans(reasons, scanned, changed)
    selected = sorted(reasons)
    total = len(graph.test_files)
    share = len(selected) / total if total else 0.0

    wide = share > args.max_share
    if wide and not args.list_wide:
        print(_TOO_WIDE)
    elif selected:
        for t in selected:
            only = (LINUX_ONLY if linux else "") + (SCAN_ONLY if t in scanned else "")
            print(f"{t}  # {only}{'; '.join(reasons[t])}" if args.why else t)
    else:
        print(_NOTHING_AFFECTED)
    print(f"{len(selected)} of {total} test files affected by {len(changed)} changed file(s)",
          file=sys.stderr)
    for why in forced:
        print(f"every test file: {why}", file=sys.stderr)
    for mod, mod_share in sorted(held.items()):
        print(f"not followed: {mod}, which {mod_share:.0%} of the test files import, so "
              f"following it would exceed --max-share {args.max_share:.0%}", file=sys.stderr)
    if wide:
        for dist, count in sorted(reach.items(), key=lambda kv: (-kv[1], kv[0]))[:_WIDE_DEPENDENCIES]:
            if count:
                print(f"dependency {dist} selects {count} of {total} test files", file=sys.stderr)
        print(f"WIDE: {share:.0%} of the suite exceeds --max-share {args.max_share:.0%}; "
              "the change touches a module most tests import, so a targeted run "
              "cannot stand in for the suite" + ("" if args.list_wide else
                                                  "; --list-wide prints the selection"),
              file=sys.stderr)
        return _WIDE_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
