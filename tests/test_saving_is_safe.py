# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two shapes that lose a person's data, searched for in all product and script code: JSON written
straight over a file, where a write cut short leaves neither the old content nor the new one, and a
file name made from the clock alone, which two saves in one second share.

A place that may stand as it is has a mark below with what makes it so."""
from __future__ import annotations

import ast
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("localm", "installer", "scripts", "docker")

# What a finer part of the name makes two calls in the same second differ by.
_DISTINCT = ("getpid", "urandom", "uuid", "token_hex", "%f", "pid", "monotonic", "_ns", "_id")
_FILE_ENDINGS = (".png", ".json", ".log", ".txt", ".md", ".mp4", ".wav", ".flac", ".zip", ".jsonl",
                 ".bak", ".unreadable", ".corrupt", "old-")


# Place: (how many such writes it holds, what makes them harmless or why they stand).
JSON_MARKS = {
    "localm/browser/session.py _new_profile_dir default / 'Preferences'":
        (1, 'Writes the preferences into a temporary profile folder it has just made, and removes that folder if the write fails.'),
    'localm/bugreport/attachments.py save_sidecar folder / _MANIFEST':
        (1, "The manifest is written last into an attachments folder that was just made for this report, so no earlier draft's files are written over."),
    'localm/bugreport/crash_guard.py arm_crash_guard _crash_marker_path(d, instance_id)':
        (1, "Writes this run's own marker after any earlier one was renamed or removed; one cut short is read as unreadable and deleted unreported at the next start."),
    'localm/bugreport/persistence.py save_report _layout_path(path)':
        (1, 'Writes the headings file beside a report that was just created under an unused name, and an unreadable one only makes that report go out as one text.'),
    'localm/cli/update_prepare.py _prepare_folders mark / sdcpp.FAILED_MARKER':
        (1, "The load-test failure marker is written into the update's own staging folder, not over an installed runtime."),
    'localm/cpu_backend_select.py _lock owner_file':
        (1, 'Writes the owner into a lock folder it has just made; a torn one only makes a later selection wait 45 seconds and then go on without the lock.'),
    'localm/cpu_backend_select.py _write_marker _marker_path(lib_dir)':
        (1, 'Writes the CPU-tier marker, which _read_marker and _marker_is_current reject when broken so ensure_cpu_tier_selected selects and writes it again.'),
    'localm/debuglog.py dump_ring_buffer path':
        (1, 'Hands the in-memory recent log lines over a restart; a cut file is skipped by load_ring_buffer and overwritten by the next restart, and no other data is in it.'),
    "localm/image_gen/comfy.py _write_image_sidecar output_path.with_suffix(output_path.suffix + '.json')":
        (1, 'Writes the settings file of the image just generated, so nothing older that still has its image is lost, and read_sidecar lists an unreadable one without settings.'),
    'localm/media/koboldcpp/convert15.py convert record_part':
        (1, 'Writes the conversion record to a part file, then puts it in place with os.replace.'),
    'localm/media/koboldcpp/runtime.py _install staging / MARKER':
        (1, 'Writes the runtime marker into a staging folder inside a fresh scratch folder, before that folder is put in place.'),
    'localm/media/managed_comfy.py _acquire_update_lock lock / _LOCK_OWNER':
        (1, 'The owner record of a lock folder: still written in place; one cut short holds the lock until removed.'),
    'localm/media/managed_comfy_fresh.py _write_fresh_marker managed_root / MARKER_FILENAME':
        (1, 'The marker is written into a ComfyUI folder that this setup created (it refuses an existing one), after all install steps are done.'),
    'localm/media/managed_comfy_provision.py _write_marker managed_root / MARKER_FILENAME':
        (1, 'Writes the provenance marker into the ComfyUI folder this same run created, after every install step, and readers of its content treat a cut one as unknown.'),
    'localm/media/managed_comfy_update.py _update_marker out_path':
        (1, 'Writes the updated marker into the staged ComfyUI tree while the installed marker is only read.'),
    'localm/media/sdcpp/runtime.py _install dest / FAILED_MARKER':
        (1, 'failed_before reads a broken marker as no recorded failure, so the build is load-tested again and the marker is written again if it fails.'),
    'localm/media/sdcpp/runtime.py _install staging / MARKER':
        (1, 'Writes the marker into a temporary staging folder that is moved into place afterwards.'),
    'localm/media/sdcpp/runtime.py _require_vc_runtime marker':
        (1, 'Records the missing Visual C++ files; _vc_known_missing treats an unreadable record as none, so the next install checks again and writes it again.'),
    'localm/media/source_archive.py write_record Path(folder) / SOURCE_RECORD':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/model_manager/pull.py _start_part rec':
        (1, 'The old record and partial are removed first, and a torn new record never matches, so the new download just starts from the beginning.'),
    'localm/model_manager/pull.py _write_partial_owner _partial_owner_path(partial)':
        (1, 'Writes the owner record of a partial file with a new random name before that partial file exists.'),
    "localm/music_gen/comfy.py _music_job output_path.with_suffix(output_path.suffix + '.json')":
        (1, 'Writes the settings file beside the track just saved; one cut short is ignored with a warning and the track is listed without settings.'),
    "localm/plugins/builtin/image/backends/native.py _write_sidecar out_path.with_suffix(out_path.suffix + '.json')":
        (1, 'Writes the settings file of the image just saved, so nothing older that still has its image is lost, and read_sidecar lists an unreadable one without settings.'),
    'localm/plugins/builtin/jobs/store.py _write_result_file fh':
        (1, "Opened with 'x': the file is new."),
    "localm/plugins/builtin/music/backends/native.py _save_sidecar out_path.with_suffix(out_path.suffix + '.json')":
        (1, 'Writes the settings file beside the track just made; a torn one only leaves that track listed without its settings (gallery.read_sidecar warns).'),
    "localm/plugins/builtin/video/backends/native.py _generate Path(out_path).with_suffix(Path(out_path).suffix + '.json')":
        (1, 'The settings file belongs to the clip that was just written, and a torn one is listed without settings.'),
    'localm/plugins/coder/agent/checkpoint.py migrate_legacy_checkpoint new_path':
        (1, 'Writes the old session under a fresh id and deletes the old file only after that; a cut new file is skipped by list_checkpoints.'),
    'localm/plugins/engine.py _write_marker Path(dest) / _PLUGIN_MARKER':
        (1, 'Writes the marker into the fresh staging copy of a third-party plugin, and an unreadable marker still reads as third-party.'),
    'localm/plugins/loadmark.py loading path':
        (1, 'The mark is a new file; its rewrite goes through replace_file.'),
    'localm/plugins/own_env.py install staging / STAMP':
        (1, 'The stamp is written into a staging folder that replaces the installed environment only afterwards.'),
    'localm/restart_record.py take_over f':
        (1, 'The record of one restart of the server, written anew for each.'),
    'localm/setup_llama/cuda.py record_cuda_runtime target / CUDA_RUNTIME_RECORD':
        (1, 'Writes the CUDA library record into the staging folder of a runtime being provisioned, not into the installed runtime.'),
    'localm/setup_llama/hip_libraries.py _add dest / HIP_LIBRARIES_MARKER':
        (1, 'Writes the marker into a freshly filled assembly folder that is renamed into place only afterwards.'),
    'localm/setup_llama/older_glibc.py adapt_folder folder / RECORD':
        (1, 'The record is written into the staging folder of the engine being installed, which is thrown away if the install fails.'),
    'localm/setup_llama/rocm_cpu.py _install_overlay target / CPU_OVERLAY_MARKER':
        (1, 'Writes the overlay marker, which installed_cpu_overlay reads as absent when broken so rocm_build_is_current reports the runtime not current and it is provisioned again.'),
    'localm/setup_llama/rocm_cpu.py _record_overlay_attempt marker':
        (1, 'cpu_overlay_failed reads a cut marker as no failed attempt, so rocm_build_is_current is false and the next provision tries the overlay and writes the marker again.'),
    'localm/setup_llama/runtime_dir.py _provisioning_lock lock / _PROVISION_LOCK_OWNER':
        (1, 'The owner record of a lock folder: still written in place; one cut short holds the lock until removed.'),
    'localm/start_repair.py write_spare new / _STATE':
        (1, 'Writes the state file into a freshly built spare folder that is renamed into place afterwards.'),
    "localm/start_repair_run.py report Path(self.task['said'])":
        (1, "Writes the repair's message into the empty temporary file made for this one run."),
    'localm/tls.py _make_leaf _meta_path(home)':
        (1, 'Writes a description of the certificate that no code reads back; reuse is decided from the certificate and key files.'),
    'localm/update_mechanism/disk.py write f':
        (1, 'Written to a .tmp file, which write_json then puts in place.'),
    "localm/updater.py _install_trust_bridge root / 'localm' / _BRIDGE_MODULE":
        (1, "Adds the bridge module to an extracted release in the update's work folder, not to the installed one."),
    'localm/updater.py _record_rollback _updates_dir() / name':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater.py _record_rollback _updates_dir() / updater_components.STATUS_FILE':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater_components.py _journal_write fh':
        (1, 'Appends a line: nothing written before is written over.'),
    'localm/updater_components.py _mark_checked _updates_dir() / CHECKED_FILE':
        (1, '_is_checked reads a cut file as not checked, so the components are checked and recorded again.'),
    'localm/updater_components.py _write_status _updates_dir() / STATUS_FILE':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater_handoff.py _list_anew new_folder / update_package.NAME':
        (1, "Rewrites the file list inside the release just extracted into this update's own work folder, which is not yet installed."),
    'localm/updater_old_clients.py _tell_old_version runtime':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    "localm/updater_old_clients.py _tell_old_version updates / 'components-update.json'":
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater_parts.py _swap_deps snap.parent / REPAIR_STATUS':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater_parts.py note_kept_record updater._updates_dir() / KEPT_RECORD_FILE':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    'localm/updater_runtime.py _write_status _updates_dir() / STATUS_FILE':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    "localm/video_gen/comfy.py _write_video_sidecar output_path.with_suffix(output_path.suffix + '.json')":
        (1, 'The settings file belongs to the clip that was just saved, and a torn one is listed without settings.'),
    "scripts/bump_tts_bundle.py build_bundle workdir / 'package.json'":
        (1, 'Writes into the temporary build folder made for this run.'),
    'scripts/check_hygiene.py _write_import_baseline REPO / _IMPORT_BASELINE':
        (1, 'Rewrites a git-tracked baseline counted from the code, and a broken one makes the check fail saying it is not valid JSON.'),
    'scripts/check_mutation_floors.py main out':
        (1, 'A developer script, not part of LocaLM.'),
    'scripts/check_pins.py main Path(args.json)':
        (1, 'It is a report of this run that running the check again makes again.'),
    'scripts/check_pretokenizer_redos.py main Path(args.out)':
        (1, 'Writes a measurement report that running the script again produces again.'),
    'scripts/confirm_comfyui_runtime.py _save_receipt path':
        (1, 'It is a confirmation receipt that a new run makes again, and a torn one is refused as missing or unreadable, never believed.'),
    'scripts/confirm_llama_runtime.py _write_receipt path':
        (1, 'Writes a receipt that another run produces again, and bump_llama_pin refuses one it cannot read.'),
    'scripts/confirm_rocm_runtime.py child_main Path(out_path)':
        (1, 'Writes the stage result to a file the parent deleted just before starting the child.'),
    'scripts/confirm_rocm_runtime.py run_child in_path':
        (1, "Writes a child stage's input from memory just before starting that child, and every run writes it again."),
    'scripts/confirm_sdcpp_runtime.py confirm pins_file':
        (1, "The candidate pins are written into this run's own folder for its child processes."),
    'scripts/confirm_sdcpp_runtime.py run_child spec_path':
        (1, "Writes the child's input into this run's own scratch folder, built from values held in memory."),
    'scripts/crash_recovery_watchdog.py write_exit_record exit_record_path(crash_dir, instance_id)':
        (1, 'Writes the exit record named after the dead instance, and _read_exit_record treats an unreadable one as none.'),
    'scripts/export_openapi.py write_schema out':
        (1, 'The schema is generated from the code and running the script again writes it again.'),
    'scripts/hf_remote_code_census.py cached_repos listing':
        (1, 'A developer script, not part of LocaLM.'),
    'scripts/hf_remote_code_census.py main args.json':
        (1, 'Writes the raw results just fetched for a developer census, which a rerun fetches and writes again.'),
    'scripts/log_audit.py main args.json':
        (1, 'Writes a report of the audit, which running it again on the same logs makes again.'),
    'scripts/model_census.py main args.json':
        (1, 'Writes the --json copy of the census rows, which a rerun computes again from the models folder.'),
    "scripts/model_census.py make_home home / 'config.json'":
        (1, 'Writes the config into a home folder just made by mkdtemp.'),
    'scripts/mutation_parts.py mark path':
        (1, "Writes the part marker into the job's own results folder from the two command line arguments, and merge reports an unreadable one."),
    "scripts/mutation_parts.py merge out_dir / f'{module}.py.meta'":
        (1, 'The merged file is made from the part result files, which are only read, so merging again writes it again.'),
    'scripts/mutation_scope.py main args.write_map':
        (1, "Writes a generated map that is either CI's new proposed file or the git-tracked one, which git restores."),
    'scripts/real_update.py setup config':
        (1, 'Rewrites the config of a test install this run has just made inside its own new work folder.'),
    "scripts/real_update.py sign Path(f'{target}.sig')":
        (1, "Writes the signature of the release zip just built in the run's throwaway work folder."),
    'scripts/rollback_update.py _record_rollback updates_dir / name':
        (1, 'Part of the update mechanism, which works without the rest of LocaLM: still written in place.'),
    "scripts/run_affected_tests.py run_shard out_dir / f'ids-{index}.json'":
        (1, "Writes this shard's result into the job's own output folder, and the verifying step reports an unreadable one."),
    'scripts/run_affected_tests.py run_shard skip':
        (1, "Writes the shard's skip list from the plan before pytest reads it, and every run writes it again."),
    'scripts/run_affected_tests.py write_plan path':
        (1, 'Writes a test plan computed from the diff, made again by running again, and load_plan refuses a cut one.'),
    'scripts/tests_since.py main args.out':
        (1, "Writes a result computed again from the pull request's CI data on every job, and a cut file fails its reader loudly."),
}

NAME_MARKS = {
    "localm/bugreport/persistence.py <module> f'{kind}-{when}-{n}.md'":
        (1, "Opened with 'x', and a number is added until the name is free."),
    "localm/bugreport/persistence.py <module> f'{kind}-{when}.md'":
        (1, "Opened with 'x', and a number is added until the name is free."),
    'localm/config.py _atomic_write_json f"{path.name}.unreadable-{time.strftime(\'%Y%m%d-%H%M%S\')}"':
        (1, 'Only a damaged file is set aside this way; a second damage in the same second replaces that copy.'),
    "localm/config.py set_aside_damaged_registry f'{path.name}.unreadable-{stamp}'":
        (1, 'Only a damaged file is set aside this way; a second damage in the same second replaces that copy.'),
    "localm/debuglog.py record_native_line f'{stamp} INFO    localm.native: {typedtext.clean(text)}'":
        (1, 'A line of the log, not a file name.'),
    'localm/inference/vram_margins.py _read f"{path.name}.corrupt-{time.strftime(\'%Y%m%d-%H%M%S\')}"':
        (1, 'Only a damaged file is set aside this way; a second damage in the same second replaces that copy.'),
    "localm/plugins/gui/routes/admin.py register f'{stem}-{n}.{ext}'":
        (1, 'A number is added until no file has the name.'),
    "localm/update_mechanism/restoring.py _set_aside f'aside-{stamp}.json'":
        (1, 'Part of the update mechanism; one restore of an install runs at a time.'),
}


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted(node.value) + "." + node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func) + "()"
    return "?"


def _says_json(node) -> bool:
    return any(isinstance(c, ast.Call) and "json" in _dotted(c.func).lower()
               and _dotted(c.func).rsplit(".", 1)[-1] in ("dump", "dumps") for c in ast.walk(node))


def _scopes(tree):
    """Each function of *tree* with its name, then the module itself; a node is
    reported under the innermost one that holds it."""
    found = [(n.name, n) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return sorted(found, key=lambda item: -item[1].lineno) + [("<module>", tree)]


def json_writes(source: str) -> list:
    """``(function, target)`` for each JSON text written straight to a file whose
    name does not mark it as temporary."""
    out, seen = [], set()
    for name, scope in _scopes(ast.parse(source)):
        body = list(ast.walk(scope))
        given = {t.id: n.value for n in body if isinstance(n, ast.Assign) for t in n.targets
                 if isinstance(t, ast.Name)}
        swaps = any(isinstance(c, ast.Call) and _dotted(c.func).rsplit(".", 1)[-1] in
                    ("replace", "replace_atomic", "_replace_atomic", "rename") for c in body)
        for call in body:
            if not isinstance(call, ast.Call) or call in seen:
                continue
            target = None
            method = call.func.attr if isinstance(call.func, ast.Attribute) else ""
            piped = method == "write" and (ast.unparse(call.func.value).rsplit(".", 1)[-1]
                                           in ("stdin", "stdout", "_out") or ast.unparse(call.func.value) == "out")
            if method in ("write_text", "write") and call.args and not piped:
                value = call.args[0]
                if isinstance(value, ast.Name):
                    value = given.get(value.id, value)
                if _says_json(value):
                    target = ast.unparse(call.func.value)
            elif _dotted(call.func) in ("json.dump", "_json.dump") and len(call.args) > 1:
                target = ast.unparse(call.args[1])
            if target is None:
                continue
            seen.add(call)
            temporary = any(word in target.lower() for word in ("tmp", "temp"))
            if not (swaps and (temporary or target in ("f", "fh", "handle"))):
                out.append((name, target))
    return out


def clock_names(source: str) -> list:
    """``(function, text)`` for each file name built from a time stamp with nothing
    that differs between two calls in one second."""
    out, seen = [], set()
    for name, scope in _scopes(ast.parse(source)):
        body = list(ast.walk(scope))
        stamps = {t.id for n in body if isinstance(n, ast.Assign) and "strftime" in ast.unparse(n.value)
                  for t in n.targets if isinstance(t, ast.Name)}
        for text in body:
            if not isinstance(text, ast.JoinedStr) or text in seen:
                continue
            written = ast.unparse(text)
            stamped = "strftime" in written or any(
                isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id in stamps
                for v in text.values)
            fixed = "".join(v.value for v in text.values if isinstance(v, ast.Constant))
            a_name = any(end in fixed for end in _FILE_ENDINGS) or "ext" in written or "suffix" in written
            if stamped and a_name:
                seen.add(text)
                if not any(word in written for word in _DISTINCT):
                    out.append((name, written))
    return out


def _files() -> list:
    """The Python files of FOLDERS that git tracks; without a git checkout, every one."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", *FOLDERS], cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8")
    paths = ([ROOT / name for name in listed.stdout.split("\0") if name] if listed.returncode == 0
             else [p for folder in FOLDERS for p in (ROOT / folder).rglob("*.py*")])
    return sorted(p for p in paths if p.suffix in (".py", ".pyw") and p.is_file())


def _found(search) -> Counter:
    files = _files()
    assert any(p.name == "storekit.py" for p in files), "the search reads no product code"
    found = Counter()
    for path in files:
        where = path.relative_to(ROOT).as_posix()
        for name, what in search(path.read_text(encoding="utf-8")):
            found[f"{where} {name} {what}"] += 1
    return found


def _report(found: Counter, marks: dict, say: str) -> None:
    new = sorted(site for site, count in found.items() if count > marks.get(site, (0, ""))[0])
    gone = sorted(site for site, (count, _) in marks.items() if found.get(site, 0) < count)
    assert not new and not gone, "\n".join(
        [*(f"{site}\n    {say}" for site in new),
         *(f"{site}\n    This mark matches nothing any more: remove it." for site in gone)])


def test_no_json_is_written_straight_over_a_saved_file():
    _report(_found(json_writes), JSON_MARKS,
            "writes JSON straight over a file: a write cut short (full disk, power loss) leaves neither "
            "the old content nor the new. Use localm.storekit.replace_file, or mark it here with what "
            "makes that harmless.")


def test_no_file_is_named_from_the_clock_alone():
    _report(_found(clock_names), NAME_MARKS,
            "names a file from the time alone: a second one in the same second gets the same name and "
            "takes the first one's place. Use localm.storekit.timed_name, or mark it here with what "
            "makes that harmless.")


@pytest.mark.parametrize("source, expected", [
    ("def f(p, d):\n    p.write_text(json.dumps(d))\n", [("f", "p")]),
    ("def f(p, d):\n    text = json.dumps(d)\n    p.write_text(text)\n", [("f", "p")]),
    ("def f(p, d):\n    with open(p, 'w') as fh:\n        json.dump(d, fh)\n", [("f", "fh")]),
    ("def f(p, d):\n    with open(p, 'w') as fh:\n        fh.write(json.dumps(d))\n", [("f", "fh")]),
    ("def f(p, d):\n    tmp = p.with_suffix('.tmp')\n    tmp.write_text(json.dumps(d))\n    os.replace(tmp, p)\n", []),
    ("def f(p, d):\n    replace_file(p, json.dumps(d).encode())\n", []),
    ("def f(p):\n    p.write_text('plain')\n", []),
])
def test_the_json_search_finds_the_shape(source, expected):
    assert json_writes(source) == expected


@pytest.mark.parametrize("source, found", [
    ("def f(d):\n    return d / f\"{time.strftime('%H%M%S')}.png\"\n", 1),
    ("def f(d):\n    stamp = time.strftime('%H%M%S')\n    return d / f'x-{stamp}.json'\n", 1),
    ("def f(d):\n    return d / f\"{time.strftime('%H%M%S')}_{os.getpid()}.log\"\n", 0),
    ("def f():\n    return f\"at {time.strftime('%H%M%S')}\"\n", 0),
])
def test_the_name_search_finds_the_shape(source, found):
    assert len(clock_names(source)) == found
