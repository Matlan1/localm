# SPDX-License-Identifier: AGPL-3.0-or-later
"""A message of the server that names a command reaches the page with the page's words.

Every string of the server's code goes through the list the page swaps with
(static/app/remedies.js). What still names a command afterwards has to stand in OPEN.
"""

import ast
import json
import re
import struct
import urllib.error
from pathlib import Path

import pytest

from localm import settings_schema
from localm.config import NET_OFF_DOWNLOAD_REMEDY, NET_OFF_REMEDY, NET_OFF_UPDATE_REMEDY, net_off_lead
from localm.model_manager.unread_tensors import CANNOT_TELL
from localm.model_manager.unsupported import GGUF_IMATRIX_REFUSAL, gguf_header_refusal
from localm.setup_llama import download, load_probe
from localm.setup_llama.card_family import moved_card_note
from localm.setup_llama.load_probe import _name_missing_dll
from localm.updater_components import INTEL_TORCH_KEPT
from localm.vc_runtime import describe_missing
from tests._server_sentences import server_sentences
from tests.test_page_texts_name_no_command import CATALOGS, COMMANDS, STATIC, command_in
from tests.test_settings_section_placement import GROUP_PLACEMENT, MEDIA_GROUP

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (STATIC / "app" / "remedies.js").read_text(encoding="utf-8")
REMEDIES = json.loads(re.search(r"export const REMEDIES = (\{.*?\n\});", SOURCE, re.S).group(1))

#: Code whose texts only a terminal, another program or an agent over MCP reads. The page
#: starts pull, rm, comfy and setup-llama as jobs and shows what they print, so the files
#: of those commands are not here.
TERMINAL = ("localm/cli/", "localm/plugins/mcpserver/", "localm/plugins/coder/cli/",
            "localm/plugins/builtin/jobs/cli.py", "localm/plugins/builtin/memory/cli.py",
            "localm/plugins/gui/cli.py", "localm/media/koboldcpp/cli.py", "localm/media/sdcpp/cli.py",
            "localm/globalcmd.py", "localm/portmux.py", "localm/inference/routes/ollama.py",
            "localm/start_repair.py")
SHOWN_AS_JOB = ("localm/cli/models.py", "localm/cli/comfy.py")

#: file: how many of its texts still name a command, "page" those a person can meet on
#: the page, "terminal" the others and "piece" the parts of a sentence that is put together
#: (test_server_texts_are_swapped_whole.py). Only the first are work; a number only gets smaller.
OPEN = json.loads((Path(__file__).parent / "data" / "server_texts_open.json").read_text(encoding="utf-8"))

#: What a gap of an f-string may hold; one of them has to make the ending fit.
SAMPLES = ("vulkan", "", "owner/repo", "b10355", "latest", "owner/repo --type vae --sha256 ab",
           "localm setup-llama --backend cuda --force", "localm config n_cpu_moe 12",
           "no runtime (none found - run 'localm setup-llama')", "localm integrity --repair")

# A gap or a %s behind the name of the program counts as a command that cannot be read.
_NAMED = re.compile(rf"\blocalm (?:(?:{'|'.join(map(re.escape, COMMANDS))})\b|%s|\{{\w*\}})|\bpip install\b", re.I)
#: The colours of a line, which the page gets without them.
_COLOURS = re.compile(r"\[/?(?:bold|dim|red|yellow|green|cyan)\b[^\]\n]*\]")
#: What a gap behind the word localm holds when it is no command.
_NO_COMMAND = re.compile(r"version|AT_START|install_record|_label|\bkind\b|\bold\b|\bnew\b|\bapp\b|stated|'app'")


def pattern(says, to="remedy"):
    """remedyPattern() of remedies.js."""
    seen = set()

    def gap(found):
        name = found.group(1)
        group = "(?:" if name in seen else f"(?P<{name}>"
        seen.add(name)
        return group + REMEDIES["gaps"][name] + ")"

    src = re.sub(r"([.*+?^${}()|\[\]\\])", r"\\\1", says)
    src = re.sub(r"\\\{(\w+)\\\}", gap, src)
    end = r"(?:\.(?!\w)|(?=[,;\]]|\)(?![\\/])|:(?![\\/\d])|\s*(?:\n|\Z)))" if to else r"\.?(?!\w)"
    src = re.sub(r"\s+", lambda _: r"\s+", src)
    # Letters and digits count as in JavaScript, where an umlaut is no letter.
    return re.compile((src if to else re.sub(r"^\\s\+", lambda _: r"\s*", src)) + end, re.ASCII)


PATTERNS = sorted(((says, pattern(says, remedy["to"])) for remedy in REMEDIES["list"] for says in remedy["says"]),
                  key=lambda entry: -len(entry[0]))
STARTS = [(says, pattern(says)) for start in REMEDIES["starts"] for says in start["says"]]
CHECKS = [(says, pattern(says)) for check in REMEDIES["checks"] for says in check["says"]]
UPDATES = [(says, pattern(says)) for reason in REMEDIES["updates"] for says in reason["says"]]
LOAD = sorted(((says, pattern(says, part["to"])) for part in REMEDIES["load"] for says in part["says"]), key=lambda entry: -len(entry[0]))
PARTS = sorted(((says, pattern(says, part["to"])) for part in REMEDIES["parts"] for says in part["says"]), key=lambda entry: -len(entry[0]))
REASONS = [(says, pattern(says)) for reason in REMEDIES["reasons"] for says in reason["says"]]


def swapped(text):
    for _, ending in PATTERNS:
        text = ending.sub("", text)
    return text


def text_of(node, sample):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        said = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                said += part.value
            elif part.conversion == ord("r"):
                said += repr(sample)
            else:
                unread = said.endswith("localm ") and not _NO_COMMAND.search(ast.unparse(part.value))
                said += "{}" if unread else sample
        return said
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)
            and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple))):
        pieces = [text_of(piece, sample) for piece in node.args[0].elts]
        return node.func.value.value.join(sample if p is None else p for p in pieces)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        sides = [text_of(node.left, sample), text_of(node.right, sample)]
        return None if sides == [None, None] else "".join(sample if s is None else s for s in sides)
    return None


def texts(source):
    """The strings of *source* that are no docstring, one version per sample."""
    tree, skip = ast.parse(source), set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            skip.add(id(body[0].value))
        if isinstance(node, ast.JoinedStr):
            skip.update(id(part) for part in node.values)
        if isinstance(node, ast.BinOp) and text_of(node, "") is not None:
            skip.update((id(node.left), id(node.right)))
    for node in ast.walk(tree):
        if id(node) not in skip and text_of(node, "") is not None:
            yield node.lineno, [_COLOURS.sub("", text_of(node, sample)) for sample in SAMPLES]


def left_over(source):
    """The strings of *source* that name a command after the page's swap."""
    return [f"{line}: {' '.join(versions[0].split())}" for line, versions in texts(source)
            if _NAMED.search(versions[0]) and all(_NAMED.search(swapped(v)) for v in versions)]


def open_texts():
    """{file: its texts that name a command after the page's swap}, without TERMINAL."""
    found = {}
    for path in sorted((ROOT / "localm").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name in SHOWN_AS_JOB or not name.startswith(TERMINAL):
            left = left_over(path.read_text(encoding="utf-8"))
            if left:
                found[name] = left
    return found


def test_no_new_server_text_names_a_command():
    found = open_texts()
    counts = {name: len(left) for name, left in found.items()}
    known = {name: sum(kinds.values()) for name, kinds in OPEN.items()}
    new = {name: found[name] for name, n in counts.items() if n > known.get(name, 0)}
    assert not new, f"give the ending a remedy in static/app/remedies.js: {new}"
    assert counts == known, "fewer are open now: lower the numbers in tests/data/server_texts_open.json"


@pytest.mark.parametrize("source, count", [
    ('x = "It broke. Repair it with:  localm setup-llama --force"', 0),
    ('x = f"{why}. Repair it with:  localm setup-llama --force"', 0),
    ('x = "It broke. Mend it with localm setup-llama"', 1),
    ('x = "Repair it with: localm setup-llama --force --yes"', 1),
    ('x = "Mend it with localm " + "setup-llama"', 1),                  # put together from pieces
    ('x = "Mend it with localm " "setup-llama"', 1),
    ('x = " ".join(["Mend it with localm", "setup-llama"])', 1),
    ('x = f"Mend it with localm setup-llama --backend {backend}"', 1),  # with a gap
    ('x = f"Mend it with localm {command}"', 1),                        # the command is the gap
    ('x = "Mend it with localm %s" % command', 1),
    ('x = "Mend it with localm {}".format(command)', 1),
    ('COMMAND = "localm setup-llama --turbo"', 1),                      # the constant another module puts in
    ('x = f"Repair it with: {repair.COMMAND}"', 0),                     # is found where it is written
    ('x = f"this is localm {version}"', 0),
    ('def f():\n    "Runs localm setup-llama."', 0)])
def test_a_planted_command_is_found(source, count):
    assert len(left_over(source)) == count


def test_every_ending_and_every_start_is_one_the_server_writes():
    said = {v for path in (ROOT / "localm").rglob("*.py")
            for _, versions in texts(path.read_text(encoding="utf-8")) for v in versions}
    said |= server_sentences()
    written = {v for v in said if re.search(r"localm|pip install|_mode to |(?:^|[ (])--[a-z]|/hooks |pre_tool_use"
                                             r"|^toolchains: |^LOCALCODER|^In this project the coder |^The project's "
                                             r"|^Project config |graphics card had no ", v)}
    unused = [says for says, ending in PATTERNS if not any(ending.search(v) for v in written)]
    assert not unused, f"no text of the server ends like this any more: {unused}"
    said |= {swapped(v) for v in written} | {net_off_lead(v) for v in said if re.search(r"\bnot?\b|nothing", v)}
    unused = [says for says, start in STARTS if not any(start.search(v) for v in said)]
    assert not unused, f"no text of the server starts like this any more: {unused}"


#: Lines of the self-checks the page shows as they are: a switch for LocaLM's own tests, and the
#: lines on one model, whose finding is the scan's own text.
RAW_CHECKS = re.compile(r"is set: worker processes started from this environment|^model |LLAMA_CPP_LIB=.* could not be checked")
#: What the names in an f-string of the self-checks stand for.
CHECK_SAMPLES = (*SAMPLES, "12", "['a.txt']", "is not installed", "2 models were",
                 "HF backend (transformers) is installed but UNUSABLE - every HF model load will fail: ")


def test_every_line_of_the_self_checks_has_the_words_of_the_page():
    tree = ast.parse((ROOT / "localm" / "diagnostics.py").read_text(encoding="utf-8"))
    lines = [node.args[1] for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Finding" and len(node.args) > 1]
    said = [[text_of(line, sample) for sample in CHECK_SAMPLES] for line in lines if text_of(line, "")]
    assert len(said) > 20
    raw = [versions[0] for versions in said
           if not RAW_CHECKS.search(versions[0]) and not any(p.search(swapped(v)) for v in versions for _, p in CHECKS)]
    assert not raw, f"write these lines in static/app/remedies.js under checks: {raw}"


#: Reasons without words of their own. They stand behind the sentence "That did not work" or inside
#: another reason; none of them is something a person can put right.
RAW_REASONS = re.compile(r"the GPU check could not run|libraries wheel|kernel wheel|^\S* does not contain|contains no kernel files"
                         r"|PyPI Linux wheel|pins vulkan CUDA")
REASON_FILES = ("setup_llama/assets.py", "setup_llama/cuda.py", "setup_llama/download.py", "setup_llama/hip_libraries.py",
                "setup_llama/pins.py", "setup_llama/provision.py", "setup_llama/runtime_dir.py",
                "media/managed_comfy_update.py")


def test_every_reason_of_a_failed_installation_has_the_words_of_the_page():
    raw, seen = [], 0
    for name in REASON_FILES:
        for node in ast.walk(ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args):
                continue
            versions = [v for v in (text_of(node.exc.args[0], s) for s in (*SAMPLES, "12", "[Errno 13] x")) if v and v.strip(" 12")]
            if versions and " " in versions[0].strip():
                seen += 1
                if not RAW_REASONS.search(versions[0]) and not any(p.search(swapped(v)) for v in versions for _, p in REASONS):
                    raw.append(f"{name}: {versions[0]}")
    assert seen > 25
    assert not raw, f"write these in static/app/remedies.js under reasons: {raw}"


@pytest.mark.parametrize("code", [403, 404, 410, 418, 503])
def test_every_answer_of_the_download_server_has_the_words_of_the_page(code):
    for url in ("https://github.com/o/r/releases/download/b1/a.zip",
                f"https://github.com/o/r/releases/download/{download._PINNED_TAG}/a.zip", "https://a.b/c.zip"):
        said = download._http_error_message(url, urllib.error.HTTPError(url, code, "Reason", {}, None))
        rest = swapped(said)
        for _, pattern in REASONS:
            rest = pattern.sub("", rest)
        assert not re.search(r"[a-z]{3}", rest), rest


@pytest.mark.parametrize("content", [b"", b"<html><body>no</body></html>", b'{"error": 1}', b"PK\x03\x04 cut", b"\x00\xff\x01" * 99])
def test_every_kind_of_a_wrong_file_has_the_words_of_the_page(content, tmp_path):
    (tmp_path / "a.zip").write_bytes(content)
    said = download._diagnose_bad_artifact(tmp_path / "a.zip", None)
    rest = said[:said.index(" (0 bytes" if not content else f" ({len(content)} bytes")]
    assert any(p.fullmatch(rest) for _, p in REASONS), rest


#: Lines that need --from, --url, --sha256, a build of one's own or two choices at once, which the
#: page never passes, and the refusals of a roll back, which its route gives before the installer.
NOT_FROM_THE_PAGE = re.compile(r"no --sha256 provided|Point --from at|Try a different --url|build with --from instead"
                               r"|--sha256 pins the CUDA build|an explicit --sha256|--tag and --rollback both"
                               r"|The build recommended for this machine|--rollback needs|cannot be rolled back|no earlier llama")


def test_no_line_of_the_installer_names_an_option_of_the_terminal():
    raw, seen = [], 0
    for path in sorted((ROOT / "localm" / "setup_llama").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            call = isinstance(node, ast.Call) and node.args and re.search(r"(?:print|echo|Error|Exception)$", ast.unparse(node.func))
            left = [swapped(_COLOURS.sub("", said)) for said in (text_of(node.args[0], s) for s in ("vulkan", "b10355")) if said] if call else []
            for _, start in (*STARTS, *REASONS):
                left = [start.sub("", said) for said in left]
            seen += bool(left)
            if left and all(re.search(r"(?<![\w-])--[a-z]", said) and not NOT_FROM_THE_PAGE.search(said) for said in left):
                raw.append(f"{path.name}:{node.lineno}: {left[0]}")
    assert seen > 200
    assert not raw, f"give these an ending in static/app/remedies.js: {raw}"


def test_every_line_of_progress_is_one_the_installer_prints():
    printed = [_COLOURS.sub("", line) for path in [*(ROOT / "localm" / "setup_llama").glob("*.py"), ROOT / "localm/bugreport/consent.py"]
               for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(("print", "echo")) and node.args
               for line in (text_of(node.args[0], SAMPLES[0]) or "").split("\n")]
    unused = [start for start in REMEDIES["progress"] if not any(line.strip().startswith(start.strip()) for line in printed)]
    assert not unused, f"no line begins with: {unused}"


#: What the routes say to a request the page never sends.
RAW_ROUTES = ("The request body ", "paths must be ", "version must be ", "sha256 must be ", "allow_unverified needs ")


def test_every_message_of_the_update_routes_has_the_words_of_the_page():
    raw, seen = [], 0
    for route in ast.walk(ast.parse((ROOT / "localm/inference/routes/admin.py").read_text(encoding="utf-8"))):
        if not (isinstance(route, (ast.FunctionDef, ast.AsyncFunctionDef))
                and re.search(r"^update_|integrity|_hand_over|_with_applier|_apply_", route.name)):
            continue
        for node in ast.walk(route):
            found = node.args[1:2] if isinstance(node, ast.Call) and ast.unparse(node.func) == "HTTPException" else []
            if isinstance(node, ast.Dict):
                found = [v for k, v in zip(node.keys, node.values, strict=True) if isinstance(k, ast.Constant) and k.value in ("error", "reason")]
            for value in found:
                for part in value.values if isinstance(value, ast.BoolOp) else [value]:
                    said = text_of(part, "0.3.6")
                    if not said or said.startswith(RAW_ROUTES):
                        continue
                    seen += 1
                    left = swapped(said)
                    for _, words in sorted(UPDATES, key=lambda entry: -len(entry[0])):
                        left = words.sub("", left)
                    if re.search(r"[a-z]{3}", left):
                        raw.append(f"{node.lineno}: {left}")
    assert seen > 12
    assert not raw, f"write these in static/app/remedies.js under updates: {raw}"


#: What only a caller of the API gets, not the page.
RAW_UPDATES = ("no version given", "bad asset id", "refusing to install an unverified build without its sha256")


def test_every_reason_of_a_failed_update_has_the_words_of_the_page():
    raw, seen = [], 0
    for name in ("updater.py", "updater_handoff.py", "updater_parts.py", "updater_old_clients.py", "integrity.py",
                 "_proxy.py"):
        for node in ast.walk(ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("LocalmError", "Refused", "RuntimeError")
                    and node.args and re.search(r"[a-z]{3}", text_of(node.args[0], "") or "")):
                continue
            reason = next((k.value for k in node.keywords if k.arg == "reason"), None)
            versions = [text_of(node.args[0], s) + ": " + ((text_of(reason, s) or s) if reason else "x") for s in SAMPLES]
            seen += 1
            # Its first words are the page's, in the summary; what follows can come from outside.
            if not versions[0].startswith((*RAW_UPDATES, "uv exited")) and not any(
                    p.match(swapped(v)) for v in versions for _, p in UPDATES):
                raw.append(f"{name}: {versions[0]}")
            # ``warnings`` of updater.list_versions: what the list of versions says beside one.
        for node in ast.walk(ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and ast.unparse(node.func) == "warnings.append"
                    and not any(p.match(text_of(node.args[0], s)) for s in SAMPLES for _, p in UPDATES)):
                raw.append(f"{name}: {text_of(node.args[0], SAMPLES[0])}")
    assert seen > 75
    assert not raw, f"write these in static/app/remedies.js under updates: {raw}"


#: What an update is about to do and what a repair did, which the card on the installed parts never
#: shows, and the line about a runtime whose graphics card was away, which has its own words.
RAW_PARTS = re.compile(r"^(?:updates|re-provisions) the |has no kernels for this GPU$|no graphics card it can use"
                       r"|while localm restarts$|^the components are at this version's pins$")


def test_every_line_of_the_installed_parts_has_the_words_of_the_page():
    raw, seen = [], 0
    for name in ("updater_parts.py", "updater_runtime.py", "updater_components.py", "cli/update_prepare.py",
                 "update_mechanism/applier.py", "update_mechanism/job.py"):
        source = (ROOT / "localm" / name).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source.replace("{_manual_command(backend)}", "localm setup-llama --backend vulkan --force"))):
            found = []
            if isinstance(node, ast.Call):
                found += [k.value for k in node.keywords if k.arg == "note"]
                if re.search(r"(?:problems|notes|notes'\]|skipped)\.append$", ast.unparse(node.func)):
                    found += node.args
                if ast.unparse(node.func) == "self._result":
                    found += node.args[1:]
                if ast.unparse(node.func) == "result.note":
                    found += node.args[:1]
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).endswith("['note']"):
                found.append(node.value)
            for value in found:
                versions = [v for v in (text_of(value, s) for s in ("vulkan", "b10355", "7")) if v and " " in v.strip()]
                if not versions or RAW_PARTS.search(versions[0]):
                    continue
                seen += 1
                left = []
                for said in versions:
                    said = re.sub(r"(?:managed )?(PyTorch|ComfyUI|llama\.cpp)(?: stack| runtime)?", r"\1", said)
                    for start in (said, swapped(said)):
                        for _, part in PARTS:
                            start = part.sub("", start)
                        left.append(swapped(start).replace("vulkan", ""))
                if all(re.search(r"[a-z]{4}", said) for said in left):
                    raw.append(f"{name}:{node.lineno}: {min(left, key=len)}")
    kept = INTEL_TORCH_KEPT.format(build="2.9.1+xpu", card="AMD Radeon RX 7600").replace("managed ", "")
    assert any(p.sub("", swapped(kept)).strip() == "" for _, p in PARTS), swapped(kept)
    assert seen > 45
    assert not raw, f"write these in static/app/remedies.js under parts: {raw}"


#: What the loader's test says of a build, taken from the functions that return it.
LOAD_FUNCTIONS = {"setup_llama/load_probe.py": ("_informative_error_line", "_name_missing_dll", "_name_missing_shared_lib", "_made",
                                                "_native_loads_ok", "_native_gpu_loads_ok"),
                  "updater_components.py": ("_verify", "stage_uv", "_update_uv", "finish_pending"),
                  "updater_runtime.py": ("finish_pending",),
                  "update_mechanism/packages.py": ("_look",),
                  "update_mechanism/steps.py": ("put_back",),
                  "update_mechanism/steps_packages.py": ("reinstall",),
                  "update_mechanism/steps_update.py": ("put_back",)}
#: The repair sentence behind them.
SETUP_REPAIRS = "Run localm's setup again, which repairs that."


def _with_uv_lines(message: ast.expr) -> ast.JoinedStr:
    """The sentence ``packages.refused`` makes of *message*: the message, then uv's lines."""
    parts = message.values if isinstance(message, ast.JoinedStr) else [message]
    return ast.JoinedStr(values=[*parts, ast.Constant(value=": "),
                                 ast.FormattedValue(value=ast.Name(id="output"), conversion=-1)])


def test_every_sentence_of_the_load_test_has_the_words_of_the_page():
    raw, seen = [], 0
    said = [describe_missing({"vcruntime140.dll": ["ggml.dll"], "vulkan-1.dll": ["ggml-vulkan.dll"]}),
            _name_missing_dll("x: vcruntime140.dll is missing (the Microsoft Visual C++ runtime; needed by a.dll)"),
            load_probe._ABI_REJECT_PREFIX, moved_card_note("amd-rocm", ("gfx120x", "gfx117x")), moved_card_note("cuda", ("x", "y"))]
    for name, functions in LOAD_FUNCTIONS.items():
        for fn in ast.walk(ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))):
            if not (isinstance(fn, ast.FunctionDef) and fn.name in functions):
                continue
            for node in ast.walk(fn):
                value = node.value if isinstance(node, ast.Return) else None
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("problem", "repair"):
                    value = node.value
                if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".errors.append"):
                    value = node.args[0]
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                    value = node.exc.args[0]
                    if ast.unparse(node.exc.func).endswith("refused"):
                        value = _with_uv_lines(value)
                options = [value]
                while any(isinstance(one, ast.IfExp) for one in options):
                    options = [part for one in options for part in ((one.body, one.orelse) if isinstance(one, ast.IfExp) else (one,))]
                for one in value.elts if isinstance(value, ast.Tuple) else options:
                    text = text_of(one, "vulkan") if one is not None else None
                    if text and re.search(r" exited |files of it are lost", text):
                        text = text_of(one, "7")
                    if text and "installed again: " in text:
                        text = text_of(one, "7 7")
                    if text and " " in text.strip() and "C++ runtime) - vulkan" not in text:
                        said.append(text)
    for text in said:
        seen += 1
        left = text.replace(SETUP_REPAIRS, "")
        for _, words in (*LOAD, *PARTS):
            left = words.sub("", left)
        if re.search(r"[a-z]{3}", re.sub(r"vulkan|https?://\S+", "", left)):
            raw.append(left)
    assert seen > 12
    assert not raw, f"write these in static/app/remedies.js under load: {raw}"


#: What the scan writes of one model: the calls that keep a line for the page, in these files.
SCAN_FILES = ("gguf.py", "model_scan.py", "template_lint.py", "unread_tensors.py", "weight_scan.py")
#: Lines whose values are sentences or endings themselves, with such a value.
SCAN_WHOLE = {
    "the metadata value 7 7; no loader needs it": "the metadata value 7 holds 7; no loader needs it",
    "7 is a single weight file; 7": f"7 is a single weight file; {CANNOT_TELL}",
    "7 is a GGUF file inside a model folder; 7": f"7 is a GGUF file inside a model folder; {CANNOT_TELL}",
    "this file holds 7 tensor7 the 7 loader does not use, so llama.cpp refuses it (the file lists 7 tensors, the loader builds 7)7":
        "this file holds 7 tensors the 7 loader does not use, so llama.cpp refuses it (the file lists 7 tensors, the loader builds 7); "
        "the tensors that look unused: 7",
    "the weight files hold 7 weight7 the model has no place for, so no loader uses 7: 7":
        "the weight files hold 7 weights the model has no place for, so no loader uses them: 7",
    "the weight files have 7 place7 where a layer is missing or incomplete: 7":
        "the weight files have 7 places where a layer is missing or incomplete: 7",
}
#: Lines that hold a text the scan was given, and no sentence of its own.
SCAN_PASSED_ON = {"line", "str(exc)"}


def _scan_lines():
    """Each line of the scan that the page can show, with its kind: the code of the finding, "not checked" or "left out"."""
    for name in SCAN_FILES:
        for node in ast.walk(ast.parse((ROOT / "localm" / "model_manager" / name).read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            called = ast.unparse(node.func)
            if called in ("Finding", "_add") and len(node.args) > 2:
                kind, said = ast.unparse(node.args[0]).strip("'"), node.args[2]
            elif called == "report.incomplete.append":
                kind, said = "not checked", node.args[0]
            elif called == "report.skip":
                kind, said = "left out", node.args[1]
            else:
                continue
            if ast.unparse(said) not in SCAN_PASSED_ON:
                yield f"{name}:{node.lineno}", kind, said


def _scan_words(text, kind, entries):
    kind = {"rule.code": "gguf-dead-bytes"}.get(kind, kind).replace("template-conditional-", "template-")
    return any(re.fullmatch(re.sub(r"\\{\w+\\}", "[\\\\s\\\\S]*?", re.escape(says)), text) for part in entries for says in part["says"]
               if not part.get("known") and part.get("of", kind) == kind)


def test_every_line_of_the_scan_has_the_words_of_the_page():
    raw, seen = [], 0
    for where, kind, said in _scan_lines():
        text = text_of(said, "7")
        if not text or not re.search(r"[a-z]{3,} [a-z]{2,}", text):
            continue
        seen += 1
        text = SCAN_WHOLE.get(text, text)
        if not (_scan_words(text, kind, REMEDIES["scan"]) or _scan_words(text.removeprefix("7: "), kind, REMEDIES["scanParts"])):
            raw.append(f"{where} ({kind}) {text}")
    assert seen > 60, seen
    assert not raw, f"write these in static/app/remedies.js under scan, each with its kind as `of`: {raw}"


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_every_remedy_has_its_words(lang):
    keys = {r["to"] for r in REMEDIES["list"] if r["to"]} | {"remedy.packagesElsewhere", "loadNotice.askOwner", "why.other"}
    keys |= {start["to"] for start in REMEDIES["starts"] + REMEDIES["checks"] + REMEDIES["reasons"] + REMEDIES["updates"] + REMEDIES["parts"] + REMEDIES["load"] if start["to"]}
    keys |= {part["to"] for part in REMEDIES["scan"] + REMEDIES["scanParts"]} | {"scanPart.more", "scanPart.bytes", "scanPart.length"}
    keys |= {part["to"] for part in REMEDIES["answers"] + REMEDIES["answerParts"]}
    keys |= {"settings.field." + re.sub(r"_(\w)", lambda m: m.group(1).upper(), r["key"]) + ".label"
             for r in REMEDIES["list"] + REMEDIES["starts"] + REMEDIES["scan"] if "key" in r}
    for key in keys:
        assert CATALOGS[lang][key] and not command_in(CATALOGS[lang][key]), key
    assert {k for k in CATALOGS[lang] if k.startswith(("remedy.", "said.", "check.", "why.", "parts.", "load.", "scan.", "scanPart."))} <= keys


#: The place a sentence names -> the texts it is written with on the page itself.
PLACES = {
    "runtimeInstall": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "newestBuild": ("settings.runtime.buildLabel", "settings.runtime.subHead"),
    "packages": ("plugins.installDependencies", "nav.plugins"),
    "packagesElsewhere": (),
    "addModel": ("nav.models", "models.pull.title"),
    "addAnyModel": ("nav.models", "models.pull.title"),
    "addAbleModel": ("nav.models", "models.pull.title"),
    "addAbleExample": ("nav.models", "models.pull.title"),
    "keepChats": ("settings.title", "settings.group.privacy", "settings.field.mode.label", "settings.option.log", "settings.option.full"),
    "addImageModel": ("nav.models", "models.pull.title", "settings.group.media"),
    "keyLetters": (),
    "emptyKeyFile": ("settings.title", "settings.group.security", "settings.keys.title", "settings.keys.createButton",),
    "downloadBrowser": ("browser.setup.download", "settings.title", "settings.group.server",),
    "noReportSaved": ("settings.title", "settings.group.system", "settings.bug.title", "settings.field.keepDiagnostics.label",),
    "sendReport": ("settings.title", "settings.group.system", "settings.bug.title", "settings.bug.sendButton",),
    "interruptedList": ("nav.models", "models.interrupted.title",),
    "manageHere": (),
    "noGrammar": (),
    "grammarOff": (),
    "isReranker": (),
    "keylessNetwork": (),
    "musicModels": ("plugins.label.music",),
    "musicVariant": ("plugins.label.music", "nativeModels.music.variant"),
    "otherEngine": ("settings.title", "settings.group.media", "settings.field.media.nativeRuntime.label"),
    "speechModel": (),
    "convertFirst": ("nav.models", "models.convert.button"),
    "addPackages": ("nav.models", "models.action.packages"),
    "projectorKept": (),
    "projectorOfOther": (),
    "projectorWhich": (),
    "removeOther": ("nav.models", "models.action.remove"),
    "noProjector": (),
    "nothingToSync": ("knowledge.title", "knowledge.addDocs"),
    "goneDocs": ("knowledge.title", "knowledge.infoButton"),
    "searchAnew": ("knowledge.title", "knowledge.reembedButton"),
    "coderNoServer": ("jobs.runNow",),
    "videoModel": ("plugins.label.video",),
    "serverKey": (),
    "serverStopped": ("coder.session.continueLast",),
    "stopJob": ("coder.jobs.stopBtn", "coder.jobs.heading"),
    "trustProject": ("coder.setup.hooksBtn",),
    "noCollections": ("knowledge.title", "knowledge.createButton"),
    "turnsUsed": (),
    "ownBuild": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "embeddingModel": ("nav.models", "models.col.role"),
    "nothingSynced": ("knowledge.title", "knowledge.infoButton"),
    "comfyNoVersion": (),
    "nothingAdded": ("knowledge.title", "knowledge.reembedButton"),
    "goneFolders": ("knowledge.title", "knowledge.infoButton"),
    "setType": ("nav.models", "models.col.role"),
    "setRole": ("nav.models", "models.col.role"),
    "downloadEmbedding": ("knowledge.title",),
    "netOn": ("settings.group.server", "settings.field.netMode.label"),
    "netOnDownloads": ("settings.group.server", "settings.field.netAllowModelDownloads.label"),
    "netOnUpdates": ("settings.field.netMode.label", "settings.field.updateIgnoreNetPolicy.label"),
    "gatedRepo": ("settings.field.hfToken.label", "settings.group.model"),
    "runtimeAgain": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeLater": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeOrVulkan": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeTested": ("settings.runtime.buildLabel", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeOther": ("settings.runtime.buildLabel", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeMove": ("settings.runtime.rollbackButton", "settings.runtime.buildLabel", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeSetBuild": ("settings.runtime.buildLabel", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeKeepOrRetry": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "runtimeClose": (),
    "runtimeNetwork": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "diagnostics": ("settings.title", "settings.group.system", "settings.diagnostics.runButton"),
    "report": (),
    "redistributable": (),
    "repairFiles": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.integrity.subHead", "settings.integrity.repairButton"),
    "repairAfter": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.integrity.subHead", "settings.integrity.repairButton"),
    "launcher": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.launcher.subHead", "settings.launcher.rebuildButton"),
    "versions": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.update.versionsButton"),
    "comfySetup": ("settings.title", "settings.group.media", "settings.comfy.setup"),
    "comfyAgain": ("settings.title", "settings.group.media", "settings.comfy.remove", "settings.comfy.setup"),
    "comfyFresh": ("settings.field.comfyWorkdir.label", "settings.title", "settings.group.media", "settings.comfy.setup"),
    "comfyRestart": ("settings.title", "settings.group.media", "settings.comfy.restart"),
    "comfyStop": ("settings.title", "settings.group.media", "settings.comfy.stop"),
    "adapterAttach": ("nav.models", "models.adapter.attach"),
    "adapterDetach": ("nav.models", "models.adapter.detach"),
    "roleLater": ("models.col.role", "nav.models"),
    "otherName": ("nav.models",),
    "interrupted": ("nav.models", "models.interrupted.title"),
    "setupRepairs": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.parts.subHead", "settings.parts.repairButton"),
    "tryChat": (),
    "noRollback": ("settings.runtime.rollbackButton",),
    "runtimePinned": ("settings.runtime.buildLabel", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "updateThenRuntime": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.runtime.subHead"),
    "repairLater": ("settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.integrity.subHead", "settings.integrity.repairButton"),
    "integrityShows": ("settings.integrity.checkButton", "settings.title", "settings.group.system", "settings.sectionHeading.updates", "settings.integrity.subHead"),
    "comfyPackages": ("settings.title", "settings.group.media", "settings.comfy.update"),
}
PLACES |= dict.fromkeys(("runtimeUpdate", "runtimeReinstall", "runtimeRestart", "runtimeBackend", "runtimeChoose"),
                        PLACES["runtimeInstall"])


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_every_place_is_called_what_the_page_calls_it(lang):
    said = {k.removeprefix("remedy.") for k in CATALOGS[lang] if k.startswith("remedy.")}
    assert said == {*PLACES, "setting", "settingTo", "searchServices"}
    for name, keys in PLACES.items():
        for key in keys:
            assert CATALOGS[lang][key] in CATALOGS[lang]["remedy." + name], (name, key)
    for key in PLACES["runtimeInstall"]:
        assert CATALOGS[lang][key] in CATALOGS[lang]["parts.cardBack"], key
        assert CATALOGS[lang][key] in CATALOGS[lang]["parts.driverBack"], key


def test_every_setting_of_a_remedy_has_the_right_and_the_place_it_names():
    fields = {f.key: f for f in settings_schema.CORE_FIELDS}
    places = {group: top for group, (top, _) in GROUP_PLACEMENT.items()} | {MEDIA_GROUP: "media"}
    for remedy in REMEDIES["list"] + REMEDIES["starts"]:
        if "key" in remedy:
            field = fields[remedy["key"]]
            assert remedy["to"].startswith("said.") or remedy["may"] == ("owner" if field.admin_only else "settings"), field.key
            assert remedy["group"] == places[field.group], field.key


#: file: how many places in it draw a server's text without the swap. A number only gets smaller.
#: The one in samplers.js is an element, no text.
RAW_PLACES = {"app/coder.js": 6, "app/samplers.js": 1}

_DRAWS = re.compile(r"^[^\n]*?(?:textContent \+?=|\.title =|createTextNode\(|\bel\(|\.append\(|\bonLine\()(.*?);(?=\s|$)", re.M | re.S)
_SERVER_TEXT = re.compile(r"\b(?!voice\.)\w+\.(?:\w+_)?(?:detail|reason|error|warning|note|message|summary|blocked|line)\b")


def raw_places(script):
    """The statements of *script* that draw a message of the server without pageText()."""
    found = []
    for drawn in _DRAWS.finditer(re.sub(r"^\s*(?://|\*|/\*).*$", "", script, flags=re.M)):
        # Without the gaps of a translated sentence, what goes through the swap and what is only asked for.
        rest = re.sub(r"(?<!\$)\{ [^{}]*\}|(?:page|check|reason|update)Text\((?:[^()]|\([^()]*\))*\)|\w[\w.]* \? |\"[^\"]*\"", "", drawn.group(1))
        if _SERVER_TEXT.search(rest):
            found.append(" ".join(drawn.group(0).split()))
    return found


def test_every_place_that_draws_a_server_text_swaps_it():
    scripts = [*STATIC.glob("app/*.js"), *STATIC.glob("pages/*.js"),
               *(ROOT / "localm" / "plugins" / "builtin").glob("*/static/*.js")]
    found = {f"{p.parent.name}/{p.name}": raw_places(p.read_text(encoding="utf-8")) for p in scripts}
    found = {name: lines for name, lines in found.items() if lines}
    assert {name: len(lines) for name, lines in found.items()} == RAW_PLACES, found


@pytest.mark.parametrize("line, raw", [
    ('box.textContent = data.detail || "";', True), ('row.appendChild(el("p", "", report.note));', True),
    ('mic.title = `${x}: ${d.reason}`;', True),
    ('mic.title = ok\n  ? t("a.b")\n  : data.reason;', True), ('box.textContent = pageText(data.detail) || t("a.b");', False),
    ('box.textContent = t("a.b", { message: e.message });', False), ('box.textContent = t("a.note");', False),
    ("err.append(state.error);", True), ("if (onLine) onLine(ev.line || ev.text);", True),
    ("onLine(window.pageText(ev.line || ev.text));", False)])
def test_a_raw_place_is_recognised(line, raw):
    assert bool(raw_places(line)) == raw


def test_the_network_sentences_are_swapped_whole():
    for sentence in (NET_OFF_REMEDY, NET_OFF_DOWNLOAD_REMEDY, NET_OFF_UPDATE_REMEDY):
        assert swapped(sentence) == ""


def is_one_of(text, entries):
    """Whether *text* as a whole is one of the sentences of *entries*, as _whole() of remedies.js reads them."""
    for entry in entries:
        for says in entry["says"]:
            cut = re.split(r"\{(\w+)\}", says)
            src = "".join(re.escape(part) if i % 2 == 0 else "(.+)" for i, part in enumerate(cut))
            if re.fullmatch(src, text, re.S):
                return True
    return False


#: An entry marked ``known`` is only a place and a reason, so it says nothing about a text being covered.
ANSWERED = [entry for entry in REMEDIES["answers"] if not entry.get("known")]
#: The functions of each file whose texts a rename answers with as its notes, or a removal job prints.
NOTES = {"model_manager/registry.py": ("_migrate_model_references", "record_stored_references", "remove_models", "_delete_files"),
         "plugins/builtin/chat/plug.py": ("rename_notes",), "plugins/builtin/jobs/plug.py": ("rename_notes",)}
#: What the model routes say to a request the page never sends.
RAW_ANSWERS = ("Name at least one model", "Invalid type: ")


def model_answers():
    """(line, text) of every refusal and job line the model routes of the page write."""
    mutation = ast.parse((ROOT / "localm/plugins/gui/routes/models/mutation.py").read_text(encoding="utf-8"))
    server = ast.parse((ROOT / "localm/inference/http_server.py").read_text(encoding="utf-8"))
    rename = [node for node in ast.walk(server)
              if isinstance(node, ast.AsyncFunctionDef) and node.name == "rename_registered_model"]
    assert len(rename) == 1
    for tree in (mutation, *rename):
        for node in ast.walk(tree):
            found = []
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "HTTPException":
                found = node.args[1:2]
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("detail", "refusal"):
                found = [node.value]
            elif isinstance(node, ast.Dict):
                found = [v for k, v in zip(node.keys, node.values, strict=True)
                         if isinstance(k, ast.Constant) and k.value == "text"]
            for value in found:
                for part in value.values if isinstance(value, ast.BoolOp) else [value]:
                    said = text_of(part, "x")
                    if said:
                        yield node.lineno, said


def test_every_answer_of_the_model_routes_has_the_words_of_the_page():
    said = list(model_answers())
    assert len(said) > 20
    raw = [f"{line}: {text}" for line, text in said
           if not text.startswith(RAW_ANSWERS) and not is_one_of(text, ANSWERED)]
    assert not raw, f"write these in static/app/remedies.js under answers: {raw}"


def test_every_reason_inside_a_model_answer_has_the_words_of_the_page():
    head = b"GGUF" + struct.pack("<I", 1) + bytes(16)
    reasons = [gguf_header_refusal(head), gguf_header_refusal(b"GGUF" + struct.pack("<I", 9) + bytes(16)),
               gguf_header_refusal(b"GGUF" + struct.pack(">I", 3) + bytes(16)), GGUF_IMATRIX_REFUSAL]
    for name, functions in (("model_manager/registry.py", ("engine_holding_model_file",)),
                            ("model_manager/gguf.py", ("gguf_adapter_incompatibility",)),
                            ("pathsafe.py", ("reject_unsafe_path_string",))):
        tree = ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))
        for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in functions):
            for node in ast.walk(function):
                found = []
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "ModelFileHold":
                    found = node.args[1:2]
                elif isinstance(node, ast.Call) and ast.unparse(node.func) == "ValueError":
                    found = node.args[:1]
                elif isinstance(node, ast.Return) and name.endswith("gguf.py") and node.value is not None:
                    found = [node.value]
                reasons += [text_of(part, "x") for part in found if text_of(part, "x")]
    assert len(reasons) > 14
    raw = [text for text in reasons
           if text != "path must be absolute" and not is_one_of(text, REMEDIES["answerParts"])]
    assert not raw, f"write these in static/app/remedies.js under answerParts: {raw}"


def test_every_refusal_of_attach_and_relocate_has_the_words_of_the_page():
    tree = ast.parse((ROOT / "localm/model_manager/registry.py").read_text(encoding="utf-8"))
    said = []
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                     and n.name in ("attach_adapter", "relocate_target")):
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "AdapterError":
                said.append(text_of(node.args[0], "x"))
            elif function.name == "relocate_target" and isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                said.append(text_of(node.value.elts[1], "x"))
    # A text of gaps only is a place and a reason; the reasons are the test above.
    said = [text for text in said if text and re.search(r"[a-z]{3}", text)]
    assert len(said) > 8
    raw = [text for text in said
           if text != "an adapter cannot be attached to itself" and not is_one_of(text, ANSWERED)]
    assert not raw, f"write these in static/app/remedies.js under answers: {raw}"


@pytest.mark.parametrize("name, function, before", [
    ("model_manager/gguf_repack.py", "unconvertible_message", ""),
    ("model_manager/registry.py", "_unfinished_gguf_reason", "x "),
])
def test_a_refusal_written_elsewhere_has_the_words_of_the_page(name, function, before):
    tree = ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))
    said = [text_of(node.value, "x") for found in ast.walk(tree)
            if isinstance(found, ast.FunctionDef) and found.name == function
            for node in ast.walk(found) if isinstance(node, ast.Return) and node.value is not None]
    said = [before + text for text in said if text]
    assert said
    assert not [text for text in said if not is_one_of(text, ANSWERED)]


def test_every_reason_of_a_failed_conversion_has_the_words_of_the_page():
    said = []
    for name in ("gguf_repack.py", "convert.py"):
        for node in ast.walk(ast.parse((ROOT / "localm/model_manager" / name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("ConversionImpossible"):
                said.append(text_of(node.args[0], "x"))
    # A gap between the two sentences holds what was not put back.
    said = [text.replace(").x ", "). Not restored: x. ") for text in said if text and re.search(r"[a-z]{3}", text)]
    assert len(said) > 11
    # The same sentence when every file was put back.
    said += [text.replace("Not restored: x.", "No file of the model was changed.") for text in said if "Not restored" in text]
    raw = [text for text in said if not is_one_of(text, REMEDIES["answerParts"])]
    assert not raw, f"write these in static/app/remedies.js under answerParts: {raw}"


def test_every_note_and_removal_line_has_the_words_of_the_page():
    said = []
    for name, functions in NOTES.items():
        tree = ast.parse((ROOT / "localm" / name).read_text(encoding="utf-8"))
        for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in functions):
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and ast.unparse(node.func) in ("notes.append", "OSError"):
                    said.append(text_of(node.args[0], "x"))
                elif (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "refused"
                        or isinstance(node, ast.keyword) and node.arg == "error"):
                    said.append(text_of(node.value, "x"))
                elif isinstance(node, ast.Return) and isinstance(node.value, ast.IfExp):
                    said += [text_of(item, "x") for item in getattr(node.value.body, "elts", [])]
    said = [text for text in said if text and re.search(r"[a-z]{3}", text)]
    assert len(said) > 12
    # A gap there holds the name of a part of LocaLM. A file that kept its new name is said as the
    # end of the sentence about the file in use.
    named = [text.replace("of x: x", "of settings: x").replace("update x: x", "update saved chats: x") for text in said]
    raw = [text for text in named if not text.startswith("A file could not get its name back")
           and not is_one_of(text, ANSWERED)]
    assert not raw, f"write these in static/app/remedies.js under answers: {raw}"


def test_the_line_a_conversion_starts_with_has_the_words_of_the_page():
    tree = ast.parse((ROOT / "localm/model_manager/gguf_repack.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    starts = [text_of(node.args[0], "x") for node in calls if ast.unparse(node.func) == "announce"]
    hows = [arg.value for node in calls if ast.unparse(node.func) == "_write_converted"
            for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    assert len(starts) == 1 and len(hows) == 2, (starts, hows)
    said = [starts[0].removesuffix("x") + how for how in hows]
    assert not [text for text in said if not is_one_of(text, ANSWERED)]


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_a_reason_inside_an_answer_ends_in_one_full_stop(lang):
    # The reasons for which a removal is held stand in the middle of their sentence.
    inside = [entry["to"] for entry in REMEDIES["answerParts"] if entry["to"].startswith("why.hold")]
    wrong = [entry["to"] for entry in REMEDIES["answerParts"]
             if entry["to"] not in inside and not re.search(r"[^.]\.$", CATALOGS[lang][entry["to"]])]
    wrong += [key for key in inside if CATALOGS[lang][key].endswith(".")]
    assert not wrong
