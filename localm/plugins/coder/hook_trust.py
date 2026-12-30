# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which project tool hooks and MCP servers the user has trusted.

A project's ``.localcoder/config.toml`` can declare commands that run around
every tool call (hooks.py) and MCP servers the coder starts (mcp.py). Those
hooks run and those servers start only once the user has trusted them. Trust is
recorded per config file as a digest of the hooks and servers it declares
(commands_digest): editing, adding or removing a hook or a server changes the
digest, and the changed config needs trusting again. The programs in
``[toolchains]``, the project's links to another computer and a LOCALCODER.md that is a link
out of the project are asked about one by one beside that digest (own_items), and only they are
held back until the yes.

The store is ``<data dir>/coder-hook-trust.json``, a JSON object mapping a
config file's normalised absolute path to ``{"sha256": <digest>,
"trusted_at": <unix time>, "guard": <guard_digest>, "own": {<item>: <digest>}}``; a record
without ``guard`` or ``own`` was written before they existed. It is written when the user
asks for trust to be remembered, and to add ``guard`` to a record without one.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from localm.debuglog import logger

from .data_guard import near_path
from .project_config import KEYS

_FILENAME = "coder-hook-trust.json"

# Held, outside the store's cross-process lock, across every read-modify-write
# of the store. LOCK ORDER: _LOCK (outer) -> the store's .lock file.
_LOCK = threading.Lock()

# Unreadable-store messages already logged at WARNING since the store was last
# read successfully.
_WARNED: set[str] = set()
_WARNED_LOCK = threading.Lock()


def _store() -> Path:
    from localm.config import home_dir
    return home_dir() / _FILENAME


def config_key(config_path: Path) -> str:
    """The store key for *config_path*: its absolute path, case-folded where the
    filesystem is case-insensitive. A link at the end, ``.localcoder/config.toml``, stays."""
    path = Path(config_path)
    end = path.parts[-2:] if path.parts[-2:] == (".localcoder", "config.toml") else ()
    return os.path.normcase((path.parents[1] if end else path).resolve().joinpath(*end))


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str).encode("utf-8", "surrogatepass")


def hooks_digest(hooks_table: Any) -> str:
    """SHA-256 of the ``[hooks]`` table exactly as parsed, keys sorted, so any
    change to a command, matcher, timeout or the list of hooks changes it."""
    return hashlib.sha256(_canonical(hooks_table)).hexdigest()


_COMMANDS_PREFIX = b"localm-coder-commands-v1\0"


def commands_digest(raw: dict) -> str:
    """The digest trust is recorded against for a parsed project config *raw*:
    everything in it that runs commands, its ``[hooks]`` and ``[mcp]`` tables.

    Without an ``mcp`` key it is ``hooks_digest`` of the ``[hooks]`` table. With
    one it is the SHA-256 of a fixed prefix and both tables as parsed, so any
    change to an MCP server's command, args, env or flags changes it, and it
    never equals a hooks-only digest."""
    if "mcp" not in raw:
        return hooks_digest(raw.get("hooks"))
    tables = {"mcp": raw["mcp"]}
    if "hooks" in raw:
        tables["hooks"] = raw["hooks"]
    return hashlib.sha256(_COMMANDS_PREFIX + _canonical(tables)).hexdigest()


_PROJECT_PREFIX = b"localm-coder-project-v1\0"

# Config keys that take effect only once the project is trusted.
GATED_KEYS: tuple[str, ...] = tuple(k for k, kind in KEYS.items() if kind == "asks")

# Files under a project's .localcoder folder that take effect only once the
# project is trusted, relative to that folder.
CONTENT_FILES: tuple[str, ...] = ("system.md", "memory.md")
SKILLS_DIR = "skills"

_MAX_SKILL_ENTRIES = 10_000


def _is_link(path: Path) -> bool:
    """Whether *path* is a symlink or an NTFS junction (not followed)."""
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _file_fingerprint(path: Path) -> str:
    """``sha256:<hex>`` of *path*'s bytes, ``link:<target>`` for a link (not
    followed), ``unreadable:<error>`` when it cannot be read."""
    if _is_link(path):
        try:
            return "link:" + os.readlink(path)
        except OSError as e:
            return f"link-unreadable:{type(e).__name__}"
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    except OSError as e:
        return f"unreadable:{type(e).__name__}"
    return "sha256:" + h.hexdigest()


def project_folder(cwd: Path) -> Path:
    """The ``.localcoder`` folder whose instruction, memory and skill files a
    session in *cwd* reads."""
    return near_path(cwd).resolve() / ".localcoder"


def project_content(cwd: Path) -> list[tuple[str, str]]:
    """The trust-gated files in *cwd*'s own ``.localcoder`` folder
    (folder_content)."""
    return folder_content(project_folder(cwd))


def folder_content(folder: Path) -> list[tuple[str, str]]:
    """The trust-gated files of the ``.localcoder`` folder *folder* that exist,
    as sorted ``(path relative to the folder, fingerprint)`` pairs.

    Covers ``system.md``, ``memory.md`` and every entry under ``skills/``. A
    link is recorded with its target and not followed; a folder that cannot be
    listed is recorded as unreadable. At most ``_MAX_SKILL_ENTRIES`` skill
    entries are listed, and one more entry records that the list was cut."""
    from .data_guard import near_path
    folder = near_path(folder)
    out: list[tuple[str, str]] = []
    if not folder.is_dir():
        return out
    for name in CONTENT_FILES:
        p = folder / name
        if _is_link(p) or p.exists():
            out.append((name, _file_fingerprint(p)))
    skills = folder / SKILLS_DIR
    if _is_link(skills):
        out.append((SKILLS_DIR, _file_fingerprint(skills)))
    elif skills.is_dir():
        count = 0
        stack = [skills]
        while stack:
            current = stack.pop()
            try:
                entries = sorted(os.scandir(current), key=lambda e: e.name)
            except OSError as e:
                rel = Path(current).relative_to(folder).as_posix()
                out.append((rel + "/", f"unreadable:{type(e).__name__}"))
                continue
            for entry in entries:
                count += 1
                if count > _MAX_SKILL_ENTRIES:
                    out.append((SKILLS_DIR + "/", "truncated"))
                    stack.clear()
                    break
                p = Path(entry.path)
                rel = p.relative_to(folder).as_posix()
                if _is_link(p):
                    out.append((rel, _file_fingerprint(p)))
                elif entry.is_dir(follow_symlinks=False):
                    out.append((rel + "/", "dir"))
                    stack.append(p)
                else:
                    out.append((rel, _file_fingerprint(p)))
    return sorted(out)


def project_digest(raw: dict, content: list[tuple[str, str]]) -> str:
    """The digest trust is recorded against for a project whose parsed config
    is *raw* and whose trust-gated files are *content* (folder_content).

    Equals ``commands_digest(raw)`` when the config sets none of
    ``GATED_KEYS`` and there are no gated files. Otherwise it is the SHA-256 of
    a fixed prefix, the ``[hooks]`` and ``[mcp]`` tables, every ``GATED_KEYS``
    value and every gated file's fingerprint, so a change to any of them
    changes it. Other keys (``max_turns``, ``temperature``, ...) are not part
    of it."""
    gated = {k: raw[k] for k in GATED_KEYS if k in raw}
    if not content and not gated:
        return commands_digest(raw)
    payload = {"hooks": raw.get("hooks"), "mcp": raw.get("mcp"), "keys": gated,
               "files": [list(item) for item in content]}
    return hashlib.sha256(_PROJECT_PREFIX + _canonical(payload)).hexdigest()


def trust_subject(cwd: Path):
    """``(config path or None, parsed config, trust path, gated files)`` for a
    session in *cwd*.

    The trust is recorded under, and the gated files are read from, *cwd*'s
    own ``.localcoder`` folder when the project config lives there or that
    folder holds gated files; otherwise under the project config found by
    walking up from *cwd* and its folder, so every folder below one project
    shares its trust. With neither, the trust path is
    ``<cwd>/.localcoder/config.toml``. Raises ProjectConfigUnreadable when the
    project config exists but cannot be read."""
    from .project_config import find_project_config, read_project_config_file
    config = find_project_config(near_path(cwd))
    raw = read_project_config_file(config) if config is not None else {}
    local = project_folder(cwd)
    local_content = folder_content(local)
    if config is not None:
        config_folder = Path(config).resolve().parent
        if config_folder == local or not local_content:
            content = local_content if config_folder == local else folder_content(config_folder)
            return config, raw, Path(config), content + _memory_file_content(config, raw)
    extra = _memory_file_content(config, raw) if config is not None else []
    return config, raw, local / "config.toml", local_content + extra


def _memory_file_content(config: Path, raw: dict) -> list[tuple[str, str]]:
    """The ``memory_file`` the project config names, as one ``(name,
    fingerprint)`` pair, so a change to the file's bytes changes the digest.
    Empty when the key is absent or its value is refused (memory.py)."""
    if "memory_file" not in raw:
        return []
    from .memory import configured_memory_path
    path, _ = configured_memory_path(Path(config).resolve().parent.parent)
    if path is None:
        return []
    return [("memory_file:" + str(raw["memory_file"]), _file_fingerprint(path))]


def guard_digest(raw: dict) -> str | None:
    """The digest of the settings of *raw* that protect the user in a trusted project:
    ``always_confirm`` beside ``auto_approve``, ``model_refs`` beside ``model``, or None."""
    held = {}
    if raw.get("auto_approve"):
        held["always_confirm"] = raw.get("always_confirm")
    if raw.get("model") is not None:
        held["model_refs"] = raw.get("model_refs")
    return hashlib.sha256(_canonical(held)).hexdigest() if held else None


class OwnItem(NamedTuple):
    """Something asked about by itself: the digest trust in it is recorded against, the lines
    that show it to the user, and the path the answer is recorded under when that is not the
    project's trust path. An item with such a path does not wait for the rest of the project
    to be trusted."""
    digest: str
    lines: list[str]
    record: Path | None = None


TOOLCHAINS = "toolchains"
NOTES = "LOCALCODER.md"
LINKS = "links"


def _links_record(cwd: Path) -> Path:
    """The path the answer about the links of *cwd* to another computer is recorded under."""
    return project_folder(cwd) / "config.toml"


def _links_item(cwd: Path, links: list[tuple[str, str]]) -> OwnItem:
    """The item for the *links* (data_guard.far_links) of *cwd* to another computer."""
    from .data_guard import share_of
    first, more = links[0][0], len(links) - 1
    what = f"{first} and {more} more file{'s'[:more != 1]} are links" if more else f"{first} is a link"
    shares = ", ".join(dict.fromkeys(share_of(target) for _, target in links))
    return OwnItem(hashlib.sha256(_canonical(links)).hexdigest(), [
        f"{what} to another computer: {shares}. LocaLM reads {'them' if more else 'it'} only after your yes."
    ], _links_record(cwd))


def allow_links(cwd: Path) -> None:
    """Let the readers of project files follow the links of the project at *cwd* to another
    computer when the user said yes to those there are now, else not."""
    from .data_guard import allow_shares, far_links, share_of
    name, record = f"{LINKS}:{config_key(cwd)}", _links_record(cwd)
    with _SESSION_LOCK:
        answered = f"{config_key(record)}|{name}" in _SESSION
    kept = (_record(record) or {}).get("own")
    links = far_links(str(cwd)) if answered or isinstance(kept, dict) and name in kept else []
    yes = bool(links) and own_decision(record, name, _links_item(cwd, links)) is True
    allow_shares(str(cwd), [share_of(target) for _, target in links] if yes else [])


class LinksQuestion(NamedTuple):
    """The question before files are read from another computer: *first* is the first linked file
    or, with *include*, the C or C++ file whose include names the *shares*; *more* counts the
    other linked files."""
    first: str
    more: int
    shares: list[str]
    include: bool = False


def links_question(cwd: Path) -> LinksQuestion | None:
    """The question about the links of *cwd* to another computer, None when there are none or
    they have an answer."""
    from .data_guard import far_links, share_of
    from .hooks import display_safe
    links = far_links(str(cwd))
    if not links or own_decision(_links_record(cwd), f"{LINKS}:{config_key(cwd)}",
                                 _links_item(cwd, links)) is not None:
        return None
    return LinksQuestion(display_safe(links[0][0]), len(links) - 1,
                         list(dict.fromkeys(share_of(target) for _, target in links)))


def link_shares(cwd: Path) -> set[str]:
    """The shares, in lower case, that links of the project at *cwd* lead to."""
    from .data_guard import far_links, share_of
    return {share_of(target).lower() for _, target in far_links(str(cwd))}


# The session answers that a session which can close gave: _SESSION key -> (that session, the folder).
_GIVEN: dict[str, tuple[str, Path]] = {}


def answer_links(cwd: Path, read: bool, keep: bool, giver: str = "") -> str:
    """Record the answer to links_question for *cwd*, kept with *keep*, else for this process,
    or with *giver*, a session's id, until drop_answers of it; and apply it. Returns what to tell
    the user when it could not be kept, else ""."""
    from .data_guard import far_links
    links = far_links(str(cwd))
    if not links:
        return ""
    said = _answer(_links_record(cwd), f"{LINKS}:{config_key(cwd)}",
                   _links_item(cwd, links).digest, read, keep, cwd, giver)
    allow_links(cwd)
    return said


def _include_name(cwd: Path, share: str) -> str:
    return f"include:{config_key(cwd)}:{share.lower()}"


def include_decision(cwd: Path, share: str) -> bool | None:
    """The answer about reading from *share*, which only an include of the project at *cwd* names:
    True, False, or None when there is none."""
    return own_decision(_links_record(cwd), _include_name(cwd, share), OwnItem(share.lower(), []))


def answer_include(cwd: Path, shares: list[str], read: bool, keep: bool, giver: str = "") -> str:
    """Record the answer about *shares* for the includes of the project at *cwd*, as answer_links does."""
    said = [_answer(_links_record(cwd), _include_name(cwd, share), share.lower(), read, keep, cwd, giver)
            for share in shares]
    return next(filter(None, said), "")


def include_answers(cwd: Path) -> dict[str, bool]:
    """The kept answers about the shares that includes of the project at *cwd* name: each share,
    in lower case, and whether it is read."""
    record, prefix = _record(_links_record(cwd)) or {}, _include_name(cwd, "")
    return {name[len(prefix):]: yes for table, yes in (("own", True), ("refused", False))
            for name in _table(record.get(table)) if name.startswith(prefix)}


def drop_answers(giver: str) -> None:
    """Drop the session answers about links and includes that the session *giver* gave."""
    with _SESSION_LOCK:
        gone = {key: cwd for key, (by, cwd) in _GIVEN.items() if by == giver}
        for key in gone:
            del _GIVEN[key]
            _SESSION.pop(key, None)
    for cwd in set(gone.values()):
        allow_links(cwd)


def forget_links(cwd: Path) -> bool:
    """Forget the answers about links and includes of the project at *cwd* that lead to another
    computer. Returns True when a kept record was removed. Raises like forget_trust."""
    return forget_trust(_links_record(cwd))


def _table(value) -> dict:
    return value if isinstance(value, dict) else {}


def _answer(record: Path, name: str, digest: str, yes: bool, keep: bool, cwd: Path, giver: str) -> str:
    """Record the answer *yes* about the item *name* with *digest* under *record*, for this process
    and, with *keep*, in the store: a yes under ``own``, a no under ``refused``. An answer not
    kept that the session *giver* of the folder *cwd* gave is remembered for drop_answers.
    Returns what to tell the user when it could not be kept, else ""."""
    set_session_decision(record, digest, yes, name=name)
    with _SESSION_LOCK:
        if giver and not keep:
            _GIVEN[f"{config_key(record)}|{name}"] = (giver, cwd)
        else:
            _GIVEN.pop(f"{config_key(record)}|{name}", None)
    if not keep:
        return ""
    try:
        with _locked():
            entries = _load_strict()
            entry = dict(_table(entries.get(config_key(record))))
            said, unsaid = ("own", "refused") if yes else ("refused", "own")
            entry[said] = {**_table(entry.get(said)), name: digest}
            if name in _table(entry.get(unsaid)):
                entry[unsaid] = {k: v for k, v in entry[unsaid].items() if k != name}
            entries[config_key(record)] = entry
            _write(entries)
    except (OSError, TrustStoreUnreadable) as e:
        logger.warning("coder project trust: an answer about %s could not be kept (%s)", record, e)
        return f"Your answer holds for this session only: it could not be saved ({e})."
    return ""


def left_out(cwd: Path) -> list[str]:
    """The links of the project at *cwd* to another computer that are not followed, each as
    display_safe shows it."""
    from .data_guard import allowed_shares, far_links, share_of
    from .hooks import display_safe
    allow_links(cwd)
    return [display_safe(name) for name, target in far_links(str(cwd))
            if share_of(target).lower() not in allowed_shares(os.path.join(str(cwd), name))]


def left_out_line(cwd: Path, names: list[str] | None = None) -> str:
    """The line naming the *names* of left_out(cwd), "" when there are none."""
    names = left_out(cwd) if names is None else names
    if not names:
        return ""
    why = "they are links" if len(names) > 1 else "it is a link"
    return f"Left out, because {why} to another computer: {', '.join(names)}."


def _toolchains_item(table: Any, base: Path) -> OwnItem:
    """The programs the ``[toolchains]`` *table* starts, relative paths from *base*, or the
    table as it stands when it cannot be read."""
    from .toolchains import program_path, settings_from_config
    try:
        programs = [("/".join(filter(None, (folder, name))), program_path(base, path))
                    for folder, name, path in settings_from_config({TOOLCHAINS: table})[1]]
    except (ValueError, OSError):
        programs = []
    lines = [f'toolchains: {name} = "{path}": this program is started to read its version and '
             "to check your code" for name, path in programs]
    return OwnItem(hashlib.sha256(_canonical(programs or table)).hexdigest(), lines or [
        f"toolchains = {json.dumps(table, default=str)}"])


def notes_link_target(cwd: Path) -> str | None:
    """Where ``LOCALCODER.md`` in *cwd* leads when it is a link out of *cwd*, else None, and
    None for one to another ``LOCALCODER.md`` of the same repository. Only the links are
    read, the file they lead to is not touched."""
    from localm.instances import resolve_root_dir

    from .data_guard import _first_link_target, _is_network_path, _local_realpath, _posix_resolve
    folder = os.path.realpath(cwd)
    path = here = os.path.join(folder, NOTES)
    if not _is_link(Path(path)):
        return None
    try:
        real = (_posix_resolve if os.name == "posix" else _local_realpath)(path)
        if real is not None:
            root = resolve_root_dir(folder) if os.path.basename(real) == NOTES else folder
            inside = Path(os.path.normcase(real)).is_relative_to(os.path.normcase(root))
            return None if inside else real
        for _ in range(64):
            here = (None if _is_network_path(here) else _first_link_target(here)) or here
    except (OSError, ValueError) as e:
        logger.debug("coder project trust: the link %s could not be followed: %s", here, e)
    return here


def own_items(cwd: Path, config: Path | None, raw: dict) -> dict[str, OwnItem]:
    """What of the project at *cwd* is asked about by itself, by item name."""
    from .data_guard import far_links
    items = {TOOLCHAINS: _toolchains_item(raw[TOOLCHAINS], Path(config).resolve().parent.parent)
             } if raw.get(TOOLCHAINS) and config is not None else {}
    links = far_links(str(cwd))
    if links:
        items[f"{LINKS}:{config_key(cwd)}"] = _links_item(cwd, links)
    target = notes_link_target(cwd)
    if target is not None and NOTES not in dict(links):
        items[f"{NOTES}:{config_key(cwd)}"] = OwnItem(
            hashlib.sha256(target.encode("utf-8", "surrogatepass")).hexdigest(),
            [f'LOCALCODER.md is a link to "{target}", outside this folder: project notes the agent '
             "reads"])
    return items


def own_decision(path: Path, name: str, item: OwnItem) -> bool | None:
    """Whether the user said yes to *item* of the project recorded under *path*: this
    process's answer, else a kept yes or no, else None."""
    said = session_decision(path, item.digest, name=name)
    if said is not None:
        return said
    record = _record(path) or {}
    if _table(record.get("own")).get(name) == item.digest:
        return True
    return False if _table(record.get("refused")).get(name) == item.digest else None


def own_allowed(cwd: Path, name: str) -> bool:
    """hooks.ToolHooks.allowed for the project at *cwd* as it is now. Raises
    ProjectConfigUnreadable."""
    from .hooks import ToolHooks
    hooks = ToolHooks.load(near_path(cwd))
    return hooks is not None and hooks.allowed(name)


def notes_link_waits(cwd: Path) -> bool:
    """Whether ``LOCALCODER.md`` in *cwd* is a link out of it that may not be used. For one to
    another computer the answer about the project's links counts (allow_links)."""
    from .data_guard import allowed_shares, follow_links
    from .project_config import ProjectConfigUnreadable
    path = os.path.join(str(cwd), NOTES)
    try:
        if follow_links(path, str(cwd))[1] is not None:
            allow_links(cwd)
            return follow_links(path, str(cwd), allowed_shares(path))[0] is None
        return notes_link_target(cwd) is not None and not own_allowed(
            cwd, f"{NOTES}:{config_key(cwd)}")
    except (OSError, ProjectConfigUnreadable):
        return True


def trust_path(cwd: Path, config_path: Path | None = None) -> Path:
    """The path trust for a session in *cwd* is recorded under
    (trust_subject). *config_path* is ignored."""
    return trust_subject(cwd)[2]


def gated_items(raw: dict, content: list[tuple[str, str]]) -> list[str]:
    """One line per setting or file that takes effect only once the project is
    trusted, for display to the user. Values are shown through ``json.dumps``
    with ASCII escapes."""
    lines: list[str] = []
    if raw.get("auto_approve"):
        lines.append("auto_approve = true: tool calls that change files or run "
                     "commands are not confirmed")
    if raw.get("verify"):
        lines.append(f"verify = {json.dumps(str(raw['verify']), ensure_ascii=True)}: "
                     "run as a shell command after every turn that changed files")
    if raw.get("model") is not None:
        lines.append(f"model = {json.dumps(str(raw['model']), ensure_ascii=True)}")
    if raw.get("memory_file"):
        lines.append(f"memory_file = {json.dumps(str(raw['memory_file']), ensure_ascii=True)}: "
                     "project memory the agent reads")
    if raw.get("mode") is not None and _mode_widens(raw.get("mode")):
        lines.append(f"mode = {json.dumps(str(raw['mode']), ensure_ascii=True)}: "
                     "records more of the session than your own coder mode")
    names = {rel for rel, _ in content}
    if "system.md" in names:
        lines.append(".localcoder/system.md: instructions the agent follows")
    if "memory.md" in names:
        lines.append(".localcoder/memory.md: project memory the agent reads")
    skills = sorted({rel.split("/")[1] for rel, _ in content
                     if rel.startswith(SKILLS_DIR + "/") and rel.count("/") >= 1
                     and rel.split("/")[1]})
    if skills or SKILLS_DIR in names:
        lines.append(".localcoder/skills: agent skills "
                     + (json.dumps(skills, ensure_ascii=True) if skills else "(a link)"))
    return lines


def has_gated(raw: dict, content: list[tuple[str, str]]) -> bool:
    """Whether trusting the project would change anything beyond its hooks and
    MCP servers."""
    if content:
        return True
    if any(raw.get(k) not in (None, False, "") for k in GATED_KEYS if k != "mode"):
        return True
    return raw.get("mode") is not None and _mode_widens(raw.get("mode"))


def _mode_widens(value) -> bool:
    """Whether a project ``mode`` of *value* would record more than the coder
    mode resolved without the project. An invalid value does not: callers
    refuse it on their own."""
    from .project_config import mode_widens
    return mode_widens(value)


# Trust decisions made for this process only ("this session" at the prompt, or
# a refusal), keyed like the store, with "|<item>" behind it for an own item:
# config_key -> (digest, guard, trusted).
_SESSION: dict[str, tuple[str, str | None, bool]] = {}
_SESSION_LOCK = threading.Lock()


def set_session_decision(path: Path, digest: str, trusted: bool,
                         guard: str | None = None, name: str = "") -> None:
    """Record, for this process only, that the project with *digest* and *guard* at *path*,
    or its own item *name*, was trusted or refused."""
    with _SESSION_LOCK:
        _SESSION[config_key(path) + (name and "|" + name)] = (digest, guard, bool(trusted))


def clear_session_decision(path: Path, links: bool = True) -> None:
    """Drop this process's decisions for *path*, those about its own items included; without
    *links* those about links and includes that lead to another computer stay."""
    key = config_key(path)
    kept = () if links else (f"{key}|{LINKS}:", f"{key}|include:")
    with _SESSION_LOCK:
        for entry in [k for k in _SESSION
                      if (k == key or k.startswith(key + "|")) and not k.startswith(kept)]:
            del _SESSION[entry]


def session_decision(path: Path, digest: str, guard: str | None = None,
                     name: str = "") -> bool | None:
    """This process's decision for the project with *digest* and *guard* at *path*, or for
    its own item *name*: True, False, or None when there is none."""
    with _SESSION_LOCK:
        entry = _SESSION.get(config_key(path) + (name and "|" + name))
    if entry is None or entry[0] != digest or None not in (guard, entry[1]) and guard != entry[1]:
        return None
    return entry[2]


def project_trusted(cwd: Path) -> bool:
    """Whether the trust-gated settings and files of the project at *cwd* may
    take effect: True when it has none, else this process's decision for its
    current digest, else the trust store. Raises ProjectConfigUnreadable when
    the project config exists but cannot be read."""
    _, raw, path, content = trust_subject(near_path(cwd))
    if not has_gated(raw, content):
        return True
    digest = project_digest(raw, content)
    decided = session_decision(path, digest, guard_digest(raw))
    if decided is not None:
        return decided
    return is_trusted(path, digest, guard_digest(raw))


def _current(cwd: Path):
    """``(trust path, digest, guard_digest)`` of the project at *cwd*, or None when it
    has nothing trust-gated or its config cannot be read."""
    from .project_config import ProjectConfigUnreadable
    try:
        _, raw, path, content = trust_subject(near_path(cwd))
    except ProjectConfigUnreadable:
        return None
    if not has_gated(raw, content) and not set(raw) & {"hooks", "mcp"}:
        return None
    return path, project_digest(raw, content), guard_digest(raw)


# Digests keep_trust moved trust from: (config_key, old digest) -> new digest.
_RENEWED: dict[tuple[str, str], str] = {}


def renewed_digest(path: Path, digest: str) -> str:
    """*digest*, or the digest keep_trust moved the trust for *path* to from
    it in this process."""
    with _SESSION_LOCK:
        return _RENEWED.get((config_key(path), digest), digest)


@contextmanager
def keep_trust(cwd: Path):
    """Keep the project at *cwd* trusted across an edit the user makes through
    localm (``/remember``, ``/forget``): when it was trusted before the edit,
    the digest after it is trusted the same way, for this process only or in
    the store, and a ToolHooks still holding the old digest takes the new one
    at its next refresh_trust (renewed_digest). A store that cannot be written is logged at WARNING and the
    project stays trusted for this process."""
    before = _current(cwd)
    how = None
    old_digest = ""
    if before is not None:
        path, digest, guard = before
        old_digest = digest
        decided = session_decision(path, digest, guard)
        if decided is not False and is_trusted(path, digest, guard):
            how = "store"
        elif decided:
            how = "session"
    yield
    if how is None:
        return
    after = _current(cwd)
    if after is None or after == before:
        return
    path, digest, guard = after
    set_session_decision(path, digest, True, guard)
    key = config_key(path)
    with _SESSION_LOCK:
        for entry, new in list(_RENEWED.items()):
            if entry[0] == key and new == old_digest:
                _RENEWED[entry] = digest
        _RENEWED[(key, old_digest)] = digest
    if how == "store":
        try:
            remember_trust(path, digest, guard)
        except (OSError, TrustStoreUnreadable) as e:
            logger.warning("coder project trust: the edit to %s could not be "
                           "recorded as trusted (%s); it is trusted for this "
                           "session only", path, e)


class TrustStoreUnreadable(Exception):
    """The trust store exists but could not be read or is not a JSON object."""


def _load_strict() -> dict:
    """The store's contents. Returns {} when there is no store; raises
    TrustStoreUnreadable when one exists but is unreadable or malformed."""
    try:
        raw = json.loads(_store().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as e:
        raise TrustStoreUnreadable(f"{_store()}: {e}") from e
    if not isinstance(raw, dict):
        raise TrustStoreUnreadable(f"{_store()}: not a JSON object")
    return raw


def is_trusted(config_path: Path, digest: str, guard: str | None = None) -> bool:
    """Whether the store trusts *digest* and, where its record has one, *guard* (_record)."""
    entry = _record(config_path)
    return (entry is not None and entry.get("sha256") == digest
            and (guard is None or entry.get("guard", guard) == guard))


def _record(config_path: Path) -> dict | None:
    """The store's record for *config_path*, or None.

    An unreadable store trusts nothing and None is returned. The failure is
    logged at WARNING the first time it is seen, and at DEBUG while it
    repeats, until the store is read successfully again. Never raises."""
    try:
        entries = _load_strict()
    except TrustStoreUnreadable as e:
        msg = str(e)
        with _WARNED_LOCK:
            first = msg not in _WARNED
            _WARNED.add(msg)
        log = logger.warning if first else logger.debug
        log("coder hook trust: %s; no project hooks are trusted until it is "
            "fixed or removed", msg)
        return None
    with _WARNED_LOCK:
        _WARNED.clear()
    entry = entries.get(config_key(config_path))
    return entry if isinstance(entry, dict) else None


@contextmanager
def _locked():
    from localm.config import _cross_process_lock
    store = _store()
    store.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, _cross_process_lock(store):
        yield


def _write(entries: dict) -> None:
    """Replace the store with *entries* through a temporary file in the same
    folder. Raises OSError when it could not be written; the old file is then
    unchanged."""
    from localm.config import _replace_atomic
    store = _store()
    fd, tmp = tempfile.mkstemp(prefix=store.name + ".", suffix=".tmp",
                               dir=str(store.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(entries, indent=2, sort_keys=True))
        _replace_atomic(Path(tmp), store)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def add_guard(config_path: Path, digest: str, guard: str) -> None:
    """Add *guard* to the record of *config_path* for *digest* when it has none. Never raises."""
    if "guard" in (_record(config_path) or {}):
        return
    try:
        with _locked():
            entries = _load_strict()
            entry = entries.get(config_key(config_path))
            if isinstance(entry, dict) and entry.get("sha256") == digest:
                entry.setdefault("guard", guard)
                _write(entries)
    except (OSError, TrustStoreUnreadable) as e:
        logger.warning("coder project trust: the record of %s could not be brought up to "
                       "date (%s)", config_path, e)


def remember_trust(config_path: Path, digest: str, guard: str | None = None,
                   own: dict[str, OwnItem] | None = None) -> None:
    """Record that the hooks with *digest* in *config_path* are trusted, with its
    guard_digest *guard* and the yes to the items *own*. A kept yes to other items stays.

    Raises OSError when the store cannot be written, and TrustStoreUnreadable
    when an existing store cannot be read (it is left untouched rather than
    overwritten)."""
    with _locked():
        entries = _load_strict()
        old = entries.get(config_key(config_path))
        entry = {"sha256": digest, "trusted_at": int(time.time())}
        if guard is not None:
            entry["guard"] = guard
        kept = old.get("own") if isinstance(old, dict) else None
        kept = {**(kept if isinstance(kept, dict) else {}),
                **{name: item.digest for name, item in (own or {}).items()}}
        if kept:
            entry["own"] = kept
        refused = {name: said for name, said in _table(_table(old).get("refused")).items()
                   if name not in (own or {})}
        if refused:
            entry["refused"] = refused
        entries[config_key(config_path)] = entry
        for name, item in (own or {}).items():
            if item.record is not None and config_key(item.record) != config_key(config_path):
                other = dict(_table(entries.get(config_key(item.record))))
                other["own"] = {**_table(other.get("own")), name: item.digest}
                other["refused"] = {k: v for k, v in _table(other.get("refused")).items() if k != name}
                entries[config_key(item.record)] = other
        _write(entries)


def forget_trust(config_path: Path) -> bool:
    """Remove the record for *config_path*. Returns True when one was removed.

    Raises OSError when the store cannot be written, and TrustStoreUnreadable
    when an existing store cannot be read. This process's decision for
    *config_path* is dropped once the store is updated."""
    with _locked():
        entries = _load_strict()
        if entries.pop(config_key(config_path), None) is None:
            clear_session_decision(config_path)
            return False
        _write(entries)
        clear_session_decision(config_path)
        return True


def _checks_key(folder: Path) -> str:
    return "checks:" + config_key(folder)


def checks_answer(folder: Path) -> bool | None:
    """The kept answer to "may localm run the checks of *folder*?", or None.
    Raises TrustStoreUnreadable."""
    entry = _load_strict().get(_checks_key(folder))
    run = entry.get("run") if isinstance(entry, dict) else None
    return run if isinstance(run, bool) else None


def checks_sdks(folder: Path) -> list[str]:
    """The SDKs that the question with the kept answer for *folder* named as downloads.
    Raises TrustStoreUnreadable."""
    entry = _load_strict().get(_checks_key(folder))
    sdks = entry.get("sdks") if isinstance(entry, dict) else None
    return sdks if isinstance(sdks, list) else []


def remember_checks(folder: Path, run: bool, sdks: list[str] | None = None) -> None:
    """Keep the answer for *folder*, with the *sdks* its question named as downloads.
    Raises OSError or TrustStoreUnreadable."""
    with _locked():
        entries = _load_strict()
        entries[_checks_key(folder)] = {"run": run, "answered_at": int(time.time()),
                                        **({"sdks": sdks} if sdks else {})}
        _write(entries)


def forget_checks(folder: Path) -> None:
    """Remove the kept answer for *folder*. Raises OSError or
    TrustStoreUnreadable."""
    with _locked():
        entries = _load_strict()
        if entries.pop(_checks_key(folder), None) is not None:
            _write(entries)
