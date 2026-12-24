# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checkpoint location + indexing helpers, module-level so the GUI resume probe
can read a checkpoint (checkpoint_info) without constructing an Agent, and so the
startup-scan deadline (_index_deadline) is resolvable standalone."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from localm.debuglog import logger
from localm.storeformat import StoreFormatTooNew, check_stamp

from ..indexer import _BUILD_DEADLINE_S

def _project_digest(cwd) -> str:
    """Stable per-project id: sha256 of the case-normalised, resolved cwd, so
    each project's resume checkpoint gets its own file under HOME."""
    import hashlib
    import os
    key = os.path.normcase(str(Path(cwd).resolve()))
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:16]

def _project_dir_for(cwd) -> Path:
    """The directory holding EVERY saved checkpoint for this project - one file
    per session id, ``HOME/checkpoints/<project-digest>/``. HOME_DIR is imported
    lazily so tests that monkeypatch ``config.HOME_DIR`` are honoured."""
    from localm.config import HOME_DIR
    return HOME_DIR / "checkpoints" / _project_digest(cwd)

_PROJECT_MAP_NAME = "projectmap.json"

def _project_map_path_for(cwd) -> Path:
    """Where the cross-session project-map cache lives for *cwd*:
    ``HOME/checkpoints/<project-digest>/projectmap.json`` - a SIBLING of this
    project's per-session checkpoint files, not one of them: the map describes
    the filesystem, not a conversation, so every coder session in this project
    shares and refreshes the SAME cache file. See
    ``localm.plugins.coder.indexer.ProjectMap.load_cached_and_reconcile`` and
    ``save_cache`` for the read/write side."""
    return _project_dir_for(cwd) / _PROJECT_MAP_NAME

#: A checkpoint's "state": the run it holds ended normally (``finished``) or was
#: cut off before it ended (``interrupted``). A file with no "state" key was
#: written by a build that only kept interrupted sessions, so it reads as
#: interrupted.
STATE_FINISHED = "finished"
STATE_INTERRUPTED = "interrupted"


def checkpoint_state(data: dict) -> str:
    """``STATE_FINISHED`` or ``STATE_INTERRUPTED`` for a parsed checkpoint."""
    return STATE_FINISHED if data.get("state") == STATE_FINISHED else STATE_INTERRUPTED


_ID_OK = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")


def is_valid_checkpoint_id(checkpoint_id: str) -> bool:
    """Is *checkpoint_id* safe to use as a filename component?

    Ids are minted as ``uuid4().hex[:12]``, so the real keyspace is hex; this
    accepts the slightly wider word-character set so a hand-migrated or
    future-format id is not rejected, while excluding every separator and dot.

    The id is concatenated into a path by _checkpoint_path_for and can arrive
    from an HTTP request body (the web resume_id): an id of
    ``../../../../windows/win.ini`` resolves clean outside the checkpoints tree,
    and load_checkpoint RETAINS the id it was given, so the next save_checkpoint
    - and the cwd-change migration - would mkdir and write there. Validated at
    the path helper rather than only at the route, so every caller is covered by
    construction.
    """
    return bool(_ID_OK.match(checkpoint_id or ""))


def _is_checkpoint_file(p: Path) -> bool:
    """Does *p* carry a per-session checkpoint's name, ``<checkpoint-id>.json``
    with a valid id? False for the project map that shares the directory."""
    return (p.suffix == ".json" and p.name != _PROJECT_MAP_NAME
            and is_valid_checkpoint_id(p.stem))


def _checkpoint_files(d: Path) -> list:
    """Every per-session checkpoint file in the project directory *d*."""
    return [p for p in d.glob("*.json") if _is_checkpoint_file(p)]


def _checkpoint_path_for(cwd, checkpoint_id: str) -> Path:
    """One session's resume checkpoint:
    ``HOME/checkpoints/<project-digest>/<checkpoint-id>.json``.

    Keyed on (project, session), not project alone: a path naming the project
    only has every session in it write the exact same file, so a second coder
    session started in the same project destroys the first session's saved
    conversation at its next save. *checkpoint_id* is generated once per Agent
    (``Agent._checkpoint_id`` in core.py) and carried across resume, so
    continuing a restored session keeps writing to the SAME file rather than
    minting a new one every save.

    Session DATA lives in HOME, not the project tree. Project-local config
    (.localcoder/config.toml), memory (LOCALCODER.md), and full-mode transcripts
    (.localcoder/sessions/) stay in the project; only the checkpoint is in
    HOME."""
    if not is_valid_checkpoint_id(checkpoint_id):
        raise ValueError(f"Invalid checkpoint id: {checkpoint_id!r}")
    return _project_dir_for(cwd) / (checkpoint_id + ".json")

def _legacy_checkpoint_path_for(cwd) -> Path:
    """The legacy in-project checkpoint path, still READ for back-compat so a
    session saved by an older build can still be resumed and cleaned up.

    The older single-file-per-project HOME path collapses onto this same
    read-only role once a session using it is next loaded:
    ``Agent.load_checkpoint()`` migrates it into the per-session layout - see
    ``_PersistenceMixin.load_checkpoint``."""
    return Path(cwd) / ".localcoder" / "checkpoint.json"

def _legacy_home_checkpoint_path_for(cwd) -> Path:
    """The legacy single checkpoint per project:
    ``HOME/checkpoints/<project-digest>.json`` (a FILE, sibling to the new
    per-project DIRECTORY of the same base name - the two can never collide on
    disk, a directory and a file cannot share one path). Read once for
    migration; never written again."""
    from localm.config import HOME_DIR
    return HOME_DIR / "checkpoints" / (_project_digest(cwd) + ".json")

def _read_checkpoint(p: Path) -> Optional[dict]:
    """Parse a checkpoint file, or None if absent / unreadable / wrong shape."""
    try:
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    try:
        check_stamp(data.get("version"), 1, p, "coder checkpoint")
    except StoreFormatTooNew as e:
        logger.warning("%s", e)
        return None
    if data.get("version") == 1 and isinstance(data.get("messages"), list):
        return data
    return None

#: Display titles are truncated to this many characters (a listing row, not a
#: transcript) - collapsed to one line first, since the source text is often
#: multi-line.
_TITLE_MAX_CHARS = 80

def _derive_title(raw: str) -> str:
    """A short, single-line display title from a session's first task/message
    text. *raw* must be the text BEFORE any episodic-memory preamble is
    prepended (see ``Agent._session_title`` capture in loop.py) - titling from
    the wrapped text would show boilerplate ("Relevant past lessons: ...")
    instead of what the user actually asked for."""
    collapsed = " ".join(raw.split())
    if not collapsed:
        return "(untitled session)"
    if len(collapsed) <= _TITLE_MAX_CHARS:
        return collapsed
    return collapsed[:_TITLE_MAX_CHARS - 1].rstrip() + "…"

def _entry_from_checkpoint(checkpoint_id: str, data: dict) -> dict:
    """The listing/probe row shape shared by ``list_checkpoints`` and
    ``checkpoint_info`` - one place so the two can never drift apart on which
    fields a row carries."""
    return {
        "id": checkpoint_id,
        "title": data.get("title") or "(untitled session)",
        "state": checkpoint_state(data),
        "interrupted_at": data.get("interrupted_at"),
        "turns": data.get("turns", len(data["messages"])),
        "total_tokens": data.get("total_tokens", 0),
        "messages": len(data["messages"]),
        "changed_files": len(data.get("changed_files") or {}),
    }

def _any_checkpoint_file_present(cwd) -> bool:
    """True if at least one checkpoint-shaped file exists for *cwd*, whether or
    not it parses - distinguishes "never saved one" from "saved one that is now
    unreadable" for checkpoint_info's caller."""
    d = _project_dir_for(cwd)
    if d.is_dir() and _checkpoint_files(d):
        return True
    return (_legacy_home_checkpoint_path_for(cwd).is_file()
            or _legacy_checkpoint_path_for(cwd).is_file())

def list_checkpoints(cwd) -> list:
    """Every saved checkpoint for *cwd*, NEWEST first, so a resume can choose
    among several interrupted sessions in one project.

    Sorted by file mtime, not ``interrupted_at``: mtime is stamped by the
    filesystem on every save, so it cannot be missing or hand-edited wrong the
    way a JSON field could, and it is what "newest" means here - when this file
    was last written, not when the interruption inside it happened.

    Best-effort per file: one unreadable or corrupt checkpoint is skipped, not
    raised."""
    d = _project_dir_for(cwd)
    if not d.is_dir():
        return []
    dated = []
    for p in _checkpoint_files(d):
        data = _read_checkpoint(p)
        if data is None:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        dated.append((mtime, p.stem, data))
    dated.sort(key=lambda t: t[0], reverse=True)
    return [_entry_from_checkpoint(cid, data) for _mtime, cid, data in dated]

def pick_resume_entry(entries: list) -> Optional[dict]:
    """The row of *entries* (newest first) that a bare resume continues: the
    newest INTERRUPTED session when there is one, so a newer finished session
    never hides unfinished work; otherwise the newest."""
    for e in entries:
        if e["state"] == STATE_INTERRUPTED:
            return e
    return entries[0] if entries else None


def checkpoint_info(cwd) -> Optional[dict]:
    """Summary of the session a bare resume continues for *cwd* (see
    ``pick_resume_entry``), then the legacy single-file locations - used by the
    GUI resume probe and the REPL banner without building an Agent. When that
    is an interrupted session and a finished one is saved as well, the newest
    finished one rides along under ``alternative``; see ``list_checkpoints`` for
    choosing among all of them."""
    entries = list_checkpoints(cwd)
    picked = pick_resume_entry(entries)
    if picked is not None:
        if picked["state"] == STATE_INTERRUPTED:
            finished = next((e for e in entries if e["state"] == STATE_FINISHED), None)
            if finished is not None:
                return {**picked, "alternative": finished}
        return picked
    for p in (_legacy_home_checkpoint_path_for(cwd), _legacy_checkpoint_path_for(cwd)):
        data = _read_checkpoint(p)
        if data is not None:
            return {
                "state": checkpoint_state(data),
                "interrupted_at": data.get("interrupted_at"),
                "turns": data.get("turns", len(data["messages"])),
                "total_tokens": data.get("total_tokens", 0),
                "messages": len(data["messages"]),
            }
    if _any_checkpoint_file_present(cwd):
        return {"unreadable": True}
    return None

def delete_checkpoint(cwd, checkpoint_id: str) -> bool:
    """Delete one saved session: ``HOME/checkpoints/<project-digest>/<id>.json``.

    Returns True when the file was removed, False when there was no such file.
    Nothing else is touched: not the project map beside it, not another
    session's checkpoint, not the project directory.

    Raises ValueError for an id that fails ``is_valid_checkpoint_id``, and
    OSError when the file could not be removed or is still present afterwards.
    """
    import os
    p = _checkpoint_path_for(cwd, checkpoint_id)
    if not os.path.lexists(p):
        return False
    p.unlink()
    if os.path.lexists(p):
        raise OSError(f"{p.name} is still present after deleting it")
    return True


#: How many finished sessions a project keeps. Older ones are pruned when a
#: newer run finishes, so finished sessions do not pile up; a session that is
#: live is never pruned, and the margin covers a session open in another process
#: (a terminal REPL) that this process cannot see.
FINISHED_SESSIONS_KEPT = 5

#: save_checkpoint writes "state" right after "version", so a finished file
#: carries it in its first bytes and a prune can tell without parsing the file.
_STATE_PEEK_BYTES = 256
_FINISHED_HEAD = re.compile(rb'"state"\s*:\s*"finished"')

_live_id_providers: list = []


def register_live_checkpoint_ids(provider) -> None:
    """Register a callable returning the checkpoint ids of the sessions that are
    open in this process (the GUI's session registry), so pruning leaves them."""
    if provider not in _live_id_providers:
        _live_id_providers.append(provider)


def _live_checkpoint_ids() -> set:
    live: set = set()
    for provider in list(_live_id_providers):
        try:
            live.update(provider())
        except Exception:
            logger.warning("coder: a live-session provider failed; its sessions "
                           "are treated as not live for this prune", exc_info=True)
    return live


def prune_finished_checkpoints(cwd, keep_id: str,
                               keep: int = FINISHED_SESSIONS_KEPT) -> int:
    """Delete the oldest FINISHED checkpoints of *cwd*'s project beyond the
    newest *keep*. *keep_id* and every session live in this process are never
    deleted, and interrupted checkpoints are never touched. Returns how many
    files were removed; a file that cannot be removed is logged and left."""
    d = _project_dir_for(cwd)
    if not d.is_dir():
        return 0
    finished = []
    for p in _checkpoint_files(d):
        try:
            with open(p, "rb") as fh:
                head = fh.read(_STATE_PEEK_BYTES)
            if _FINISHED_HEAD.search(head) is None:
                continue
            finished.append((p.stat().st_mtime, p))
        except OSError:
            continue
    finished.sort(key=lambda t: t[0], reverse=True)
    protected = _live_checkpoint_ids() | {keep_id}
    removed = 0
    for _mtime, p in finished[max(keep, 0):]:
        if p.stem in protected:
            continue
        try:
            p.unlink(missing_ok=True)
            removed += 1
        except OSError as e:
            logger.warning("coder: could not remove the older finished session "
                           "%s: %s", p.name, e)
    return removed


def describe_saved_session(data: dict) -> str:
    """The one sentence the CLI, the REPL and the GUI feed share for a session
    just restored from *data*: which kind it is and what comes next."""
    finished = checkpoint_state(data) == STATE_FINISHED
    title = data.get("title")
    label = f' "{title}"' if title else ""
    kind = "finished" if finished else "interrupted"
    when = data.get("interrupted_at") or "unknown time"
    tail = ("Your next message continues this conversation." if finished
            else "Continue where you left off.")
    return (f"Resumed session{label} ({kind}, {data.get('turns', '?')} turns, "
            f"saved {when}). {tail}")


def delete_project_checkpoints(cwd) -> int:
    """Delete every saved session for *cwd*. Returns how many checkpoint files
    were removed.

    Removes the per-project directory ``HOME/checkpoints/<project-digest>/``
    (every checkpoint in it and the project map beside them) and both legacy
    checkpoint files. Of the project directory itself, only
    ``.localcoder/checkpoint.json`` is removed; every other file in it is left
    alone. A per-project directory that is a symlink or junction is refused, not
    followed.

    Raises OSError when any of those paths could not be removed or is still
    present afterwards.
    """
    import os
    import shutil
    removed = 0
    d = _project_dir_for(cwd)
    if os.path.lexists(d):
        if d.is_dir():
            removed += len(_checkpoint_files(d))
        shutil.rmtree(d)
    for p in (_legacy_home_checkpoint_path_for(cwd), _legacy_checkpoint_path_for(cwd)):
        if os.path.lexists(p):
            p.unlink()
            removed += 1
    remaining = [p for p in (d, _legacy_home_checkpoint_path_for(cwd),
                             _legacy_checkpoint_path_for(cwd))
                 if os.path.lexists(p)]
    if remaining:
        raise OSError("still present after deleting: "
                      + ", ".join(str(p) for p in remaining))
    return removed


def _first_user_text(messages: list) -> str:
    """The first user message's raw text, or "" - the fallback title source
    ``resume_checkpoint`` uses for a checkpoint saved before "title" existed."""
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
    return ""

def migrate_legacy_checkpoint(cwd, legacy_path: Path, data: dict) -> str:
    """Adopt a checkpoint found at a legacy location into the per-session
    layout: mint a fresh id, write *data* under it (backfilling "title" when the
    legacy file predates that field too), and remove the legacy file so it is
    migrated ONCE, not re-read and re-copied on every future load. Returns the
    new checkpoint id.

    Never raises: on any I/O error it leaves *legacy_path* alone rather than
    deleting the only copy before the new one is confirmed, and the caller still
    gets usable in-memory data back."""
    import uuid
    new_id = uuid.uuid4().hex[:12]
    if not data.get("title"):
        data = {**data, "title": _derive_title(_first_user_text(data["messages"]))}
    new_path = _checkpoint_path_for(cwd, new_id)
    try:
        new_path.parent.mkdir(parents=True, exist_ok=True)
        new_path.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                            encoding="utf-8")
        legacy_path.unlink(missing_ok=True)
    except OSError:
        pass
    return new_id

def _index_deadline() -> Optional[float]:
    """Wall-clock cap (seconds) for the startup project scan. Reads the
    registered ``coder_index_timeout`` setting (``localm config
    coder_index_timeout N``, or the Settings page); a value <= 0 disables the
    deadline. Falls back to ``_BUILD_DEADLINE_S`` only if config itself is
    unreadable (this function must never raise)."""
    raw = None
    try:
        from localm.config import load_config
        raw = load_config().get("coder_index_timeout")
    except Exception:
        pass
    if raw is None:
        return _BUILD_DEADLINE_S
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return _BUILD_DEADLINE_S
    return v if v > 0 else None
