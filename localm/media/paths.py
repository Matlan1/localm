# SPDX-License-Identifier: AGPL-3.0-or-later
"""Filesystem policy for the caller-supplied paths the media plugins accept.

Two of them reach the filesystem from the image/music/video routes, and both are
reachable by a NON-privileged, media-scoped key:

* ``input_image`` (img2img / image-to-video) is READ and then UPLOADED to
  ComfyUI. ``sanitize_comfy_url`` permits a LAN or public ``api_url`` over
  plaintext http, so this is a read-AND-TRANSMIT primitive, not a local read.
  ``allowed_input_roots`` confines it to the places a source image legitimately
  comes from, never the whole data dir, which is localm's credential store
  (auth.key, auth.json, sessions.json, rag/, coder/, bug-reports/).

* the ``/move`` ``dest`` comes from the request body and goes into
  ``mkdir(parents=True)`` + ``shutil.move``. ``gallery.require_owner`` gates only
  ARTIFACT ownership (true for the scoped key that generated the file, and for
  any caller when the artifact has no recorded owner), so ``confined_move_dest``
  gates the outside-the-data-dir case on host filesystem access.

Both policies live here, in one place, for every media plugin.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from localm import pathsafe as _pathsafe
from localm.media import held as _held

if TYPE_CHECKING:
    from fastapi import Request

# The gallery subdirectories of the data dir, one per media plugin. Defined here
# and consumed by each plug.py, so the input policy below and the directories the
# plugins write to share one definition.
IMAGE_DIR_NAME = "gui_images"
VIDEO_DIR_NAME = "gui_video"
MUSIC_DIR_NAME = "gui_music"

# <home>/uploads, where POST /api/upload puts files "so models and tools can
# read them". That is precisely this route's intended inbox.
UPLOADS_DIR_NAME = "uploads"


def gallery_dir(dir_name: str) -> Path:
    from localm.config import home_dir
    return home_dir() / dir_name


_GALLERY_NAMES = {"image": IMAGE_DIR_NAME, "music": MUSIC_DIR_NAME,
                  "video": VIDEO_DIR_NAME}


def gallery(kind: str) -> Path:
    """The gallery folder of *kind* ("image", "music", "video")."""
    return gallery_dir(_GALLERY_NAMES[kind])


def output_dir(kind: str, kept: bool) -> Path:
    """The folder a new *kind* ("image", "music", "video") file is generated into:
    the gallery when it is *kept*, else this process's held folder
    (``localm.media.held``). Created when missing; raises ``OSError`` when it
    cannot be."""
    if not kept:
        return _held.folder(kind)
    d = gallery(kind)
    d.mkdir(parents=True, exist_ok=True)
    return d


def media_dirs(kind: str) -> list[Path]:
    """The folders a *kind* file of a known name may be in: this process's held
    folder when it has one, then the gallery."""
    held = _held.current_folder(kind)
    return ([held] if held is not None else []) + [gallery(kind)]


def media_file(kind: str, gallery: Path, name: str, noun: str) -> Path:
    """The *kind* file *name*, held or in the folder *gallery*; raises the
    ``HTTPException`` of ``pathsafe.confined_file`` (400 for an unsafe name, 404
    *noun* not found)."""
    held = _held.current_folder(kind)
    if held is not None:
        path = _pathsafe.confined_name(held, name)
        if path.is_file() and _held.tracks(kind, path.name):
            return path
    return _pathsafe.confined_file(gallery, name, noun)


def refuse_settings_beside_media(target: Path, folders: list[Path]) -> None:
    """Raise a 409 when *target* is named as the settings file
    (``<media name>.json``) of a file in one of *folders*."""
    from fastapi import HTTPException
    if target.suffix.lower() == ".json" and any((d / target.stem).exists() for d in folders):
        raise HTTPException(409, f"Already exists: {target.stem}, and a settings file is not put beside it on its own")


def rename_target(kind: str, path: Path, new_name: str) -> Path:
    """The path *path* becomes when renamed to *new_name* in its own folder. An
    unsafe name is a 400; a name a held or gallery file already has, and the
    settings file name of such a file, are a 409."""
    from fastapi import HTTPException
    target = _pathsafe.confined_name(path.parent, new_name)
    if any((d / target.name).exists() for d in media_dirs(kind)):
        raise HTTPException(409, f"Already exists: {new_name}")
    refuse_settings_beside_media(target, media_dirs(kind))
    return target


def _resolved_home() -> Path | None:
    """The resolved data dir, or None when it cannot be resolved."""
    from localm.config import home_dir
    try:
        return home_dir().resolve()
    except OSError as e:
        # Not silently swallowed: without the data dir there is no input root at
        # all, so every input_image is refused until it resolves. That is
        # fail-CLOSED because every allowed root is a subdirectory OF the data
        # dir. A root that is not under home would break that property.
        from localm.debuglog import logger
        logger.warning("cannot resolve the localm data directory (%s); no "
                       "input-image root is available, so every input_image "
                       "will be rejected until it resolves", e)
        return None


def _home_input_roots(home: Path) -> list[Path]:
    """The subdirectories of the data dir an input_image may come from."""
    return [home / name for name in (UPLOADS_DIR_NAME, IMAGE_DIR_NAME,
                                     VIDEO_DIR_NAME, MUSIC_DIR_NAME)]


#: Whether the caller may use the held file with this recorded owner.
MayUse = Callable[[Optional[str]], bool]


def _held_input(path: Path, may_use: Optional[MayUse]) -> bool:
    """Whether the resolved *path* is a finished held file the caller may use (any
    finished one when *may_use* is None)."""
    for kind in _held.KINDS:
        d = _held.current_folder(kind)
        if d is not None and path.parent == d.resolve():
            return _held.tracks(kind, path.name) and (
                may_use is None or may_use(_held.owner_of(kind, path.name)))
    return False


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


# check_input_image and confined_move_dest below answer a coarse question: does
# this ALREADY-RESOLVED path fall under one of a caller's own allowed root
# directories, for a READ-and-forward (input_image) or a directory pick (move
# dest), never a specific new or targeted entry. They therefore do not use
# pathsafe.confined_under / confined_absolute_or_under, which confine a
# caller-named STRING to one new or targeted entry. Revisit if either function
# starts gating a delete or an exact-identity write.


# The UNC/device predicate is localm.pathsafe.is_unc_or_device_path, NOT a copy.
# Re-exported here so this module's own callers and its tests read as one policy
# surface.
is_unc_or_device_path = _pathsafe.is_unc_or_device_path


def allowed_input_roots() -> list[Path]:
    """Roots an ``input_image`` may live under.

    NOT the data dir: that holds auth.key (the plaintext owner key) and the rest
    of localm's credential store, and these routes are mounted under the
    non-privileged ``image`` / ``video`` scopes. The allowed set is the upload
    inbox plus the generated-media galleries, which is what the GUI's two real
    flows produce: a file uploaded on the Settings page, and the gallery's "use
    as input" button (it fills the field with a gui_images path).

    The install directory is NOT a root either, source checkout or not. A
    reference image belongs in <home>/uploads.

    The roots are NOT created here - a policy check must not have the side
    effect of making a directory. A root that does not exist simply matches
    nothing.
    """
    home = _resolved_home()
    return list(_home_input_roots(home)) if home is not None else []


class InputImageRefused(ValueError):
    """An ``input_image`` was refused by the policy below.

    A ValueError, not an HTTPException: the policy is NOT HTTP-specific - the
    MCP server reaches the same ComfyUI upload over stdio JSON-RPC.
    ``confined_input_image`` is the thin HTTP wrapper; ``check_input_image`` is
    the policy. Same split ``pathsafe`` draws between ``confined_name`` (raises
    HTTPException) and ``confined_under`` (raises ValueError)."""


class InputImageUnavailable(InputImageRefused):
    """The policy could not be EVALUATED - the data dir would not resolve.

    Distinct from an ordinary refusal, so a FAULT is never reported as a routine
    policy decision. Subclasses InputImageRefused, so a caller that only wants
    "did this pass" still fails closed by catching the base."""


def _expand_data_dir_label(raw: str, home: Path) -> str:
    """*raw* with a leading ``pathscrub.DATA_DIR_LABEL`` (the form a scrubbed
    gallery path takes) replaced by *home*; any other string is returned
    unchanged."""
    from localm.pathscrub import DATA_DIR_LABEL
    if raw == DATA_DIR_LABEL:
        return str(home)
    for sep in ("/", "\\"):
        if raw.startswith(DATA_DIR_LABEL + sep):
            return str(home / raw[len(DATA_DIR_LABEL) + 1:])
    return raw


def _is_bare_name(raw: str) -> bool:
    """True when *raw* is a file name with no folder, drive or device part."""
    return (bool(raw) and raw not in (".", "..") and not any(c in raw for c in "/\\:")
            and Path(raw).name == raw)


def _is_file(path: Path) -> bool:
    """``path.is_file()``, False for a path the system refuses to look at (a
    name too long, for example) instead of raising."""
    try:
        return path.is_file()
    except OSError:
        return False


def _bare_name_target(raw: str, roots: list[Path], may_use: Optional[MayUse]) -> str:
    """The path of the file named *raw* (a bare file name) directly in one of *roots*, or of the held file of that name the caller may
    use, or *raw* unchanged when there is none. Raises InputImageRefused when there
    is more than one."""
    held = [d.resolve() / raw for d in map(_held.current_folder, _held.KINDS) if d is not None]
    hits = ([root / raw for root in roots if _is_file(root / raw)]
            + [p for p in held if _is_file(p) and _held_input(p, may_use)])
    if len(hits) > 1:
        raise InputImageRefused(
            f"'{raw}' is in more than one of the uploads folder and the generated-media "
            "galleries; give the full path of the one you mean.")
    return str(hits[0]) if hits else raw


def check_input_image(raw: str, may_use: Optional[MayUse] = None, *,
                      extra_dirs: tuple[str, ...] = ()) -> Path:
    """Resolve and confine an ``input_image`` to an allowed root, or raise.
    *extra_dirs* names further folders of the data dir this caller may read from.

    The transport-independent policy. Raises InputImageRefused when the path
    escapes every allowed root or does not point at an existing file, and
    InputImageUnavailable when the data dir cannot be resolved at all. A path
    starting with ``pathscrub.DATA_DIR_LABEL`` (the scrubbed gallery form a
    caller other than the local operator is given) is read relative to the data
    dir. A bare file name (no folder) names the file of that name in the uploads
    folder or one of the generated-media galleries; a name more than one of them
    holds is refused. A held file (``localm.media.held``) is accepted when it is
    finished and *may_use* accepts its owner. Symlinks are resolved first, so a link inside an allowed
    root that targets outside it is still rejected.

    Messages name the allowed LOCATIONS but never an absolute path: the data dir
    contains the OS username, and every caller of this is reachable by a
    principal that is not the owner.

    An unresolvable data dir FAILS CLOSED. Because every allowed root is a
    subdirectory OF the data dir, "no data dir" really does mean "nothing
    is permitted" - there is no wider root left to fall back to.
    """
    home = _resolved_home()
    if home is None:
        raise InputImageUnavailable(
            "Cannot resolve the localm data directory, so no input image can be "
            "authorised. See the server log for the cause.")
    roots = _home_input_roots(home) + [home / name for name in extra_dirs]
    target = _expand_data_dir_label(raw, home)
    if _is_bare_name(target):
        target = _bare_name_target(target, roots, may_use)
    # BEFORE any syscall on the caller's string: a UNC path would be refused
    # below anyway (it cannot be under a local data dir), but only AFTER
    # .resolve() had already dialled SMB and stalled the event loop for minutes.
    # Skipped only if the data dir is ITSELF a UNC path, where a UNC input can
    # legitimately be under an allowed root.
    if is_unc_or_device_path(target) and not is_unc_or_device_path(str(home)):
        raise InputImageRefused(
            "Input image must be a local file you uploaded or a generated "
            "image; network (UNC) and device paths are not accepted.")
    try:
        resolved = Path(target).expanduser().resolve()
    except (OSError, ValueError, RuntimeError) as e:
        raise InputImageRefused("Invalid input image path") from e
    if not (any(_under(resolved, h) for h in roots)
            or _held_input(resolved, may_use)):
        raise InputImageRefused(
            "Input image must be a file you uploaded (the Settings page's "
            "uploads folder) or one of the generated-media galleries"
            + "".join(f" or {name}" for name in extra_dirs) + ". Other "
            "locations, including the localm data directory itself and the "
            "localm install directory, are not readable here.")
    if not _is_file(resolved):
        raise InputImageRefused(f"Input image not found: {raw}")
    return resolved


def confined_input_image(raw: str, may_use: Optional[MayUse] = None) -> Path:
    """``check_input_image`` for an HTTP route: the same policy, as an
    HTTPException.

    A 500 for InputImageUnavailable and a 400 for everything else, so a fault
    the operator must fix is not returned as a caller mistake."""
    from fastapi import HTTPException
    try:
        return check_input_image(raw, may_use)
    except InputImageUnavailable as e:
        raise HTTPException(500, str(e)) from e
    except InputImageRefused as e:
        raise HTTPException(400, str(e)) from e


def confined_move_dest(request: Request, raw: str) -> Path:
    """Resolve a ``/move`` destination directory and check the caller may write
    there. Returns the resolved path WITHOUT creating it (the caller does the
    mkdir, once this has passed).

    A principal with host filesystem access - the owner/ADMIN key, open mode, or
    a key the owner explicitly granted ``fs_access=host`` - gets "any folder on
    this machine". The folder picker that supplies ``dest`` in the GUI flow
    (``/api/fs/dirs``) is gated on the same dial.

    Every other principal is confined to the data dir. This SUPPLEMENTS
    ``gallery.require_owner``: that dependency proves ARTIFACT ownership, which
    is a different question from authority over the host filesystem, and it
    passes for ANY caller when the artifact has no recorded owner (open mode,
    legacy or hand-placed files).
    """
    from fastapi import HTTPException

    from localm.config import home_dir
    from localm.inference.http_server import effective_fs_access
    # The credential check FIRST, because it costs no syscall, then the
    # pure-string UNC/device check - both before .resolve() touches the caller's
    # string. A non-host caller's UNC dest is refused below regardless (it is not
    # under the data dir), but resolving it first would dial SMB and stall the
    # event loop for minutes before saying so.
    #
    # A host-fs principal is NOT string-checked: moving a generated file to a
    # network share is legitimate for the owner. That path can still block the
    # loop.
    fs_host = effective_fs_access(request) == "host"
    if not fs_host and is_unc_or_device_path(raw):
        raise HTTPException(
            403, "This key cannot move media to a network (UNC) or device "
                 "path; it has no host filesystem access.")
    try:
        resolved = Path(raw).expanduser().resolve()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, "Invalid destination path") from e
    if fs_host:
        return resolved
    try:
        home = home_dir().resolve()
    except OSError as e:
        # The boundary itself is unavailable, so the destination cannot be
        # proven inside it. Deny with the REAL reason, not the ordinary "outside
        # the data directory" one.
        #
        # The exception is NOT interpolated: str(OSError) carries .filename, so
        # it would hand the absolute data dir path - and hence the OS username -
        # to the only principal that reaches this branch, a non-owner key that
        # just failed the fs_access check. The cause goes to the server log
        # instead. This branch calls home_dir().resolve() directly rather than
        # _resolved_home(), so it does its OWN logging below.
        from localm.debuglog import logger
        logger.warning("move destination refused: the localm data directory "
                       "could not be resolved", exc_info=True)
        raise HTTPException(
            500, "Cannot resolve the localm data directory, so the destination "
                 "could not be authorised. See the server log for the cause.") from e
    if not _under(resolved, home):
        raise HTTPException(
            403, "This key cannot move media outside the localm data "
                 "directory (it has no host filesystem access).")
    return resolved
