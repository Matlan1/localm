# SPDX-License-Identifier: AGPL-3.0-or-later
"""The provisioned components of a localm update besides the llama.cpp runtime.

Each component a release pins and localm installs on request is compared with
what is installed (:func:`plan`), and an installed one whose pin differs is
brought to the release's pin (:func:`finish_pending`):

- ``pytorch``: the PyTorch and transformers stack in the install's venv, which
  setup installs from its own wheel source (``python -m localm.hwdetect
  torch-args <backend>``: the ``[gpu]`` extra, AMD's Windows ROCm wheels, the
  CUDA, XPU or ROCm wheel lines) outside the dependency step; the same step is
  re-run when what is installed does not satisfy it;
- ``sdcpp``: the stable-diffusion.cpp image runtime, one directory per tag and
  backend under ``<data dir>/runtimes/sdcpp``; each installed backend is
  installed at the new tag (``localm setup-sdcpp``) beside the old one;
- ``koboldcpp``: the KoboldCpp music runtime, one directory per tag and build
  under ``<data dir>/runtimes/koboldcpp`` (``localm setup-music``);
- ``comfyui``: localm's managed ComfyUI, when it is on a commit localm pinned:
  its checkout, its venv's pinned PyTorch and its pinned custom nodes
  (``localm comfy update --reinstall-requirements``); one the user chose
  (``comfy update --commit``, or a copy of their own ComfyUI) is kept;
- ``uv``: the uv copy inside the install (``<root>/.uv``); a uv the user
  installed elsewhere is kept.

A component that is not installed is never installed by an update.

Before a component is replaced, a copy of what it replaces is kept
(:func:`snapshot`): the ComfyUI commit, its edits, its marker and its custom
nodes' commits beside the update backup (:func:`snapshot_dir`); a venv as hard
links in a folder beside the venv; the uv folder. A component that fails
restores every component this run replaced, and a later rollback of the update
restores them too (:func:`restore`). A new runtime directory of sd.cpp or
KoboldCpp never replaces the old one, which stays in place for a rollback.

The same snapshot keeps the venv as it was before the update's dependency step
(:data:`DEPS`), so a rollback also puts back every dependency and the install
record of localm itself.
"""

from __future__ import annotations

import ast
import json
import os
import posixpath
import re
import sys
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

PENDING_FILE = "pending-components.json"
STATUS_FILE = "components-update.json"
# The install root and version whose components were last found at its pins.
CHECKED_FILE = "components-checked.json"
# The (install root, version) pairs found at their pins in this process while
# the session mode allowed no automatic write.
_checked_in_process: set = set()
# Seconds a failed first-start update waits before the next start tries again.
RETRY_AFTER_S = 3600.0
STATE_FILE = "state.json"
# Tries of the replace of a state file, 50 ms apart.
_REPLACE_TRIES = 20
# Marks a venv copy a snapshot made; holds that snapshot folder's path.
COPY_MARKER = ".localm-venv-copy"
# The folder, in a snapshot, that keeps the uv folder of the install.
_KEPT_UV = "kept-uv"

# Commands that use a provisioned component, and so finish a pending update of
# one before they start.
COMPONENT_COMMANDS = frozenset({"run", "serve", "gui", "image", "music", "video"})

# The order components are updated in.
ORDER = ("pytorch", "sdcpp", "koboldcpp", "comfyui", "uv")
# The snapshot entry for the whole venv as it was before an update's
# dependency step (dependencies and the install's own install record). Kept
# and restored like a component, never planned or updated as one.
DEPS = "venv"

LABELS = {"pytorch": "PyTorch stack",
          "sdcpp": "stable-diffusion.cpp image runtime",
          "koboldcpp": "KoboldCpp music runtime",
          "comfyui": "managed ComfyUI",
          "uv": "uv"}

_SDCPP_SOURCE = "localm/media/sdcpp/pins.py"
_KOBOLD_SOURCE = "localm/media/koboldcpp/pins.py"
_COMFY_SOURCE = "localm/media/managed_comfy_fresh.py"
_SDCPP_MARKER = "localm-sdcpp.json"
_KOBOLD_MARKER = "localm-koboldcpp.json"
_COMFY_MARKER = ".localm-comfy.json"

# The ``localm setup-music --backend`` value that installs each KoboldCpp build.
_KOBOLD_BUILD_BACKEND = {"cuda": "cuda", "nocuda": "cpu", "metal": "metal"}

# Distributions a venv restore never touches: the install's own editable package.
_OWN_DISTS = frozenset({"localm"})

# Folders under the venv's site-packages whose native libraries a running
# process holds once it imported PyTorch.
_TORCH_HELD = ("torch/lib", "tokenizers")
_TORCH_HELD_GLOB = "_rocm_sdk_*"

# Seconds a stopped ComfyUI process may take to exit.
_STOP_WAIT_S = 10.0
_ASK_TIMEOUT_S = 300


def _warn(msg, *args) -> None:
    from localm.debuglog import logger
    logger.warning(msg, *args)


# ------------------------------ reading the pins -----------------------------

def _literals(path: Path, names) -> dict:
    """The literal values of the top-level assignments to *names* in the Python
    file at *path*, parsed (never imported). Empty when the file cannot be read
    or parsed; a name whose value is not a literal is left out."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, SyntaxError, RecursionError):
        return {}
    out = {}
    for node in tree.body:
        targets: list = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is None:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id in names:
                try:
                    out[t.id] = ast.literal_eval(value)
                except (ValueError, TypeError, SyntaxError, RecursionError):
                    continue
    return out


def _uv_pin(root: Path) -> Optional[str]:
    from localm import uv_tool
    try:
        return uv_tool.read_pin(root)[0]
    except uv_tool.UvBootstrapError:
        return None


def _runtime():
    """The ``localm.updater_runtime`` module."""
    from localm import updater_runtime
    return updater_runtime


def _sha(v) -> Optional[str]:
    from localm import update_package
    v = v.lower() if isinstance(v, str) else None
    return v if update_package.is_sha256(v) else None


def _stated_llama(root: Path) -> Optional[dict]:
    ur = _runtime()
    pins = ur.staged_pins(root)
    if not pins["pinned_tag"]:
        return None
    version = pins["pinned_tag"]
    if pins["rocm_build"]:
        version += f" amd-rocm {pins['rocm_build']}"
    assets: dict = {}
    for rel in ur._RELEASE_TREE_FILES:
        lit = _literals(root / rel, {"DEFAULT_URL", "DEFAULT_URL_SHA256", "_PINNED_FALLBACK_SHA256",
                                     "_CUDA_LINUX_PINNED_SHA256"})
        if not lit:
            continue
        for key in ("_PINNED_FALLBACK_SHA256", "_CUDA_LINUX_PINNED_SHA256"):
            table = lit.get(key)
            if isinstance(table, dict):
                for k, v in table.items():
                    if _sha(v):
                        assets[str(k)] = _sha(v)
        url, sha = lit.get("DEFAULT_URL"), _sha(lit.get("DEFAULT_URL_SHA256"))
        if isinstance(url, str) and sha:
            assets[url.rsplit("/", 1)[-1]] = sha
        break
    return {"version": version, "assets": dict(sorted(assets.items()))}


def _stated_cuda(root: Path) -> Optional[dict]:
    ur = _runtime()
    lines = ur.cuda_pins(root)
    if not lines:
        return None
    shas: dict = {}
    for rel in ur._CUDA_FILES:
        pin = _literals(root / rel, {"_CUDA_RUNTIME_PIN"}).get("_CUDA_RUNTIME_PIN")
        if isinstance(pin, dict):
            shas = pin
            break
    assets = {}
    parts = []
    for line in sorted(lines):
        for pkg, ver in sorted(lines[line].items()):
            parts.append(f"{line} {pkg}=={ver}")
            entry = shas.get(pkg)
            if isinstance(entry, (tuple, list)) and len(entry) == 2 and _sha(entry[1]):
                assets[f"linux-x86_64/{pkg}=={ver}"] = _sha(entry[1])
    return {"version": "; ".join(parts), "assets": dict(sorted(assets.items()))}


def _stated_pytorch(root: Path) -> Optional[dict]:
    reqs = sorted(_extras(root, ["gpu"]))
    if not reqs:
        return None
    return {"version": "; ".join(reqs), "assets": {}}


def _table_assets(table) -> dict:
    out = {}
    if not isinstance(table, dict):
        return out
    for key, value in table.items():
        if isinstance(key, tuple) and isinstance(value, tuple) and value and _sha(value[-1]):
            out["/".join(map(str, key))] = _sha(value[-1])
    return out


def _stated_sdcpp(root: Path) -> Optional[dict]:
    lit = _literals(root / _SDCPP_SOURCE, {"TAG", "ASSETS", "EXTRA_ASSETS"})
    if not isinstance(lit.get("TAG"), str):
        return None
    assets = _table_assets(lit.get("ASSETS"))
    extras = lit.get("EXTRA_ASSETS")
    if isinstance(extras, dict):
        for key, items in extras.items():
            for item in items or []:
                if isinstance(key, tuple) and isinstance(item, tuple) and len(item) == 2 \
                        and _sha(item[1]):
                    assets["/".join(map(str, key)) + f"/{item[0]}"] = _sha(item[1])
    return {"version": lit["TAG"], "assets": dict(sorted(assets.items()))}


def _stated_koboldcpp(root: Path) -> Optional[dict]:
    lit = _literals(root / _KOBOLD_SOURCE, {"TAG", "ASSETS"})
    if not isinstance(lit.get("TAG"), str):
        return None
    return {"version": lit["TAG"],
            "assets": dict(sorted(_table_assets(lit.get("ASSETS")).items()))}


def _stated_comfyui(root: Path) -> Optional[dict]:
    commit = _literals(root / _COMFY_SOURCE, {"COMFYUI_PINNED_COMMIT"}).get(
        "COMFYUI_PINNED_COMMIT")
    if not isinstance(commit, str):
        return None
    return {"version": commit, "assets": {}}


# The setup scripts that pin uv, per platform family.
_UV_SETUP_SCRIPTS = {"windows": ("setup.bat", "setup-gui.bat"),
                   "posix": ("setup.sh", "setup-gui.sh")}


def _stated_uv(root: Path) -> Optional[dict]:
    from localm import uv_tool
    versions, assets = {}, {}
    for plat, scripts in _UV_SETUP_SCRIPTS.items():
        for name in scripts:
            try:
                text = (root / name).read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue
            ver, sha = uv_tool._VERSION_RE.search(text), uv_tool._SHA_RE.search(text)
            if ver and sha:
                versions[plat] = ver.group(1)
                assets[f"{plat}/installer"] = sha.group(1).lower()
                break
    if not versions:
        return None
    distinct = sorted(set(versions.values()))
    version = distinct[0] if len(distinct) == 1 else "; ".join(
        f"{p} {v}" for p, v in sorted(versions.items()))
    return {"version": version, "assets": dict(sorted(assets.items()))}


# Every component an update can carry: the native llama.cpp runtime and its CUDA
# libraries (``updater_runtime``), then :data:`ORDER`. Each has its reader in
# :data:`_STATED_READERS`.
STATED = ("llama.cpp", "cuda-runtime") + ORDER

_STATED_READERS = {"llama.cpp": _stated_llama, "cuda-runtime": _stated_cuda,
                   "pytorch": _stated_pytorch, "sdcpp": _stated_sdcpp,
                   "koboldcpp": _stated_koboldcpp, "comfyui": _stated_comfyui,
                   "uv": _stated_uv}


def stated_components(root) -> dict:
    """``{component: {"version", "assets"}}`` for every component of
    :data:`STATED` the localm tree at *root* pins, read as text (never
    imported), in the shape of the update package statement
    (:mod:`localm.update_package`): the version and, per platform and backend
    (per asset name for the llama.cpp builds), the sha256 of what is downloaded.
    A component pinned by a commit (ComfyUI) or resolved per machine from a
    wheel index (PyTorch) has no assets. A component the tree does not pin is
    absent. Raises KeyError for a component of :data:`STATED` with no reader."""
    root = Path(root)
    out = {}
    for name in STATED:
        found = _STATED_READERS[name](root)
        if found is not None:
            out[name] = found
    return out


def staged_pins(root) -> dict:
    """The component pins of the localm tree at *root*, read as text: ``{"sdcpp":
    {"tag", "assets"}, "koboldcpp": {"tag", "version", "assets"}, "comfyui":
    {"commit", "version"}, "uv": version}``, each None when that tree does not
    pin it. ``assets`` is the set of (platform, backend or build) the tree can
    install. The PyTorch stack's pins depend on the hardware and are asked of
    the tree itself (:func:`_ask_tree`)."""
    root = Path(root)
    out: dict = {"sdcpp": None, "koboldcpp": None, "comfyui": None, "uv": _uv_pin(root)}
    sd = _literals(root / _SDCPP_SOURCE, {"TAG", "ASSETS"})
    if isinstance(sd.get("TAG"), str):
        out["sdcpp"] = {"tag": sd["TAG"], "assets": set((sd.get("ASSETS") or {}).keys())}
    kb = _literals(root / _KOBOLD_SOURCE, {"TAG", "VERSION", "ASSETS"})
    if isinstance(kb.get("TAG"), str):
        out["koboldcpp"] = {"tag": kb["TAG"], "version": kb.get("VERSION"),
                            "assets": set((kb.get("ASSETS") or {}).keys())}
    cf = _literals(root / _COMFY_SOURCE, {"COMFYUI_PINNED_COMMIT", "COMFYUI_PINNED_VERSION"})
    if isinstance(cf.get("COMFYUI_PINNED_COMMIT"), str):
        out["comfyui"] = {"commit": cf["COMFYUI_PINNED_COMMIT"],
                          "version": cf.get("COMFYUI_PINNED_VERSION")}
    return out


def _extras(root: Path, names) -> list:
    """The requirement strings of the optional-dependency groups *names* in the
    ``pyproject.toml`` of the tree at *root*."""
    from localm import updater
    data = updater._read_toml(root / "pyproject.toml")
    groups = ((data.get("project") or {}).get("optional-dependencies") or {}
              if isinstance(data, dict) else {})
    out = []
    for n in names:
        out += [str(x) for x in groups.get(n) or []]
    return out


_COMFY_INFO = (
    "import json\n"
    "from localm import hwdetect\n"
    "from localm.media import managed_comfy_fresh as f\n"
    "det = hwdetect.detect()\n"
    "spec = f.comfy_torch_spec(det)\n"
    "card = getattr(f, 'amd_card', lambda d: '')(det)\n"
    "nodes = [[n.name, n.repo, n.commit] for n in f.required_custom_nodes().nodes]\n"
    "print(json.dumps({'torch': f.comfy_torch_install_args(spec), 'nodes': nodes,\n"
    "                  'vendors': det.vendors, 'card': card}))\n")


def _ask_tree(root: Path, argv: list) -> Optional[str]:
    """Run *argv* (``selfcmd.module_argv`` or ``code_argv``) with the localm tree at *root*
    first on the import path and return its standard output, or None when it fails. Used for what
    a tree decides from the hardware (the PyTorch wheel source)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"]
                                     if env.get("PYTHONPATH") else "")
    try:
        r = subprocess.run(argv, cwd=str(root), env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=_ASK_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        _warn("update: could not ask the localm tree at %s: %s", root, e)
        return None
    if r.returncode != 0:
        _warn("update: the localm tree at %s answered %s: %s", root, r.returncode,
              (r.stderr or "").strip()[-300:])
        return None
    return r.stdout


def torch_args(root: Path, backend: str, venv: Optional[Path] = None) -> Optional[str]:
    """What the setup of the tree at *root* installs PyTorch with for the
    llama.cpp *backend* on this machine in the environment *venv* (``python -m
    localm.hwdetect torch-args``): pip arguments, "" for no PyTorch, None when it
    cannot be asked."""
    from localm import selfcmd
    where = [str(venv)] if venv is not None else []
    out = _ask_tree(root, selfcmd.module_argv("localm.hwdetect", "torch-args", backend, *where))
    return None if out is None else (out.strip().splitlines() or [""])[-1].strip()


def comfy_info(root: Path) -> Optional[dict]:
    """The managed ComfyUI's PyTorch install arguments and pinned custom nodes
    the tree at *root* chooses on this machine, with the makers of its graphics and the
    name of its AMD card: ``{"torch": [args], "nodes": [[name, repo, commit]],
    "vendors": [...], "card": name}``, or None when it cannot be asked."""
    from localm import selfcmd
    out = _ask_tree(root, selfcmd.code_argv(_COMFY_INFO))
    if out is None:
        return None
    try:
        data = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


# ------------------------------ venv contents --------------------------------

def site_packages(venv: Path) -> Optional[Path]:
    """The site-packages folder of the venv at *venv*, or None."""
    win = venv / "Lib" / "site-packages"
    if win.is_dir():
        return win
    for p in sorted((venv / "lib").glob("python3*/site-packages")):
        return p
    return None


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def dist_infos(site: Path) -> list:
    """``(canonical name, version, folder name)`` of every ``*.dist-info`` folder in
    *site* whose metadata names both, two versions of one distribution included."""
    out: list = []
    try:
        infos = list(site.glob("*.dist-info"))
    except OSError:
        return out
    for d in infos:
        name = version = None
        try:
            with open(d / "METADATA", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        break
                    if line.startswith("Name:"):
                        name = line.split(":", 1)[1].strip()
                    elif line.startswith("Version:"):
                        version = line.split(":", 1)[1].strip()
        except OSError:
            continue
        if name and version:
            out.append((_canon(name), version, d.name))
    return out


def dists(site: Path) -> dict:
    """``{canonical name: {"dir", "version"}}`` for every distribution installed
    in *site* (:func:`dist_infos`)."""
    return {name: {"dir": folder, "version": version}
            for name, version, folder in dist_infos(site)}


def _packaging():
    try:
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement  # type: ignore
        from pip._vendor.packaging.version import InvalidVersion  # type: ignore
    return Requirement, InvalidVersion


def unsatisfied(reqs, installed: dict) -> list:
    """The requirement strings of *reqs* (markers evaluated for this machine)
    the distributions *installed* (from :func:`dists`) do not satisfy, each as
    ``"name have (wants spec)"``."""
    Requirement, InvalidVersion = _packaging()
    out = []
    for s in reqs:
        try:
            r = Requirement(s)
        except Exception:
            continue
        if r.marker is not None and not r.marker.evaluate({"extra": ""}):
            continue
        have = (installed.get(_canon(r.name)) or {}).get("version")
        if have is None:
            out.append(f"{r.name} missing (wants {r.specifier or 'any'})")
            continue
        if not r.specifier:
            continue
        try:
            ok = r.specifier.contains(have, prereleases=True)
        except InvalidVersion:
            ok = False
        if not ok:
            out.append(f"{r.name} {have} (wants {r.specifier})")
    return out


#: What the names of AMD's library packages begin with, one package per family of cards.
_AMD_LIBRARIES = "rocm-sdk-libraries-"


def other_amd_family(reqs, site: Path) -> list:
    """What :func:`unsatisfied` cannot see of AMD's PyTorch in *site*: one built for another
    family of cards than the library package among *reqs*, whose versions are the same."""
    from localm import hwdetect
    built = hwdetect.amd_torch_built_for(site)
    wanted = [_canon(re.split(r"[=<>;\s]", str(r))[0]) for r in reqs]
    return [f"torch for {hwdetect.AMD_ROCM_FAMILIES[built].series} cards"] if amd_libraries_left(
        wanted, built) else []


def amd_libraries_left(installed, built: str) -> list:
    """The AMD library packages among the names *installed* that are not for the family *built*."""
    from localm import hwdetect
    fam = hwdetect.AMD_ROCM_FAMILIES.get(built)
    own = {f"{_AMD_LIBRARIES}{f.lower()}" for f in (fam.win_torch, fam.linux_torch) if f} if fam else None
    return [n for n in installed if own and n.startswith(_AMD_LIBRARIES) and n not in own]


def amd_builds(venv: Path, wanted: list, locked: dict) -> tuple:
    """``(index, packages)``: those of *wanted*, ``(name, version)``, that AMD builds for each
    family of cards under one version (none beside AMD's packages per chip), and the index of
    the family that PyTorch in *venv* is for, which its package ``rocm`` or else its only
    library package names; "" when neither does. One that *locked* (``{(name, version): url}``)
    has from that index is left out on Windows, whose files a lock names."""
    from localm import hwdetect
    site = site_packages(venv) or venv
    names = [_canon(n) for n, _v in wanted]
    there = {*names, *dists(site)}
    if any(n.startswith("rocm-sdk-device-") for n in there):
        return "", []
    versions = {(dists(site).get("rocm") or {}).get("version"), *(v for n, v in wanted if _canon(n) == "rocm")}
    amd = [(w, url) for n, w in zip(names, wanted, strict=True) for url in [locked.get((n, w[1]), "")]
           if n == "rocm" or n.startswith("rocm-sdk-") or (n in hwdetect.TORCH_PIN_PACKAGES and (
               url.startswith(hwdetect._AMD_WHEELS) or w[1].partition("+rocm")[2] in versions - {None, ""}))]
    built = hwdetect.amd_torch_built_for(site)
    found = {hwdetect.amd_rocm_index(f) for f in ([built] if built else hwdetect.AMD_ROCM_FAMILIES)
             if built or any(n.startswith(_AMD_LIBRARIES) and not amd_libraries_left([n], f)
                             for n in there)} - {""}
    index = found.pop() if len(found) == 1 else ""
    return index, [w for w, url in amd if not index or sys.platform != "win32" or not url.startswith(index)]


def _requirements_in(args) -> list:
    """The requirement strings among pip install *args* (not options or their
    values)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in ("--find-links", "--index-url", "--extra-index-url", "-f", "-i"):
            skip = True
            continue
        if a.startswith("-") or a.startswith("."):
            continue
        out.append(a)
    return out


# ------------------------------ what is installed ----------------------------

def _home(home=None) -> Path:
    if home is not None:
        return Path(home)
    from localm.config import home_dir
    return home_dir()


def _sdcpp():
    """The module that installs the runtimes for pictures."""
    from localm.media.sdcpp import runtime
    return runtime


def _platform() -> Optional[str]:
    return _sdcpp().platform_key()


def _write_state(path: Path, state: dict) -> None:
    """Make the state file *path* hold *state*: all of it, or what it held
    before. A replace Windows refuses because another program holds the file is
    tried again. Raises OSError."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(state))
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(_REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == _REPLACE_TRIES - 1:
                    raise
                time.sleep(0.05)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as e:
            _warn("update: could not remove %s: %s", tmp, e)


def _read_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _runtime_entries(base: Path, marker: str, key: str) -> list:
    """``[(tag, item, mtime)]`` for every directory under *base* whose *marker*
    names a tag and an *item* (backend or build) matching the directory name
    ``<tag>-<item>``."""
    out = []
    try:
        dirs = [d for d in base.iterdir() if d.is_dir()]
    except OSError:
        return out
    for d in dirs:
        meta = _read_json(d / marker)
        if not meta:
            continue
        tag, item = meta.get("tag"), meta.get(key)
        if not isinstance(tag, str) or not isinstance(item, str) or d.name != f"{tag}-{item}":
            continue
        try:
            mtime = (d / marker).stat().st_mtime
        except OSError:
            continue
        out.append((tag, item, mtime))
    return out


def _current_tag(entries: list, preferred: Optional[str]) -> Optional[str]:
    """The tag in use: *preferred* (the installed tree's pin) when something is
    installed at it, else the tag of the most recently installed entry."""
    if not entries:
        return None
    if preferred and any(e[0] == preferred for e in entries):
        return preferred
    return max(entries, key=lambda e: e[2])[0]


def _new(name: str) -> dict:
    return {"name": name, "label": LABELS[name], "installed": False, "current": None,
            "target": None, "update": False, "check": False, "items": [], "kept": False,
            "stays": None, "note": None}


def _plan_tagged(name: str, staged: Optional[dict], installed_pin: Optional[dict],
                 base: Path, marker: str, key: str, plat: Optional[str],
                 failed: Optional[Callable] = None) -> dict:
    """*failed* ``(folder, tag)`` says whether the build *tag* did not work on this machine."""
    out = _new(name)
    entries = _runtime_entries(base, marker, key)
    current = _current_tag(entries, (installed_pin or {}).get("tag"))
    if current is None:
        return out
    items = sorted({e[1] for e in entries if e[0] == current})
    out.update(installed=True, current=current, items=items)
    if staged is None:
        out["note"] = f"this version does not use the {LABELS[name]}; it was left as it is"
        return out
    target = staged["tag"]
    out["target"] = target
    have = {e[1] for e in entries if e[0] == target}
    need = [i for i in items if i not in have]
    if not need:
        return out
    skipped = []
    todo = []
    for item in need:
        if (plat, item) not in staged["assets"]:
            skipped.append(f"{item}: this release ships no {item} build for this platform")
        elif failed and failed(base / f"{target}-{item}", target):
            skipped.append(f"{item}: it did not load on this machine before")
        else:
            todo.append(item)
    out["items"] = todo
    notes = []
    if todo:
        out["update"] = True
        notes.append(f"updates the {LABELS[name]} ({', '.join(todo)}) from {current} "
                     f"to {target}")
    if skipped:
        notes.append(f"left the {LABELS[name]} {current} as it is for "
                     + "; ".join(skipped))
    out["note"] = "; ".join(notes)
    return out


def _git_head(root: Path) -> Optional[str]:
    """The commit of the source tree at *root*
    (:func:`localm.media.source_archive.tree_commit`), or None."""
    from localm.media import source_archive
    return source_archive.tree_commit(root)


def comfy_root(home=None) -> Path:
    """Where the managed ComfyUI of the data dir *home* lives."""
    from localm.media import managed_comfy as mc
    return _home(home) / mc._INSTALL_DIRNAME


def _comfy_venv(root: Path) -> Path:
    return root / "venv"


def _comfy_installed(root: Path) -> bool:
    from localm.media import managed_comfy as mc
    return ((root / "main.py").is_file() and mc._venv_python_path(root).is_file()
            and (root / _COMFY_MARKER).is_file())


def keeps_intel_torch(version: str, torch_args, vendors) -> bool:
    """Whether an update leaves the installed PyTorch *version* as it is because it is
    Intel's build ("2.9.1+xpu"), Intel graphics are among the *vendors* of this PC, and
    *torch_args* (``managed_comfy_fresh.comfy_torch_install_args``) pins another maker's. Only a user's
    own ``comfy update --reinstall-requirements`` replaces it."""
    return (version.endswith("+xpu") and "intel" in vendors
            and any(str(a).startswith("torch==") and not str(a).endswith("+xpu")
                    for a in torch_args))


#: What is said about a PyTorch :func:`keeps_intel_torch` leaves in place.
INTEL_TORCH_SWITCH = ("it cannot use your {card}. To switch: localm comfy update "
                      "--reinstall-requirements (downloads several GB)")
INTEL_TORCH_STATUS = "{build}, made for Intel graphics; " + INTEL_TORCH_SWITCH
INTEL_TORCH_KEPT = ("kept the PyTorch of the managed ComfyUI ({build}, made for Intel graphics); "
                    + INTEL_TORCH_SWITCH)


def _comfy_extra_changes(tree: Path, root: Path) -> Optional[tuple]:
    """What of the managed ComfyUI at *root* differs from the pinned PyTorch
    and custom nodes the tree at *tree* chooses: a list of short descriptions, and the
    sentence about a PyTorch that stays (:func:`keeps_intel_torch`) or
    None. None when the tree cannot be asked."""
    info = comfy_info(tree)
    if info is None:
        return None
    out: list = []
    kept = None
    site = site_packages(_comfy_venv(root))
    torch = info.get("torch") or []
    pinned = [r for r in _requirements_in(torch) if "==" in r]
    if site is not None and pinned:
        installed = dists(site)
        build = (installed.get("torch") or {}).get("version") or ""
        if keeps_intel_torch(build, torch, info.get("vendors") or []):
            kept = INTEL_TORCH_KEPT.format(build=build, card=info.get("card") or "AMD Radeon")
        else:
            out += [f"PyTorch: {u}" for u in unsatisfied(pinned, installed) + other_amd_family(pinned, site)]
    for name, _repo, commit in info.get("nodes") or []:
        node = root / "custom_nodes" / str(name)
        if node.is_dir():
            head = _git_head(node)
            if head is not None and head != commit:
                out.append(f"custom node {name}: {head[:12]} (wants {str(commit)[:12]})")
    return out, kept


def plan_comfy(tree, *, home=None) -> dict:
    """The managed ComfyUI's entry of :func:`plan` for the tree at *tree*, as the
    disk is now."""
    tree = Path(tree)
    return _plan_comfy(staged_pins(tree)["comfyui"], _home(home), tree, True)


def _plan_comfy(staged: Optional[dict], home, tree: Path, deep: bool) -> dict:
    out = _new("comfyui")
    root = comfy_root(home)
    if not _comfy_installed(root):
        return out
    marker = _read_json(root / _COMFY_MARKER) or {}
    head = _git_head(root) or marker.get("commit")
    out.update(installed=True, current=head)
    if staged is None:
        out["note"] = "this version does not manage a ComfyUI; it was left as it is"
        return out
    out["target"] = staged["commit"]
    shown = f"ComfyUI {staged.get('version') or staged['commit'][:12]}"
    if not marker.get("comfyui_version"):
        if head != staged["commit"]:
            out["kept"] = True
            out["note"] = (f"kept the managed ComfyUI on the version you chose "
                           f"({str(head or '?')[:12]}); this release ships {shown}")
        return out
    if _git_head(root) is None:
        if head != staged["commit"]:
            out["note"] = (f"the managed ComfyUI has no recorded source commit, so it was left as it "
                           f"is; this release ships {shown} (to install it: localm comfy "
                           "remove, then localm comfy setup)")
        return out
    changes = []
    if head != staged["commit"]:
        changes.append(f"ComfyUI {marker.get('comfyui_version')} ({str(head)[:12]}) -> {shown}")
    if not deep:
        out["check"] = True
    else:
        extra = _comfy_extra_changes(tree, root)
        if extra is None:
            out["note"] = ("could not ask this release which PyTorch and custom nodes the "
                           "managed ComfyUI uses; they were left as they are")
        else:
            changes += extra[0]
            out.update(kept=extra[1] is not None, stays=extra[1], note=extra[1])
    if changes:
        out["update"] = True
        out["items"] = changes
        out["note"] = "updates the managed ComfyUI: " + ", ".join(changes) + (
            "; " + out["note"] if out["note"] else "")
    return out


def _llama_backend(installed_root: Path) -> Optional[str]:
    from localm import _apply_update as au
    from localm.setup_llama.runtime_dir import _provisioned_backend
    return _provisioned_backend(Path(installed_root) / au.RUNTIME_LIB)


def torch_step(tree: Path, spec: str) -> tuple:
    """The requirements and ``uv pip`` argv lists (without the uv executable)
    of the PyTorch step setup runs for the torch-args *spec* in the tree at
    *tree*: ``(requirements, commands, wheel_line)``. ``wheel_line`` is the
    ``--torch-backend`` value (``cu126``, ``rocm6.2``, ...) or None. The commands
    install the project's dependencies and these extras from ``pyproject.toml``
    and leave the project and ``Scripts/localm.exe`` as they are, so they can run
    while that launcher is the running program. See
    test_the_pytorch_step_leaves_the_project_alone."""
    if spec.strip() == "-e .[gpu]":
        return (_extras(tree, ["gpu", "audio"]),
                [["pip", "install", "-p", ".venv", "-r", "pyproject.toml",
                  "--extra", "gpu", "--extra", "audio"]], None)
    args = shlex.split(spec, posix=True)
    line = None
    for a in args:
        if a.startswith("--torch-backend="):
            line = a.split("=", 1)[1]
    from localm.hwdetect import TORCH_PINS_FILE
    coupled = [str(r) for r in (_literals(tree / "localm" / "hwdetect.py",
                                          {"TORCH_COUPLED_REQUIREMENTS"})
                                .get("TORCH_COUPLED_REQUIREMENTS") or ())]
    commands = [["pip", "install", "-p", ".venv", *args],
                ["pip", "install", "-p", ".venv", "-r", "pyproject.toml",
                 "--extra", "hf", "--extra", "audio", *coupled, "-c", TORCH_PINS_FILE]]
    return (_requirements_in(args) + _extras(tree, ["hf", "audio"]) + coupled, commands, line)


def _local_label(version: str) -> Optional[str]:
    return version.split("+", 1)[1] if "+" in version else None


def _family(label: Optional[str]) -> Optional[str]:
    m = re.match(r"[a-z]+", label or "")
    return m.group(0) if m else None


def _torch_req_label(reqs) -> Optional[str]:
    """The local version label of an exact ``torch==`` requirement in *reqs*."""
    for r in reqs:
        m = re.match(r"\s*torch\s*==\s*([^\s;]+)", r)
        if m:
            return _local_label(m.group(1))
    return None


def torch_labels(tree: Path) -> set:
    """The local version labels (``cu126``, ``rocm7.13.0``, ...) of the PyTorch
    builds the setup of the tree at *tree* installs from any of its wheel
    sources, read as text."""
    hw = _literals(tree / "localm" / "hwdetect.py", {"_TORCH_BACKEND", "_AMD_ROCM_WIN_TORCH"})
    out = {str(v) for v in (hw.get("_TORCH_BACKEND") or {}).values()}
    for req in [str(hw.get("_AMD_ROCM_WIN_TORCH") or "")] + _extras(tree, ["gpu"]):
        label = _torch_req_label([req])
        if label:
            out.add(label)
    return out


def _describe_torch(installed: dict) -> str:
    parts = [f"{n} {installed[n]['version']}" for n in ("torch", "transformers")
             if n in installed]
    return ", ".join(parts)


def plan_torch_for_card(root: Path, backend: Optional[str] = None,
                        new_maker: bool = True) -> dict:
    """The plan (:func:`plan`) that brings the PyTorch stack of the install at *root* to
    the one for the card of this machine, with *new_maker* also from another maker's, beside
    the *backend* runtime (default the installed one). ``wanted`` is the label of the new
    build."""
    return _plan_torch(Path(root), Path(root), True, new_maker=new_maker, backend=backend)


def _newer_cuda_line_works(label: Optional[str], line: str) -> bool:
    """Whether the installed CUDA build *label* ("cu130") is of the newer line, the wanted
    *line* is not, and the installed one has code for a card of this machine."""
    from localm import hwdetect
    have, wanted = (int(x[2:]) if x and re.fullmatch(r"cu\d+", x) else 0 for x in (label, line))
    return (0 < wanted < hwdetect._CUDA_BLACKWELL_FIRST_LINE <= have
            and not hwdetect.cuda_line_unfit(have, wanted))


def _plan_torch(tree: Path, installed_root: Path, deep: bool, new_maker: bool = False,
                backend: Optional[str] = None) -> dict:
    """The PyTorch stack's plan. The installed torch counts as the one setup
    installed when its build label is one either tree's setup installs from
    its wheel sources (:func:`torch_labels`), or, against an exact pin, a build
    of the pin's family; any other build is the user's and is kept, and so is one for
    another maker's cards unless *new_maker*, with which a missing one is installed too: every
    setup installs it with the runtime of a card and leaves it out for the processor."""
    out = _new("pytorch")
    site = site_packages(Path(installed_root) / ".venv")
    if site is None:
        return out
    installed = dists(site)
    there = "torch" in installed
    if not there and not new_maker:
        return out
    out.update(installed=there, current=_describe_torch(installed) if there else None)
    if not deep:
        out["check"] = True
        return out
    backend = backend or _llama_backend(installed_root)
    if not backend:
        return out
    spec = torch_args(tree, backend, Path(installed_root) / ".venv")
    if spec is None:
        out["note"] = ("could not ask this release which PyTorch it installs here; the "
                       "PyTorch stack was left as it is")
        return out
    if not spec:
        return out
    reqs, commands, line = torch_step(tree, spec)
    have = installed["torch"]["version"] if there else ""
    label = _local_label(have)
    wanted = out["wanted"] = line or _torch_req_label(reqs)
    known = torch_labels(tree) | torch_labels(Path(installed_root))
    ours = not there or label is not None and (label in known or (
        line is None and wanted is not None and _family(label) == _family(wanted)))
    if not ours or (not new_maker and wanted and _family(label) != _family(wanted)):
        if wanted and label != wanted:
            out["kept"] = True
            out["note"] = (f"kept your PyTorch {have}; this release installs the "
                           f"{wanted} build for the {backend} runtime")
        return out
    problems = unsatisfied(reqs, installed) + other_amd_family(reqs, site)
    if there and line and label != line and not _newer_cuda_line_works(label, line):
        problems.append(f"torch {have} (wants the {line} build)")
    if not problems:
        return out
    out.update(update=True, target=spec, items=commands)
    out["note"] = "updates the PyTorch stack: " + ", ".join(problems)
    return out


def _plan_uv(staged: Optional[str], installed_root: Path) -> dict:
    from localm import uv_tool
    out = _new("uv")
    contained = uv_tool.contained_uv(installed_root)
    if contained is None:
        found = uv_tool.find_uv(installed_root)
        if found and staged:
            version = uv_tool.uv_version(found)
            if version and version != staged:
                out["kept"] = True
                out["note"] = (f"kept your own uv {version} ({found}); this release pins "
                               f"uv {staged}")
        return out
    version = uv_tool.uv_version(contained)
    out.update(installed=True, current=version, target=staged)
    if not staged or version == staged:
        return out
    if version is None:
        out["note"] = (f"updates the uv in {contained.parent}, which does not report its "
                       f"version, to uv {staged}")
    else:
        out["note"] = f"updates the uv inside localm from {version} to {staged}"
    out["update"] = True
    return out


def plan(staged_root, installed_root, *, home=None, deep: bool = True,
         new_maker: bool = False) -> list:
    """What applying the tree at *staged_root* over the install at
    *installed_root* (data dir *home*, default the configured one) must do to
    each component, in :data:`ORDER`: a list of ``{"name", "label",
    "installed", "current", "target", "update", "check", "items", "kept",
    "stays", "note"}``.

    ``update`` is True only for an installed component whose installed version
    differs from the staged tree's pin and that the user did not choose
    themselves (``kept`` True, named in ``note``). ``items`` are the sd.cpp
    backends or KoboldCpp builds to install, the PyTorch step's argv lists, or
    the ComfyUI changes. ``stays`` is the sentence about a part of an updated
    component that is left as it is, or None (:func:`remarks`). ``note`` is a
    one-line, user-facing sentence for the update summary, or None.

    The PyTorch stack and the managed ComfyUI's PyTorch and custom nodes are
    decided by running the staged tree's own code (:func:`_ask_tree`); with
    *deep* False that is skipped and ``check`` is True for an installed one,
    meaning only :func:`finish_pending` can tell. *new_maker*: PyTorch may change to the
    build for another maker's cards. Never raises: a component
    that cannot be read is reported in its note and not updated."""
    staged_root, installed_root = Path(staged_root), Path(installed_root)
    staged = staged_pins(staged_root)
    installed = staged_pins(installed_root)
    home = _home(home)
    plat = _platform()
    makers = {
        "pytorch": lambda: _plan_torch(staged_root, installed_root, deep, new_maker),
        "sdcpp": lambda: _plan_tagged(
            "sdcpp", staged["sdcpp"], installed["sdcpp"], home / "runtimes" / "sdcpp",
            _SDCPP_MARKER, "backend", plat, failed=_sdcpp().failed_before),
        "koboldcpp": lambda: _plan_tagged(
            "koboldcpp", staged["koboldcpp"], installed["koboldcpp"],
            home / "runtimes" / "koboldcpp", _KOBOLD_MARKER, "build", plat),
        "comfyui": lambda: _plan_comfy(staged["comfyui"], home, staged_root, deep),
        "uv": lambda: _plan_uv(staged["uv"], installed_root),
    }
    out = []
    for name in ORDER:
        try:
            out.append(makers[name]())
        except Exception as e:
            _warn("update: could not compare the installed %s with the release's pin: %s",
                  LABELS[name], e)
            p = _new(name)
            p["note"] = (f"could not compare the installed {LABELS[name]} with this "
                         f"release's pin ({e}); it was left as it is")
            out.append(p)
    return out


def summary(plans) -> Optional[str]:
    """The notes of *plans* as one line, or None when none has one."""
    notes = [p["note"] for p in plans or [] if p.get("note")]
    return "; ".join(notes) or None


def remarks(plans) -> list:
    """What to say about *plans* besides the updates they make: the note of each one that
    updates nothing, and what another leaves in place (its ``stays``)."""
    said = [p.get("stays") if p["update"] else p["note"] for p in plans]
    return [s for s in said if s]


def needs_finish(plans) -> bool:
    """Whether *plans* (from :func:`plan`) leave anything for
    :func:`finish_pending`: a component to update or one only it can decide."""
    return any(p["update"] or p.get("check") for p in plans)


# ------------------------------ who holds them -------------------------------

def _running_in(folder: Path) -> Optional[list]:
    from localm import install_manifest
    if not folder.is_dir():
        return []
    return install_manifest.running_from([folder])


def blockers(plans, installed_root) -> list:
    """Processes that keep a component of *plans* from being updated and that
    the update does not stop: a uv running from inside the install. ``[{"pid",
    "name"}]``."""
    out = []
    for p in plans:
        if p["name"] == "uv" and p["update"]:
            for pid, exe in _running_in(Path(installed_root) / ".uv") or []:
                out.append({"pid": pid, "name": f"uv ({exe})"})
    return out


def _stop_comfy(root: Path, say: Callable) -> list:
    """Stop every process running the managed ComfyUI at *root* (its venv's
    Python, and whatever that started). Returns the holders left as ``[{"pid",
    "name"}]``."""
    import time

    from localm import install_manifest, updater_runtime
    if not root.is_dir():
        return []
    procs = install_manifest.list_processes() or []
    found = install_manifest.running_from([root], procs=procs)
    if not found:
        return []
    by_pid = {p[0]: p for p in procs}
    starts = {p[0]: p[3] for p in procs}
    deadline = time.monotonic() + _STOP_WAIT_S
    left = []
    for pid, _exe in found:
        if pid not in by_pid:
            continue
        say(f"Stopping the managed ComfyUI (pid {pid})...")
        left += updater_runtime._stop_tree(install_manifest.descendants(by_pid, pid), deadline,
                                           starts)
    return [{"pid": pid, "name": "the managed ComfyUI"} for pid in left]


def _torch_folders(installed_root: Path) -> list:
    """The folders with the PyTorch stack's native libraries of the install."""
    site = site_packages(installed_root / ".venv")
    if site is None:
        return []
    return [d for d in [site / rel for rel in _TORCH_HELD] + sorted(site.glob(_TORCH_HELD_GLOB))
            if d.is_dir()]


def torch_holders(installed_root: Path) -> list:
    """The processes that hold the PyTorch stack (``updater_runtime.holders``)."""
    return [h for d in _torch_folders(installed_root) for h in _runtime().holders(d)]


def _stop_torch_holders(installed_root: Path, say: Callable) -> list:
    """Stop this install's own processes that hold the PyTorch stack's native
    libraries (``updater_runtime.stop_own_holders``). Returns the holders left."""
    return [h for d in _torch_folders(installed_root)
            for h in _runtime().stop_own_holders(d, installed_root, say=say)]


# ------------------------------ pending marker -------------------------------

def _updates_dir(create: bool = True) -> Path:
    from localm import updater
    return updater._updates_dir(create=create)


def write_pending(plans, *, root, version: str, repair: bool = False,
                  new_maker: bool = False) -> None:
    """Record that the components of *plans* (:func:`needs_finish`) must be
    finished in the install at *root*, for :func:`finish_pending`; *repair*
    marks a repair of the installed version (a failure rolls nothing back),
    *new_maker* as in :func:`plan`. Raises OSError."""
    data = {"root": str(Path(root).resolve()), "version": version, "new_maker": new_maker,
            "components": [p["name"] for p in plans if p["update"] or p.get("check")],
            "repair": bool(repair)}
    path = _updates_dir() / PENDING_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def read_pending() -> Optional[dict]:
    """The pending component update, or None. A marker that cannot be parsed is
    reported in the log and treated as none."""
    path = _updates_dir(create=False) / PENDING_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as e:
        _warn("update: ignoring an unreadable pending component update %s: %s", path, e)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("components"), list):
        return None
    return data


def clear_pending() -> None:
    try:
        (_updates_dir(create=False) / PENDING_FILE).unlink()
    except FileNotFoundError:
        pass


def _replace_json(path: Path, obj) -> None:
    """Write *obj* as JSON to *path*: it holds all of it, or what it held before. A
    swap another program refuses for a moment is tried again for one second.
    Raises OSError."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj))
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
    finally:
        try:
            tmp.unlink()
        except OSError:
            # Gone after the swap; else left behind, and written over next time.
            pass


def _write_status(status: dict, root: Optional[Path] = None,
                  version: Optional[str] = None) -> None:
    import time
    status = dict(status, root=str(Path(root).resolve()) if root else None, version=version,
                  at=time.time())
    try:
        _replace_json(_updates_dir() / STATUS_FILE, status)
    except OSError as e:
        _warn("update: could not record the component update result: %s", e)


def _mark_checked(root: Path, version: Optional[str]) -> None:
    """Record that every component of the install at *root*, at *version*, is
    at its pins (or kept by the user's choice): in :data:`CHECKED_FILE`, or,
    when the session mode allows no automatic write
    (``audit.automatic_write_allowed("server")`` False, as in privacy mode),
    only in this process, without writing or creating anything on disk."""
    from localm import audit
    resolved = str(Path(root).resolve())
    if not audit.automatic_write_allowed("server"):
        _checked_in_process.add((resolved, version))
        return
    try:
        (_updates_dir() / CHECKED_FILE).write_text(json.dumps(
            {"root": resolved, "version": version}), encoding="utf-8")
    except OSError as e:
        _warn("update: could not record the component check: %s", e)


def _is_checked(root: Path, version: Optional[str]) -> bool:
    """Whether :func:`_mark_checked` recorded the install at *root* at
    *version*, in this process or in :data:`CHECKED_FILE`. False for an empty
    *version*."""
    if not version:
        return False
    resolved = str(Path(root).resolve())
    if (resolved, version) in _checked_in_process:
        return True
    data = _read_json(_updates_dir(create=False) / CHECKED_FILE) or {}
    return data.get("version") == version and data.get("root") == resolved


def last_status() -> Optional[dict]:
    """The result of the last :func:`finish_pending` that changed or tried to
    change something, or None."""
    return _read_json(_updates_dir(create=False) / STATUS_FILE)


def catch_up(root=None, *, repair: bool = False) -> Optional[list]:
    """Record a pending component update when none is pending and a component
    installed for the install at *root* (default the running install) is not
    at the pin that install's own release ships (:func:`plan` of the install
    against itself); *repair* marks it as in :func:`write_pending`. Returns the
    plans when it recorded one, else None. Raises OSError when the marker cannot
    be written.

    Checks once per install root and version: after the components were found
    at their pins (:func:`finish_pending` or this check) it returns None at
    once; when the session mode allows no automatic write that is recorded in
    this process only (:func:`_mark_checked`), so each new process checks
    again. After a failed attempt it waits :data:`RETRY_AFTER_S` seconds before
    trying again."""
    import time

    from localm import _version, updater
    root = Path(root) if root else updater.repo_root()
    if read_pending() is not None:
        return None
    version = _version.read_version()
    if _is_checked(root, version):
        return None
    last = last_status() or {}
    if (last.get("state") in ("failed", "waiting") and last.get("version") == version
            and last.get("root") == str(root.resolve())
            and time.time() - float(last.get("at") or 0) < RETRY_AFTER_S):
        return None
    plans = plan(root, root)
    if not any(p["update"] for p in plans):
        _mark_checked(root, version)
        return None
    write_pending(plans, root=root, version=version, repair=repair)
    return plans


# ------------------------------ snapshot / restore ---------------------------

def snapshot_dir(backup_dir) -> Path:
    """Where the update whose backup is *backup_dir* keeps the components it
    replaced: a sibling ``<backup_dir>-components``."""
    backup_dir = Path(backup_dir)
    return backup_dir.with_name(backup_dir.name + "-components")


def _venv_copy_path(venv: Path, dest: Path, kind: str = "") -> Path:
    """Where the snapshot *dest* keeps its copy of the venv at *venv*: a folder
    beside the venv (same volume, so its files are hard links). *kind* ``"deps"``
    names the copy :data:`DEPS` keeps, apart from the PyTorch one."""
    return venv.parent / (f".{venv.name}-{dest.name}" + (f"-{kind}" if kind else ""))


def _long(path: Path) -> Path:
    """*path* in the form that reaches a file deeper than 260 characters on
    Windows. Standard library only: the standalone rollback loads this module by
    file path with no ``localm`` to import. See
    test_the_standalone_rollback_runs_when_localm_cannot_be_imported."""
    path = Path(os.path.abspath(path))
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        text = str(path)
        return Path("\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text)
    return path


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_owner(copy: Path) -> Optional[str]:
    """The snapshot folder a venv copy at *copy* belongs to (from its
    ``COPY_MARKER``), or None when *copy* is not a venv copy this module made."""
    try:
        return (copy / COPY_MARKER).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _own_copy(info: Optional[dict], src: Path) -> Optional[Path]:
    """The venv copy named by the snapshot entry *info* of the snapshot *src*,
    only when that folder is one :func:`_clone_venv` made for *src*: its name is
    ``.<venv>-<src name>`` and its marker names *src*. None otherwise."""
    raw = (info or {}).get("venv_copy")
    if not raw:
        return None
    copy = Path(str(raw))
    if not copy.name.startswith(".") or not (copy.name.endswith(f"-{src.name}")
                                             or copy.name.endswith(f"-{src.name}-deps")):
        return None
    try:
        owner = _copy_owner(copy)
        return copy if owner and Path(owner).resolve() == src.resolve() else None
    except OSError:
        return None


def _delete_venv_copy(copy: Path, venv: Path) -> None:
    """Delete *copy*, a copy of the venv *venv* made of hard links. On Windows a file a
    running process has loaded cannot be deleted under any of its names: it is moved
    into the folder :func:`_clear_moved_aside` empties. Raises OSError."""
    aside = _long(_move_aside_dir(venv)) / uuid.uuid4().hex

    def move_loaded(function, path, error) -> None:
        if os.name != "nt" or function is not os.unlink or not isinstance(error, PermissionError):
            raise error
        aside.mkdir(parents=True, exist_ok=True)
        os.replace(path, aside / f"{uuid.uuid4().hex}-{os.path.basename(path)}")

    shutil.rmtree(_long(copy), onexc=move_loaded)


def _clone_venv(venv: Path, copy: Path, owner: Path) -> None:
    """Recreate every file of *venv* in *copy* (replaced first) as a hard link,
    or a copy where a link cannot be made, and mark *copy* as belonging to the
    snapshot *owner*. Raises OSError."""
    venv, copy = _long(venv), _long(copy)
    if copy.exists():
        _delete_venv_copy(copy, venv)
    copy.mkdir(parents=True)
    (copy / COPY_MARKER).write_text(str(owner.resolve()), encoding="utf-8")
    for dirpath, _dirnames, filenames in os.walk(venv):
        rel = os.path.relpath(dirpath, venv)
        target = copy / rel if rel != "." else copy
        target.mkdir(parents=True, exist_ok=True)
        for f in filenames:
            _link(Path(dirpath) / f, target / f)


def record_rows(site: Path, dist_dir: str) -> list:
    """The rows ``[path relative to *site*, hash, size]`` of the RECORD of the
    distribution *dist_dir*; hash and size may be empty or missing. Raises OSError
    when there is no RECORD and ValueError when it cannot be decoded."""
    import csv
    with open(site / dist_dir / "RECORD", encoding="utf-8", newline="") as fh:
        return [row for row in csv.reader(fh) if row]


def _record(site: Path, dist_dir: str) -> list:
    """The paths, relative to *site*, of the distribution *dist_dir*'s files."""
    try:
        return [row[0] for row in record_rows(site, dist_dir)]
    except OSError:
        return []


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _same_file(a: Path, b: Path) -> bool:
    """Whether *a* and *b* are one file or hold the same bytes. False when
    either cannot be read."""
    try:
        if os.path.samefile(a, b):
            return True
        if a.stat().st_size != b.stat().st_size:
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca, cb = fa.read(1 << 20), fb.read(1 << 20)
                if ca != cb:
                    return False
                if not ca:
                    return True
    except OSError:
        return False


def venv_changes(copy: Path, venv: Path, *, own: bool = False) -> Optional[list]:
    """The canonical names of the distributions whose installed version in
    *venv* differs from the one kept in *copy* (by :func:`_clone_venv`), added
    or removed ones included; the install's own package only with *own*. None
    when either side's packages cannot be found."""
    site_now, site_was = site_packages(venv), site_packages(copy)
    if site_now is None or site_was is None:
        return None
    now, was = dists(site_now), dists(site_was)
    return [name for name in sorted(set(now) | set(was))
            if (own or name not in _OWN_DISTS)
            and (now.get(name) or {}).get("dir") != (was.get(name) or {}).get("dir")]


# The folder beside a venv that a venv restore moves replaced files into
# before deleting them (a file a running process has loaded can be moved,
# not deleted).
_MOVED_ASIDE = ".localm-replaced"


def _move_aside_dir(venv: Path) -> Path:
    return venv.parent / f"{venv.name}{_MOVED_ASIDE}"


def _clear_moved_aside(venv: Path) -> bool:
    """Delete what earlier venv restores moved aside; a file still in use is
    left for the next one. Nothing is deleted while the journal of
    :func:`move_replaced_aside` names a file that is neither put back nor
    replaced, or cannot be read. Returns whether the folder is gone."""
    d = _move_aside_dir(venv)
    if not d.is_dir():
        return True
    try:
        if aside_open(venv):
            return False
    except OSError:
        return False
    shutil.rmtree(d, ignore_errors=True)
    return not d.exists()


def _restore_venv(copy: Path, venv: Path, *, own: bool = False, only=None,
                  force: bool = False) -> list:
    """Put back, in *venv*, every distribution whose installed version differs
    from the one kept in *copy* (by :func:`_clone_venv`), removing ones added
    since, or only those of them named in *only*: the changed distributions'
    files are moved aside, then the kept ones' files are put back, so a file
    two distributions share ends up restored. A file both versions hold with
    the same bytes is left in place. The install's own package (its install
    record, entry points and editable path file) is restored only with *own*.
    A folder left empty is removed. Nothing outside *venv* is touched.

    A file is moved aside (``<venv>.localm-replaced``, deleted afterwards),
    never deleted in place, so a module a running process has loaded (this
    one included) can be replaced. When a file cannot be moved, every file
    already moved is moved back and the restore is refused with nothing
    changed. With *force* every distribution named in *only* is restored whether
    its installed version differs or not (a half-made install of the same
    version included), and the files that a newer version left in folders only
    that distribution owns are removed. Returns the failures."""
    shown, shown_copy = venv, copy
    venv, copy = _long(venv), _long(copy)
    site_now, site_was = site_packages(venv), site_packages(copy)
    changed = venv_changes(copy, venv, own=own)
    if site_now is None or site_was is None or changed is None:
        return [f"could not find the packages of {shown} or of its copy {shown_copy}"]
    now, was = dists(site_now), dists(site_was)
    if only is not None:
        wanted = {_canon(n) for n in only}
        if force:
            changed = sorted(n for n in wanted if n in now or n in was)
        else:
            changed = [n for n in changed if n in wanted]
    copy_r, venv_r = copy.resolve(), venv.resolve()
    keep = {}
    for name in changed:
        if name in was:
            listed = [site_was / rel for rel in _record(site_was, was[name]["dir"])]
            listed += [f for f in (site_was / was[name]["dir"]).rglob("*") if f.is_file()]
            for src in listed:
                if _inside(src, copy) and src.is_file():
                    keep[(venv_r / src.resolve().relative_to(copy_r))] = src
    unchanged, remove = set(), {}
    for name in changed:
        if name in now:
            for rel in _record(site_now, now[name]["dir"]):
                p = site_now / rel
                if not (_inside(p, venv) and p.is_file()):
                    continue
                pr = p.resolve()
                kept = keep.get(pr)
                if kept is not None and (pr in unchanged or _same_file(p, kept)):
                    unchanged.add(pr)
                    continue
                remove[pr] = rel
    remove.update({dst: str(dst.relative_to(venv_r)) for dst in keep
                   if dst not in unchanged and dst not in remove and dst.exists()})
    aside = _move_aside_dir(venv) / uuid.uuid4().hex
    moved = []
    try:
        for pr in remove:
            target = aside / f"{len(moved)}-{pr.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(pr, target)
            moved.append((pr, target))
    except OSError as e:
        back = []
        for pr, target in reversed(moved):
            try:
                os.replace(target, pr)
            except OSError as be:
                back.append(f"{pr}: {be}")
        if back:
            return [f"{shown}: a file could not be replaced ({e}) AND putting the moved files "
                    "back failed: " + "; ".join(back[:5])]
        return [f"{shown}: not restored, a file is in use ({e}); nothing was changed. Close "
                "every localm process and run the rollback again"]
    errors = []
    for name in changed:
        if name in now:
            folder = site_now / now[name]["dir"]
            if force and name in was and now[name]["dir"] == was[name]["dir"]:
                for f in [f for f in folder.rglob("*") if f.is_file() and f.resolve() not in keep]:
                    try:
                        f.unlink()
                    except OSError as e:
                        errors.append(f"remove {f.name}: {e}")
            else:
                shutil.rmtree(folder, ignore_errors=True)
    for dst, src in keep.items():
        if dst in unchanged:
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            _link(src, dst)
        except OSError as e:
            errors.append(f"restore {dst.relative_to(venv_r)}: {e}")
    for pr, _target in moved:
        d = pr.parent
        while d != venv_r and venv_r in d.parents:
            try:
                if [e.name for e in d.iterdir()] == ["__pycache__"]:
                    shutil.rmtree(d / "__pycache__", ignore_errors=True)
                d.rmdir()
            except OSError:
                break
            d = d.parent
    if force:
        errors += _remove_new_files(site_now, [n for n in changed if n in was], was, site_was)
    _clear_moved_aside(venv)
    return [f"{shown}: " + "; ".join(errors[:5])] if errors else []


def _remove_new_files(site: Path, names: list, was: dict, site_was: Path) -> list:
    """Delete, in the top-level folders of *site* that only the distributions *names*
    own, the files those distributions' restored records (``was``, in *site_was*) do
    not list: what an install of another version left there before it was ended.
    Compiled files stay. Returns one line for each file that could not be deleted."""
    def norm(rel: str) -> str:
        rel = posixpath.normpath(rel.replace("\\", "/"))
        return rel.lower() if os.name == "nt" else rel

    def tops(rels) -> set:
        return {r.split("/")[0] for r in rels if "/" in r and not r.startswith("../")}

    listed = {n: {norm(r) for r in _record(site_was, was[n]["dir"])} for n in names}
    others: set = set()
    for dname, info in dists(site).items():
        if dname not in listed:
            others |= tops(norm(r) for r in _record(site, info["dir"]))
    errors = []
    for rels in listed.values():
        for top in sorted(tops(rels) - others):
            if top.endswith(".dist-info") or top == "__pycache__":
                continue
            folder = site / top
            for current, _dirs, files in os.walk(folder):
                for fname in files:
                    path = Path(current) / fname
                    rel = norm(path.relative_to(site).as_posix())
                    if rel in rels or "__pycache__" in rel.split("/"):
                        continue
                    try:
                        path.unlink()
                    except OSError as e:
                        errors.append(f"{path}: {e}")
            for current, _dirs, _files in os.walk(folder, topdown=False):
                try:
                    os.rmdir(current)
                except OSError:
                    pass
    return errors


_JOURNAL = "journal.jsonl"
_PYTHONS = re.compile(r"(?:Scripts|bin)/pythonw?[0-9.]*(?:\.exe)?", re.I)
#: The folders of the aside folder that hold files :func:`move_replaced_aside` moved.
_ASIDE_PREFIX = "repair-"


def _journal_path(venv: Path) -> Path:
    return _move_aside_dir(venv) / _JOURNAL


def _journal_write(venv: Path, entry: dict) -> None:
    """Append *entry* to the journal of the files moved aside out of *venv* and flush
    it to disk. Raises OSError."""
    path = _journal_path(venv)
    _long(path.parent).mkdir(parents=True, exist_ok=True)
    with open(_long(path), "ab") as fh:
        fh.write((json.dumps(entry) + "\n").encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())


#: The end of the name a command program is copied to before the original is moved aside.
_TMP_SUFFIX = ".localm-new"
_CUT_MOVE = re.compile(r'"move": \["((?:[^"\\]|\\.)*)", "((?:[^"\\]|\\.)*)"')


def aside_state(venv: Path) -> dict:
    """What the journal of the files moved out of *venv* says is still open (since the
    last ``back`` or ``synced`` line): ``{"moves": [(original, where it was moved to)],
    "dists": [canonical names of the distributions a reinstall replaces], "copy": the
    kept copy of the venv, "snapshot": the snapshot that holds it, "tmps": the temporary
    copies of command programs that may be left beside them, "displaced": files a put
    back moved aside to make room, "cut": the last line was cut off}``. A last line that is cut off is read as far as it goes: a move whose two paths
    are there is listed, one whose paths are not leaves the files of the aside folder that
    no line names to :func:`_orphans`. Raises OSError when the journal cannot be read or has a damaged line
    before the last."""
    try:
        with open(_long(_journal_path(venv)), encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except FileNotFoundError:
        return {"moves": [], "dists": [], "copy": "", "snapshot": "", "tmps": [], "cut": False,
                "displaced": []}
    except (OSError, ValueError) as e:
        raise OSError(f"the journal {_journal_path(venv)} cannot be read: {e}") from e
    state = {"moves": [], "dists": [], "copy": "", "snapshot": "", "tmps": [], "cut": False,
             "displaced": []}
    for n, line in enumerate(lines):
        try:
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError("not an entry")
        except (ValueError, RecursionError) as e:
            if n != len(lines) - 1:
                raise OSError(f"the journal {_journal_path(venv)} is damaged at line {n + 1}: {e}") from e
            state["cut"] = True
            cut = _CUT_MOVE.search(line)
            if cut:
                try:
                    paths = [json.loads(f'"{g}"') for g in cut.groups()]
                except (ValueError, RecursionError):
                    continue
                _add_move(state, venv, *paths)
            continue
        move = entry.get("move")
        if isinstance(move, list) and len(move) == 2 and all(isinstance(m, str) for m in move):
            _add_move(state, venv, move[0], move[1])
        elif isinstance(entry.get("displaced"), str):
            if not _inside(Path(entry["displaced"]), _move_aside_dir(venv)):
                raise OSError(f"the journal {_journal_path(venv)} names a file outside the aside "
                              f"folder: {entry['displaced'][:200]}")
            state["displaced"].append(entry["displaced"])
        elif isinstance(entry.get("tmp"), str):
            _confine_tmp(venv, entry["tmp"])
            state["tmps"].append(entry["tmp"])
        elif isinstance(entry.get("dist"), str):
            state["dists"].append(entry["dist"])
        elif isinstance(entry.get("copy"), str):
            _confine_copy(venv, entry["copy"], str(entry.get("snapshot") or ""))
            state["copy"], state["snapshot"] = entry["copy"], str(entry.get("snapshot") or "")
        elif entry.get("end") in ("back", "synced"):
            state["moves"].clear()
            state["dists"].clear()
            state["tmps"].clear()
            state["displaced"].clear()
    return state


def _confine_move(venv: Path, original: str, aside: str) -> None:
    """Raise OSError unless the journal's *original* is in *venv* and *aside* in the
    folder of :func:`move_replaced_aside`: a journal that names anything else is not one
    this module wrote."""
    aside_dir = _move_aside_dir(venv)
    if not (_inside(Path(original), venv) and Path(original).resolve() != venv.resolve()
            and _inside(Path(aside), aside_dir) and Path(aside).resolve() != aside_dir.resolve()):
        raise OSError(f"the journal {_journal_path(venv)} names a file outside the venv: "
                      f"{original[:200]} -> {aside[:200]}")


def _add_move(state: dict, venv: Path, original: str, aside: str) -> None:
    """Add the journal's move of *original* to *aside* to *state*, the only way a move
    gets in. Raises OSError as :func:`_confine_move` does."""
    _confine_move(venv, original, aside)
    state["moves"].append((original, aside))


def _confine_tmp(venv: Path, tmp: str) -> None:
    """Raise OSError unless the journal's *tmp* is a temporary copy in *venv*."""
    if not (_inside(Path(tmp), venv) and tmp.endswith(_TMP_SUFFIX)):
        raise OSError(f"the journal {_journal_path(venv)} names a temporary file that is not "
                      f"one of the venv: {tmp[:200]}")


def _confine_copy(venv: Path, copy: str, snapshot: str) -> None:
    """Raise OSError unless the journal's *copy* of the venv is the folder beside *venv*
    that :func:`_venv_copy_path` makes, and its *snapshot* (empty for none) the one that
    folder is named for."""
    path = Path(copy)
    if path.parent != venv.parent or not path.name.startswith(f".{venv.name}-"):
        raise OSError(f"the journal {_journal_path(venv)} names a copy of the venv that is "
                      f"not beside it: {copy[:200]}")
    if snapshot and _venv_copy_path(venv, Path(snapshot), "deps") != path:
        raise OSError(f"the journal {_journal_path(venv)} names a snapshot that the copy of "
                      f"the venv was not made for: {snapshot[:200]}")


def aside_pending(venv: Path) -> list:
    """``[(original, where it was moved to)]``: the files :func:`move_replaced_aside`
    moved out of *venv* that the journal (``<venv>.localm-replaced/journal.jsonl``) does
    not yet call put back (:func:`replay_aside`) or replaced (:func:`settle_aside`).
    Raises OSError as :func:`aside_state` does."""
    return aside_state(venv)["moves"]


def aside_open(venv: Path) -> bool:
    """Whether the journal of *venv* still has a move, a temporary copy or a reinstall
    that is neither put back nor settled. Raises OSError as :func:`aside_state` does."""
    state = aside_state(venv)
    return bool(state["moves"] or state["dists"] or state["tmps"])


def aside_note(venv: Path, copy: Path, snapshot: Path) -> None:
    """Write to the journal of *venv* the kept copy of the venv and the snapshot that
    holds it, which :func:`replay_aside` restores from. Raises OSError."""
    _journal_write(venv, {"copy": str(copy), "snapshot": str(snapshot)})


def _orphans(venv: Path, known: set) -> list:
    """The files in the folders :func:`move_replaced_aside` made that no journal line
    names: a file moved by a move whose line was cut off."""
    out = []
    root = _move_aside_dir(venv)
    try:
        folders = [d for d in root.iterdir() if d.is_dir() and d.name.startswith(_ASIDE_PREFIX)]
    except OSError:
        return out
    for folder in folders:
        for current, _dirs, files in os.walk(folder):
            out += [str(Path(current) / f) for f in files if str(Path(current) / f) not in known]
    return out


_OWN_SCRIPT = re.compile(r"Scripts/(?!pythonw?[0-9.]*\.exe$)[^/]+\.exe", re.I)


def _aside_candidate(site: Path, venv: Path, name: str, rel: str) -> Optional[Path]:
    """The file the RECORD row *rel* of the distribution *name* names, as a path in *venv*,
    or None for one that is never moved: the distribution's own ``.dist-info`` folder,
    compiled files, ``.pth`` files, ``pyvenv.cfg`` and the interpreters. Of the install's
    own package only its command programs (``Scripts/*.exe``) are moved. Raises OSError
    for a path outside *venv*."""
    text = rel.replace("\\", "/")
    base = site.relative_to(venv).as_posix()
    norm = posixpath.normpath(posixpath.join(base, text))
    if (posixpath.isabs(text) or norm == ".." or norm.startswith("../")
            or (os.name == "nt" and ":" in text)):
        raise OSError(f"the package {name} lists a file outside the venv: {rel[:200]}")
    parts = norm.split("/")
    if name in _OWN_DISTS:
        return venv / norm if _OWN_SCRIPT.fullmatch(norm) else None
    if ("__pycache__" in parts or _PYTHONS.fullmatch(norm) or norm.lower() == "pyvenv.cfg"
            or norm.lower().endswith(".pth") or any(part.endswith(".dist-info") for part in parts)):
        return None
    return venv / norm


def _copy_flushed(src: Path, dst: Path) -> None:
    """Copy the file *src* to *dst* whole and flush it to disk before returning. Raises
    OSError; a copy that stops halfway leaves *dst*, never *src*."""
    with open(_long(src), "rb") as a, open(_long(dst), "wb") as b:
        shutil.copyfileobj(a, b)
        b.flush()
        os.fsync(b.fileno())
    shutil.copystat(_long(src), _long(dst))


def move_replaced_aside(venv: Path, removed: list) -> list:
    """Move the files of the distributions named in *removed* out of *venv* into
    ``<venv>.localm-replaced``, so that a file a running process has loaded or mapped
    does not stop uv from replacing the distribution (Windows moves such a file but
    does not delete it). Never moved: the distribution's own ``.dist-info`` folder,
    compiled files, ``.pth`` files, ``pyvenv.cfg`` and the interpreters. Of the
    install's own package only its command programs (``Scripts/*.exe``, one of which
    runs this) are moved: each is first copied whole to a temporary name beside it, then
    moved aside, then the copy takes its name, so that uv can delete the name that a
    running program holds while the command still starts (:func:`put_back_aside` puts
    the original back over the copy). *removed* is the first list of
    ``update_mechanism.packages.changes``: ``(canonical name, version, local)``. Every
    RECORD is read before anything is written, then the journal names the distributions
    and each move, written to disk before the move is made (:func:`aside_state`). Returns
    ``[(original, where it was moved to)]``, empty off Windows. Raises OSError, with every
    file already moved put back (:func:`put_back_aside`) or, when that fails too, named in
    the message; nothing is moved when a RECORD cannot be read or names a file outside
    *venv*."""
    import csv
    if os.name != "nt" or not removed:
        return []
    site = site_packages(venv)
    if site is None:
        return []
    now = dists(site)
    files: list = []
    names: list = []
    copied_back: set = set()
    for name, _version, _local in removed:
        if name not in now:
            continue
        try:
            rows = record_rows(site, now[name]["dir"])
        except FileNotFoundError:
            continue
        except (OSError, ValueError, csv.Error) as e:
            raise OSError(f"the list of files (RECORD) of {name} cannot be read: {e}") from e
        names.append(name)
        for row in rows:
            path = _aside_candidate(site, venv, name, row[0])
            if path is not None and _inside(path, venv) and path.is_file():
                files.append(path)
                if name in _OWN_DISTS:
                    copied_back.add(path)
    files = list(dict.fromkeys(files))
    aside = _move_aside_dir(venv) / (_ASIDE_PREFIX + uuid.uuid4().hex)
    journal: list = []
    try:
        for name in names:
            _journal_write(venv, {"dist": name})
        for path in files:
            target = aside / f"{len(journal)}-{path.name}"
            tmp = path.with_name(path.name + _TMP_SUFFIX)
            if path in copied_back:
                _journal_write(venv, {"tmp": str(tmp)})
                _copy_flushed(path, tmp)
            _journal_write(venv, {"move": [str(path), str(target)]})
            _long(target.parent).mkdir(parents=True, exist_ok=True)
            os.replace(_long(path), _long(target))
            if path in copied_back:
                os.replace(_long(tmp), _long(path))
            journal.append((path, target))
    except BaseException as e:
        failed = put_back_aside(venv)
        if failed and isinstance(e, OSError):
            raise OSError(f"{e}; putting the moved files back failed: "
                          + "; ".join(failed[:5])) from e
        raise
    return journal


def _put_original_back(venv: Path, original: Path, aside: Path) -> None:
    """Move *aside* back to *original*. A file at *original* with the same bytes stays (it
    may be running); another one (a new, half-written or loaded file, or the copy of a
    command program) is moved aside first, which Windows allows for a program that runs,
    and the journal names it. Raises OSError."""
    if os.path.lexists(_long(original)):
        if _same_file(original, aside):
            return
        gone = aside.parent / f"displaced-{uuid.uuid4().hex}-{original.name}"
        _journal_write(venv, {"displaced": str(gone)})
        os.replace(_long(original), _long(gone))
    _long(original.parent).mkdir(parents=True, exist_ok=True)
    os.replace(_long(aside), _long(original))


def _remove_tmps(venv: Path, tmps: list) -> None:
    """Delete the temporary copies of command programs named in *tmps*. One that is held
    (by a scanner, say) is tried again, then moved into the aside folder, then left and
    logged: it harms nothing."""
    for tmp in tmps:
        for attempt in range(2):
            try:
                os.unlink(_long(Path(tmp)))
                break
            except FileNotFoundError:
                break
            except OSError as e:
                if attempt == 0:
                    time.sleep(0.2)
                    continue
                try:
                    folder = _move_aside_dir(venv)
                    _long(folder).mkdir(parents=True, exist_ok=True)
                    os.replace(_long(Path(tmp)), _long(folder / f"leftover-{uuid.uuid4().hex}"))
                except OSError:
                    _warn("update: could not delete the temporary copy %s: %s", tmp, e)


def put_back_aside(venv: Path) -> list:
    """Move every file the journal of *venv* still names (:func:`aside_pending`) back to
    where it was, over whatever file is there (a half-written or new one, or the copy of
    a command program), and delete the temporary copies; the journal then calls them put
    back. A file whose move was never made stays. When the last line of the journal was
    cut off, a file in the aside folder that no line names is an error. Returns one line
    for each file that could not be moved back or is gone; nothing is called put back
    while there is one."""
    try:
        state = aside_state(venv)
    except OSError as e:
        return [str(e)]
    pending, tmps, cut = state["moves"], state["tmps"], state["cut"]
    errors = []
    for original, aside in reversed(pending):
        if not os.path.lexists(_long(Path(aside))):
            if not os.path.lexists(_long(Path(original))):
                errors.append(f"{original}: the moved file {aside} is not there")
            continue
        try:
            _put_original_back(venv, Path(original), Path(aside))
        except OSError as e:
            errors.append(f"{original}: {e}")
    _remove_tmps(venv, tmps)
    if cut:
        known = {a for _o, a in pending} | set(state["displaced"])
        for stray in _orphans(venv, known):
            errors.append(f"{stray}: a file moved aside that the journal does not name")
    if (pending or tmps) and not errors:
        try:
            _journal_write(venv, {"end": "back"})
        except OSError as e:
            errors.append(f"{_journal_path(venv)}: {e}")
    return errors


def replay_aside(venv: Path, *, discard_snapshot: bool = True) -> list:
    """Bring the packages a reinstall that did not end was replacing in *venv* back as
    they were, all of each: every distribution the journal names is restored from the
    kept copy of the venv (:func:`aside_note`) whether uv had started on it or not, with
    what a newer version left of it removed. Without that copy the moved files are only
    moved back (:func:`put_back_aside`), which a reinstall that had started can leave
    mixed with new ones; that is one of the lines returned. The journal calls everything
    put back, and the aside folder and (with *discard_snapshot*) the snapshot are deleted,
    only when nothing failed. Can be run again after it was ended halfway. Returns one
    line for each failure."""
    try:
        state = aside_state(venv)
    except OSError as e:
        return [str(e)]
    if not (state["moves"] or state["dists"] or state["tmps"]):
        _clear_moved_aside(venv)
        return []
    copy = Path(state["copy"]) if state["copy"] else None
    if copy is None or not copy.is_dir() or site_packages(copy) is None:
        failed = put_back_aside(venv)
        return [*failed, f"the kept copy of the environment ({state['copy'] or 'none'}) is not "
                "there, so the files were only moved back; run `localm update --repair` again"]
    if state["dists"]:
        errors = _restore_venv(copy, venv, only=state["dists"], force=True)
        if errors:
            return errors
    errors = put_back_aside(venv)
    if errors:
        return errors
    if state["snapshot"] and discard_snapshot and _holds_copy(Path(state["snapshot"]), copy):
        discard(Path(state["snapshot"]))
    if discard_snapshot:
        _clear_moved_aside(venv)
    return []


def _holds_copy(snapshot: Path, copy: Path) -> bool:
    """Whether the snapshot folder *snapshot* is the one that keeps the venv copy *copy*:
    its state file names it, and the copy's marker names *snapshot*."""
    state = _read_json(snapshot / STATE_FILE) or {}
    own = _own_copy((state.get("components") or {}).get(DEPS), snapshot)
    return own is not None and str(own) == str(copy)


def settle_aside(venv: Path) -> list:
    """The files moved aside out of *venv* are replaced: the journal says so. The folder
    is left for :func:`_clear_moved_aside`, which the caller runs after it discarded the
    snapshot. Returns one line when the journal could not be written."""
    try:
        if aside_open(venv):
            _journal_write(venv, {"end": "synced"})
    except OSError as e:
        return [f"{_journal_path(venv)}: {e}"]
    return []


def _snapshot_tree(root: Path, dest: Path) -> dict:
    """Copy the source files of the tree at *root* (``source_archive.tree_files``,
    as they are on disk, the localm patch set included) and its source record into
    *dest*. Returns ``{"commit", "files"}``. Raises OSError when the tree's files
    cannot be read or a copy fails."""
    from localm.media import source_archive
    head = _git_head(root)
    files = source_archive.tree_files(root)
    if head is None or files is None:
        raise OSError(f"could not read the source tree of {root}")
    kept = []
    long_root, long_dest = source_archive.long_path(root), source_archive.long_path(dest)
    for rel in files:
        src = long_root / rel
        if src.is_file():
            out = long_dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
            kept.append(rel)
    rec = source_archive.read_record(root) or {}
    source_archive.write_record(dest, rec.get("repo") or str(root), head, kept)
    return {"commit": head, "files": kept}


def _snapshot_comfy(root: Path, dest: Path) -> dict:
    """Keep the managed ComfyUI's source files (with the localm patch set), its
    marker, its custom nodes' source files and its venv. Raises OSError when any
    of them cannot be read or written."""
    src = _snapshot_tree(root, dest / "comfy-src")
    shutil.copy2(root / _COMFY_MARKER, dest / "comfy-marker.json")
    nodes = {}
    nodes_dir = root / "custom_nodes"
    if nodes_dir.is_dir():
        for d in sorted(nodes_dir.iterdir()):
            if d.is_dir() and _git_head(d):
                nodes[d.name] = _snapshot_tree(d, dest / "comfy-nodes" / d.name)["commit"]
    venv = _comfy_venv(root)
    copy = _venv_copy_path(venv, dest)
    _clone_venv(venv, copy, dest)
    return {"commit": src["commit"], "nodes": nodes, "venv_copy": str(copy)}


def _restore_tree(kept: Path, root: Path) -> list:
    """Make the source files of the tree at *root* those kept in *kept* by
    :func:`_snapshot_tree`. Returns the failures; when a file could not be put
    back, the failure says that *root* holds a mix of old and new files and where
    the originals are kept, and that folder stays in place through a later
    restore."""
    from localm.media import source_archive
    if source_archive.read_record(kept) is None:
        return [f"{root}: the kept copy of its source at {kept} cannot be read"]
    backup = source_archive.new_backup_path(root, "restore")
    try:
        change = source_archive.apply_tree(kept, root, source_archive.tree_files(root), backup)
    except OSError as e:
        return [f"{root}: {e}"]
    change.discard()
    return []


def _restore_fetched(repo: str, commit: str, root: Path) -> list:
    """Make the source files of the tree at *root* those of *commit* of the
    GitHub repository *repo*, fetched as a source archive. Returns the
    failures."""
    from localm.media import managed_comfy as mc
    from localm.media import source_archive
    staging = root.parent / f".{root.name}-fetch-{os.getpid()}"
    if staging.exists():
        mc.rmtree_robust(staging)
    try:
        try:
            source_archive.fetch_tree(repo, commit, staging)
        except (source_archive.ArchiveError, OSError) as e:
            return [f"{root}: could not fetch {commit[:12]}: {e}"]
        return _restore_tree(staging, root)
    finally:
        if staging.exists():
            mc.rmtree_robust(staging)


def _restore_comfy_legacy(root: Path, info: dict) -> list:
    """Put back the source of a managed ComfyUI kept by an older localm (its
    commit and its custom nodes' commits, no copy of the files): each tree is
    fetched at its commit and written over the current one, then localm's patch
    set is applied again. Returns the failures."""
    from localm.media import managed_comfy_fresh as fresh
    from localm.media import source_archive
    from localm.media.comfy_patches import apply_patches
    errors = [f"managed ComfyUI: {e}"
              for e in _restore_fetched(fresh.COMFYUI_REPO, info["commit"], root)]
    if errors:
        return errors
    repos = {n.name: n.repo for n in fresh.required_custom_nodes().nodes}
    for name, commit in (info.get("nodes") or {}).items():
        node = root / "custom_nodes" / name
        if not node.is_dir() or source_archive.tree_commit(node) == commit:
            continue
        if name not in repos:
            errors.append(f"managed ComfyUI: custom node {name}: localm does not know where "
                          f"to fetch {str(commit)[:12]} from")
            continue
        errors += [f"managed ComfyUI: custom node {name}: {e}"
                   for e in _restore_fetched(repos[name], commit, node)]
    errors += [f"managed ComfyUI: patch {o.name}: {o.detail}"
               for o in apply_patches(root) if not o.ok]
    return errors


def _restore_comfy(root: Path, src: Path, info: dict, say: Callable) -> list:
    """Put the managed ComfyUI kept in *src* back at *root*: its source files,
    marker, custom nodes' source files and venv. Returns the failures."""
    from localm.media import managed_comfy as mc
    errors = []
    left = _stop_comfy(root, say)
    if left:
        return [f"the managed ComfyUI (pid {left[0]['pid']}) did not stop, so it was not "
                "restored"]
    acquired, busy = mc._acquire_update_lock("update")
    if not acquired:
        return [f"the managed ComfyUI was not restored: {busy}"]
    try:
        say(f"Restoring the managed ComfyUI ({info['commit'][:12]})...")
        legacy = not (src / "comfy-src").exists() and (src / "comfy.patch").exists()
        if legacy:
            errors += _restore_comfy_legacy(root, info)
        else:
            errors += [f"managed ComfyUI: {e}" for e in _restore_tree(src / "comfy-src", root)]
        if errors:
            return errors
        for name in ({} if legacy else (info.get("nodes") or {})):
            node, kept = root / "custom_nodes" / name, src / "comfy-nodes" / name
            if node.is_dir() and kept.is_dir():
                errors += [f"managed ComfyUI: custom node {name}: {e}"
                           for e in _restore_tree(kept, node)]
        try:
            shutil.copy2(src / "comfy-marker.json", root / _COMFY_MARKER)
        except OSError as e:
            errors.append(f"managed ComfyUI: could not restore its marker: {e}")
        if info.get("venv_copy"):
            copy = _own_copy(info, src)
            errors += (_restore_venv(copy, _comfy_venv(root)) if copy is not None else
                       [f"managed ComfyUI: {info['venv_copy']} is not a venv copy of {src}"])
    finally:
        mc._release_update_lock()
    return errors


def _snapshot_torch(installed_root: Path, dest: Path) -> dict:
    venv = installed_root / ".venv"
    copy = _venv_copy_path(venv, dest)
    _clone_venv(venv, copy, dest)
    return {"venv_copy": str(copy)}


def _restore_torch(installed_root: Path, src: Path, info: dict, say: Callable) -> list:
    """Put back what the PyTorch step changed (``"dists"``, every distribution
    that differs when unrecorded). Nothing is stopped when nothing differs."""
    copy = _own_copy(info, src)
    if copy is None:
        return [f"PyTorch stack: {info.get('venv_copy')} is not a venv copy of {src}"]
    venv = installed_root / ".venv"
    changed = venv_changes(copy, venv)
    if changed is None:
        return [f"could not find the packages of {venv} or of its copy {copy}"]
    only = info.get("dists")
    if isinstance(only, list):
        changed = [n for n in changed if n in only]
    if not changed:
        return []
    left = _stop_torch_holders(installed_root, say)
    if left:
        from localm import updater_runtime
        return ["the PyTorch stack is in use, so it was not restored: "
                + updater_runtime.describe_holders(left)]
    say("Restoring the PyTorch stack...")
    return _restore_venv(copy, venv, only=changed)


def _touches_torch(copy: Path, venv: Path, changed: list) -> bool:
    """Whether any of the distributions *changed* has a file in a folder the
    PyTorch stack's processes hold (:data:`_TORCH_HELD`, :data:`_TORCH_HELD_GLOB`)
    in *venv* or in its copy *copy*."""
    import fnmatch
    for site in (site_packages(venv), site_packages(copy)):
        if site is None:
            continue
        d = dists(site)
        for name in changed:
            if name not in d:
                continue
            for rel in _record(site, d[name]["dir"]):
                rel = rel.replace("\\", "/")
                top = rel.split("/", 1)[0]
                if any(rel.startswith(h + "/") for h in _TORCH_HELD) or fnmatch.fnmatch(
                        top, _TORCH_HELD_GLOB):
                    return True
    return False


def record_changes(src, name: str, root) -> None:
    """Record, in the entry *name* (:data:`DEPS` or ``"pytorch"``) of the snapshot
    *src*, the distributions that step changed in the venv of the install at
    *root* (``"dists"``), so a rollback puts back only those and leaves what was
    installed later (a plugin's packages). Raises OSError when it cannot be
    recorded."""
    src = Path(src)
    state = _read_json(src / STATE_FILE)
    info = (state or {}).get("components", {}).get(name) if state else None
    copy = _own_copy(info, src)
    if state is None or info is None or copy is None:
        raise OSError(f"{src} holds no venv copy for {name}")
    changed = venv_changes(copy, Path(root) / ".venv", own=name == DEPS)
    if changed is None:
        raise OSError(f"could not read the packages of {Path(root) / '.venv'}")
    info["dists"] = changed
    _write_state(src / STATE_FILE, state)


def backup_version(backup_dir) -> Optional[str]:
    """The version the update backup *backup_dir* holds, or None when it cannot
    be read."""
    try:
        return (Path(backup_dir) / "VERSION").read_text(encoding="utf-8").strip() or None
    except (OSError, ValueError):
        return None


def snapshot_is_for(src, version: Optional[str]) -> bool:
    """Whether the snapshot *src* belongs to the update whose backup holds
    *version*. False when it names another version: a build without these
    snapshots applied a later update and replaced the backup, so what it keeps
    is not what a rollback of that update puts back. True when either is
    unknown."""
    kept = (_read_json(Path(src) / STATE_FILE) or {}).get("backup_version")
    return not kept or not version or kept == version


def snapshot_readable(src, version: Optional[str] = None) -> bool:
    """False when the snapshot *src* has a state file that cannot be read, or
    one that marks an earlier record as lost and belongs to the backup of
    *version* (:func:`snapshot_is_for`): what it kept cannot be restored. True
    otherwise, also without a state file."""
    path = Path(src) / STATE_FILE
    if not path.exists():
        return True
    state = _read_json(path)
    return (isinstance(state, dict) and isinstance(state.get("components"), dict)
            and not (state.get("lost_earlier") and snapshot_is_for(src, version)))


def _restore_deps(installed_root: Path, src: Path, info: dict, say: Callable) -> list:
    """Put the venv kept before the update's dependency step back: every
    distribution that step changed (``"dists"``, every one that differs when
    unrecorded), the install's own install record included. Stops this
    install's processes holding the PyTorch stack first when a PyTorch library
    changes."""
    copy = _own_copy(info, src)
    if copy is None:
        return [f"dependencies: {info.get('venv_copy')} is not a venv copy of {src}"]
    venv = installed_root / ".venv"
    changed = venv_changes(copy, venv, own=True)
    if changed is None:
        return [f"could not find the packages of {venv} or of its copy {copy}"]
    only = info.get("dists")
    if isinstance(only, list):
        changed = [n for n in changed if n in only]
    if not changed:
        return []
    if _touches_torch(copy, venv, changed):
        left = _stop_torch_holders(installed_root, say)
        if left:
            from localm import updater_runtime
            return ["the dependencies are in use, so they were not restored: "
                    + updater_runtime.describe_holders(left)]
    say("Restoring the previous dependencies...")
    return _restore_venv(copy, venv, own=True, only=changed)


def _snapshot_deps(installed_root: Path, dest: Path) -> dict:
    venv = installed_root / ".venv"
    copy = _venv_copy_path(venv, dest, "deps")
    _clone_venv(venv, copy, dest)
    return {"venv_copy": str(copy)}


def _snapshot_uv(installed_root: Path, dest: Path) -> dict:
    shutil.copytree(installed_root / ".uv", dest / _KEPT_UV)
    return {}


def _restore_uv(installed_root: Path, src: Path, say: Callable) -> list:
    live = installed_root / ".uv"
    kept = src / _KEPT_UV
    if not kept.is_dir():
        return [f"uv: the kept copy {kept} is missing"]
    running = _running_in(live)
    if running:
        return [f"uv: {live} is in use (pid {running[0][0]}), so it was not restored"]
    say("Restoring the uv inside localm...")
    try:
        if live.exists():
            shutil.rmtree(live)
        shutil.copytree(kept, live)
    except OSError as e:
        return [f"uv: could not restore {live}: {e}"]
    return []


def discard(src) -> None:
    """Remove the snapshot *src* and the venv copies it keeps elsewhere. A
    folder that cannot be removed is reported in the log."""
    src = Path(src)
    state = _read_json(src / STATE_FILE) or {}
    for name, info in (state.get("components") or {}).items():
        _drop_one(src, name, info)
    if src.exists():
        try:
            shutil.rmtree(_long(src))
        except OSError as e:
            _warn("update: could not remove the kept components %s: %s", src, e)


def _drop_one(src: Path, name: str, info: Optional[dict]) -> None:
    """Remove what the snapshot *src* keeps for component *name* (entry *info*)
    outside its own state file: a venv copy it made, the kept uv folder, the
    kept ComfyUI files. A venv copy that is not one it made is left alone."""
    copy = _own_copy(info, src)
    if copy is not None:
        venv = copy.name[1:].removesuffix("-deps").removesuffix(f"-{src.name}")
        try:
            _delete_venv_copy(copy, copy.parent / venv)
        except OSError as e:
            _warn("update: could not remove the kept venv copy %s: %s", copy, e)
    elif (info or {}).get("venv_copy"):
        _warn("update: not removing %s: it is not a venv copy of %s",
              (info or {}).get("venv_copy"), src)
    extra = {"uv": [_KEPT_UV], "comfyui": ["comfy-src", "comfy-nodes", "comfy.patch",
                                                        "comfy-marker.json"]}.get(name, [])
    for rel in extra:
        p = src / rel
        try:
            if p.is_dir():
                shutil.rmtree(_long(p))
            elif p.exists():
                p.unlink()
        except OSError as e:
            _warn("update: could not remove the kept %s: %s", p, e)


def snapshot(names, dest, *, root, home=None, add: bool = False,
             for_backup: Optional[str] = None) -> dict:
    """Keep the components *names* of the install at *root* in *dest* and
    return the state :func:`restore` reads, also written to
    ``<dest>/state.json``. An earlier snapshot in *dest* is discarded first;
    with *add* it is kept instead and only the components it does not hold yet
    are added (what it already holds is the older state, the one a rollback
    needs). With *add*, an earlier record that cannot be read is first replaced
    by one marking it as lost (:func:`snapshot_readable` is then False), before
    anything is removed or copied. *for_backup* names the version the update
    backup holds (:func:`snapshot_is_for`). Raises OSError; what this call kept
    is removed again when the snapshot cannot be completed."""
    dest = Path(dest)
    root = Path(root)
    loaded = _read_json(dest / STATE_FILE) if add else None
    fresh = not loaded or not isinstance(loaded.get("components"), dict)
    state: dict = {"root": str(root.resolve()), "components": {}}
    if add and fresh and (dest / STATE_FILE).exists():
        state["lost_earlier"] = True
        if for_backup:
            state["backup_version"] = for_backup
        _write_state(dest / STATE_FILE, state)
        _empty_but_for_state(dest)
        fresh = False
    elif fresh:
        discard(dest)
    elif loaded is not None:
        state = loaded
    if for_backup and not state.get("backup_version"):
        state["backup_version"] = for_backup
    dest.mkdir(parents=True, exist_ok=True)
    added: list = []
    try:
        for name in names:
            if name in state["components"]:
                continue
            added.append(name)
            if name == "comfyui":
                state["components"][name] = _snapshot_comfy(comfy_root(home), dest)
            elif name == "pytorch":
                state["components"][name] = _snapshot_torch(root, dest)
            elif name == DEPS:
                state["components"][name] = _snapshot_deps(root, dest)
            elif name == "uv":
                state["components"][name] = _snapshot_uv(root, dest)
            else:
                state["components"][name] = {}
            _write_state(dest / STATE_FILE, state)
    except (OSError, shutil.Error) as e:
        if fresh:
            discard(dest)
        else:
            for name in added:
                _drop_one(dest, name, state["components"].pop(name, None)
                          or {"venv_copy": str(_venv_copy_path(
                              (comfy_root(home) / "venv") if name == "comfyui"
                              else root / ".venv", dest,
                              "deps" if name == DEPS else ""))})
            try:
                _write_state(dest / STATE_FILE, state)
            except OSError as w:
                _warn("update: could not rewrite the kept components state %s: %s", dest, w)
        raise OSError(str(e)) from None
    return state


def _empty_but_for_state(src: Path) -> None:
    """Remove everything in the snapshot folder *src* except its state file. What
    cannot be removed is reported in the log."""
    for entry in src.iterdir():
        if entry.name == STATE_FILE:
            continue
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(_long(entry))
            else:
                entry.unlink()
        except OSError as e:
            _warn("update: could not remove %s: %s", entry, e)


def restore(src, *, root, home=None, say: Optional[Callable] = None,
            names=None) -> list:
    """Put the components kept in *src* (by :func:`snapshot`), or only those of
    them in *names*, back in the install at *root*. Returns the failures as
    strings (empty on success, or when *src* holds nothing). sd.cpp and
    KoboldCpp need nothing: their earlier runtime directories are never
    replaced. The PyTorch copy, taken after the dependency step, is restored
    before the :data:`DEPS` copy taken before it, so the two steps are undone in
    reverse order."""
    say = say or (lambda _m: None)
    src = Path(src)
    state = _read_json(src / STATE_FILE)
    if not state:
        return []
    errors = []
    comps = {k: v for k, v in (state.get("components") or {}).items()
             if names is None or k in names}
    if "pytorch" in comps:
        errors += _restore_torch(Path(root), src, comps["pytorch"], say)
    if DEPS in comps:
        errors += _restore_deps(Path(root), src, comps[DEPS], say)
    if "comfyui" in comps:
        errors += _restore_comfy(comfy_root(home), src, comps["comfyui"], say)
    if "uv" in comps:
        errors += _restore_uv(Path(root), src, say)
    return errors


def snapshot_names(src) -> list:
    """The components a snapshot at *src* holds, :data:`DEPS` included."""
    state = _read_json(Path(src) / STATE_FILE) or {}
    return [n for n in ORDER + (DEPS,) if n in (state.get("components") or {})]


def installed_names(names, root, *, home=None) -> list:
    """Those of the components *names* that are installed now for the install
    at *root* (a ComfyUI, PyTorch or uv removed since is not restored)."""
    from localm import uv_tool
    out = []
    for n in names:
        if n == "comfyui" and not _comfy_installed(comfy_root(home)):
            continue
        if n == "uv" and uv_tool.contained_uv(root) is None:
            continue
        if n in ("pytorch", DEPS) and site_packages(Path(root) / ".venv") is None:
            continue
        out.append(n)
    return out


# ------------------------------ the update itself ----------------------------

def _tree_text(root: Path, rel: str) -> str:
    try:
        return (root / rel).read_text(encoding="utf-8")
    except OSError:
        return ""


def _commands(p: dict, root: Path):
    """The argv lists that update component *p* with the localm tree at *root*,
    one at a time: for PyTorch, a command that constrains the install with
    ``hwdetect.TORCH_PINS_FILE`` is produced after the commands before it ran,
    with that file written from the torch packages then installed
    (:func:`_write_torch_pins`)."""
    if p["name"] == "pytorch":
        from localm import updater
        from localm.hwdetect import TORCH_PINS_FILE
        uv = updater._uv_for_deps(root)
        for c in p["items"]:
            if TORCH_PINS_FILE in c:
                _write_torch_pins(root)
            yield [uv, *c]
        return
    from localm import selfcmd
    if p["name"] == "sdcpp":
        yield from (selfcmd.argv("setup-sdcpp", "--backend", b, "--yes")
                    for b in p["items"])
        return
    if p["name"] == "koboldcpp":
        yield from (selfcmd.argv("setup-music", "--backend",
                                 str(_KOBOLD_BUILD_BACKEND.get(b, b)), "--no-models", "--no-test")
                    for b in p["items"])
        return
    if p["name"] == "comfyui":
        cmd = selfcmd.argv("comfy", "update")
        if '"--reinstall-requirements"' in _tree_text(root, "localm/cli/comfy.py"):
            cmd.append("--reinstall-requirements")
            if '"--keep-torch"' in _tree_text(root, "localm/cli/comfy.py"):
                cmd.append("--keep-torch")
        yield cmd


def _write_torch_pins(root: Path, venv: Optional[Path] = None,
                      path: Optional[Path] = None) -> Path:
    """Write the exact versions of the torch packages the venv at *venv* (default the
    one of the install at *root*) has now (``hwdetect.torch_pins``), one per line,
    empty when it has none, to *path* (default ``hwdetect.TORCH_PINS_FILE`` there).
    Returns the path. Raises OSError when it cannot be written."""
    from localm.hwdetect import TORCH_PINS_FILE, torch_pins
    site = site_packages(Path(root) / ".venv" if venv is None else venv)
    installed = {name: (info or {}).get("version")
                 for name, info in (dists(site) if site is not None else {}).items()}
    path = Path(root) / TORCH_PINS_FILE if path is None else path
    path.write_text("".join(f"{line}\n" for line in torch_pins(installed)), encoding="utf-8")
    return path


def fetch_pytorch(future, commands, say: Callable) -> list:
    """Fetch what the PyTorch step *commands* (:func:`torch_step`) install, into
    *future* (``update_mechanism.steps_packages.Future``). Returns the commands for
    the install's venv, with the torch versions they were fetched with pinned. Raises
    ``mover.Refused``, also for an install the network policy refuses, and OSError."""
    from localm import hwdetect, pyinstall
    from localm.hwdetect import TORCH_PINS_FILE
    from localm.update_mechanism import mover, packages
    say("Fetching the PyTorch packages...")
    ready = []
    for command in commands:
        if TORCH_PINS_FILE in command:
            pins = _write_torch_pins(future.root, future.stage, future.work / "torch-pins.txt")
            command = [str(_short(pins)) if a == TORCH_PINS_FILE else a for a in command]
        try:
            pyinstall.check_command([future.uv, *command], future.tree)
        except pyinstall.InstallRefused as e:
            raise mover.Refused(str(e)) from e
        future.add([future.uv, *command])
        ready.append(command)
    if future.staged:
        built = hwdetect.amd_torch_built_for(site_packages(future.stage) or future.stage)
        packages.stage_leaving(future.root, future.id, amd_libraries_left(
            dists(site_packages(future.venv) or future.venv), built))
    return ready


def _short(path: Path) -> str:
    from localm.update_mechanism import disk
    return disk.short_path(path)


def _update_pytorch(p: dict, root: Path, env: dict, say: Callable) -> Optional[str]:
    """Carry out the PyTorch step *p* on the install at *root*: what it installs is
    fetched first, then the packages it replaces are moved aside and the new ones
    installed and tested (``update_mechanism.steps``). None on success, else what
    failed, with the old packages in place."""
    from localm.update_mechanism import steps
    try:
        with steps.Work(root) as work:
            ready = stage_pytorch(work, p["items"], env, say)
            return exchange_pytorch(work, ready, p["items"], env, say) if ready else None
    except steps.STEP_ERRORS as e:
        return str(e)


def stage_pytorch(work, items: list, env: dict, say: Callable) -> list:
    """Fetch what the PyTorch commands *items* install beside the install of *work*
    (``steps.Work``), which stays as it is. Returns the commands for
    :func:`exchange_pytorch`, empty when nothing changes. Raises ``steps.STEP_ERRORS``."""
    from localm import updater
    from localm.update_mechanism import steps_packages
    future = steps_packages.Future(work.root, work.id, updater._uv_for_deps(work.root), env=env,
                                   say=say, tree=work.root)
    ready = fetch_pytorch(future, items, say)
    return ready if future.staged else []


def exchange_pytorch(work, ready: list, items: list, env: dict, say: Callable, *,
                     network: bool = True) -> Optional[str]:
    """Move the packages staged in *work* in, without a network, and test them. None on
    success, else what failed, with the old packages in place. An old package that is not
    complete any more is fetched again, without *network* only from uv's cache."""
    from localm import updater
    from localm.update_mechanism import steps, steps_packages, steps_update
    root, uv = work.root, updater._uv_for_deps(work.root)
    say("Replacing the PyTorch packages...")
    try:
        steps.change(work, [lambda: steps_packages.run_packages(
            root, work.id, None, ready, uv, env=env)],
            prove=lambda: steps_update.why_torch_fails(root / ".venv", env=env),
            reinstall=steps_packages.reinstaller(
                root, uv, env=env, say=say,
                options=lambda _id, _part: {"indexes": steps_packages.index_args(items)},
                network=network))
    except (steps.Failed, *steps.STEP_ERRORS) as e:
        return str(e)
    return None


def _verify(p: dict, root: Path, home: Path) -> Optional[str]:
    """None when component *p* is now at its target, else what is wrong."""
    target = p["target"]
    if p["name"] in ("sdcpp", "koboldcpp"):
        marker, key = ((_SDCPP_MARKER, "backend") if p["name"] == "sdcpp"
                       else (_KOBOLD_MARKER, "build"))
        base = home / "runtimes" / p["name"]
        missing = []
        for i in p["items"]:
            meta = _read_json(base / f"{target}-{i}" / marker) or {}
            if meta.get("tag") != target or meta.get(key) != i:
                missing.append(i)
        return f"{', '.join(missing)} not installed at {target}" if missing else None
    if p["name"] == "pytorch":
        again = _plan_torch(root, root, True)
        return f"it still differs: {again['note']}" if again["update"] else None
    if p["name"] == "comfyui":
        again = _plan_comfy(staged_pins(root)["comfyui"], home, root, True)
        return ("it still differs: " + ", ".join(again["items"])) if again["update"] else None
    if p["name"] == "uv":
        from localm import uv_tool
        found = uv_tool.contained_uv(root)
        version = uv_tool.uv_version(found) if found else None
        return None if version == target else f"it reports {version or 'no version'}"
    return None


def _update_uv(p: dict, root: Path, say: Callable, bootstrap: Optional[Callable]) -> Optional[str]:
    """Install the pinned uv into a folder of its own, then move its files in
    (``update_mechanism.steps``). None on success, else what failed, with the old uv
    in place."""
    from localm.update_mechanism import mover, steps
    try:
        with steps.Work(root) as work:
            problem = stage_uv(p["target"], root, work.new(mover.UV), say, bootstrap)
            if problem:
                return problem
            old = steps.staged_files(root / ".uv")
            steps.change(work, [lambda: steps.move_in(root, work.id, mover.UV, remove=old)],
                         prove=lambda: uv_reports(root, p["target"]))
    except (steps.Failed, *steps.STEP_ERRORS) as e:
        return f"could not swap in the new uv: {e}"
    return None


def stage_uv(target: str, root: Path, folder: Path, say: Callable,
             bootstrap: Optional[Callable] = None) -> Optional[str]:
    """Install the uv pinned by the tree at *root* into the empty folder *folder* and
    check that it reports the version *target*. None on success, else what failed."""
    from localm import updater, uv_tool
    refused = updater.uv_download_refusal()
    if refused:
        return refused
    folder.rmdir()
    try:
        (bootstrap or uv_tool.bootstrap_uv)(root, emit=say, dest=Path(_short(folder)))
    except uv_tool.UvBootstrapError as e:
        return str(e)
    found = uv_tool._uv_in(folder)
    got = uv_tool.uv_version(found) if found else None
    return None if got == target else (
        f"the installed uv reports {got or 'no version'}, not {target}")


def uv_reports(root: Path, target: str) -> Optional[str]:
    """None when the uv inside the install at *root* reports *target*, else what it
    reports."""
    from localm import uv_tool
    found = uv_tool.contained_uv(root)
    got = uv_tool.uv_version(found) if found else None
    return None if got == target else f"the new uv reports {got or 'no version'}, not {target}"


def _remove_created(p: dict, home: Path, existed: set) -> None:
    """Remove the runtime directories component *p* created in this run (none of
    which existed before), so a later attempt starts clean."""
    if p["name"] not in ("sdcpp", "koboldcpp"):
        return
    base = home / "runtimes" / p["name"]
    for item in p["items"]:
        d = base / f"{p['target']}-{item}"
        if d.exists() and str(d) not in existed:
            try:
                shutil.rmtree(d)
            except OSError as e:
                _warn("update: could not remove the incomplete %s %s: %s", p["label"], d, e)


def finish_pending(*, root=None, home=None, runner: Optional[Callable] = None,
                   env: Optional[dict] = None, say: Optional[Callable] = None,
                   bootstrap: Optional[Callable] = None) -> Optional[dict]:
    """Carry out the pending component update, if there is one for the install
    at *root* (default the running install). One recorded for another install
    root, or for another version than the one installed at *root*, is dropped
    and None returned.

    The components are compared with *root*'s own pins again (:func:`plan`), so
    one the user changed since is left as it is. Returns None when nothing is
    pending, else ``{"state", "components", "note", "error"}`` (also recorded
    for ``localm doctor`` when something was attempted), ``components`` the
    plans with each updated one's ``"result"``. ``state`` is:

    - ``"updated"``: every component that needed it is at the release's pin;
    - ``"current"``: none needed it;
    - ``"waiting"``: a process that is not this install's, or did not stop,
      holds a component; nothing was changed;
    - ``"failed"``: a component could not be updated; every component this run
      changed was put back (``error`` says what failed, including a restore
      that failed).

    Before anything is replaced, this install's processes that hold a
    component are stopped (the managed ComfyUI; the processes holding the
    PyTorch stack, by ``updater_runtime.stop_own_holders``) and a copy of each
    component is kept (:func:`snapshot`) beside the update backup. *say*
    receives each step as one line. *runner* runs an argv and returns its exit
    code (tests); *env* is its environment; *bootstrap* replaces
    ``uv_tool.bootstrap_uv`` (tests). A package install the network policy
    refuses (:func:`localm.pyinstall.check_command`) is not started and fails
    its component."""
    from localm import pyinstall, updater, updater_runtime
    pending = read_pending()
    if pending is None:
        return None
    root = Path(root) if root else updater.repo_root()
    if Path(pending.get("root") or "").resolve() != root.resolve():
        clear_pending()
        return None
    try:
        installed_version = (root / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        installed_version = None
    if pending.get("version") and installed_version and pending["version"] != installed_version:
        clear_pending()
        return None
    say = say or (lambda _m: None)
    home = _home(home)
    from localm.update_mechanism import steps
    why = steps.unsettled(root, wait_s=steps.SETTLE_WAIT_S)
    if why:
        _warn("update: %s", why)
    plans = plan(root, root, home=home, new_maker=bool(pending.get("new_maker")))
    todo = [p for p in plans if p["update"]]
    status = {"state": None, "components": plans, "note": summary(plans), "error": None}
    if not todo:
        clear_pending()
        status["state"] = "current"
        _mark_checked(root, installed_version)
        return status

    held = blockers(todo, root)
    names = [p["name"] for p in todo]
    if not held and "pytorch" in names:
        held += _stop_torch_holders(root, say)
    if not held and "comfyui" in names:
        held += _stop_comfy(comfy_root(home), say)
    if held:
        status.update(state="waiting", note=(
            "the components were not updated: "
            + updater_runtime.in_use_message(held, "start localm again")))
        _write_status(status, root, installed_version)
        return status

    backup = updater._backup_dir(create=True)
    snap = snapshot_dir(backup)
    held_version = backup_version(backup)
    if not snapshot_is_for(snap, held_version):
        discard(snap)
    try:
        snapshot(names, snap, root=root, home=home, add=True, for_backup=held_version)
    except OSError as e:
        clear_pending()
        status.update(state="failed", error=f"could not keep a copy of the components: {e}",
                      note=(f"the components were not updated because a copy of the current "
                            f"ones could not be kept ({e})"))
        _write_status(status, root, installed_version)
        return status

    if env is None:
        env = updater._deps_env(root)
    run = runner or (lambda c: subprocess.run(c, cwd=str(root), env=env).returncode)
    existed = set()
    for n in ("sdcpp", "koboldcpp"):
        base = home / "runtimes" / n
        if base.is_dir():
            existed |= {str(d) for d in base.iterdir() if d.is_dir()}
    done = []
    problem = None
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    for p in todo:
        done.append(p)
        say(f"Updating the {p['label']}...")
        vc_absent = False
        refused = updater.uv_download_refusal() if p["name"] == "uv" else None
        if refused:
            p.update(result="skipped", why=refused)
            say(f"The {p['label']} was not updated: {refused}")
            continue
        try:
            if p["name"] == "uv":
                problem = _update_uv(p, root, say, bootstrap)
            elif p["name"] == "pytorch" and runner is None:
                problem = _update_pytorch(p, root, env, say)
            else:
                for cmd in _commands(p, root):
                    if pyinstall.is_install_command(cmd):
                        try:
                            pyinstall.check_command(cmd, root)
                        except pyinstall.InstallRefused as e:
                            problem = str(e)
                            break
                    rc = int(run(cmd))
                    if rc == VC_RUNTIME_ABSENT_EXIT and p["name"] == "sdcpp":
                        vc_absent = True
                        break
                    if rc != 0:
                        what = (" ".join(cmd[cmd.index("-m") + 1:][:2]) if "-m" in cmd
                                else f"{Path(str(cmd[0])).name} {' '.join(cmd[1:3])}")
                        problem = f"{what} exited {rc}"
                        break
        except Exception as e:
            problem = f"could not run its update: {e}"
        if problem is None and vc_absent:
            p["result"] = "skipped"
            say(f"The {p['label']} was not updated: the Microsoft Visual C++ "
                "Redistributable is missing. Run 'localm setup-llama', which offers to "
                "install it.")
            continue
        if problem is None:
            problem = _verify(p, root, home)
        if problem is not None:
            problem = f"the {p['label']} was not updated ({problem})"
            p["result"] = "failed"
            break
        p["result"] = "updated"
    clear_pending()
    if problem is None:
        if "pytorch" in names:
            try:
                record_changes(snap, "pytorch", root)
            except OSError as e:
                _warn("update: could not record which packages the PyTorch step changed: %s; "
                      "a rollback puts back every package that differs", e)
        rest = "; ".join(remarks(plans))
        status.update(state="updated", note="; ".join(
            ("updated the " + p["label"] + (f": {p['current']} -> {p['target']}"
                                            if p["name"] in ("sdcpp", "koboldcpp", "uv")
                                            else ""))
            if p.get("result") != "skipped" else
            f"the {p['label']} was not updated: {p['why']}" if p.get("why") else
            (f"the {p['label']} was not updated: the Microsoft Visual C++ Redistributable "
             "is missing; run 'localm setup-llama', which offers to install it")
            for p in todo) + (f"; {rest}" if rest else ""))
        _write_status(status, root, installed_version)
        _mark_checked(root, installed_version)
        return status
    for p in done:
        _remove_created(p, home, existed)
    errors = restore(snap, root=root, home=home, say=say, names=names)
    kept = ("the previous versions were put back" if not errors
            else "putting the previous versions back FAILED: " + "; ".join(errors))
    status.update(state="failed", error=problem + ("; " + "; ".join(errors) if errors else ""),
                  note=f"{problem}; {kept}")
    _warn("update: component update failed: %s", status["error"])
    _write_status(status, root, installed_version)
    return status
