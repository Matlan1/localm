# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which processes of this install are running.

Every process that imports localm writes one small file into ``<root>/.localm-run``
as its first act (:func:`enter`, called by ``localm/__init__.py``), and a long-lived or
detached program that does not import localm is started through :func:`start`, which
writes one for it. A file names the process id, when that process started, what it is,
the process that started it and, when it opened programs for the user, those; no
command line, no environment, no content.

A file is believed only when

- its name carries the id of this machine and this folder: in a copied install, or on
  another machine or in another container that uses the folder, it is ignored;
- it is a regular file and, except on Windows, belongs to the user of this process
  (for root: to root or to the owner of the install); and
- what it says is well formed and is what its name says.

Every other file is left alone: not listed, not deleted. A file of this machine, folder
and user that cannot be read is tried again for a while. Then its name counts: while
the process in it runs, that is an entry of unknown purpose, which is listed and ended.
Nothing below it is, because only the file says which programs were opened for the user.
A process never removes its own file, so it is listed until it has really ended. The believed file of a process that has ended is deleted by
the next localm process that starts and by the next reader.

A short tool has no file: it is a running child of a process that has one, and
:func:`list` finds it there. A program localm opens for the user (a web browser, a
viewer) is opened through :func:`open_for_user` and is never listed and never ended.
Neither is a program below a localm process of which it cannot be told that it is a
tool: see :func:`_users_own`.

Everything that imports localm from this folder is a process of this install, also a
test run, a notebook or a script of the user, and :func:`end_others` ends it.

There is no record for an install that cannot keep one: a pip install, the container
image, a folder this process may not write to, a ``.localm-run`` that is a link or
another user's, or a system whose process start times cannot be read. :func:`current`
is then None and :func:`problem` says why.

Standard library only, and no import of localm: ``localm/__init__.py`` imports this
module before anything else of localm, and it can be loaded by file path.
"""

import json
import os
import stat
import sys
import time

TYPE_CHECKING = False
if TYPE_CHECKING:
    import builtins
    from collections.abc import Callable, Iterable

FOLDER = ".localm-run"
#: Under a data folder: the folder of the plugin load marks and the start of their file
#: names, ``<prefix><pid>-<plugin>.json`` (plugins.loadmark writes them).
LOAD_MARK_FOLDER = "plugin-load"
LOAD_MARK_PREFIX = "plugin-loading-"
#: Answers the data folder of the running program, set by localm.config. While None,
#: ``LOCALM_HOME`` names it.
data_home = None

#: The kinds of process :func:`enter` names itself. Anything else is "command"
#: (a localm command), "script" or the dotted name of a localm module.
COMMANDS = frozenset({
    "add", "bench-mtp", "bench-spec", "benchmark", "coder", "comfy", "doctor", "gui",
    "image", "install-packages", "job", "mcp", "memory", "models", "music", "plugin",
    "pull", "rag", "relocate", "rerank", "run", "search", "serve", "setup-browser",
    "setup-card", "setup-embeddings", "setup-llama", "setup-music", "setup-sdcpp", "speak", "status",
    "stop", "update", "video",
})
SCRIPTS = {"localm": "", "localm.exe": "", "localm.py": "", "localcoder": "coder",
           "localcoder.exe": "coder", "launcher.pyw": "launcher", "gui.py": "installer"}

#: How many files one process start looks at to delete those of ended processes.
_SWEEP = 8
_MAX_BYTES = 64 * 1024
#: The host of every console window; it ends with the programs it shows.
_CONSOLE_HOSTS = frozenset({"conhost.exe", "openconsole.exe"})
#: The browser process of localm's own app window.
_APP_WINDOW = "msedgewebview2.exe"
_POSIX_GRACE_S = 5.0
#: The module of the process that ends what the coder's MCP servers started once the
#: coder has ended.
WATCHER_MODULE = "localm.plugins.coder.mcp_watch"
#: The variable a program started by one of the coder's MCP servers carries: ";" separated
#: labels, one for each coder above it.
LABEL_ENV = "STARTED_BY_LOCALM"
#: How long :func:`find_labelled` reads other programs' labels, for all servers together.
SCAN_LIMIT_S = 3.0
#: How long :func:`end_others` leaves that process to do so once nothing else is left.
_WATCHER_GRACE_S = 7.0
#: How long a file that cannot be read is tried again.
_PATIENCE_S = 2.0


class Entry:
    """One running process. *start* is when it started, in a form that only this
    process has on this system; *parent* is ``(pid, start)`` or None; *recorded* is
    whether it has a file of its own; *users* are the ``(pid, start)`` of the programs
    it opened for the user, or None when its file cannot be read. *in_the_way* is what
    to close when it cannot be read or ended: ``{"path", "pid", "name"}`` of each program
    that has the file open, and of this process itself when :func:`end_others` returns
    it. pid None and name "" where the system does not say."""

    __slots__ = ("pid", "start", "purpose", "parent", "recorded", "users", "in_the_way")

    def __init__(self, pid, start, purpose, parent=None, recorded=True, users=()) -> None:
        self.pid = pid
        self.start = start
        self.purpose = purpose
        self.parent = parent
        self.recorded = recorded
        self.users = None if users is None else frozenset(users)
        self.in_the_way: tuple = ()

    @property
    def key(self) -> tuple:
        return (self.pid, self.start)

    def __eq__(self, other) -> bool:
        return isinstance(other, Entry) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __repr__(self) -> str:
        started_by = f" started by {self.parent[0]}" if self.parent else ""
        return f"<{self.purpose} pid {self.pid}{started_by}>"


class CannotTell(OSError):
    """A file of the record cannot be read, and it cannot be told whose it is or whether
    its process runs. *in_the_way* is as in :class:`Entry`."""

    def __init__(self, text: str, in_the_way=()) -> None:
        super().__init__(text)
        self.in_the_way = tuple(in_the_way)


# --------------------------------------------------------------------------- #
#  What the system says about a process                                        #
# --------------------------------------------------------------------------- #
# A row is (parent pid, start, image name or ""). Two starts are compared for equality
# only: 100 ns units since 1601 (Windows), clock ticks since boot (Linux), microseconds
# since 1970 (macOS). Which of two processes started first is asked of _order.
_UNKNOWN = (0, -1, "")
_DLLS: dict = {}


def _win_dll(name: str):
    import ctypes
    if sys.platform != "win32":
        raise OSError("not Windows")
    if name not in _DLLS:
        _DLLS[name] = ctypes.WinDLL(name, use_last_error=True)
    return _DLLS[name]


def _win_row(handle):
    """The row of the process *handle* is open on, or :data:`_UNKNOWN` when the system
    does not say."""
    import ctypes
    k32, nt = _win_dll("kernel32"), _win_dll("ntdll")
    times = (ctypes.c_uint64 * 4)()
    base = ctypes.addressof(times)
    k32.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    if not k32.GetProcessTimes(handle, base, base + 8, base + 16, base + 24):
        return _UNKNOWN
    basic = (ctypes.c_void_p * 6)()
    nt.NtQueryInformationProcess.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    if nt.NtQueryInformationProcess(handle, 0, ctypes.addressof(basic),
                                    ctypes.sizeof(basic), None) != 0:
        return _UNKNOWN
    return (int(basic[5] or 0), int(times[0]), "")


def _win_open(pid: int, access: int):
    import ctypes
    if sys.platform != "win32":
        return None
    k32 = _win_dll("kernel32")
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    ctypes.set_last_error(0)
    return k32.OpenProcess(access, 0, pid)


def _win_close(handle) -> None:
    import ctypes
    k32 = _win_dll("kernel32")
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle(handle)


def _win_exited(handle) -> bool:
    """Whether the process has ended; the handle has the right SYNCHRONIZE."""
    import ctypes
    k32 = _win_dll("kernel32")
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    return k32.WaitForSingleObject(handle, 0) == 0


def _win_process(pid: int, table=None):
    import ctypes
    if sys.platform != "win32":
        return None
    handle = _win_open(pid, 0x101000)       # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if handle:
        try:
            return None if _win_exited(handle) else _win_row(handle)
        finally:
            _win_close(handle)
    if ctypes.get_last_error() == 87:       # ERROR_INVALID_PARAMETER: no such process
        return None
    return _win_table().get(pid) if table is None else table.get(pid, _UNKNOWN)


def _win_table() -> dict:
    """Every process, from one ``NtQuerySystemInformation(SystemProcessInformation)``."""
    import ctypes
    import struct
    nt = _win_dll("ntdll")
    nt.NtQuerySystemInformation.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    nt.NtQuerySystemInformation.restype = ctypes.c_uint32
    size, need = 1 << 20, ctypes.c_uint32(0)
    for _ in range(8):
        buf = ctypes.create_string_buffer(size)
        status = nt.NtQuerySystemInformation(5, buf, size, ctypes.addressof(need))
        if status == 0:
            break
        if status != 0xC0000004:            # STATUS_INFO_LENGTH_MISMATCH
            raise OSError(f"the running processes cannot be listed (0x{status:08X})")
        size = max(size, need.value) + (1 << 18)
    else:
        raise OSError("the running processes cannot be listed")
    base, raw, rows, at = ctypes.addressof(buf), buf.raw, {}, 0
    while True:
        step, threads = struct.unpack_from("<II", raw, at)
        created, = struct.unpack_from("<q", raw, at + 32)
        length, name_at = struct.unpack_from("<H6xQ", raw, at + 56)
        pid, parent = struct.unpack_from("<QQ", raw, at + 80)
        if threads:
            name = ""
            if length and base <= name_at < base + size:
                off = name_at - base
                name = raw[off:off + length].decode("utf-16-le", "replace").lower()
            rows[pid] = (parent, created, name)
        if not step:
            return rows
        at += step


def _win_order(pid: int, start: int):
    """The number of the process in the order of creation since this system was
    installed (``ProcessTelemetryIdInformation``), which no clock is part of."""
    import ctypes
    import struct
    handle = _win_open(pid, 0x1000)
    if not handle:
        return None
    try:
        row = _win_row(handle)
        if row == _UNKNOWN or row[1] != start:
            return None
        nt = _win_dll("ntdll")
        buf = ctypes.create_string_buffer(8192)
        if nt.NtQueryInformationProcess(handle, 64, ctypes.addressof(buf), 8192, None) != 0:
            return None
        return struct.unpack_from("<Q", buf.raw, 8)[0]
    finally:
        _win_close(handle)


def _linux_row(raw: bytes):
    fields = raw[raw.rindex(b")") + 2:].split()
    if fields[0] in (b"Z", b"X"):
        return None
    return (int(fields[1]), int(fields[19]), "")


def _linux_process(pid: int):
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return _linux_row(fh.read())
    except (OSError, ValueError, IndexError):
        return None if _posix_gone(pid) else _UNKNOWN


#: How often :func:`_read_table` lists the processes at most.
_LISTINGS = 20


class _Table(dict):
    """{pid: row}. *whole* is False when processes ended while each listing was read, so
    one that these started may be missing."""
    whole = True


def _read_table(pids, read) -> _Table:
    """The processes *pids* () lists and *read* (pid) can look at. Lists again when one had
    ended before it was read, ``_LISTINGS`` times at most."""
    rows = _Table()
    seen: set = set()
    gone = True
    for _ in range(_LISTINGS):
        gone = False
        for pid in [p for p in pids() if p not in seen]:
            seen.add(pid)
            row = read(pid)
            gone = gone or row is None
            if row and row != _UNKNOWN:
                rows[pid] = row
        if not gone:
            break
    rows.whole = not gone
    return rows


def _linux_table() -> dict:
    rows = _read_table(lambda: [int(n) for n in os.listdir("/proc") if n.isdigit()], _linux_process)
    if os.getpid() not in rows:
        raise OSError("the running processes cannot be listed")
    return rows


def _posix_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return True
    except OSError:
        pass
    return False


def _mac_lib():
    import ctypes
    if "proc" not in _DLLS:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        _DLLS["proc"] = lib
    return _DLLS["proc"]


def _mac_info(pid: int) -> bytes:
    """``struct proc_bsdinfo`` of *pid*, also of one that has ended and was not waited
    for (without the 1 the system says nothing about it), or b""."""
    import ctypes
    buf = ctypes.create_string_buffer(136)
    ctypes.set_errno(0)
    done = _mac_lib().proc_pidinfo(pid, 3, 1, buf, 136)     # PROC_PIDTBSDINFO
    return buf.raw if done == 136 else b""


def _mac_process(pid: int):
    import ctypes
    import errno
    import struct
    raw = _mac_info(pid)
    if not raw:
        gone = ctypes.get_errno() == errno.ESRCH or _posix_gone(pid)
        return None if gone else _UNKNOWN
    if struct.unpack_from("=I", raw, 4)[0] == 5:            # SZOMB
        return None
    sec, usec = struct.unpack_from("=QQ", raw, 120)
    return (struct.unpack_from("=I", raw, 16)[0], sec * 1000000 + usec, "")


def _mac_table() -> dict:
    import ctypes
    lib = _mac_lib()

    def listed() -> "builtins.list":
        count = lib.proc_listallpids(None, 0)
        pids = (ctypes.c_int * (max(count, 0) + 256))()
        count = lib.proc_listallpids(pids, ctypes.sizeof(pids))
        if count <= 0:
            raise OSError("the running processes cannot be listed")
        return [pid for pid in pids[:count] if pid > 0]
    return _read_table(listed, _mac_process)


def _mac_order(pid: int, start: int):
    """When the process started on the clock that counts from boot
    (``proc_pid_rusage``, ``ri_proc_start_abstime``)."""
    import ctypes
    import struct
    row = _mac_process(pid)
    buf = ctypes.create_string_buffer(96)
    if not row or row[1] != start or _mac_lib().proc_pid_rusage(pid, 0, buf) != 0:
        return None
    return struct.unpack_from("=Q", buf.raw, 80)[0]


def _table() -> dict:
    """{pid: row} of every running process. Raises OSError when this system does not
    say."""
    if sys.platform == "win32":
        return _win_table()
    if sys.platform.startswith("linux"):
        return _linux_table()
    if sys.platform == "darwin":
        return _mac_table()
    raise OSError("the running processes cannot be listed on this system")


def _process(pid: int, table=None):
    """The row of *pid*, None when no such process runs, or :data:`_UNKNOWN` when one
    runs that this process may not look at."""
    if sys.platform == "win32":
        return _win_process(pid, table)
    if sys.platform.startswith("linux"):
        return _linux_process(pid)
    if sys.platform == "darwin":
        return _mac_process(pid)
    raise OSError("process start times cannot be read on this system")


def started_at(pid: int) -> float | None:
    """When process *pid* started, epoch seconds, or None when no such process runs or the
    system does not say. Never raises."""
    try:
        row = _process(pid)
        if not row or row[1] <= 0:
            return None
        if sys.platform == "win32":
            return row[1] / 10_000_000 - 11644473600
        if sys.platform == "darwin":
            return row[1] / 1_000_000
        return (time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
                + row[1] / os.sysconf("SC_CLK_TCK"))
    except Exception:
        return None


def _own_row():
    if sys.platform == "win32":
        import ctypes
        return _win_row(ctypes.c_void_p(-1))
    return _process(os.getpid())


def _order(pid: int, start: int):
    """A number that is smaller for a process that started earlier on this boot,
    whatever was done to the clock, or None when the system does not say."""
    if sys.platform == "win32":
        return _win_order(pid, start)
    if sys.platform == "darwin":
        return _mac_order(pid, start)
    return start


def _later(one, other):
    """Whether process *one* started after *other*, each ``(pid, start number)``; by the
    clock when the system gives no order."""
    first, second = _order(*one), _order(*other)
    if first is None or second is None:
        first, second = one[1], other[1]
    return first > second


# --------------------------------------------------------------------------- #
#  Start times, machine and folder as text                                     #
# --------------------------------------------------------------------------- #

_BOOT = None


def _boot() -> str:
    """Linux: the boot that start ticks count from. Empty elsewhere."""
    global _BOOT
    if _BOOT is None:
        _BOOT = ""
        if sys.platform.startswith("linux"):
            with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
                number = int(fh.read().strip().replace("-", ""), 16)
            _BOOT = f"{number:032x}"
    return _BOOT


def _text(number: int) -> str:
    return f"{_boot()}.{number}" if _boot() else str(number)


def _digits(text: str) -> bool:
    return text.isascii() and text.isdigit() and len(text) < 24 and str(int(text)) == text


def _number(started: str):
    """The number in *started*, or None when it counts from another boot."""
    boot, _, number = started.rpartition(".")
    return int(number) if boot == _boot() and _digits(number) else None


def _mac_uuid() -> str:
    """This Mac's hardware UUID."""
    import ctypes
    raw, wait = (ctypes.c_ubyte * 16)(), (ctypes.c_long * 2)(1, 0)
    if ctypes.CDLL(None).gethostuuid(raw, wait) != 0:
        raise OSError("this machine has no id")
    return bytes(raw).hex()


def _machine() -> str:
    """The process table this process is in, which the machine's name is not part of:
    one machine, and on Linux one pid namespace."""
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return str(winreg.QueryValueEx(key, "MachineGuid")[0])
    if sys.platform.startswith("linux"):
        text = str(os.stat("/proc/self/ns/pid").st_ino)
        try:
            with open("/etc/machine-id", encoding="ascii") as fh:
                return text + fh.read().strip()
        except (OSError, ValueError):
            return text + _boot()
    return _mac_uuid()


def _hex(text: str, length: int = 16) -> bool:
    return len(text) == length and not set(text) - set("0123456789abcdef")


def _here(install: str) -> str:
    """The id of the folder *install* on this machine. A renamed folder keeps it, a
    copy has another one."""
    at, value = os.stat(install), 0xCBF29CE484222325
    for byte in f"{_machine()} {at.st_dev & 0xFFFFFFFF} {at.st_ino}".encode("utf-8", "replace"):
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


# --------------------------------------------------------------------------- #
#  The files                                                                   #
# --------------------------------------------------------------------------- #
# Text lines: the name of the file without ".proc", the purpose, "pid-start" of the
# parent or nothing, then "pid-start" of each program opened for the user.

_CURRENT = None
_PROBLEM = "localm has not been imported"
_PLACE = ("", "")           # install and id of the record this process writes to


def root() -> str:
    """The folder of the install this code is part of."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def current():
    """The :class:`Entry` of this process, or None when it has no file; :func:`problem`
    says why."""
    return _CURRENT if _CURRENT is not None and _CURRENT.pid == os.getpid() else None


def problem() -> str:
    """Why this process has no entry. Empty when it has one."""
    if current() is not None:
        return ""
    return _PROBLEM or "a forked child has no entry of its own"


def _is_link(at) -> bool:
    """Whether the lstat result *at* is of a symbolic link or a junction."""
    return stat.S_ISLNK(at.st_mode) or bool(getattr(at, "st_reparse_tag", 0) & 0x20000000)


def _folder(install: str) -> tuple:
    """The folder of the record and the users whose files in it are believed (None: not
    looked at), or ``("", None)`` when there is no record. Raises OSError when what is
    there is not used."""
    folder = os.path.join(install, FOLDER)
    try:
        at = os.lstat(folder)
    except FileNotFoundError:
        return "", None
    if _is_link(at) or not stat.S_ISDIR(at.st_mode):
        raise OSError(f"{FOLDER} is a link or not a folder")
    if sys.platform == "win32":
        return folder, None
    users = {os.geteuid()} if os.geteuid() else {0, os.stat(install).st_uid}
    if at.st_uid not in users:
        raise OSError(f"{FOLDER} belongs to another user")
    return folder, users


def _make_folder(install: str) -> None:
    if (os.path.basename(install).lower() in ("site-packages", "dist-packages")
            or not os.path.isfile(os.path.join(install, "pyproject.toml"))):
        raise OSError("this is not an install that updates itself")
    folder = os.path.join(install, FOLDER)
    try:
        os.mkdir(folder, 0o777 if sys.platform == "win32" else 0o700)
    except FileExistsError:
        return
    if sys.platform != "win32" and os.geteuid() == 0:
        os.chown(folder, os.stat(install).st_uid, -1, follow_symlinks=False)


def _key(text: str):
    """``(pid, start)`` of "pid-start", or None."""
    pid, _, started = text.partition("-")
    boot, dot, number = started.rpartition(".")
    if not _digits(pid) or not 0 < int(pid) < 1 << 32 or not _digits(number):
        return None
    return (int(pid), started) if not dot or _hex(boot, 32) else None


def _said(here: str, name: str):
    """``(pid, start)`` of the file name of an entry of this machine and folder, whole or
    being written, or None."""
    if not name.startswith(here + "-"):
        return None
    body, _, end = name[len(here) + 1:].rpartition(".")
    if end == "new":
        body, _, number = body.rpartition(".")
        return _key(body) if _hex(number, 8) else None
    return _key(body) if end == "proc" else None


def _name(here: str, pid: int, started: str) -> str:
    """The name of the file of an entry: hex, digits, hex and digits, whatever is given.
    Raises ValueError for anything else than the parts of a name."""
    boot, _, number = started.rpartition(".")
    when = f"{int(number)}"
    if boot:
        when = f"{int(boot, 16):032x}.{when}"
    name = f"{int(here, 16):016x}-{int(pid)}-{when}.proc"
    if type(pid) is not int or not _hex(here) or _said(here, name) != (pid, started):
        raise ValueError("not the parts of a name")
    return name


def _content(name: str, entry: Entry) -> bytes:
    keys = [entry.parent, *sorted(entry.users or ())]
    lines = [name[:-5], entry.purpose, *("%d-%s" % k if k else "" for k in keys)]
    return ("\n".join(lines) + "\n").encode("ascii")


def _patiently(call, *args):
    """``call(*args)``, tried again for a moment while Windows says that another
    program has the file."""
    for _ in range(20 if sys.platform == "win32" else 0):
        try:
            return call(*args)
        except PermissionError:
            import time
            time.sleep(0.01)
    return call(*args)


def _write(place, entry: Entry, *, replace: bool = True) -> None:
    """Write the file of *entry* whole, or not at all. Without *replace* a file that is
    there already stays."""
    install, here = place
    folder = _folder(install)[0]
    if not folder:
        raise FileNotFoundError(FOLDER)
    name = _name(here, entry.pid, entry.start)
    path = os.path.join(folder, name)
    if not replace and os.path.lexists(path):
        return
    new = f"{path[:-5]}.{os.urandom(4).hex()}.new"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(new, flags, 0o600)
    try:
        try:
            os.write(fd, _content(name, entry))
        finally:
            os.close(fd)
        _patiently(os.replace, new, path)
    except BaseException:
        _unlink(new)
        raise


def _parent_of(pid: int, row):
    """``(pid, start)`` of the parent that *row*, the row of *pid*, names, or None when
    it has gone or started after its child."""
    other = _process(row[0]) if row[0] else None
    if not other or other == _UNKNOWN or _later((row[0], other[1]), (pid, row[1])):
        return None
    return (row[0], _text(other[1]))


def _purpose(argv) -> str:
    """What the interpreter started as *argv* is."""
    if "--multiprocessing-fork" in argv:
        return "worker"
    args = iter(argv[1:])
    for arg in args:
        if arg == "-m":
            module = next(args, "")
            if module != "localm":
                known = module.startswith("localm.") and module.replace(".", "").replace(
                    "_", "").isalnum() and module.isascii()
                return module if known else "script"
            break
        if arg in ("-X", "-W"):
            next(args, None)
        elif not arg.startswith("-"):
            base = os.path.basename(arg).lower()
            if base not in SCRIPTS:
                return "script"
            if SCRIPTS[base]:
                return SCRIPTS[base]
            break
        elif arg.startswith("-c"):
            return "script"
    return next((a for a in args if a in COMMANDS), "command")


def enter() -> None:
    """Record this process. Called once, by ``localm/__init__.py``, before anything
    else of localm is imported, or, when this module could not be imported then, by
    :mod:`localm.procs_repair` once it is repaired. Never raises: a process that cannot
    be recorded has no entry (:func:`current`)."""
    global _CURRENT, _PLACE, _PROBLEM
    if os.environ.get("LOCALM_CONTAINER_IMAGE"):
        _PROBLEM = "the container image keeps no record"
        return
    try:
        row = _own_row()
        if not row or row == _UNKNOWN:
            raise OSError("the start time of this process cannot be read")
        entry = Entry(os.getpid(), _text(row[1]), _purpose(sys.orig_argv),
                      _parent_of(os.getpid(), row))
        install = root()
        if not _folder(install)[0]:
            _make_folder(install)
        place = (install, _here(install))
        _write(place, entry)
        _CURRENT, _PLACE, _PROBLEM = entry, place, ""
        _sweep(*place)
    except Exception as e:
        _PROBLEM = str(e) or type(e).__name__


def start(args, *, purpose: str, **kwargs):
    """``subprocess.Popen(args, **kwargs)`` for a long-lived or detached program of
    localm that does not import localm, recorded as *purpose* (lower-case words)."""
    import subprocess
    if not (purpose.replace(" ", "").isalnum() and purpose.isascii()):
        raise ValueError(purpose)
    proc = subprocess.Popen(args, **kwargs)
    me = current()
    if me is not None:
        try:
            row = _process(proc.pid)
            if row and row != _UNKNOWN and row[0] == me.pid:
                _write(_PLACE, Entry(proc.pid, _text(row[1]), purpose, me.key), replace=False)
        except Exception:
            return proc
    return proc


def record(pid: int, *, purpose: str):
    """Record the running process *pid*, a program of localm that this process started
    through another one and that does not import localm, as *purpose* (see
    :func:`start`). Returns its :class:`Entry`, or None when this process keeps no
    records or *pid* does not run."""
    me = current()
    if me is None:
        return None
    row = _process(pid)
    if not row or row == _UNKNOWN:
        return None
    entry = Entry(pid, _text(row[1]), purpose, me.key)
    _write(_PLACE, entry, replace=False)
    return entry


def _own_children() -> set:
    table = _table()
    return {(pid, _text(row[1])) for pid, row in table.items() if row[0] == os.getpid()}


def open_for_user(call, *args, **kwargs):
    """``call(*args, **kwargs)``, which opens something in a program of the user (a web
    browser, a viewer, an editor). The programs this process starts meanwhile are noted
    as the user's: never listed, never ended."""
    global _CURRENT
    me, before = current(), set()
    try:
        before = _own_children() if me is not None else set()
    except Exception:
        me = None
        _note("a program opened for the user cannot be noted")
    try:
        opened_here = _open_at_normal_priority(call, args, kwargs)
        if opened_here is not _NOT_OPENED:
            return opened_here
        return call(*args, **kwargs)
    finally:
        if me is not None:
            try:
                opened = _own_children() - before
                me = current()
                if opened and me is not None:
                    entry = Entry(me.pid, me.start, me.purpose, me.parent,
                                  users=(me.users or frozenset()) | opened)
                    _write(_PLACE, entry)
                    _CURRENT = entry
            except Exception:
                _note("a program opened for the user could not be noted")


_NOT_OPENED = object()

# What a trampoline runs for each opener open_for_user hands to one: the
# argument is sys.argv[1]; the exit code is 0 when it opened.
_TRAMPOLINE_CODE = {
    "startfile": "import os, sys; os.startfile(sys.argv[1])",
    "browser": "import sys, webbrowser; sys.exit(0 if webbrowser.open(sys.argv[1]) else 1)",
}


_OPENER_KINDS = {
    ("nt", "startfile"): "startfile",
    ("webbrowser", "open"): "browser",
    ("webbrowser", "open_new"): "browser",
    ("webbrowser", "open_new_tab"): "browser",
}


def _opener_kind(call):
    """``"startfile"`` for ``os.startfile``, ``"browser"`` for
    ``webbrowser.open`` and its variants, by the callable's module and name;
    else None."""
    return _OPENER_KINDS.get((str(getattr(call, "__module__", "")), str(getattr(call, "__name__", ""))))


def _open_at_normal_priority(call, args, kwargs):
    """On Windows, open a URL or file that *call* (``os.startfile`` or
    ``webbrowser.open``) would open, from a trampoline process started at
    normal memory priority (``_mp_spawn.start_at_normal_memory_priority``), so
    the program it opens does not inherit localm's very low priority. Returns
    what *call* would (True/False for the browser, None for startfile), or
    ``_NOT_OPENED`` for any other call, platform or arguments. A trampoline
    that fails or cannot start is logged at WARNING; the browser then returns
    False, as ``webbrowser.open`` does, and startfile raises OSError."""
    import sys
    kind = _opener_kind(call)
    if (sys.platform != "win32" or kind is None or kwargs or len(args) != 1
            or not isinstance(args[0], str)):
        return _NOT_OPENED
    import logging
    import subprocess
    try:
        proc = start_at_normal_memory_priority(
            [sys.executable, "-I", "-c", _TRAMPOLINE_CODE[kind], args[0]])
    except OSError as e:
        if kind == "startfile":
            raise
        logging.getLogger("localm").warning("opening the browser failed: %s", e)
        return False
    try:
        code = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        logging.getLogger("localm").warning("opening %s: the opener is still running after 30 s",
                                            kind)
        return True if kind == "browser" else None
    if code != 0:
        logging.getLogger("localm").warning("opening %s failed (exit code %s)", kind, code)
        if kind == "startfile":
            raise OSError(f"could not open {args[0]} (exit code {code})")
        return False
    return True if kind == "browser" else None


def start_at_normal_memory_priority(argv: list):
    """Start *argv* hidden, with MEMORY_PRIORITY_NORMAL, whatever this process's
    own memory priority: the child is created suspended, its priority set through
    its process handle (``SetProcessInformation``), then resumed
    (``NtResumeProcess``), so every process it starts inherits normal priority.
    A priority that cannot be set is logged at WARNING and the child still runs.
    Windows-only. Raises OSError when the child cannot be started."""
    import ctypes
    import logging
    import subprocess
    from ctypes import wintypes

    create_suspended = 0x00000004
    create_no_window = 0x08000000
    ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    proc = subprocess.Popen(argv, creationflags=create_suspended | create_no_window)
    handle = wintypes.HANDLE(int(proc._handle))  # type: ignore[attr-defined]
    try:
        if not _set_memory_priority(handle, 5):
            logging.getLogger("localm").warning(
                "%s: memory priority not set to normal (error %s); it runs at localm's "
                "very low priority", argv[0], getattr(ctypes, "get_last_error", lambda: 0)())
    finally:
        status = ntdll.NtResumeProcess(handle) & 0xFFFFFFFF
        if status != 0:
            logging.getLogger("localm").warning(
                "%s: could not be resumed (status %#x); ending it", argv[0], status)
            proc.kill()
    return proc


def _set_memory_priority(handle, priority: int) -> bool:
    """Set the memory priority of the process behind *handle*; True on success."""
    import ctypes
    from ctypes import wintypes

    class _MemoryPriorityInformation(ctypes.Structure):
        _fields_ = [("MemoryPriority", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    info = _MemoryPriorityInformation(priority)
    return bool(kernel32.SetProcessInformation(handle, 0, ctypes.byref(info), ctypes.sizeof(info)))


def _note(text: str) -> None:
    import logging
    logging.getLogger("localm").debug("procs: %s", text, exc_info=True)


# --------------------------------------------------------------------------- #
#  Reading                                                                     #
# --------------------------------------------------------------------------- #

def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _state(pid: int, start: str, table=None):
    """True when the process *pid* that started at *start* runs, False when it does
    not, None when one with that pid runs whose start cannot be read."""
    number = _number(start)
    if number is None:
        return False
    row = table.get(pid) if table else None
    if not row or row[1] != number:
        row = _process(pid, table)
    if row == _UNKNOWN:
        return None
    return bool(row) and row[1] == number


def alive(entry: Entry) -> bool:
    """Whether the process of *entry* still runs. One that cannot be looked at (it
    belongs to another account) counts as running."""
    return _state(entry.pid, entry.start) is not False


def _own_file(path: str, users) -> bool:
    """Whether there is a regular file of one of *users* at *path*."""
    try:
        at = os.lstat(path)
    except FileNotFoundError:
        return False
    return (not _is_link(at) and stat.S_ISREG(at.st_mode)
            and (users is None or at.st_uid in users))


def _believed(folder: str, users, name: str, said) -> "Entry | None":
    """The entry in the file *name*, which names the process *said*, or None when it is
    not believed. Raises OSError when it cannot be read."""
    import errno
    path = os.path.join(folder, name)
    if not _own_file(path, users):
        return None
    flags = os.O_RDONLY | sum(getattr(os, f, 0) for f in (
        "O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"))
    try:
        fd = os.open(path, flags)
    except OSError as e:
        if e.errno in (errno.ENOENT, errno.ELOOP):
            return None
        raise
    try:
        now = os.fstat(fd)
        if (not stat.S_ISREG(now.st_mode) or now.st_size > _MAX_BYTES
                or (users is not None and now.st_uid not in users)):
            return None
        lines = os.read(fd, _MAX_BYTES).decode("ascii").split("\n")
    except ValueError:
        return None
    finally:
        os.close(fd)
    if len(lines) < 4 or lines.pop() or lines[0] != name[:-5] or not lines[1].isprintable():
        return None
    parent, opened = _key(lines[2]), [_key(k) for k in lines[3:]]
    if None in opened or (lines[2] and not parent):
        return None
    return Entry(said[0], said[1], lines[1], parent, users=opened)


def _drop(folder: str, users, name: str, said) -> None:
    """Delete the file *name* of the ended process *said* if it is believed, or is an
    own one that was never written whole."""
    path = os.path.join(folder, name)
    try:
        if (_own_file(path, users) if name.endswith(".new")
                else _believed(folder, users, name, said)):
            os.unlink(path)
    except OSError:
        pass


def _sweep(install: str, here: str) -> None:
    """Delete the files of ended processes among :data:`_SWEEP` of them."""
    folder, users = _folder(install)
    names = [n for n in os.listdir(folder) if n.startswith(here)]
    for i in range(min(_SWEEP, len(names))):
        name = names[(os.getpid() // 4 + i) % len(names)]
        said = _said(here, name)
        if said and _state(*said, {}) is False:
            _drop(folder, users, name, said)


def _held_by(path: str, holders) -> tuple:
    """Which programs have the file at *path* open, as *holders* says."""
    try:
        found = holders([path]) if holders else []
    except Exception:
        found = []
        _note("what has a file of the record open cannot be told")
    return tuple({"path": path, "pid": h.get("pid"), "name": h.get("name") or ""}
                 for h in found) or ({"path": path, "pid": None, "name": ""},)


def _program(pid: int) -> str:
    """The program file of *pid*, or "" when the system does not say."""
    if sys.platform == "win32":
        return _win_image(pid)
    if sys.platform == "darwin":
        import ctypes
        buf = ctypes.create_string_buffer(4096)
        done = _mac_lib().proc_pidpath(pid, buf, 4096)
        return os.fsdecode(buf.raw[:done]) if done > 0 else ""
    try:
        return os.readlink(f"/proc/{int(pid)}/exe")
    except OSError:
        return ""


def _recorded(install: str, table: dict, patience: float = 0.0, holders=None) -> dict:
    """{pid: Entry} of the running processes that have a file; deletes the files of
    those that have ended. A file that cannot be read is tried again for *patience*
    seconds in all. Raises OSError when the record cannot be read, or when it cannot be
    told whose file that is or whether its process runs."""
    import time
    folder, users = _folder(install)
    if not folder:
        return {}
    here, found, held = _here(install), {}, {}

    def look(name: str, said) -> None:
        try:
            entry = _believed(folder, users, name, said)
        except OSError:
            held[name] = said
            return
        held.pop(name, None)
        if entry is not None:
            found[entry.pid] = entry

    for name in os.listdir(folder):
        said = _said(here, name)
        if said is None:
            continue
        if _state(*said, table) is False:
            _drop(folder, users, name, said)
            continue
        if not name.endswith(".new"):
            look(name, said)
    deadline = time.monotonic() + patience
    while held and time.monotonic() < deadline:
        time.sleep(0.05)
        for name, said in tuple(held.items()):
            look(name, said)
    for name, (pid, at) in held.items():
        path = os.path.join(folder, name)
        try:
            if not _own_file(path, users):
                continue
        except OSError as e:
            raise CannotTell(f"{FOLDER}/{name} cannot be read: {e.strerror}",
                             _held_by(path, holders)) from e
        running = _state(pid, at)
        if running is None:
            raise CannotTell(f"{FOLDER}/{name} cannot be read", _held_by(path, holders))
        if running:
            found[pid] = Entry(pid, at, "unknown", users=None)
            found[pid].in_the_way = ({"path": path, "pid": None, "name": ""},)
    return found


def _children(table: dict) -> dict:
    """{pid: the pids that name it as their parent}. Whether it is, _proven says."""
    out: dict = {}
    for pid, row in table.items():
        if row[0] != pid and row[0] in table:
            out.setdefault(row[0], []).append(pid)
    return out


def _proven(above: int, pid: int, table: dict) -> bool:
    """Whether the process *above* is the parent of *pid*, which names that number: it
    did not start after its child."""
    return not _later((above, table[above][1]), (pid, table[pid][1]))


# --------------------------------------------------------------------------- #
#  Programs of the user                                                        #
# --------------------------------------------------------------------------- #

def _win_image(pid: int) -> str:
    import ctypes
    k32 = _win_dll("kernel32")
    handle = _win_open(pid, 0x1000)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = ctypes.c_uint32(32768)
        k32.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        done = k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.addressof(size))
        return buf.value if done else ""
    finally:
        _win_close(handle)


def _win_console_program(image: str) -> bool:
    """Whether the program file *image* is one for the console, as every tool is and no
    web browser, viewer or editor with a window of its own."""
    import struct
    try:
        with open(image, "rb") as fh:
            raw = fh.read(4096)
        return struct.unpack_from("<H", raw, struct.unpack_from("<I", raw, 0x3C)[0] + 92)[0] == 3
    except (OSError, struct.error):
        return False


def _win_session(pid: int) -> int:
    import ctypes
    k32 = _win_dll("kernel32")
    got = ctypes.c_uint32(0)
    k32.ProcessIdToSessionId.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    return got.value if k32.ProcessIdToSessionId(pid, ctypes.addressof(got)) else -1


def _win_windows():
    """The pids that show a window of their own, console windows left out, or None when
    this process cannot see the windows of the user: it is a service, came over the
    network, or runs on another desktop."""
    import ctypes
    if sys.platform != "win32":
        return None
    user, k32 = _win_dll("user32"), _win_dll("kernel32")
    for fn in (user.GetProcessWindowStation, user.GetThreadDesktop):
        fn.restype = ctypes.c_void_p
    user.GetProcessWindowStation.argtypes = []
    user.GetThreadDesktop.argtypes = [ctypes.c_uint32]
    user.GetUserObjectInformationW.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    text = ctypes.create_unicode_buffer(256)
    for handle, usual in ((user.GetProcessWindowStation(), "WinSta0"),
                          (user.GetThreadDesktop(k32.GetCurrentThreadId()), "Default")):
        if not handle or not user.GetUserObjectInformationW(
                handle, 2, ctypes.addressof(text), 512, None) or text.value != usual:
            return None
    pids: set = set()
    owner = ctypes.c_uint32(0)
    for fn in (user.IsWindowVisible, user.GetWindow, user.GetClassNameW,
               user.GetWindowThreadProcessId):
        fn.restype = ctypes.c_void_p
    user.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    user.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    user.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    def see(hwnd, _):
        if user.IsWindowVisible(hwnd) and not user.GetWindow(hwnd, 4):     # GW_OWNER
            user.GetClassNameW(hwnd, text, 64)
            if text.value not in ("ConsoleWindowClass", "PseudoConsoleWindow"):
                user.GetWindowThreadProcessId(hwnd, ctypes.addressof(owner))
                pids.add(owner.value)
        return 1

    proto = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    user.EnumWindows.argtypes = [proto, ctypes.c_void_p]
    return pids if user.EnumWindows(proto(see), None) else None


def _within(path: str, folder: str) -> bool:
    path, folder = (os.path.normcase(os.path.realpath(p)) for p in (path, folder))
    return os.path.dirname(folder) != folder and path.startswith(folder + os.sep)


def _users_own(install: str, table: dict):
    """A test ``(pid, above, direct)`` for an unrecorded program below a recorded
    process: True when it is, or may be, a program of the user. *above* started it and
    *direct* is the entry of *above*, or None when it has none.

    Windows: a program that is not one for the console, or shows a window. When the
    windows cannot be seen, a console program that localm started itself is a tool (the
    places that open something for the user go through open_for_user), and one further
    down may be the user's. Elsewhere: a program in a session of its own."""
    if sys.platform == "win32":
        windows = _win_windows()
        mine = _win_session(os.getpid())

        def may_be(pid: int, above: int, direct) -> bool:
            if table[pid][2] in _CONSOLE_HOSTS or (direct and direct.users is None):
                return True
            if table[pid][2] == _APP_WINDOW and (direct or table[above][2] == _APP_WINDOW):
                return False
            image = _win_image(pid)
            if image and _within(image, install):
                return False
            if not image or not _win_console_program(image):
                return True
            if windows is None or _win_session(pid) != mine:
                return not (direct or _is_starter(above, install, table))
            return pid in windows
        return may_be

    def own_session(pid: int, above: int, direct) -> bool:
        if direct and direct.users is None:
            return True
        try:
            return os.getsid(pid) != os.getsid(above)
        except OSError:
            return True
    return own_session


def _below(top: int, install: str, recorded: dict, table: dict, children: dict, skip) -> dict:
    """{pid: Entry} of the running processes of localm below *top*, without it."""
    found: dict = {}
    users = {k for e in recorded.values() for k in e.users or ()}
    todo = [top]
    while todo:
        above = todo.pop()
        for pid in children.get(above, ()):
            if pid in found or pid == top or not _proven(above, pid, table):
                continue
            entry = recorded.get(pid)
            if entry is None:
                key = (pid, _text(table[pid][1]))
                if key in users or skip(pid, above, recorded.get(above)):
                    continue
                entry = Entry(*key, "tool", (above, _text(table[above][1])), recorded=False)
            found[pid] = entry
            todo.append(pid)
    return found


def _is_starter(pid: int, install: str, table: dict) -> bool:
    """Windows: whether *pid* is a program in the venv of *install* that only starts the
    real interpreter and ends with it (``python.exe`` and ``localm.exe`` of a venv)."""
    if sys.platform != "win32":
        return False
    image = _win_image(pid)
    scripts = os.path.join(os.path.realpath(install), ".venv", "Scripts")
    return bool(image) and os.path.normcase(
        os.path.dirname(os.path.realpath(image))) == os.path.normcase(scripts)


def _starters(pid: int, install: str, table: dict) -> dict:
    """The starters above *pid* (:func:`_is_starter`)."""
    found: dict = {}
    while sys.platform == "win32":
        above = table[pid][0] if pid in table else 0
        if (above not in table or above in found or not _is_starter(above, install, table)
                or not _proven(above, pid, table)):
            break
        pid = above
        found[pid] = Entry(pid, _text(table[pid][1]), "starter",
                           _parent_of(pid, table[pid]), recorded=False)
    return found


def _unrecorded_above(pid: int, recorded: dict, table: dict) -> set:
    """Windows: the pids above *pid* up to the next process of *recorded*, that one left
    out. The program in a venv, wherever that lies, that started *pid* and takes it along
    when it is ended is among them. Empty elsewhere, and for a *pid* not in *table*."""
    found: set = set()
    while sys.platform == "win32" and pid in table:
        above = table[pid][0]
        if (above not in table or above in found or above in recorded
                or not _proven(above, pid, table)):
            break
        found.add(above)
        pid = above
    return found


def _sorted(entries: dict):
    return sorted(entries.values(), key=lambda e: (_number(e.start) or 0, e.pid))


def _all(install: str, table: dict, recorded: dict) -> dict:
    found = dict(recorded)
    children, skip = _children(table), _users_own(install, table)
    for pid in recorded:
        if pid in table:
            found.update(_below(pid, install, recorded, table, children, skip))
            for above, entry in _starters(pid, install, table).items():
                found.setdefault(above, entry)
    return found


def list(install=None, *, holders=None):
    """Every running process of the install at *install* (this one by default), oldest
    first: those that have a file, the short tools below them, and on Windows the venv
    programs that started them. The caller and what :func:`end_others` spares are among
    them: one that needs the files of the install free looks here for what still runs.
    Empty for an install without a record (:func:`current` is None there). *holders* is
    asked with ``[path]`` which programs have a file open that cannot be read, and answers
    ``[{"pid", "name"}]``. Raises OSError when the processes of this system or the record
    cannot be read, :class:`CannotTell` for one file of it."""
    install = os.fspath(install or root())
    if not _folder(install)[0]:
        return []
    table = _table()
    found = _all(install, table, _recorded(install, table, _PATIENCE_S, holders))
    for entry in found.values():
        _ask(entry, holders)
    return _sorted(found)


def _ask(entry: Entry, holders) -> None:
    if entry.users is None:
        entry.in_the_way = _held_by(entry.in_the_way[0]["path"], holders)


def descendants(entry: Entry, install=None):
    """The running processes of localm that *entry* started and those they started,
    without *entry*."""
    install = os.fspath(install or root())
    table = _table()
    if _state(entry.pid, entry.start, table) is not True:
        return []
    recorded = _recorded(install, table, _PATIENCE_S)
    return _sorted(_below(entry.pid, install, recorded, table, _children(table),
                          _users_own(install, table)))


# --------------------------------------------------------------------------- #
#  Ending                                                                      #
# --------------------------------------------------------------------------- #

def _ancestors(pid: int, table: dict) -> set:
    """*pid* and every process above it, also one whose place there is not proven."""
    found = {pid}
    while pid in table and table[pid][0] in table and table[pid][0] not in found:
        above = table[pid][0]
        if _later((above, table[above][1]), (pid, table[pid][1])):
            break
        found.add(above)
        pid = above
    return found


def ended(pid: int) -> None:
    """Remove the load marks of process *pid* from the data folder, keeping one that says
    its load ran long (``"slow"``). Call it where LocaLM itself ends *pid*, or replaces
    its program. Nothing is done when no data folder is known. Never raises."""
    try:
        home = data_home() if data_home is not None else os.environ.get("LOCALM_HOME", "").strip()
        if not home:
            return
        folder = os.path.join(str(home), LOAD_MARK_FOLDER)
        names = os.listdir(folder)
    except Exception:  # ending a process goes on without the data folder
        return
    for name in names:
        if not (name.startswith(f"{LOAD_MARK_PREFIX}{pid}-") and name.endswith(".json")):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as f:
                mark = json.load(f)
        except (OSError, ValueError, RecursionError):
            mark = None
        if isinstance(mark, dict) and mark.get("slow"):
            continue
        try:
            os.remove(path)
        except OSError:
            pass


def _end(entry: Entry, force: bool) -> None:
    """Ask the process of *entry* to end, or end it. Nothing else is ever reached: the
    start time is read through the same handle that ends it."""
    if sys.platform == "win32":
        import ctypes
        handle = _win_open(entry.pid, 0x1001)           # QUERY_LIMITED | TERMINATE
        if not handle:
            return
        try:
            row = _win_row(handle)
            if row and row != _UNKNOWN and _text(row[1]) == entry.start:
                k32 = _win_dll("kernel32")
                k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                k32.TerminateProcess(handle, 1)
                ended(entry.pid)
        finally:
            _win_close(handle)
        return
    import signal
    sig = signal.SIGKILL if force else signal.SIGTERM
    fd = None
    try:
        if hasattr(os, "pidfd_open"):
            fd = os.pidfd_open(entry.pid)
        if _state(entry.pid, entry.start) is not True:
            return
        if fd is not None:
            signal.pidfd_send_signal(fd, sig)
        else:
            os.kill(entry.pid, sig)
        ended(entry.pid)
    except OSError:
        return
    finally:
        if fd is not None:
            os.close(fd)


def end_others(install=None, *, timeout: float = 20.0,
               spare: "Iterable[Entry | int] | Callable[[builtins.list[Entry]], Iterable[Entry | int]]" = (),
               holders=None):
    """End every process of the install except this one, every process above it (a
    localm command that waits for this one among them), what this one started, and
    *spare* (entries or pids, or a function that gets the entries of all running processes,
    oldest first, and says which). What any other spared process started is not spared.
    Watchdogs end first. An MCP process watcher (:data:`WATCHER_MODULE`) is left to do
    its work and end by itself; it is ended only if it still runs
    :data:`_WATCHER_GRACE_S` after everything else has gone, or through most of
    *timeout*. A process whose file cannot be read is waited for through most of
    *timeout* and then ended alone: what it started may be a program of the user. On
    Windows the unrecorded programs a spared or awaited process was started through
    (:func:`_unrecorded_above`) are left alone as long as it is. A process that starts
    meanwhile is ended as well, unless its starter was ended in the same moment and it
    has no file: then nothing names it.

    Returns the entries that still run after *timeout* seconds of those it tried to end,
    each with what is in the way (:class:`Entry`); *holders* is as in :func:`list`.
    Empty does not say that the files of the install are free: a spared process may have
    some open, and :func:`list` names it. Raises OSError when the processes of this
    system or the record cannot be read."""
    import time
    install = os.fspath(install or root())
    if not _folder(install)[0]:
        return []
    begun = quiet = time.monotonic()
    asked: dict = {}
    me = os.getpid()
    while True:
        table = _table()
        recorded = _recorded(install, table, holders=holders)
        entries = _sorted(_all(install, table, recorded))
        named = {s.pid if isinstance(s, Entry) else s
                 for s in (spare(entries) if callable(spare) else spare)}
        spared = named | _ancestors(me, table) | set(_below(
            me, install, recorded, table, _children(table), lambda *_: False))
        for pid in named:
            spared |= _unrecorded_above(pid, recorded, table)
        rest = [e for e in entries if e.pid not in spared]
        now = time.monotonic()
        # A watcher and what it was started through.
        held = {e.pid for e in rest if e.purpose == WATCHER_MODULE}
        for pid in tuple(held):
            held |= _unrecorded_above(pid, recorded, table)
        if any(e.pid not in held for e in rest):
            quiet = now
        if now - quiet >= _WATCHER_GRACE_S or now - begun >= 0.7 * timeout:
            held = set()
        if now - begun < 0.7 * timeout:
            # A process whose file cannot be read and what it was started through.
            for entry in rest:
                if entry.users is None:
                    held |= {entry.pid} | _unrecorded_above(entry.pid, recorded, table)
        for entry in sorted(rest, key=lambda e: "watchdog" not in e.purpose):
            if entry.pid in held:
                continue
            first = asked.setdefault(entry.key, now)
            _end(entry, now - first >= _POSIX_GRACE_S)
        if not rest:
            return []
        if now - begun > timeout:
            rest = [e for e in rest if alive(e)]
            for entry in rest:
                _ask(entry, holders)
                path = _program(entry.pid)
                name = os.path.basename(path) or table.get(entry.pid, _UNKNOWN)[2]
                entry.in_the_way += ({"path": path, "pid": entry.pid, "name": name},)
            return rest
        time.sleep(0.1)

# --------------------------------------------------------------------------- #
#  What a child of this process has started                                    #
# --------------------------------------------------------------------------- #

def key_of(pid: int):
    """``(pid, start)`` of the running process *pid*, or None when it is not running
    or the system does not say."""
    row = _process(pid)
    if not row or row == _UNKNOWN:
        return None
    return (pid, _text(row[1]))


def any_ended(keys) -> bool:
    """Whether one of the processes *keys*, each a ``(pid, start)``, runs no more."""
    return any(_state(*key) is False for key in keys)


class Descendants:
    """A program this process started and every process below it, to be ended with it.

    *root* is its :func:`key_of`. *session* is its session off Windows (read from
    the system when not given). Members are remembered, so one whose parent has
    ended since is still ended. Each process is named by pid and start time, so a
    reused pid is never reached.

    What a member left behind when it ended is found too: on Windows because a
    handle to each member is held until its children are members, so no other
    process gets its pid; off Windows when the root leads a process group, by
    that group. A member that has ended and been looked at is dropped. After
    :meth:`close` nothing is added. Threads may share one object.

    *label* is what the root was given in :data:`LABEL_ENV`; a program carrying it
    whose chain of starters is gone is added with :meth:`adopt`."""

    def __init__(self, root: tuple, session=None, label: str = "") -> None:
        import threading
        self.root = root
        self.label = label
        self.members: set = set()
        self.closed = False
        self._lock = threading.Lock()
        self._handles: dict = {}
        self.above: dict = {}       # pid of a member -> pid of what started it
        self._ended: set = set()    # members dropped by the last adopt()
        self._whole = True          # what the last list of the processes was
        self._spared: set = set()   # pids doomed() left out
        self.group = False
        if sys.platform != "win32":
            try:
                self.group = os.getpgid(root[0]) == root[0]
            except OSError:
                pass
        if session is None:
            session = 0
            if sys.platform != "win32":
                try:
                    session = os.getsid(root[0])
                except OSError:
                    pass
        self.session = session
        self.add(root)

    def add(self, key: tuple) -> bool:
        """Remember the process *key*; False when it already is a member or the
        object is closed."""
        with self._lock:
            if self.closed or key in self.members:
                return False
            self.members.add(key)
            if sys.platform == "win32":
                handle = _win_open(key[0], 0x1000)      # QUERY_LIMITED_INFORMATION
                if handle:
                    row = _win_row(handle)
                    if row != _UNKNOWN and _text(row[1]) == key[1]:
                        self._handles[key] = handle
                    else:
                        _win_close(handle)
            return True

    def close(self) -> None:
        """Release what the object holds of the system."""
        with self._lock:
            self.closed = True
            while self._handles:
                _win_close(self._handles.popitem()[1])

    def refresh(self) -> None:
        """Begin a look: add every process that now runs below a member. Raises OSError
        when the processes of this system cannot be listed."""
        self._ended = set()
        self.above = {pid: self.above[pid] for pid, _ in tuple(self.members) if pid in self.above}
        self._take_in()

    def _take_in(self) -> "builtins.list":
        """The members this drops."""
        table = _table()
        self._whole = getattr(table, "whole", True)
        children = _children(table)
        root, since = self.root[0], _number(self.root[1])
        todo = [pid for pid, start in tuple(self.members)
                if _state(pid, start, table) is True]

        def add(pid: int) -> None:
            if pid != os.getpid() and self.add((pid, _text(table[pid][1]))):
                todo.append(pid)

        # The start time of each member that has ended and whose pid is still held.
        ended = {pid: _number(start) for pid, start in tuple(self._handles) if pid not in table}
        if ended:
            for pid, row in table.items():
                began = ended.get(row[0])
                if began is not None and row[1] >= began:
                    add(pid)
        # The group is the root's only while no other process has the root's pid.
        if self.group and since is not None and (
                root not in table or _text(table[root][1]) == self.root[1]):
            found = root in table
            for pid, row in table.items():
                try:
                    if pid != root and os.getpgid(pid) == root:
                        found = True
                        if row[1] >= since:
                            add(pid)
                except OSError:
                    continue
            if not found:       # an empty group: the number is free for another
                self.group = False
        while todo:
            above = todo.pop()
            for pid in children.get(above, ()):
                if pid in table and above in table and _proven(above, pid, table):
                    add(pid)
        dropped = []
        # A member that had ended when the processes were listed starts nothing
        # more, and what it started is a member now.
        for key in tuple(self.members):
            row = table.get(key[0])
            if key != self.root and (row is None or _text(row[1]) != key[1]) \
                    and _state(key[0], key[1], table) is False:
                self._drop(key)
                dropped.append(key)
        self.above.update((pid, table[pid][0]) for pid, _ in tuple(self.members) if pid in table)
        return dropped

    def _drop(self, key: tuple) -> None:
        with self._lock:
            self.members.discard(key)
            handle = self._handles.pop(key, None)
            if handle:
                _win_close(handle)

    def starters(self) -> tuple:
        """The processes whose end makes the last look outdated (:func:`any_ended`), with
        one that has ended when the list of the processes was not whole: the
        members and those its :meth:`adopt` dropped, without the root and without a
        program :meth:`doomed` left out and what is below it. Call it after doomed()."""
        def for_user(pid: int) -> bool:
            seen: set = set()
            while pid in self.above and pid not in seen and pid != self.root[0]:
                if pid in self._spared:
                    return True
                seen.add(pid)
                pid = self.above[pid]
            return False
        return (*(key for key in {*tuple(self.members), *self._ended}
                  if key != self.root and not for_user(key[0])),
                *([] if self._whole else [(0, "")]))

    def adopt(self, keys) -> None:
        """Add the processes *keys* and what runs below them, to the look begun with
        :meth:`refresh`."""
        for key in keys:
            self.add(key)
        self._ended = set(self._take_in())

    def doomed(self) -> "builtins.list[tuple]":
        """The running members to end: all but a program that was opened for the
        user and what that started. Such a program is, on Windows, one that shows a
        window; on Linux one connected to the display (:func:`_displayed`), or, when
        that cannot be asked, one in a session of its own; on macOS one in a session
        of its own. The root is never spared. Raises OSError when the processes of
        this system cannot be listed."""
        table = _table()
        alive_ = {pid: start for pid, start in tuple(self.members)
                  if _state(pid, start, table) is True}
        windows = _win_windows() if sys.platform == "win32" else None
        session = self.session
        if sys.platform != "win32" and self.root[0] in alive_:
            try:
                session = os.getsid(self.root[0])
            except OSError:
                pass

        displayed = _displayed(alive_) if sys.platform.startswith("linux") else None

        def for_user(pid: int) -> bool:
            if sys.platform == "win32":
                return windows is not None and pid in windows
            if displayed is not None:
                return pid in displayed
            try:
                return bool(session) and os.getsid(pid) != session
            except OSError:
                return False

        out = []
        self._spared = set()
        for pid, start in alive_.items():
            at, spared = pid, False
            while at != self.root[0]:
                if for_user(at):
                    spared = True
                    break
                above = table[at][0] if at in table else 0
                if above not in alive_ or above not in table or not _proven(above, at, table):
                    break
                at = above
            if spared:
                self._spared.add(pid)
            else:
                out.append((pid, start))
        return out

    def end(self, grace: float = 1.0) -> None:
        """End the doomed members (:meth:`doomed`): at once on Windows, elsewhere
        with SIGTERM and, *grace* seconds later, SIGKILL. Raises OSError when the
        processes of this system cannot be listed."""
        import time
        doomed = self.doomed()
        for pid, start in doomed:
            _end(Entry(pid, start, "tool"), False)
        if sys.platform == "win32":
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(_state(*k) is True for k in doomed):
            time.sleep(0.02)
        for pid, start in doomed:
            if _state(pid, start) is True:
                _end(Entry(pid, start, "tool"), True)


# --------------------------------------------------------------------------- #
#  Programs that carry a label                                                 #
# --------------------------------------------------------------------------- #

def new_label() -> str:
    """A label no other process carries."""
    import secrets
    return secrets.token_hex(16)


def add_label(env: dict, label: str) -> None:
    """Add *label* to :data:`LABEL_ENV` in *env*, keeping the labels already there."""
    before = env.get(LABEL_ENV, "")
    env[LABEL_ENV] = f"{before};{label}" if before else label


def _older_starter(pid: int, since: int, table: dict) -> bool:
    """Whether the chain of starters of *pid* reaches a running process that started
    before *since*."""
    seen = {pid}
    while True:
        above = table[pid][0]
        if above in seen or above not in table or not _proven(above, pid, table):
            return False
        if table[above][1] < since:
            return True
        seen.add(above)
        pid = above


def _watchers(table: dict) -> set:
    """The pids of the recorded MCP process watchers of this install."""
    try:
        install = root()
        if not _folder(install)[0]:
            return set()
        recorded = _recorded(install, table)
    except OSError as e:
        _note(f"cannot read the process records: {e}")
        return set()
    return {pid for pid, entry in recorded.items() if entry.purpose == WATCHER_MODULE}


_SAID_NO_PSUTIL = False


def _warn_no_psutil(error: Exception) -> None:
    """Say once that psutil cannot be used."""
    global _SAID_NO_PSUTIL
    if _SAID_NO_PSUTIL:
        return
    _SAID_NO_PSUTIL = True
    import logging
    logging.getLogger("localm").warning(
        "procs: psutil cannot be used (%s: %s), so programs an MCP server left behind "
        "are not looked for", type(error).__name__, error)


def _program_name(pid: int, row) -> str:
    """The name of the program of *pid*, whose row is *row*; "" when the system does
    not say."""
    return os.path.basename(_program(pid)) or row[2]


def find_labelled(labels: dict, known, limit: float = SCAN_LIMIT_S, above: "dict | None" = None) -> tuple:
    """``({label: [(pid, start)]}, [(pid, name)])``: the running processes that carry
    one of *labels*, and those that were not read within *limit* seconds. *above*, when
    given, gets the pid of what started each process found, by its pid.

    *labels* maps a label to the start of the program that was given it, as in
    :func:`key_of`. Only :data:`LABEL_ENV` of a process is looked at, and only of one
    that started since the oldest of these programs, belongs to the user of this
    process, is not this one, not in *known* and not an MCP process watcher, and, on
    Windows, whose chain of starters does not reach an older running program. A
    process the system does not let this one read is passed over. Without psutil
    nothing is found. Raises OSError when the processes cannot be listed."""
    import time
    starts = {label: _number(start) for label, start in labels.items()}
    starts = {label: start for label, start in starts.items() if start is not None}
    if not starts:
        return {}, []
    try:
        import psutil
        user = psutil.Process().username()
    except Exception as e:
        _warn_no_psutil(e)
        return {}, []
    deadline = time.monotonic() + limit
    since = min(starts.values())
    skip = {os.getpid(), *known}
    found: dict = {}
    unread: builtins.list = []
    while gone := _read_labels(starts, since, skip, user, deadline, found, unread,
                                {} if above is None else above):
        if time.monotonic() >= deadline:
            unread += gone
            break
    return found, unread


def _read_labels(starts: dict, since: int, skip: set, user: str, deadline: float,
                 found: dict, unread: "builtins.list", above: dict) -> "builtins.list":
    """One pass of :func:`find_labelled` over the processes that are not in *skip*, which
    are added to it: fills *found*, *unread* and *above*. ``[(pid, name)]`` of those that
    ended before they were read."""
    import time

    import psutil
    table = _table()
    watchers = _watchers(table)
    gone = [] if getattr(table, "whole", True) else [(0, "programs that just started")]
    for pid, row in table.items():
        if pid in skip or pid in watchers or row[1] < since:
            continue
        skip.add(pid)
        if sys.platform == "win32" and _older_starter(pid, since, table):
            continue
        try:
            process = psutil.Process(pid)
            if process.username() != user:
                continue
            if time.monotonic() >= deadline:
                unread.append((pid, _program_name(pid, row)))
                continue
            env = process.environ()
        except psutil.NoSuchProcess:
            gone.append((pid, row[2] or str(pid)))
            continue
        except (psutil.Error, OSError, ValueError):
            env = {}
        carried = env.get(LABEL_ENV, "").split(";")
        key = (pid, _text(row[1]))
        mine = [label for label in carried if label in starts and row[1] >= starts[label]]
        if (mine or not env) and key_of(pid) != key:    # not the process that was listed
            gone.append((pid, row[2] or str(pid)))
        elif mine:
            above[pid] = row[0]
            for label in mine:
                found.setdefault(label, []).append(key)
    return gone


def end_labelled(roots: dict, limit: float = SCAN_LIMIT_S) -> tuple:
    """End what carries one of the labels in *roots* (label to ``(pid, start,
    session)`` of the program that was given it, ended by now: its :func:`key_of` and
    its session, 0 on Windows), with what runs below it, sparing
    what :meth:`Descendants.doomed` spares. Looks again until nothing new carries a
    label or *limit* seconds have passed. ``(unread, running)``, each
    ``[(pid, name)]``: what was not read in time, and what was to be ended and still
    runs. Raises OSError when the processes cannot be listed."""
    import time
    trees = {label: Descendants((pid, start), session=session)
             for label, (pid, start, session) in roots.items()}
    starts = {label: start for label, (_, start, _) in roots.items()}
    deadline = time.monotonic() + limit
    handled: set = set()
    unread, running = [], {}
    try:
        while True:
            found, unread = find_labelled(starts, handled, max(deadline - time.monotonic(), 0))
            if not found:
                break
            for label, keys in found.items():
                handled.update(pid for pid, _ in keys)
                tree = trees[label]
                tree.adopt(keys)
                tree.end()
                for pid, start in tree.doomed():
                    running[pid] = start
            if time.monotonic() >= deadline:
                break
        table = _table() if running else {}
        return unread, [(pid, _program_name(pid, table[pid])) for pid, start in running.items()
                        if pid in table and _text(table[pid][1]) == start]
    finally:
        for tree in trees.values():
            tree.close()


def _displayed(pids) -> "set | None":
    """Linux: those of *pids* with a connection to an X11 or Wayland display. None when
    the kernel cannot be asked, or ``DISPLAY`` names another machine, which a program
    reaches over the network."""
    host = os.environ.get("DISPLAY", "").rsplit(":", 1)[0]
    if host not in ("", "unix"):
        return None
    wayland = os.environ.get("WAYLAND_DISPLAY", "")
    if wayland and not os.path.isabs(wayland):
        wayland = os.path.join(os.environ.get("XDG_RUNTIME_DIR", ""), wayland)
    import socket
    import struct
    names, peers = {}, {}
    try:
        with socket.socket(socket.AF_NETLINK, socket.SOCK_DGRAM, 4) as netlink:   # SOCK_DIAG
            netlink.settimeout(2.0)
            # Every unix socket, with its name and the inode of its peer.
            netlink.send(struct.pack("=IHHII", 40, 20, 0x301, 1, 0)
                         + struct.pack("=BBHIIIII", 1, 0, 0, 0xffffffff, 0, 1 | 4,
                                       0xffffffff, 0xffffffff))
            done = False
            while not done:
                data = netlink.recv(1 << 18)
                at = 0
                while at + 16 <= len(data):
                    length, kind = struct.unpack_from("=IH", data, at)
                    if kind == 2 or length < 16:        # NLMSG_ERROR
                        return None
                    if kind == 3:                       # NLMSG_DONE
                        done = True
                        break
                    inode, = struct.unpack_from("=I", data, at + 20)
                    attr = at + 32
                    while attr + 4 <= at + length:
                        size, what = struct.unpack_from("=HH", data, attr)
                        if size < 4:
                            break
                        if what == 0:                   # UNIX_DIAG_NAME
                            names[inode] = data[attr + 4:attr + size].strip(b"\0")
                        elif what == 2:                 # UNIX_DIAG_PEER
                            peers[inode], = struct.unpack_from("=I", data, attr + 4)
                        attr += (size + 3) & ~3
                    at += (length + 3) & ~3
    except (OSError, AttributeError, struct.error):
        return None
    out = set()
    for pid in pids:
        try:
            links = [os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd")]
        except OSError:
            continue
        for link in links:
            if not link.startswith("socket:["):
                continue
            name = names.get(peers.get(int(link[8:-1])), b"")
            if (b".X11-unix/X" in name or os.path.basename(name).startswith(b"wayland-")
                    or (wayland and name == os.fsencode(wayland))):
                out.add(pid)
    return out
