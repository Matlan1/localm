# SPDX-License-Identifier: AGPL-3.0-or-later
"""The job scheduler and a self-contained 5-field cron matcher.

The matcher and the due/tick logic are PURE and clock-injectable, so they run
without real time or a running event loop:

  - ``cron_match(expr, when)``    -> bool   (no I/O, no global state)
  - ``JobScheduler.due(job, now)``-> bool   (interval vs cron, given a clock)
  - ``JobScheduler.tick(now=...)``         (runs due+enabled jobs once)

``start()`` / ``stop()`` drive ``tick`` from an asyncio loop that sleeps between
wakeups (never a busy-loop). A disabled or not-due job is never run.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Callable, Optional

from localm.plugins.builtin.jobs.store import Job, JobStore, claim_is_live

# How often the loop wakes to look for due jobs.
DEFAULT_POLL_SECONDS = 30

# How far back a restarted server will catch up a missed cron slot. A slot
# older than this is not back-fired. One day.
_CATCHUP_WINDOW_SECONDS = 24 * 60 * 60

# Longest cron expression accepted, in characters. A 5-field expression that
# lists every value of every field one by one is 358 characters.
MAX_CRON_EXPR_CHARS = 512

# How long one tick may spend deciding which jobs are due (reading the store and
# matching schedules, not running jobs) before tick_error() reports it stalled.
_TICK_STALL_SECONDS = 60.0


# --------------------------------------------------------------------------- #
#  Cron matcher (minute hour day-of-month month day-of-week)                  #
# --------------------------------------------------------------------------- #
# Field ranges (inclusive). day-of-week: 0-6 with 0 = Sunday; 7 is also Sunday.
_FIELD_BOUNDS = (
    (0, 59),    # minute
    (0, 23),    # hour
    (1, 31),    # day of month
    (1, 12),    # month
    (0, 6),     # day of week (0 = Sunday)
)


def _parse_field(field: str, lo: int, hi: int) -> set:
    """Expand one cron field into the set of matching integers.

    Supports ``*``, single values, comma lists (``a,b``), ranges (``a-b``), and
    steps (``*/n`` or ``a-b/n`` or ``a/n``). Raises ValueError on a malformed
    field or an out-of-range value."""
    values: set = set()
    field = field.strip()
    if field == "":
        raise ValueError("empty cron field")
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise ValueError("empty cron list element")
        step = 1
        had_step = "/" in part
        if had_step:
            base, _, step_s = part.partition("/")
            if not step_s.isdigit() or int(step_s) < 1:
                raise ValueError(f"invalid step in cron field: {part!r}")
            step = int(step_s)
            part = base.strip()
        if part == "*" or part == "":
            start, end = lo, hi
        elif "-" in part:
            a, _, b = part.partition("-")
            if not (a.strip().lstrip("-").isdigit() and b.strip().lstrip("-").isdigit()):
                raise ValueError(f"invalid range in cron field: {part!r}")
            start, end = int(a), int(b)
        else:
            if not part.lstrip("-").isdigit():
                raise ValueError(f"invalid value in cron field: {part!r}")
            # A bare value with a step means "from this value to the field max,
            # every n" (Vixie cron: 0/15 == 0,15,30,45). Without a step it is a
            # single value.
            start = int(part)
            end = hi if had_step else start
        if start > end:
            raise ValueError(f"range start > end in cron field: {part!r}")
        for v in range(start, end + 1, step):
            if v < lo or v > hi:
                raise ValueError(f"value {v} out of range [{lo},{hi}] in cron field")
            values.add(v)
    return values


def parse_cron(expr: str) -> list:
    """Parse a 5-field cron expression into a list of 5 value-sets. Raises
    ValueError when the expression is longer than ``MAX_CRON_EXPR_CHARS``, does
    not have exactly 5 fields, or has a malformed field. The length is checked
    before anything else is done with the string."""
    if not isinstance(expr, str):
        raise ValueError("cron expression must be a string")
    if len(expr) > MAX_CRON_EXPR_CHARS:
        raise ValueError(
            f"cron expression is {len(expr)} characters, over the "
            f"{MAX_CRON_EXPR_CHARS}-character limit")
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(
            f"cron expression must have 5 fields (minute hour dom month dow), "
            f"got {len(fields)}: {expr!r}")
    sets = []
    for idx, (raw, (lo, hi)) in enumerate(zip(fields, _FIELD_BOUNDS, strict=True)):
        if idx == 4:
            # day-of-week: accept 7 as an alias for Sunday (Vixie cron), then
            # normalise to 0 so cron_match (which computes dow 0..6) still works.
            dow = _parse_field(raw, 0, 7)
            sets.append({0 if v == 7 else v for v in dow})
        else:
            sets.append(_parse_field(raw, lo, hi))
    return sets


def validate_cron(expr: str) -> None:
    """Raise ValueError if *expr* is not a valid 5-field cron expression."""
    parse_cron(expr)


def compile_cron(expr: str) -> tuple:
    """Parse *expr* once into the form ``matches_cron`` takes: the 5 value-sets
    plus whether day-of-month and day-of-week are restricted. Raises ValueError
    as ``parse_cron`` does."""
    sets = parse_cron(expr)
    fields = expr.split()
    return (sets, fields[2].strip() != "*", fields[4].strip() != "*")


def cron_match(expr: str, when: Optional[float] = None) -> bool:
    """True if the cron *expr* fires at the wall-clock time *when* (epoch
    seconds; defaults to now). Pure: no global state, no side effects.

    Day-of-month and day-of-week are matched cron-style: if BOTH are restricted
    (neither is ``*``), the job fires when EITHER matches; otherwise both must
    match. (This mirrors Vixie cron.)"""
    return matches_cron(compile_cron(expr), when)


def matches_cron(compiled: tuple, when: Optional[float] = None) -> bool:
    """``cron_match`` for an expression already parsed by ``compile_cron``."""
    if when is None:
        when = time.time()
    (minute_s, hour_s, dom_s, month_s, dow_s), dom_restricted, dow_restricted = compiled
    lt = time.localtime(when)
    # Python weekday(): Monday=0..Sunday=6; cron dow: Sunday=0..Saturday=6.
    cron_dow = (lt.tm_wday + 1) % 7
    if lt.tm_min not in minute_s:
        return False
    if lt.tm_hour not in hour_s:
        return False
    if lt.tm_mon not in month_s:
        return False
    dom_ok = lt.tm_mday in dom_s
    dow_ok = cron_dow in dow_s
    if dom_restricted and dow_restricted:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


_WEEKDAYS = ("Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays", "Sundays")


def utc_offset() -> int:
    """How many minutes this machine's clock is ahead of UTC now, for a page whose clock differs."""
    return time.localtime().tm_gmtoff // 60


def time_of(job: Job) -> dict:
    """The times of *job* for a sentence: ``kind`` is ``daily``, ``weekly`` (``days``,
    Monday 0) or ``monthly`` (``day``), each with ``time`` as HH:MM; ``minutes`` or
    ``seconds`` with their number; or ``other`` with the ``schedule`` as it is stored."""
    line = str(job.schedule).strip()
    if job.schedule_kind == "interval":
        minutes, rest = divmod(int(line), 60)
        return {"kind": "seconds", "seconds": int(line)} if rest else {"kind": "minutes", "minutes": minutes}
    other = {"kind": "other", "schedule": line}
    try:
        weekdays = parse_cron(line)[4]
    except ValueError:
        return other
    if line.split() == ["*"] * 5:
        return {"kind": "minutes", "minutes": 1}
    step = re.fullmatch(r"\*/(\d+) \* \* \* \*|0 \*(?:/(\d+))? \* \* \*", line)
    if step and not (60 % int(step[1]) if step[1] else 24 % int(step[2] or 1)):
        return {"kind": "minutes", "minutes": int(step[1] or 60 * int(step[2] or 1))}
    m = re.fullmatch(r"(\d+) (\d+) (\*|\d+) \* (\S+)", line)
    if m is None or (m[3] != "*" and m[4] != "*"):
        return other
    at = {"time": f"{int(m[2]):02d}:{int(m[1]):02d}"}
    if m[3] != "*":
        return {"kind": "monthly", "day": int(m[3]), **at}
    if len(weekdays) < 7:
        return {"kind": "weekly", "days": sorted((d + 6) % 7 for d in weekdays), **at}
    return {"kind": "daily", **at}


def time_text(when: dict) -> str:
    """:func:`time_of`'s answer as an English sentence; the page has its own in its
    language (``scheduleText`` in coder.js)."""
    kind = when["kind"]
    if kind == "other":
        return f"cron: {when['schedule']}"
    if kind == "seconds":
        return "Every second." if when["seconds"] == 1 else f"Every {when['seconds']} seconds."
    if kind == "minutes":
        hours, rest = divmod(when["minutes"], 60)
        if rest:
            return "Every minute." if when["minutes"] == 1 else f"Every {when['minutes']} minutes."
        if hours > 24 and not hours % 24:
            return f"Every {hours // 24} days."
        return "Every hour." if hours == 1 else f"Every {hours} hours."
    if kind == "monthly":
        if when["day"] > 28:
            return f"On day {when['day']} at {when['time']}, only in months that have it."
        return f"On day {when['day']} of every month at {when['time']}."
    if kind == "daily":
        return f"Every day at {when['time']}."
    *first, last = [_WEEKDAYS[d] for d in when["days"]]
    days = f"{', '.join(first)}{',' * (len(first) > 1)} and {last}" if first else last
    return f"{'Monday to Friday' if when['days'] == [0, 1, 2, 3, 4] else days} at {when['time']}."


# How far next_run looks ahead for a cron time.
_NEXT_RUN_DAYS = 400


def next_run(job: Job, now: Optional[float] = None) -> Optional[float]:
    """When *job* runs next (epoch seconds) if it is on and localm is open then, or
    None when no time is found within ``_NEXT_RUN_DAYS``."""
    now = time.time() if now is None else now
    if job.schedule_kind == "interval":
        return now if job.last_run is None else max(now, job.last_run + int(job.schedule))
    compiled = compile_cron(str(job.schedule))
    hours = compiled[0][1]
    when = now // 60 * 60 + 60
    while when < now + _NEXT_RUN_DAYS * 86400:
        if matches_cron(compiled, when):
            return when
        at = time.localtime(when)
        when += 60 if at.tm_hour in hours else (60 - at.tm_min) * 60
    return None


# --------------------------------------------------------------------------- #
#  Scheduler                                                                   #
# --------------------------------------------------------------------------- #

class TickStalledError(RuntimeError):
    """A tick has spent more than ``_TICK_STALL_SECONDS`` deciding which jobs
    are due without returning."""


class JobScheduler:
    """Runs enabled + due jobs on a periodic asyncio loop.

    The decision logic is pure and clock-injectable (``due`` / ``tick`` take a
    ``now``). ``start`` spawns the loop on the running event loop; ``stop``
    cancels it. A disabled or not-due job is never run; a job that errors is
    recorded and never crashes the tick.
    """

    def __init__(self, store: Optional[JobStore] = None, *,
                 run_job: Optional[Callable] = None,
                 engine: Optional[Callable] = None,
                 poll_seconds: int = DEFAULT_POLL_SECONDS) -> None:
        self.store = store or JobStore()
        # run_job is injectable; defaults to the real runner.
        self._run_job = run_job
        # engine resolver: a zero-arg callable returning the inference engine
        # (or None to let the runner load one via the model manager).
        self._engine = engine
        self.poll_seconds = max(1, int(poll_seconds))
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event() if False else None   # set lazily in start()
        self._running = False
        # Track interval cron firings within the same minute so a 30s poll does
        # not run a cron job twice in its matching minute: job id -> last fired
        # cron-minute epoch (floor to 60s).
        self._cron_fired: dict = {}
        # Log-once/on-change state for a FAILING tick: the signature of the last
        # logged failure, so an identical one is not re-logged every poll.
        self._last_tick_error: Optional[str] = None
        # time.monotonic() at which the running tick started deciding which jobs
        # are due, or None outside that phase.
        self._choosing_since: Optional[float] = None

    # ---- pure decision logic ----------------------------------------------
    def due(self, job: Job, now: float) -> bool:
        """True if *job* should run at *now* (epoch seconds). Does NOT consider
        ``enabled``; the caller filters that. A job whose run claim is live
        (another run in flight, in this or another process) is never due."""
        if claim_is_live(job.claim):
            return False
        if job.schedule_kind == "interval":
            try:
                interval = int(job.schedule)
            except (TypeError, ValueError):
                return False
            if job.last_run is None:
                return True
            return (now - job.last_run) >= interval
        if job.schedule_kind == "cron":
            minute = int(now // 60) * 60
            already = self._cron_fired.get(job.id) == minute
            try:
                matches_now = cron_match(str(job.schedule), now)
            except ValueError:
                return False
            if matches_now:
                # Avoid double-firing within the same matching minute on a
                # sub-minute poll: only fire once per cron-minute per job. A run
                # recorded by another process inside this minute counts too.
                if job.last_run is not None and job.last_run >= minute:
                    return False
                return not already
            # Catch-up: a slot that came due while the server was DOWN fires
            # ONCE on the next tick, for any missed matching minute strictly
            # after last_run. Only for jobs that have run before, so a
            # freshly-created cron job never back-fires history, and bounded by
            # _CATCHUP_WINDOW_SECONDS. record_result stamps last_run, so the
            # caught-up slot is not re-fired next tick.
            if job.last_run is None or already:
                return False
            return self._missed_cron_slot(job, now)
        return False

    def _missed_cron_slot(self, job: Job, now: float) -> bool:
        """True if a cron-matching minute lies in ``(last_run, now)`` within the
        bounded catch-up window. Scans minute-by-minute from just after now back
        to the window floor, short-circuiting on the first match. The expression
        is parsed once, not once per minute scanned."""
        try:
            compiled = compile_cron(str(job.schedule))
            floor = max(float(job.last_run), now - _CATCHUP_WINDOW_SECONDS)
            m = int(now // 60) * 60 - 60          # the minute before "now"
            while m > floor:
                if matches_cron(compiled, m):
                    return True
                m -= 60
        except (ValueError, TypeError):
            return False
        return False

    def _resolve_run(self) -> Callable:
        if self._run_job is not None:
            return self._run_job
        from localm.plugins.builtin.jobs.runner import run_job as _run
        return _run

    def tick(self, now: Optional[float] = None) -> list:
        """Run every enabled + due job once. Pure-ish: side effects are limited
        to running each due job and recording its result. Returns the list of
        job ids that ran this tick. Never raises out (a per-job error is caught
        and recorded).

        Overlap guard: if a previous run (this scheduler or a GUI "run now") is
        still in flight, the tick SKIPS its due jobs rather than stacking a second
        model load. Skipped jobs are due again next tick - an interval job runs as
        soon as the slow run finishes, and a cron job is not marked fired, so its
        minute is not consumed."""
        if now is None:
            now = time.time()
        self._choosing_since = time.monotonic()
        try:
            current = self.store.list()
            # Prune _cron_fired for jobs that no longer exist.
            if self._cron_fired:
                live = {j.id for j in current}
                for jid in [k for k in self._cron_fired if k not in live]:
                    del self._cron_fired[jid]
            due_jobs = [j for j in current if j.enabled and self.due(j, now)]
        finally:
            self._choosing_since = None
        if not due_jobs:
            return []

        from localm.plugins.builtin.jobs.runguard import run_slot

        ran: list = []
        run_job = self._resolve_run()
        engine = self._engine() if callable(self._engine) else self._engine
        with run_slot() as got_slot:
            if not got_slot:
                from localm.debuglog import logger
                logger.info(
                    "jobs: skipping %d due job(s) this tick - a previous job run is "
                    "still in progress (avoids stacking model loads / VRAM OOM)",
                    len(due_jobs))
                return ran
            for job in due_jobs:
                try:
                    claimed = self.store.claim(
                        job.id, predicate=lambda j: j.enabled and self.due(j, now))
                except Exception as e:
                    from localm.debuglog import logger
                    logger.warning("jobs scheduler: could not claim job %s: %s",
                                   job.id, e)
                    continue
                if claimed is None:
                    continue          # gone, disabled, already run or running elsewhere
                job = claimed
                if job.schedule_kind == "cron":
                    self._cron_fired[job.id] = int(now // 60) * 60
                try:
                    result = run_job(job, engine=engine)
                except Exception as e:    # the runner shouldn't raise, but guard
                    result = {"status": "error", "output": "", "error": str(e),
                              "started": now, "finished": time.time()}
                try:
                    self.store.record_result(job.id, result)
                except Exception as e:
                    self.store.release_claim(job.id, job.claim)
                    # Recording must never crash the scheduler loop; the
                    # persistence failure is logged at debug instead.
                    from localm.debuglog import logger
                    logger.debug(
                        "jobs scheduler: could not record result for %s: %s",
                        job.id, e)
                ran.append(job.id)
        return ran

    # ---- async loop --------------------------------------------------------
    def _note_tick_error(self, exc: BaseException) -> None:
        """Log a failing tick ONCE per distinct error, not every poll. A
        persistent failure (an unreadable jobs.json makes ``store.list()`` raise
        every tick and halts all scheduled jobs) is logged at WARNING the first
        time and on every change of signature."""
        signature = f"{type(exc).__name__}: {exc}"
        if signature == self._last_tick_error:
            return
        self._last_tick_error = signature
        from localm.debuglog import logger
        logger.warning(
            "jobs scheduler: tick failed - scheduled jobs will not fire until this "
            "clears: %s", signature)

    def _note_tick_ok(self) -> None:
        """After a tick succeeds, clear the failure state (noting recovery once) so
        a later recurrence is logged again rather than suppressed as a duplicate."""
        if self._last_tick_error is None:
            return
        self._last_tick_error = None
        from localm.debuglog import logger
        logger.info(
            "jobs scheduler: tick recovered; scheduled jobs are firing again")

    def tick_error(self) -> Optional[str]:
        """The current failing-tick signature, or None while ticks are healthy.
        Reflects _note_tick_error's latch, and also reports a tick that has spent
        more than ``_TICK_STALL_SECONDS`` deciding which jobs are due and has not
        returned. Calling this does not itself run a tick."""
        if self._last_tick_error is not None:
            return self._last_tick_error
        return self._stall_message()

    def _stall_message(self) -> Optional[str]:
        """A description of the running tick when it has been deciding which
        jobs are due for more than ``_TICK_STALL_SECONDS``, else None."""
        since = self._choosing_since
        if since is None or time.monotonic() - since <= _TICK_STALL_SECONDS:
            return None
        return (f"the scheduler has spent more than {_TICK_STALL_SECONDS:.0f}s "
                "deciding which jobs are due and has not finished")

    async def _loop(self) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            try:
                # Run the (blocking) tick off the event loop so a slow job run
                # never stalls the loop or the server. While it runs, a stall in
                # deciding which jobs are due is logged once.
                fut = asyncio.get_running_loop().run_in_executor(None, self.tick)
                while True:
                    done, _ = await asyncio.wait({fut}, timeout=self.poll_seconds)
                    if done:
                        break
                    stalled = self._stall_message()
                    if stalled is not None:
                        self._note_tick_error(TickStalledError(stalled))
                fut.result()
            except Exception as e:
                # A tick must never kill the loop; the failure is logged
                # once/on-change instead.
                self._note_tick_error(e)
            else:
                self._note_tick_ok()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_seconds)
            except TimeoutError:
                pass        # normal wakeup; loop again

    def start(self) -> bool:
        """Start the scheduler loop on the running event loop. Returns False
        (no-op) when there is no running loop (e.g. a sync test or headless
        CLI) or it is already running, so callers can guard safely."""
        if self._running:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False        # no event loop: caller is not under a server
        self._stop = asyncio.Event()
        self._task = loop.create_task(self._loop())
        self._running = True
        return True

    def stop(self) -> None:
        """Signal the loop to stop and cancel its task. Safe to call when not
        running."""
        if self._stop is not None:
            self._stop.set()
        if self._task is not None:
            self._task.cancel()
            self._task = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running
