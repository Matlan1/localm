# Scheduled jobs

> Scheduled jobs are provided by the `jobs` plugin. The GUI **Jobs** tab, the
> in-app scheduler, and the eight `/api/jobs` routes listed below appear only
> when it is installed and enabled (`localm plugin install jobs`). The plugin
> has no pip extra. Two other paths under the same prefix,
> `/api/jobs/{id}/events` and `/api/jobs/{id}/cancel`, belong to a different
> thing and are always present; see
> [Two things live under `/api/jobs`](#two-things-live-under-apijobs).

A job runs a chat prompt, a coder task, a memory-synthesis pass, or a knowledge
collection re-sync on a
repeating schedule: a fixed interval or a 5-field cron expression. A chat job can
search the web and fetch pages (up to the Web lookups per message setting, 100
rounds when that is 0) unless
`net_mode` is `off`; there is no per-run approval prompt. Its searches go to
the services you chose (`web_search_services`), or, until you choose, only to
Wikipedia; the run's result records who answered, and `localm job run` and
`localm job results` print it (see
[network.md](network.md#the-search-services)). The Jobs page shows it at the
run, says in the form of a chat job where its searches go, and asks who may get
the search words when you add one before you have chosen. An in-app
scheduler wakes periodically while a `localm gui` or `localm serve` process
is up, runs every enabled job that is due, and records each run's result so
you can read it later. Typical uses: a nightly "summarise today's changes"
coder task, an hourly digest, a weekday morning briefing.

Three things to know up front:

- **The scheduler lives inside a running server.** It only ticks while a
  `localm gui` or `localm serve` (with the jobs plugin active) is running. There
  is no background daemon; close the server and nothing fires until it is back
  up. A job that came due while the server was down runs ONCE on the next tick
  after restart (a single catch-up, not one run per missed slot): an interval
  job runs as soon as its interval has elapsed, and a cron job back-fires only a
  slot missed within the last 24 hours; a slot missed longer ago is skipped.
- **The CLI, GUI, and API share one on-disk store.** `localm job ...`,
  the Jobs page, and the eight `/api/jobs` routes below all read and write the
  same files under `<data dir>/jobs/`. A change made from the terminal is picked up by a
  running server on its next tick.
- **Run results are explicit user data.** Like generated images, a job's
  recorded results are saved in every session mode, including privacy; the
  underlying chat or coder turn still honours the effective session mode, so it
  leaves no extra transcript in privacy mode.

## From the terminal

```bash
# A chat job every hour (the default when neither --cron nor --every is given)
localm job add digest --prompt "Summarise the top AI news in five bullets."

# An interval job, in seconds
localm job add ping --prompt "Say hello." --every 1800        # every 30 min

# A cron job: 09:00 Monday-Friday  (min hour day-of-month month day-of-week)
localm job add briefing --prompt "Draft my morning briefing." --cron "0 9 * * 1-5"

# A coder job: run an agent task in a repo, scoped to a path glob
localm job add nightly-tests \
  --coder --cwd D:\projects\myapp --scope "tests/**" \
  --prompt "Run the test suite and summarise any failures." \
  --cron "0 2 * * *"

# A knowledge re-sync: keep an indexed folder current, nightly at 03:00
localm job add sync-manuals --rag --collection manuals --cron "0 3 * * *"

localm job list                 # id, name, schedule, enabled state, last status
localm job show <job_id>        # full definition: schedule, prompt, cwd/scope, allow_shell
localm job run <job_id>         # run once now and record the result
localm job results <job_id> [--limit N] [--offset N]  # past run results, newest first
localm job disable <job_id>     # keep it but stop it firing
localm job stop <job_id>        # end the run that is under way; the job stays
localm job enable <job_id>
localm job remove <job_id>      # delete the job and its stored results
```

`localm job run` runs the job inside the localm server already running for this
data folder and directory (it sends the owner key, or the server's instance
token in open mode, like `localm unload`). A chat or memory job then uses the
model the server has loaded, a coder job runs in the server, and a knowledge
re-sync runs there too. If another job is already running in the server, the
command says so and exits 1 instead of loading a second model. With no server
running, the job runs in the terminal's own process and a chat or memory job
loads its model there. A coder job always needs a running server: without one
the run fails and says to start `localm serve` or `localm gui`.

`localm job add` options:

| Option | Meaning |
|---|---|
| `--prompt` | The prompt to run on schedule (required for chat/coder jobs; omit for `--memory` and `--rag`). |
| `--memory` | Synthesise durable facts from recent sessions into the assistant memory; needs no `--prompt`. `--coder`, `--memory` and `--rag` are mutually exclusive. |
| `--rag --collection NAME` | Re-sync a knowledge collection against the folders it was indexed from; needs no `--prompt`. See [Keeping an indexed folder current](#keeping-an-indexed-folder-current). |
| `--cron "M H Dom Month Dow"` | A 5-field cron schedule: minute, hour, day-of-month, month, day-of-week (0 = Sunday; 7 is also accepted as Sunday). Mutually exclusive with `--every`. |
| `--every SECONDS` | Interval schedule in seconds (1 or more). Defaults to hourly if neither schedule flag is given. |
| `--coder` | Run a coder agent task instead of a chat prompt. |
| `--cwd DIR` | Working directory for a coder job (required with `--coder`). |
| `--scope GLOB` | File-access glob for a coder job. Confines the file tools only: `run_shell`/`run_tests` execute a process and cannot be bounded by a path check, so leave `--allow-shell` off (the default) if you need the scope to be a hard boundary. |
| `--allow-shell` | Coder jobs only: allow full shell execution. Off by default; a scheduled coder job runs restricted (read plus confined edits, no shell, no network, no sub-agents, no MCP servers, no writes inside `.localcoder` or `.git`) unless you pass this. |
| `--model M` | Registered model to run the job with (a name from `localm list`, not a path; an unregistered name is refused when the job is created). Without one, the active model runs it unless it needs something that model lacks (a coder job always needs structured tool calls; a chat job needs them only when web access is on, or when its prompt needs a longer window than the model supports), in which case an installed model that has them answers instead. |
| `--disabled` | Create the job disabled; it will not run until you enable it. |

## From the GUI

The **Jobs** tab (visible once the plugin is enabled) lists every job with its
schedule and last result. From there you can create a job (chat, coder, or a
knowledge re-sync, interval or cron), enable or disable it, run it now, and
browse each job's past run results. While a run is under way the job shows how
long it has been running and offers **Stop** (see [Stopping a run](#stopping-a-run)).
There is no edit action in the GUI; to
change a job's schedule or prompt, delete it and add it again, or use
`PUT /api/jobs/{id}` directly. See [gui.md](gui.md).

## Jobs the coder sets up

Ask the coder for something regular ("every morning at 9, run the tests and write the
result to a file") in a page session or in `localm coder`, and it sets up a coder job for
the session's folder with its `schedule_job` tool. The job is off and waits for you:

- On the page a card shows its name, when it runs, whether it can run programs (its
  `allow_shell`), whether a review of its changes can cost money, and under **Details** the
  task and the folder. **Turn on**, **Turn off** and **Remove** are yours; auto-approve does
  not turn a job on. In a terminal the coder's answer is followed by the same facts and one
  question. The Jobs page marks such a job "waits for you" and names the folder.
- It never runs at the moment you turn it on. A job for 09:00 first runs at the next 09:00,
  one for every 60 minutes an hour later.
- It can run every day, on chosen weekdays or on one day of the month at a time, or every
  15 minutes and longer. A session sets up at most 5, and the coder sets up no more while
  20 of its jobs are on or waiting. Anything else is made on the Jobs page.
- It keeps the session's file scope, and records no more of its conversations than the
  session did. In a private session nothing is saved before you turn the job on.
- It belongs to the key of the session (the owner's to the owner) and works with the local
  model that is loaded when it runs, whatever model the session used.

The tool is not offered in a dry run or patch-mode session, to a restricted key or one
without the `jobs` scope, or where nobody can answer (a one-shot run, a scheduled run, a
sub-agent, MCP). `localm job add`, `enable` and `run` started by the coder are refused, and
`disable` and `remove` need your approval of that exact command line, which then runs as a
whole.

## HTTP API

When the plugin is active the server mounts a small REST surface, scoped to the
`jobs` capability (it requires a valid API key when auth is configured, the
same as the rest of the management API; see [server-api.md](server-api.md)).
In open mode (no key configured) these routes still need this instance's
shell token or attach token, same as `/api/activity` below - a bare `curl`
with no credentials is refused here too.
Each job is bound to the key that created it: a `jobs`-scoped key sees and can
touch only its own jobs (an owner/`admin` key sees every job). A job created in
the terminal or with no key configured (open mode) has no such key: once a key
exists, only an owner/`admin` key sees and changes it. It keeps running, with
the rights it was given. A foreign job id 404s the
same as a nonexistent one, so a key can never confirm another principal's job
even exists.

| Method + path | Purpose |
|---|---|
| `GET /api/jobs` | List the caller's own jobs: `{"jobs": [...], "scheduler_warning": ...}`, where `scheduler_warning` is null while the scheduler's ticks are healthy. |
| `POST /api/jobs` | Create a job. |
| `GET /api/jobs/{id}` | Job detail. |
| `PUT /api/jobs/{id}` | Update a job. Fields left out keep their value; `model`, `cwd` and `scope` sent as `null` are cleared (a coder job still needs a `cwd`). |
| `DELETE /api/jobs/{id}` | Delete a job and its results. Deleting a shell-enabled job needs the owner key or a `coder:full` key, like editing or running one. A run that finishes after its job was deleted records nothing. |
| `POST /api/jobs/{id}/run` | Run the job now and record the result (`result_id` is null when the job was deleted while it ran). `409` if another run (this job or another) is already in progress in the server, so runs inside one server never stack model loads. `localm job run` uses this route when a server is running for the same data folder and directory, so the run shares the server's loaded model and its one-run-at-a-time guard. |
| `POST /api/jobs/{id}/stop` | Ask the running run of the job to stop (see [Stopping a run](#stopping-a-run)). Answers `{"status": "stopping"}`, or `409` when this server is not running the job. Stopping a shell-enabled job needs the owner key or a `coder:full` key. |
| `GET /api/jobs/{id}/results` | Past run results, newest first. Paginated with `?limit=` (default 100, max 1000) and `?offset=`. |

A create/update body carries: `name`, `task_kind` (`chat`, `coder`, `memory`, or
`rag` - the memory and rag kinds mirror the CLI's `--memory` / `--rag` flags and
need no `prompt`), `prompt`, `schedule_kind` (`interval` or `cron`), `schedule`
(seconds as an integer, or a 5-field cron string), and the optional `model`,
`cwd` (required for a `coder` job), `scope`, `collection`, `allow_shell`, and `enabled` fields.
A job in an answer also has `last_run`, `last_status`, `running`, and for a job the coder
set up `by_coder`, `waiting` (not empty until it was turned on once), `session_mode` and
`next_run`. The card of such a job reads and changes it at
`/api/coder/sessions/{session}/schedules/{id}` (`GET`; `POST` with `{"on": true}` or
`false`; `DELETE`), which also reaches a private session's job that is not saved yet.
Creating a job needs the scope for its task kind as well as `jobs`: `chat`,
`coder`, `memory` or `rag` (a `jobs`-only key gets `403`). At run time a job
created by a key other than the owner key runs only while that key still exists
and still holds that scope; a job whose creating key was revoked, expired or
narrowed is not run and records an error result instead. A run already in
progress when that happens is stopped at its next step (a coder tool call, a
chat or memory model call, a knowledge file) and records an error: at once for
a revoke in the running server, within about five seconds for a revoke from
another process, an expiry or a narrowed scope. What the run wrote before it
stopped (files a coder run edited, facts a memory run saved) stays. A coder
run that did not finish its task, or had a tool call denied, records an error
that carries its answer and names the denied calls. A coder run that did its
work and ended with failing tests records the result `tests fail` with its
answer, which names them; `localm job run` then exits 3. A stopped
knowledge run keeps none of the documents it indexed in that run, unless it was
already saving the collection's index: that save is finished first, so the
collection is never left half written. Jobs created with the owner key, or in open mode,
are not affected. A run with nothing to do (a memory job in privacy mode, or with
no new sessions) records the result `skipped`.
`allow_shell` (coder jobs only) is privileged: setting it requires the owner key
or a `coder:full` key, so a plain `jobs`-scoped client cannot schedule a
shell-capable job; editing or running an already shell-enabled job needs the same.
A caller without the owner key or a `coder:full` key cannot choose a coder job's
`cwd`: the job is stored with the instance's project root instead, and the
response shows the `cwd` that will be used. `model` must be a registered model
name, and a UNC or device-path `cwd` is refused. `collection` is required for a
`rag` job and refused at creation if it is not a valid collection name. A key
confined to RAG folders (`rag_roots`) gets `403` when it creates a `rag` job, or
points one with an update, at an existing collection holding documents from
outside those folders. At run time such a job re-syncs under its creating key's
folders, and is not run (an error result is recorded) when they no longer cover
the collection.

## Stopping a run

A run that is under way can be stopped from the Jobs tab, with
`localm job stop <job_id>`, with `POST /api/jobs/{id}/stop`, or from the
server's operations list (the Activity list, `localm status` and
`localm cancel <id>`). Ctrl+C on `localm job run` stops the run as well.

The run is recorded in the job's history as `stopped`, with the text it had
written. The job and its schedule are not changed, and the run does not start
again by itself: the next one comes at its next scheduled time.

A stop does not undo what the run already did (saved facts, edited files, sent
requests). It takes effect at once between two pieces of a reply, but:

- while the model is still loading, once it has loaded;
- before the first piece of a reply from a coder job or from another localm
  server, at that first piece;
- during a knowledge re-sync, after the file it is on. The files that run had
  indexed are not kept and are indexed again by the next run.

`localm job stop` asks every running server of the same data folder. A run
started with `localm job run` while no server was running is in that terminal
only: end it with Ctrl+C there.

## Two things live under `/api/jobs`

Two unrelated things answer under this prefix, and they are meant to. The eight
routes above are this plugin's: they manage recurring task DEFINITIONS in a
store on disk, and once an API key is configured every one of them is gated on
the `jobs` capability.

`GET /api/jobs/{id}/events` and `POST /api/jobs/{id}/cancel` belong to the
server's registry of operations running RIGHT NOW: a model pull, a knowledge
index, an image or video generation, a ComfyUI setup. They are part of the
server itself, so they answer on a headless `localm serve` with no plugins
installed, and they are gated on a valid key plus ownership of that particular
operation, never on the `jobs` scope. Their ids come from the response of
whichever POST started the operation. Nothing is shared between the two
families: an id from one returns 404 on the other, exactly as an id that does
not exist does, and the two kinds of id look identical, so the path you call is
what decides which registry answers.

`GET /api/jobs/{id}/events` streams server-sent events: the operation's kept
history (its last 10,000 events), then each new event, until an `end` event.
Every event except a live-view `frame` carries `seq`, its number within the
operation, counting from 1. To resume after a dropped connection, pass the last
`seq` you received as `?after=<seq>`: the stream then starts with the next
event. A jump in `seq` means the events in between were not kept (they fell out
of the history, or the reader fell too far behind), so they cannot be shown. An
operation rebuilt after a server restart numbers its events from 1 again and
ignores `after`: it always replays its whole history.

`GET /api/activity` is how you find those in-flight operations without already
holding an id. It answers `{"now": <server clock>, "operations": [...], "stalls": [...]}`, where
each entry carries `id`, `kind`, `status`, `created_at`, `finished_at` (null
while it runs), `cancellable`, a `label` (null unless the operation has one: a model pull, a
ComfyUI setup or update, a llama.cpp runtime setup or update, system
diagnostics, a browser session, view or download, and text-to-speech; show
`kind` when it is null), and `pct`/`phase` once the
operation has something real to report, with `detail` when the last progress
report carried one. `pct` is absent, never `0`, before then. Compute an
age as `now - created_at`, using the server's `now` rather than your own clock.
It is deliberately not under `/api/jobs`, so that one prefix does not mean two
things. `localm status` and the MCP activity tool read this same route; on a
server with no API key configured they authenticate with that instance's local
attach token, which is why a bare `curl` with no credentials is refused there.

Every operation's lifecycle (not its output or progress) is also mirrored to disk
under `<data dir>/activity/`, so a restart or a crash does not lose track of
what was happening: on the next start, any row still marked `running` is
reported as **`interrupted`** rather than `failed`, since whether the work
actually finished is genuinely unknown, and stopping or restarting the server
also terminates the background child processes it started instead of
abandoning them. Progress (`pct`/`phase`) is not mirrored and does not survive
a restart. In privacy mode (unless "Keep diagnostics" is on) only operations
still running are mirrored, without their result, so a finished operation, such
as a generated image, leaves nothing under `activity/` and is not listed after a
restart.

For a caller using a key without the owner scope, every text in an operation's
row and event stream has local paths replaced (`<data>`, `<install>`, `<env>`, `~`, `<redacted>` for another account's
name, and `<path>` for the folders of any other path on the machine), as in the
other routes that report local paths to such a key in messages and errors.

What it does not promise beyond that: a finished operation is dropped about an
hour after it finishes, and only when some new operation starts, so an idle
server may keep showing it longer; an operation still marked `running` is
never dropped, at any age.

Cancelling an operation that has not finished answers `{"status": "cancelling"}`;
one that already ended answers `{"status": "not_running", "state": ...}` with the state
it ended in. It terminates the subprocess behind a model pull, a model
removal or a ComfyUI setup; for the in-process operations it is only a request
the work has to notice, and image, video, music and text-to-speech generation
(and a browser live view) are the ones that notice it, while a knowledge index,
upload, re-embed or embedding setup keeps running to completion after being
marked `cancelled`. On a server with API keys
configured, you see and can touch only the operations your own key started (an
owner or `admin` key sees all); with no key configured there are no owners, so
any authenticated local caller sees everything, which is the intended behaviour
for a single-owner machine.

## Keeping an indexed folder current

A knowledge collection is indexed once, from files and folders you name. Files
added to (or deleted from) an indexed folder afterwards are not noticed on their
own: there is no filesystem watcher, deliberately, because a watcher daemon
would break localm's self-contained design. A **`rag` job** is the supported way
to keep the index current.

```bash
localm job add sync-manuals --rag --collection manuals --cron "0 3 * * *"
localm rag resync manuals        # or run it by hand, any time
```

Each run re-walks the folders the collection was indexed from and re-indexes
incrementally: a new file is added, a changed file is re-indexed, and an
unchanged file is skipped by content hash, so a nightly run over a large folder
costs a read per file and nothing more. It loads no chat model.

**Files that look like keys, passwords or certificates are never added by a
re-sync.** The ones you added are kept up to date by a job of yours; a job made
with another API key leaves them as they are and says so. New ones are listed on
the Knowledge page under Info and by `localm rag docs NAME --left-out`; the job's
result only says that there are some. See
[rag.md](rag.md#files-that-look-like-keys-passwords-or-certificates).

**A deleted file is flagged, not removed.** If a document's source file has
disappeared, the re-sync marks that entry `missing` and reports it; the document
stays in the index and stays searchable, and the flag clears by itself if the
file comes back. This is deliberate: a moved file, an unplugged drive, or a
half-finished cloud sync must not be able to silently delete part of your index
(the model registry treats a missing model file the same way). Remove such
entries when you are sure, with `localm rag resync NAME --prune-missing` or by
removing the document from the Knowledge page.

**An unreachable folder is skipped whole.** If an indexed folder is not
available at run time (deleted, unmounted, or replaced by a file), the run
reports it and touches nothing underneath it - no indexing, no flagging, no
pruning. That includes the case the filesystem hides: unmounting a drive on
Linux or macOS leaves the mount point behind as an ordinary empty folder, so a
mount point that is empty *while documents are still indexed under it* is
treated as unavailable rather than as a folder whose files were all deleted.

**A degraded vector index is reported, never quietly repaired away.** If the
stored embeddings no longer match the chunks (an interrupted embed, or a
truncated or hand-edited file), the run says so in its output and leaves the
vector file on disk, moved aside as `vectors.json.rejected` if the chunks had to
be rewritten. Search keeps working lexically meanwhile. Rebuild the index with
`localm rag repair NAME --embed`.

**A manual `rag` write and a scheduled run cannot corrupt each other.** They are
separate processes, and writes to one collection are serialised across processes:
whichever starts second waits for the collection and then stands down rather than
interleaving. A scheduled run that stands down says so in its output ("is being
written by ...") and re-walks the same folders on its next run, so nothing is
lost - and a hand-run `localm rag add|resync` that hits a running job refuses
without changing anything, naming the job's process. Holding a collection has no
time limit, so a long index is never cut short; a holder that dies stops
reporting and its lock is reclaimed automatically.

**Confinement still applies.** A scheduled re-sync runs under the same allowed
or denied folder policy as an interactive add (Settings > Plugins > Knowledge (RAG)), including
the always-refused credential folders. A folder that was legal when it was
indexed but is outside the policy now is skipped and reported, never indexed.
When every folder of the collection is skipped, the run is recorded as an error
("nothing was synced"), not as ok.
Secret-looking files dropped into an indexed folder are filtered exactly as they
are on a normal add.

Embeddings: a re-sync indexes new documents with the configured embedding model
when one is available. If it is not, the new documents are indexed lexical-only,
and the run says so explicitly when that would dilute a collection that has
semantic search.

## How scheduling works

A schedule is either an **interval** (seconds between runs) or a **cron**
expression (see the `--every` / `--cron` rows above). The 5-field cron matcher
supports ranges (`1-5`), lists (`1,3,5`), `*`, and step values (`*/15`,
`1-30/5`, `5/15`). When both day-of-month and day-of-week are restricted, the
job fires when either matches; otherwise both must match. An expression is
limited to 512 characters.

The scheduler polls about every 30 seconds, so a job fires at the first tick at
or after its due time, not to the exact second. An interval job that has never
run is due on the first tick after it is created; a new cron job waits for its
first matching minute. Due jobs run one after another within a tick, and a tick
that finds a run already in progress (a scheduled run or a run-now) skips its due
jobs until the next tick.

## Troubleshooting

- **A run failed.** The error is surfaced, not swallowed: the CLI prints
  `Job failed: <reason>`, the Jobs tab shows a toast and the run in the history.
  Check the error there (and `--debug`/the server log for the full trace).
- **No automatic retry.** A failed run does not retry immediately; the job fires
  again at its next scheduled tick. Re-run it now from the Jobs tab or the CLI.
- **A job never fires.** Schedules only advance while the server process is alive
  (see above) - keep `localm serve`/`localm gui` running, or run it on a machine
  that stays up. Confirm the job is enabled and its next-run time is in the future.
- **Stop a job.** To end a run that is under way, see
  [Stopping a run](#stopping-a-run). To keep a job from firing again, disable or
  delete it from the Jobs tab or with `localm job`; neither ends a run that has
  already started.
- **The job store was corrupt.** If `<data dir>/jobs/`'s definitions file fails
  to parse (a crash mid-write, a damaged filesystem), localm does not lose your
  jobs silently: the corrupt file is copied aside as
  `<file>.corrupt-<timestamp>` (owner-key digests redacted, the last 3 copies
  kept) and a warning is logged, then localm starts with an empty job list. A
  single unreadable job entry inside an otherwise-valid file is skipped the
  same way, logged, and does not block the rest of the store from loading.
