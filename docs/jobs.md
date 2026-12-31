# Scheduled jobs

A job runs by itself on a schedule: a chat prompt, a coding task, a memory pass, or a re-sync of a
[Knowledge](rag.md) collection. Typical uses are a morning briefing or a nightly test run.

Jobs run only while LocaLM is running (`localm gui` or `localm serve`). There is no separate background service.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Set up your first job

Install the Jobs plugin on the **Plugins** page, or in a terminal:

```bash
localm plugin install jobs
```

A **Jobs** page appears in the sidebar. Then:

1. Open **Jobs** and go to **Add job**.
2. Enter a name, pick the task, and write the prompt.
3. Choose the schedule: every N hours, every day, every week, a number of seconds, or a cron expression.
4. Press **Add job**.

The list shows each job with its text, its schedule and its last run. Per job you can **Run now**, **Disable**, open **Results**, or
**Delete**. While a job runs, the first button is **Stop**.

A job cannot be edited on the page. Delete it and add it again, or use the [HTTP API](#http-api).

## From the terminal

```bash
localm job add digest --prompt "Give me five ideas for dinner this week."
```

Without a schedule, a job runs every hour. Use `--cron` for a time of day, or `--every` for a number of seconds:

```bash
localm job add briefing --cron "0 9 * * 1-5" --prompt "Summarise this morning's technology news."
localm job add ping --every 1800 --prompt "Say hello."
```

`--model` takes a name as `localm list` shows it. Without it, the job uses the active model, or another one if **Model autoswitch**
allows it. The [command reference](cli.md#localm-job) lists all options of `job add`.

`localm job list` shows when each job runs and its ID, which the other commands need:

```bash
localm job list
localm job show JOB_ID        # the full definition
localm job run JOB_ID         # run it once now
localm job results JOB_ID     # what past runs answered, newest first
localm job stop JOB_ID        # end the run that is under way
localm job disable JOB_ID     # keep the job, stop its schedule
localm job enable JOB_ID
localm job remove JOB_ID      # delete the job and its results
```

## Schedules

A cron expression has five fields: minute, hour, day of the month, month, day of the week.

| Expression | Runs |
|---|---|
| `0 9 * * 1-5` | 09:00, Monday to Friday |
| `0 3 * * *` | 03:00 every day |
| `*/15 * * * *` | every 15 minutes |
| `0 8 1,15 * *` | 08:00 on the 1st and 15th |

Sunday is 0 or 7. If both the day of the month and the day of the week are set, the job runs when either matches. Times
follow the clock of the computer LocaLM runs on.

LocaLM looks for due jobs about every 30 seconds and runs them one after another. A new interval job runs at the next look,
a new cron job at its first matching time.

If LocaLM was not running when a job was due, the job runs once after the next start. For a cron job this covers the last
24 hours, and only if the job has run before.

## Chat jobs and the web

A chat job may search the web and read pages without asking, also when **Network access** is set to **Ask first**. It cannot when
network access is off. It cannot either when the key that created the job lacks `web`, and its result then says so. The limit is
**Web lookups per message**, 20 by default.

If the answer only repeats itself, it is ended and the model is asked once more, without thinking. The result says so.

Its search words go to the services you chose, or only to Wikipedia if you have not chosen any. Each result says who
answered. See [search services](network.md#the-search-services).

## Coding jobs

Warning: a scheduled coding job changes files without asking. With `--allow-shell` it also runs commands without asking.
Use a project under version control, and read the result.

```bash
localm job add nightly-tests --coder --cwd PROJECT_FOLDER --allow-shell --cron "0 2 * * *" --prompt "Run the test suite."
```

What a coding job may do:

| | Default | With `--allow-shell` | With `--allow-shell --allow-web` |
|---|---|---|---|
| Read, search and edit files in the project | yes | yes | yes |
| Run commands and tests | no | yes | yes |
| Commit, use sub-agents, MCP servers and skills | no | yes | yes |
| Change `.localcoder` and `.git` | no | yes | yes |
| Use the web | no | depends on **Network access** | yes, unless **Network access** is off |
| Change files and run commands after it has read a web page, a skill or the answer of an MCP server | no | no | yes |

Warning: a web page or an MCP server's answer can hold orders for the model, and nobody is there to stop the job when it follows them. It could then change
files, run commands or send data away. Use `--allow-web` only for a job that needs it.

- The project's own MCP servers and skills are used only if you trusted the project for good, with `/hooks trust` in a
  [coding session](coder.md).
- `--scope` limits the file tools only. Commands can still reach every file your account can.
- Without `--allow-shell`, a job leaves LocaLM's data folder out, also when it lies inside the project, and its result says so.
  It does not start in a project that lies in that folder.
- If **Network access** is on **Ask first**, web tools and `git push` are refused in a job, because nobody is there to answer. To allow
  them for one job, use `--allow-web`. To allow them for all, set **Network tools in unattended coder runs** to **Allow**.
- A step that asks even in an auto-approved session is refused. Examples are reaching LocaLM's own data folder, and changing
  files or running commands after the agent has read a web page in a job without `--allow-web`.
- The job follows the project's [settings](coder.md#project-settings). It does not use a tool that `always_confirm` names, because nobody
  is there to answer. That also holds for tools that [went missing from it during a task](coder.md#project-settings). When the settings
  file cannot be read, the job does not start.
- A coding job needs the [Coder](coder.md) plugin and a running server.
- `--allow-shell` and `--allow-web` are not on the Jobs page. Use the terminal or the HTTP API. The page says in each job's row whether
  it can run programs, which of them the project keeps from it, and when it has `--allow-web`. The coding agent sets up its jobs without it.

A run in which the project's tests fail is marked `tests fail`. One that did not finish, or was refused a step, is marked
`error`, and its result names the refused steps.

A job whose task orders a program in plain words ("Run report.py") while the job may not run any is not started, and its result
says so. When it only turns out during the run that a program is needed, the result says what was not run and which files were
written without it.

## Jobs the coder sets up

Ask the [coding agent](coder.md) for something regular, for example "every morning at 9, run the tests and write the result to a
file". It sets up a coding job for the folder of the session. The job is off until you turn it on, unless you [choose
otherwise](#how-much-the-coder-may-schedule-on-its-own):

- **On the page** a line in the conversation shows when it runs, how its task begins, and whether it may run programs or can cost money.
  **Details** shows the whole task and the folder. Press **Turn on**, or **Remove**. A job that is on also has **Turn off** and **Run now**.
  When the task starts a program and the job may not run any, the line says so and offers **Allow programs**.
- **In a terminal** you see the same and are asked once.
- **On the Jobs page** the job is marked "waits for you".

Auto-approve does not turn a job on. A job never runs at the moment you turn it on: one for 09:00 runs at the next 09:00, one for every
hour an hour later.

The agent can set up a job for every day, chosen weekdays, one day of the month, or every 15 minutes and longer. One session can
set up 5 jobs. No more are added while 20 jobs of the agent are on or waiting. For anything else, use the Jobs page.

When you ask for something at a set time of day and no job comes of it, the last line of the task says so, unless the agent
asks you something or answers that no job is needed.

- The job keeps the scope of the session and saves no more of its conversations than the session did. In a private session,
  the job itself is saved only when you turn it on.
- It belongs to the key of the session, and works with the local model that is loaded when it runs.
- The agent cannot do this in a single task, a dry run, patch mode, a scheduled job, a sub-agent or over MCP, nor with a key that
  lacks `coder:full` or `jobs`.

### How much the coder may schedule on its own

Without your choice, every job of the agent waits for you. **When the coder schedules work** changes that:

| Answer | What starts without a question |
|---|---|
| **Ask me first** | Nothing |
| **Ask me only for risky ones** | Jobs that only read and change files. One that can run programs or cost money waits |
| **Start without asking** | Every job. A project you downloaded could get the agent to set one up |

You answer in the line of a job, in the terminal after you turned a job on, in the window that starts a session, or in **Settings >
Plugins > Coder**. The answer counts for one folder or for all folders:

- A folder's own answer wins.
- A folder without one follows the general answer. When a folder above it is stricter, it follows that one. "Start without asking"
  does not reach the folders inside a folder.
- `localm job answers` shows all answers in the terminal, and `localm job answers --forget FOLDER` drops the one of a folder.
- An answer counts for jobs set up from then on. When you choose **Ask me first** in Settings, LocaLM
  offers to turn off the jobs that are on.

A job that starts without a question still shows its line, with **Turn off** and **Remove**, and its first run is a later one.

Whatever you chose, a job waits when:

- the agent may have read a web page or other outside content in this conversation, also before you continued it later. That
  includes a command that names an address or a program such as `curl`, `gh` or `git pull`, unless every address in it is this
  computer's own, such as `http://localhost:8000`; what a program or script fetches by itself, LocaLM cannot see;
- it would work in your home folder, on a whole drive, or in the folder with LocaLM's data;
- the folder was replaced by another one since you answered;
- it has other rights than the same job that is on already. If you turn it on, in its line, on the Jobs page
  or with `localm job enable`, the other one is turned off;
- your answer cannot be read. Settings then offers to discard the answers of the folders, and all of them follow the general one;
- the session is private, or belongs to a key that is not the owner's.

A project's files cannot give an answer, and LocaLM asks you before the agent changes the file with your answers.

## Memory jobs

```bash
localm job add remember --memory --cron "0 4 * * *"
```

This needs the [Memory](memory.md) plugin and a session mode of `log` or `full`. In privacy mode, the default, the run is recorded as
`skipped`. Memory jobs can be added only in the terminal or over the HTTP API.

## Keeping an indexed folder current

LocaLM does not watch folders. A re-sync job picks up what changed in the folders of a collection:

```bash
localm job add sync-manuals --rag --collection manuals --cron "0 3 * * *"
```

- New files are added, changed files are indexed again, unchanged files are skipped.
- A deleted file is marked as missing and stays searchable. Remove such entries with
  `localm rag resync manuals --prune-missing`.
- A folder that cannot be reached or is empty now, such as an unplugged drive, is skipped and left as it was.
- New or changed images, scanned PDF pages and audio are not read by a re-sync. Add those on the Knowledge page.
- New files that look like keys or passwords are left out. See
  [Knowledge](rag.md#files-that-look-like-keys-passwords-or-certificates).

The job follows the folder rules in **Settings > Plugins > Knowledge (RAG)**. If every folder of the collection is refused or
unreachable, the run is marked `error`.

## Stop a run

Press **Stop** on the Jobs page, run `localm job stop JOB_ID`, or press Ctrl+C in the terminal where `localm job run` is
running. The job and its schedule stay.

Edited files, saved facts and sent requests remain. A stopped re-sync keeps nothing it indexed in that run; the next run reads
those files again.

A stop waits for the model to finish loading, and a re-sync first finishes the file it is on.

Disabling or removing a job does not end a run that has already started.

## Run a job by hand

`localm job run` hands the job to the LocaLM server that was started in the folder you are in, or in the same project. That
server uses the model it has loaded. Without such a server, the job loads its model in the terminal.

Only one job runs at a time in a server. If another is running, the command says so and exits.

| Exit code | Meaning |
|---|---|
| 0 | The run finished |
| 1 | It failed or was refused |
| 3 | It finished, and tests fail |
| 130 | You stopped it |

## What is saved

Jobs, their prompts and their results are stored in the `jobs` folder of your [data folder](data.md), in every session mode,
privacy mode included. Removing a job deletes its results. If they cannot be deleted, the job stays and LocaLM says why.

A coding job also keeps a session log and a transcript, as the coding agent does by default. To stop that, set its session mode
to `privacy`:

```bash
localm config coder_mode privacy
```

[Privacy](privacy.md) lists what each mode stores.

## Problems

| What you see | What to do |
|---|---|
| A job never runs | Keep `localm gui` or `localm serve` running, and check with `localm job show JOB_ID` that it is enabled. |
| A run failed | Read the reason under **Results** or with `localm job results JOB_ID`. It runs again at its next time; there is no earlier retry. |
| "none answered" on a coding job | Start `localm serve` or `localm gui` in the folder you are in, and run the job again. |
| The list is empty after a crash | The damaged file was kept beside the new one, as `<name>.corrupt-<time>` in the `jobs` folder. |

## HTTP API

These routes exist while the Jobs plugin is active. They need a key with the `jobs` scope. Without any key configured, they
answer only the page and commands on this computer. See [the API guide](server-api.md).

| Route | What it does |
|---|---|
| `GET /api/jobs` | Your jobs, and `scheduler_warning` if the scheduler has a problem (else null) |
| `POST /api/jobs` | Create a job |
| `GET /api/jobs/{id}` | One job. `running` is null or `{"seconds", "stopping"}` |
| `PUT /api/jobs/{id}` | Change a job. Fields you leave out stay; `model`, `cwd` and `scope` are cleared with `null` |
| `DELETE /api/jobs/{id}` | Delete the job and its results |
| `POST /api/jobs/{id}/run` | Run it now and return the result. `409` while another job runs |
| `POST /api/jobs/{id}/stop` | Stop its run. `409` if it is not running here |
| `GET /api/jobs/{id}/results` | Past results, newest first. `?limit=` (100, at most 1000) and `?offset=` |

A create/update body carries:

| Field | Value |
|---|---|
| `name` | required |
| `task_kind` | `chat` (default), `coder`, `memory` or `rag` |
| `schedule_kind` | `interval` (default) or `cron` |
| `schedule` | seconds, or the cron expression. Default: 3600 |
| `prompt` | required for `chat` and `coder` |
| `model` | the name of a registered model |
| `cwd`, `scope`, `allow_shell`, `allow_web` | for `coder`; `cwd` is required, `allow_web` needs `allow_shell` |
| `collection` | required for `rag` |
| `enabled` | default true |

A job in an answer also has `last_run`, `last_status`, `running` and `when`, its times taken apart (`kind` is `daily`, `weekly`, `monthly`,
`minutes`, `seconds`, or `other` for a cron expression without a simple sentence). A job the coding agent set up has `by_coder`, `waiting` (empty
once it was turned on), `session_mode` and `next_run`. A `coder` job has `may`: `programs`, whether it can run programs now, and `asks`, the
tools for programs that the project's `always_confirm` keeps from it.

Its line on the page uses `/api/coder/sessions/{session}/schedules/{id}`: `GET`, `POST` with `{"on": true}` or `false`, and `DELETE`. `POST` to its `/programs` lets it run programs; that needs the owner key or `coder:full`.

### What a key may do

- Creating a job also needs the scope of its task: `chat`, `coder`, `memory` or `rag`.
- A memory job works on the memory of the key that created it. Jobs of the owner key and of `admin` keys share your memory.
- A key sees only its own jobs, others answer `404`. The owner key and `admin` keys see all.
- Setting `allow_shell` or `allow_web`, and editing, running, stopping or deleting a job that has it, needs the owner key or `coder:full`.
- Without one of those, `cwd` is replaced by the server's project folder. The answer shows the folder that will be used.
- The re-sync of a key with [Knowledge folders](rag.md#per-key-folder-scoping) of its own reads only files in these folders.
- If the key that created a job is revoked, expires, or loses `jobs` or the scope of the task, its jobs stop running. A run
  under way ends at its next step, within a few seconds, also when the key loses another scope than `chat`. Jobs of the owner key
  are not affected.

`GET /api/jobs/{id}/events` and `POST /api/jobs/{id}/cancel` do not belong to scheduled jobs. They follow downloads and other
running operations, see [the API guide](server-api.md).
