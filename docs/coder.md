# The coding agent

The coding agent works in a project folder on your computer. You describe a task; it reads the code, edits files, runs commands
and tests, and tells you what it did. It uses a model on your computer unless you choose a cloud model.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

- [Start it](#start-it)
- [What it asks before doing](#what-it-asks-before-doing)
- [Work in a session](#work-in-a-session)
- [Make it check its work](#make-it-check-its-work)
- [Set up a project](#set-up-a-project)
- [Use a cloud model or another server](#use-a-cloud-model-or-another-server)
- [Scripts and CI](#scripts-and-ci)
- [Commands in a session](#commands-in-a-session), [built-in tools](#built-in-tools)
- [Limits](#limits)

The [command reference](cli.md#localm-coder) lists every option of `localm coder`.

## Start it

The agent is a plugin. Install it on the **Plugins** page, or in a terminal:

```bash
localm plugin install coder
```

You also need a chat model. A bigger one makes fewer mistakes, see [managing models](managing-models.md). Commit your work to git
before you let the agent change a project, because its undo covers file edits only.

### On the web page

1. Open **Coder** and enter the **Project directory**, or pick it with **browse**.
2. Pick a **Model**, or keep the active one. Another model replaces the one that chat uses too. The other fields can stay empty.
3. Press **Start session**.
4. Type a task in the box at the bottom, for example "The date filter ignores the time zone. Find out why and fix it."

Every step appears in the session as it happens. Finished steps fold into one line, which still names what failed. Click a line to
see its steps, and a step to see the change and the output. A card asks you before the agent changes a file or runs a command.

### In a terminal

Go to the project folder and name a model as `localm list` shows it. The short name you gave `localm pull` does not work here.

```bash
cd PATH_TO_PROJECT
localm coder --model Qwen2.5-7B-Instruct-Q4_K_M
```

If the terminal does not find `localm`, write the full path of the start script in the LocaLM folder in its place, for example
`~/localm/localm.sh`. On Windows the script is `localm.bat`.

Type a task at the `You:` prompt. `/help` lists the commands and `/exit` ends the session. `localcoder` is a second name for
`localm coder`.

The agent uses the LocaLM server that already runs for this folder, or starts one. A server it starts keeps running after you
leave; `localm stop` ends it.

If the running server has another model loaded, it switches to the one you name, for chat too. `--new` starts a separate server
instead, which ends with the session.

If something does not work, `localm coder doctor --model MODEL` checks the server, the context window, git, the test command and
the MCP servers.

### One task, then exit

Put the task in quotes:

```bash
localm coder "add type hints to utils.py" --model Qwen2.5-7B-Instruct-Q4_K_M
```

Warning: a single task changes files without asking you. See the next section.

## What it asks before doing

In a session, on the page or in the terminal:

| Action | Asks first |
|---|---|
| Read and search files, look at git status, diff and log | No |
| Write or edit a file (you see the difference first) | Yes |
| Run a command, start a background job, run the tests | Yes |
| Commit, create a branch, push | Yes |
| Start a sub-agent, generate an image, search a Knowledge collection | Yes |
| Open a web page or search the web | Yes, unless [network access](network.md) is set to allow. If it is off, the agent cannot do it. |
| Use a tool of an MCP server or a plugin | Yes, unless the MCP server is marked `trusted` |

In the terminal, answer `y` or `n`. Any other text is a no, and the agent reads it as advice. `a` allows the tool for the rest of the
session. For commands it covers only that exact command, for web pages only that site.

On the page, the main button says what will happen: **Run** for a command, **Apply change** for a file, **Approve** for other tools.
The button beside it is the no. A yes covers this one call. The box below allows more, for the rest of the session, and says what:
ticked for a command, every later command in this session runs without a question.

A question on the page waits until you answer. To reject unanswered questions after some time, set **Coder approval timeout (s)** in
Settings > Plugins > Coder.

### When it does not ask

- **A single task** (`localm coder "TASK"`) edits files, commits and starts sub-agents without asking. Commands and tests are denied,
  because nobody is asked. `--yes` allows them.
- **`--yes`, `--ci`, `/approve` and Auto-approve on the page** allow the actions in the table, except the two groups below.
- **Pushes and web tools** follow [network access](network.md). On `ask`, the default, they still ask, and are denied in a single
  task without `--allow-network`. On `allow`, web tools run without a question. So do pushes in a single task and with auto-approve.
- **Tools of plugins, and of MCP servers not marked `trusted`,** still ask, and are denied if nobody can answer.
- **A project's `auto_approve = true`** works like `--yes` in the terminal, once you [trust the project](#trust-a-project).
- **"Approve and auto-run"** on a [plan](#plan-first) works like Auto-approve for the rest of that task.
- **Scheduled jobs** run with nobody to ask and edit files freely. They can run commands only if you created them with
  `--allow-shell`. See [scheduled jobs](jobs.md).
- **Tasks from another program over MCP** also edit files freely. See [MCP](mcp.md).
- **Commands that only read**, such as `ls`, `cat`, `grep` or `git log` inside the project, run without a question in a session. Set
  `auto_allow_read_only_shell = false` in the [project settings](#project-settings) to be asked.
  In a partial clone git downloads nothing for such a command unless [network access](network.md) is `allow`. If it needs a
  file that was never downloaded, it fails, and the same command then asks. With a git older than 2.45 it asks at once.

To let edits through but still be asked about commands and tests, use `--yes --interactive-confirm`. On the page, tick
**Still confirm shell commands** together with auto-approve.

### When it asks for another reason

Some calls are asked about although you allowed the tool before or use Auto-approve. The question then says why. Its box, or `a` in the
terminal, covers this reason too, for the rest of the session:

| The question says | The box covers |
|---|---|
| The coder has read text from outside since your last message: a web page, a search result, an excerpt from a [Knowledge](rag.md) collection, a [skill](skills.md) or the output of an MCP tool. Such text can contain instructions meant to misuse the agent. | the tool |
| The git settings of the project start programs, or cannot be read | the tool with these programs |
| It runs code of the project (a hook, the tests, a check) while files are changed without a question | the tool, or exactly this hook or check |
| The model did not write the call in the usual format | the tool |
| The call may come from a text the coder has read, or stands only in the model's reasoning | exactly this call |
| It reaches LocaLM's own keys, settings or jobs, or that could not be checked | exactly this command or call |
| The safety check for the command did not run | exactly this command |
| It stops a job that you keep running or that another session started | stopping this job |

Tools on the project's [`always_confirm`](#project-settings) list are asked about each time and have no box. A call that can change
nothing is answered without a question.

If nobody can answer, such a call is denied. `--yes`, `--ci` and a trusted `auto_approve` do not ask after text from outside.

The check for LocaLM's own data catches the usual ways. A program that works around it on purpose is not stopped.

The agent cannot add, turn on or run a job with `localm job` in a command of its own. It has a tool for that, and
[you turn the job on](jobs.md#jobs-the-coder-sets-up).

### What it refuses

A few destructive commands are refused even with `--yes`:

- deleting a drive, a home folder or a system folder
- formatting or overwriting a disk
- writing to files that hold credentials, such as SSH keys
- feeding a download straight into an interpreter
- force-pushing or deleting a protected branch
- `git reset --hard`

This catches mistakes. It is not a sandbox: a command the agent runs can do whatever your user account can do.

## Work in a session

### Plan first

For a large or unclear change, let the agent make a plan before it touches anything. Press **plan mode** under the message box, or
type `/plan`. The agent can then only read, until you answer its plan:

| Page | Terminal | What happens |
|---|---|---|
| **Approve plan** | `y` | The agent starts work and asks as usual |
| **Approve and auto-run** | `a` | It changes files and runs commands for this task without asking, then runs the project's check, if there is one |
| **Send back** | `n`, or your changes as text | It stays in plan mode and revises the plan |

### Run nothing

Press **run nothing** under the message box, or type `/run-nothing`, and the coder reads and changes files but starts no command and no
test until you turn it off again. That also holds for the tests LocaLM runs by itself, for sub-agents and for the next tasks of the
conversation, whatever was approved before. The last line of a task then says `not tested: "run nothing" is on`.

- A hook of your project still runs before a change, but not after one.
- A tool of an MCP server or a plugin asks each time, since LocaLM cannot see what it starts. The MCP servers themselves still start.
- A task with a goal does not start, because the goal needs its command.
- LocaLM still checks the syntax of each changed file and looks for mistakes in Python files. No program of your project starts for that.

A program you started yourself, such as a test watcher, still reacts to the changed files. Background commands that already run go on. **bg** on the page, or `/bg` on the terminal, stops them.

When your task itself says not to run the tests, or not to run anything, LocaLM starts none. The line at its end quotes your words and has a
**Run the tests** button, which runs the tests of the changed files without asking the model. If they fail, **Keep fixing** comes next. The
button is not there while **run nothing** is on.

LocaLM hears common wordings in English, German, Spanish and French, such as "Do not run the tests", "Führe keine Tests aus", "No ejecutes
nada" or "N'exécute pas les tests", and not every way to say it. **run nothing** works with any wording. The order holds for its task, or
until a message of its own says "Now run the tests" while the agent works.

For a single task in the terminal: `localm coder --run-nothing "TASK"`.

### Change direction or stop

- **Page:** a message you send while the agent works is delivered at its next step. **Stop** halts it.
- **Terminal:** press Ctrl+C to stop the task, then type what should be different. This also stops the session's
  [background jobs](#background-jobs), except those you keep. Ctrl+C at the prompt ends the session.

The agent also stops by itself when it is stuck in a loop, and says so. The conversation stays, so you can give it a hint and go on.

### Attach files

- **Page:** the paperclip attaches text files and documents. The agent does not take pictures.
- **Terminal:** write `@src/app.py`, or `@src/app.py:10-40` for some of the lines.

In the terminal, end a line with `\` to continue on the next one. Pasted text with several lines is one message.

### See and undo changes

**files** on the page, or `/changes` and `/diff` in the terminal, show what changed in this session. **undo** or `/undo` reverts the
last change the agent made to files, and you can repeat it. It does not revert commands or commits.

### Text encodings

A change keeps the file's encoding, byte order mark and line endings. Every line you did not ask to change keeps its bytes.

- **Read:** UTF-8, UTF-16 with a byte order mark, your system's code page, Windows-1252 and Latin-1.
- **Refused:** a new character the file's encoding cannot hold. To make a file UTF-8, convert it in an editor.
- **Not changed:** a file with NUL bytes and no byte order mark.
- **Patch mode** takes UTF-8 files only.
- **Wrong letters** show for another old code page, such as a Cyrillic one on a Western system.

### Continue later

The agent keeps its sessions, unless you use privacy mode. To continue the last one in this folder:

```bash
localm coder --resume --model MODEL
```

`/sessions` lists the saved sessions and `/resume ID` opens one. On the page, use **Continue last session**, or the list of
sessions beside the page. A project keeps its five most recent finished sessions; interrupted ones stay until you resume or delete
them.

### Long tasks

A task may take 40 steps, called turns. Then the agent asks whether to go on. Change the limit with `--max-turns` or **Max turns**;
0 means no limit.

When the conversation no longer fits the model's context window, the agent summarises the older part. Your current request and the
list of changed files are kept. `/compact` does it earlier. If this happens often, give the model a larger window, see
[model tuning](model-tuning.md).

### Sub-agents

The agent can hand parts of a task to sub-agents, at most two at a time. You approve the start.

- A normal sub-agent works in your folder, and asks you like the main agent does.
- Two parallel ones, and one started in the background, each work in their own git worktree and branch, from your last commit. You
  get the differences to review; nothing is merged for you. The project must be a git repository.
- One in the background asks you with cards on the page. In the terminal it cannot ask, so it needs auto-approve.

### Background jobs

The agent can start long-running commands such as a development server. They stop when the session ends, unless you keep them. If a
job opens a network port, a line in the conversation shows its address, with **Keep running** and **Stop**. Your answer counts for this
job, for this session or always in this project. The line also tells you when the server has ended or could not be fully stopped.

A command can end and leave a program running, such as a start script that starts a server. That holds for background jobs and for every
other command of the agent. The program counts as a job: a server has its line, and **Stop** or the end of the session ends it.

- The same holds for a build server that a build leaves behind, such as the one of Gradle, also when a build of yours uses it by then.
  **Keep running** spares it.
- A browser window that opened for you stays.
- LocaLM cannot find a program that runs under another service (`docker run -d`) or with more rights than LocaLM. Nor one that
  drops the environment variable `STARTED_BY_LOCALM` once the script that started it has ended.
- `gpg-agent` and `ssh-agent` keep your keys to themselves: on Linux LocaLM cannot read them, so they stay. On Windows those of Git
  stay too.
- In a terminal session beside a running LocaLM server, **Keep running** works for background jobs only.
- On macOS a program that detached itself from the script stays, because LocaLM cannot tell whether it shows a window.

In a session, use the **bg** button or `/bg`. From any terminal:

```bash
localm coder jobs             # list the jobs with their addresses
localm coder jobs log ID      # show the end of the output
localm coder jobs keep ID     # keep a job until LocaLM stops
localm coder jobs stop ID     # stop it and everything it started
```

The [command reference](cli.md#localm-coder-jobs) has the rest. Every job ends when the LocaLM server stops. Jobs cannot outlive the
session with `--new`, `--online`, `--anthropic`, or a `--url` that is not a LocaLM server on this computer.

**Coder background servers** in Settings > Plugins > Coder sets the answer for all projects: `ask` (default), `keep` or `stop`. By
default a session can run 4 jobs and a server 12.

### Try something without risk

| You want to | Terminal | Page |
|---|---|---|
| Get a plan and a rough effort, nothing else | `localm coder "TASK" --estimate` | **estimate** |
| See what it would do, without edits or commands | `--dry-run` | **Dry run** |
| Get the edits as a patch file, your files stay as they are | `--patch-mode changes.patch` | **Patch mode**, then **patch** |
| Keep the file tools inside part of the project | `--scope "src/**/*.py"` | **Scope** |

Commands and tests still run in patch mode and can change files. A scope does not limit them either, nor `git_diff` and `git_log`.
Searches and folder lists leave out what is outside the scope and say so.

## Make it check its work

A model can say it is done when it is not. LocaLM can run a command, usually your tests, and go by its exit code.

### In a session

LocaLM looks for the project's test command and runs it after each task that changed files. In a project with more than 30 test
files it runs only the tests of the changed files, unless you [choose otherwise](#which-tests-run). If a test fails, the agent gets the output
and fixes the problem. It tries up to 8 rounds or 20 minutes, and gives up earlier if the same tests keep failing. The answer then
says that the check fails.

On the page, the last line of a task says what the tests say:

- `Task finished · tests pass · changed: calc.py`
- `Task finished · tests of the changed files pass: test_calc.py · 810 other test files did not run · changed: calc.py`. The button
  **Run all tests** then runs all of them once.
- `Task finished · the tests ran and none failed · changed: Calc.kt`. Gradle, .NET, RSpec and PHPUnit do not print which tests passed,
  and with CTest and Meson no test that passed may be named for the file.
- `Task finished · tests pass, with changes in test_calc.py:4 after a failed test run: check that they are what you asked for`.
  After the first failed test run, LocaLM names every test file that existed then and reads differently at the end, whether a test
  in it failed or not, and also a source file with tests in it. Without a line number, a command changed the file.
- `Task finished · tests pass, but checks were removed or switched off in test_calc.py`. A test file that was there before the task
  has fewer checks now, or a test in it no longer runs. Checks that moved to another test file do not count.
- `Tests fail: test_add, test_sub · changed: calc.py`
- `Task finished · not tested: pytest is not installed · changed: calc.py`
- `Task ended, the answer broke off`, for a question. When work was done all the same, the task counts as finished and the line says both.
- `Task ended, edits never made: src/report.cc:7,11`. The agent sent several edits at once, one did not fit, so none was made. LocaLM asks
  it once about those that are still missing, and this line names the places that still have their old text after that.
- `Task finished, old name still at: Log.cs:7`. An edit renamed or removed a function, method or class, and other files still use
  the old name. The agent is told after each edit and asked once before the end. This line names the places that surely mean it, for you to decide.
  When edits are only collected as a patch, the agent is not told after each edit.

It goes by the test runs of the task, not by the words of the answer. When tests fail, the line has a **Keep fixing** button. In a
terminal session LocaLM asks `Keep fixing? [y/N]` instead.

Keep fixing goes on with the same task: LocaLM runs the failing tests again, and the agent works on them until they pass, with a new
turn limit. It lifts an order to wait or only to report, such as "do not fix it yet". What your task forbids by name, for example
"do not change test_calc.py", and what you refused, still counts.

The first time, LocaLM asks whether it may run the project's own checks, because they are programs that can do anything you can.
Your answer covers checks added to the project later. `/verify ask` on the terminal, or **controls** on the page, lets you change it.
If you say no to a single test run of the agent, this answer still holds, and the agent is told when LocaLM runs the check itself at the end.

To set the command yourself:

```bash
localm coder --model MODEL --verify "pytest -x"
```

On the page, fill in **Verification command**. In a running session use `/verify COMMAND`, `/verify auto` or `/verify off`.
`--no-verify` starts without a check.

A check has no time limit. LocaLM ends one that prints nothing and uses no processor time for 10 minutes, and Stop ends a running one.
An ended check gave no answer, which is not a failure. The agent is told so once, and the check runs again only if the agent then
changes something. Otherwise the answer says that the check did not finish, and the task does not count as finished.

### For a single task

`--until` repeats the task until the command succeeds, five times at most. Change that with `--goal-max-iters`.

```bash
localm coder "make the tests pass" --model MODEL --yes --until "pytest -x"
```

`--verify` has no effect on a single task. In a terminal session, `/goal COMMAND` does the same as `--until` for the tasks you type
next.

### Which tests run

After a change in a project with more than 30 test files, only the tests of the changed files run: those named after a file or
using it, at most 15 for each file. In a smaller project all tests run.

All of them also run when a file changed that every test
may depend on, such as `conftest.py` or the settings of the test tool, and when the tool cannot run single files. At the end of a single task
LocaLM keeps to the tests of the changed files then, and the last line says what they may not cover.

You can choose, in Settings > Plugins > Coder for all projects and for one project under **controls** on the page or on the terminal:

| Setting | Choices | On the terminal, for this project |
|---|---|---|
| **Tests while the coder works** | tests of the changed files, all tests | `/verify tests changed\|all\|default` |
| **Tests at the end of a task** | tests of the changed files, all tests, none | `/verify end changed\|all\|none\|default` |

**Run all tests** under the last line of a task, or `/verify run`, runs all of them once, in every language of the
project. For tests that cannot run, a line says why.

If you ask the agent for all tests, it runs all. A verification command you set yourself always runs as it is. The choice for one project is kept in LocaLM's data folder, not in
the project, so a project from somebody else cannot change it.

### Which tests it finds

LocaLM recognises Cargo, Go, npm, yarn, pnpm, bun, Deno, Maven, Gradle, .NET, Pest, PHPUnit, the `test` script of Composer, RSpec,
minitest and test-unit (also under Rails and rake), bats, Pester, pytest, CMake, Meson, and a Makefile with a `test`
or `check` target. The tool has to be installed. If a project has several, a language you set yourself goes first.

bats and Pester run shell and PowerShell tests:

- bats is the one in the project, else the one installed; on Windows the bash of Git for Windows runs it. It runs the `.bats`
  files, and it also runs `setup_suite.bash` beside the first of them by itself.
- Pester 5 or newer runs the `*.Tests.ps1` files that LocaLM names, never a whole folder.
- Test files in `node_modules`, in installed packages and in other repositories inside the project do not run.
- In a project of another language they run when nothing else there runs tests, or when you name such a file or folder.
- A changed script runs the tests named for it or naming it.

A bats or Pester run that the agent types as a shell command is read the same way, including a Pester run whose failed tests
end with exit code 0.

In a PHP project the tests run with the Pest or PHPUnit that Composer installed there. In a Ruby project they run with the gems of the
`Gemfile`, and `Gemfile.lock` is put back afterwards if Bundler rewrote it. In a Laravel project with cached settings the run does not
use the cache, so the tests keep to the test settings instead of your real database.

A single task has no check command unless you chose all tests for the end; it runs the tests of the files it changed, in Go those of
their folder. Runs that LocaLM starts itself for single files download nothing; if something is missing, the answer says so. If a test that failed asserts less afterwards or
is switched off, the agent is asked about it once.

A test run that prints nothing and uses no processor time for 5 minutes is stopped. A build may run for 10 minutes.

### Checks on every edit

LocaLM checks the syntax after each edit and tells the agent about new errors. For PHP and Ruby it asks the installed `php` or `ruby`,
unless that is older than the version the project asks for. An edit that breaks a working Python or TOML file is
usually refused.

Shell and PowerShell scripts are read by their own shell, which runs nothing of them:

- A shell script is read with `bash -n`, or with `sh -n` when its first line names `sh`. On Windows these are the ones of
  Git for Windows. A `.bats` file is read with LocaLM's built-in bash grammar.
- A PowerShell script is read with PowerShell's parser.
- There is no check for a script of another shell such as `zsh`, for a `.bats` file with extended patterns, for PowerShell
  text with `using module`, `using assembly`, `Import-DscResource` or `configuration`, for PowerShell 7 syntax where only
  Windows PowerShell is installed, or in a restricted session. A PowerShell type that is not found is not told, since
  another file may declare it.

In a Python file it also names mistakes that break the file when it runs, for example an undefined name, too few values for `%` or
`format()`, or `is` with a text. LocaLM looks for them itself: no program of your project starts for that, and the settings of your
project's linters are not read. A `# noqa` comment switches a line off.

Unused imports and other questions of style are left to the [linters](#linters-and-formatters) at the end of a task. Turn the look
for mistakes off with `diagnostics = false` in the [project settings](#project-settings).

### Linters and formatters

If your project is set up for one of these, LocaLM runs it before a task ends, and the agent corrects what it finds in the files it
changed:

- Ruff, Flake8, mypy, Pyright, basedpyright and Black
- ESLint, Biome and Prettier
- golangci-lint, Clippy and rustfmt
- PHPStan, Psalm, PHP CS Fixer, PHP_CodeSniffer and Pint, as Composer installed them, and RuboCop and Standard Ruby
- Checkstyle, Spotless, ktlint and detekt
- `dotnet format`, Fantomas, clang-format and clang-tidy
- shellcheck (with a `.shellcheckrc`), shfmt (with shell settings in `.editorconfig`) and PSScriptAnalyzer (with a
  `PSScriptAnalyzerSettings.psd1`, which may name rule modules of the project that it then loads)

They only check. Nothing is installed or downloaded. LocaLM leaves out a program that is missing, or that with the settings of your
project would download something or write a file outside of the build folders, and says so.

Ruff gets only the environment variables it needs to start. When its settings take a path from another one
(`extend = "$NAME/ruff.toml"`), ruff cannot read them, and LocaLM says so.

A problem in a line the task did not change is told to the agent once. The answer names it if the file stayed as it was checked.
LocaLM does not know whether the task caused it.

LocaLM cannot prevent that code of your project itself, such as a plug-in or a build script, writes a file. It compares the files
of the project before and after each program, also when you stop it. Files that git ignores, the build folders and folders of
editors are not compared.

When files changed meanwhile, LocaLM tells you which, in the last line of the task too. It cannot tell whether your project changed
them or somebody who saved them. Such a change is not one of the agent: it is not in the list of changed files, and Undo takes back
only what the agent changed.

A program is not started again in the session when a file it was asked about changed, or when files change a second time while it
runs.

A file counts as clean only when the program shows that it looked at it. Some do not say which files they look at, for example
golangci-lint, detekt and clang-tidy. For these LocaLM says that they reported nothing.

### A second opinion

`/review` lets a model read the changes of the session and name serious problems. If they are longer than 12,000 characters, it sees
only the start and the end, and the answer says so. To do this before the end of every task, turn on **Review changes before finishing** in
Settings > Plugins > Coder.

By default the agent's own model reviews. **Reviewer model target** can name another one: `local` with a model name (runs on the
processor), `openai`, `anthropic`, or a URL. A reviewer outside your computer receives your changes, and is skipped in privacy mode.

## Set up a project

### Notes for the agent

Put a file `LOCALCODER.md` in the project folder with what the agent should know: how to run the tests, conventions, pitfalls. The
agent gets up to 3,000 characters of it.

`/remember TEXT` adds a line, `/forget TEXT` removes the lines that contain it, and `/memory` shows the file. On the page, use the
**memory** button. If you edit the file by hand, start a new session. The agent has no tool of its own for these notes.

For instructions such as a style guide, use `.localcoder/system.md`, also up to 3,000 characters. `--system "TEXT"` or **Custom
instructions** replaces it for one session.

### Project settings

`.localcoder/config.toml` in the project folder sets defaults. Command-line options win over it.

```toml
model = "Qwen2.5-7B-Instruct-Q4_K_M"
verify = "pytest -x"
always_confirm = ["run_shell", "git_push"]
max_turns = 60
```

| Key | What it does |
|---|---|
| `model` (T) | Model to use |
| `verify` (T) | Command that checks the work |
| `auto_approve` (T) | `true` works like `--yes` |
| `memory_file` (T) | Another file inside the project in place of `LOCALCODER.md` |
| `mode` (T if it saves more than your own setting) | `privacy`, `log` or `full` |
| `always_confirm` | List of tools that ask even with `--yes` |
| `auto_allow_read_only_shell` | `false`: ask before commands that only read, too |
| `max_turns`, `max_tokens`, `temperature`, `repeat_penalty`, `seed` | Limits and sampling |
| `language` | Language and version, see [below](#language-and-version) |
| `diagnostics` | `false`: no look for mistakes in Python files after edits |
| `compaction_flush` | `false`: do not collect notes before the conversation is summarised |
| `[toolchains]` (T) | Interpreter or compiler per language. A relative path starts at the project folder. |
| `[mcp.servers.NAME]` (T) | MCP servers, see [MCP](mcp.md) |
| `[[hooks.pre_tool_use]]`, `[[hooks.post_tool_use]]` (T) | Your own commands around tool calls, see [below](#hooks) |

(T): used only after you trust the project.

A session on the page and a [scheduled job](jobs.md) follow the project too:

- `always_confirm` holds there as well: **Auto-approve** and "always allow" do not lift it. A job cannot ask, so it does not use these
  tools, and its result names them.
- On the page, an empty field of the setup form means what the project says, and shows it. What you type there wins. The page does not use
  `model` and `auto_approve` of the project.
- In a job, a project can lower the turn limit. It can raise or remove it only when you [trusted](#trust-a-project) the project.

When tools go missing from `always_confirm` during a task, whatever changed the file, the coder still asks each time before them, in
this session and in later ones. What you change yourself between two tasks counts at once.

A line under the task and at the start of each later session names these tools. On the page it has two buttons, in a terminal session
two keys:

- **Put them back** (`p`) writes them into the file again.
- **Stop asking every time** (`s`) ends it.

When the coder asks you about a change that takes tools off the list, the question names them. After your yes they no longer ask, and
no line follows.

In privacy mode this holds until LocaLM is closed, because nothing is written then. Otherwise LocaLM keeps the tool names in its data
folder, with a checksum of the project folder.

A value that cannot be used, for example a tool name with a typing mistake in `always_confirm`, is named when the session starts. When
the file itself cannot be read, nothing starts until you fix or remove it.

### Trust a project

A project you downloaded can bring its own agent settings, and these can start programs. LocaLM therefore ignores the keys marked
(T), `system.md`, `.localcoder/memory.md` and the project's skills until you trust the project.

If a project you already trust adds `[toolchains]`, only that waits, and everything else keeps working.

A terminal session lists them and asks: `y` for this session, `a` until something changes, anything else for no. You can also
decide with:

- `--trust-hooks` when you start the agent. This also works in scripts.
- `/hooks`, `/hooks trust` and `/hooks forget` in a session.
- **hooks** in the setup form on the page.

Trust covers the settings as they are now. If they change, you are asked again. It does not cover the scripts that a hook
calls, so read those too. The same goes for the file behind a `system.md` or `memory.md` that is a link.

A link from the project to another computer is not followed until you say yes to it. The terminal asks before it reads the
project, and after `/cd`; the page asks on a card when the first task starts. `/hooks trust` does not say yes to it, and
`/hooks forget` makes LocaLM ask again. See [Security](security.md#projects-you-open-with-the-coder).

`LOCALCODER.md` is given to the model without trust, unless it is a link to a file outside the folder
you opened. In a project that has other settings you did not trust, the model is told to treat the
notes as information, not as instructions.

### Hooks

A hook runs your own command before or after the agent uses a tool. Here the first can stop an edit, and the second checks the
code afterwards:

```toml
[[hooks.pre_tool_use]]
matcher = "write_file|edit_file|patch_file"
command = "python scripts/guard.py"
timeout = 30

[[hooks.post_tool_use]]
matcher = "write_file|edit_file|patch_file"
command = ["ruff", "check", "--quiet", "."]
```

`matcher` is a regular expression for the whole tool name; `*` matches every tool. `timeout` is in seconds, 60 by default and 600 at
most. A command written as text runs in the shell, a list runs directly.

The command runs in the project folder and gets JSON on standard input: `event`, `tool`, `args`, `cwd`, `project_dir` and
`plan_mode`. After the tool it also gets `ok`, `output` and `output_truncated`. The variables `LOCALM_CODER_HOOK_EVENT`,
`LOCALM_CODER_TOOL` and `LOCALM_CODER_PROJECT_DIR` are set.

| Exit code | Before the tool | After the tool |
|---|---|---|
| 0 | The tool runs | Nothing happens |
| 2 | The tool is blocked; the agent reads the hook's error output | The agent reads the hook's error output, and you see its first line |
| Other, or a timeout | The tool is blocked | You get a warning |

- A complaint of a `post_tool_use` hook is repeated at the end of the answer, unless the same hook has accepted the file since or the
  file is gone.
- In [plan mode](#plan-first) the agent only reads, and the hooks you trusted still run before and after each tool it uses. `plan_mode`
  is then `true`, so a hook can leave its work out.
- If a project has a `pre_tool_use` hook you did not trust, the tools it matches are refused.
- If file edits run without asking and commands do not, you are asked before each hook run, until you allow exactly this hook for the
  session. A single task without `--yes` has nobody to ask, so the hook is refused.

### Which files it knows

At the start the agent gets a map of the project of up to 3,000 characters: the source, script and text files, and the functions and
classes in them as far as there is room.

- **In a git project** it lists the files that are in git, and new ones that git does not ignore. That holds when the folder is the top
  folder of the project.
- **Left out everywhere:** hidden folders, installed packages and build output such as `node_modules` and `build`.
- **The map says what is left out:** the folders, and how many files are of a kind LocaLM does not know.
- **Names beside a file** are its types and functions first, then the members of its classes.
- **The outline of a file** (`outline_file`) lists what it declares, with first and last lines. Where the parser could not read the
  file, a line is marked `[by pattern]` and its last line is an estimate. bats and Lua files are listed by pattern as a whole.
- **F# files** (`.fs`, `.fsi`, `.fsx`) are in the map, the outline and the search for uses. An edit that brings a new
  syntax error into one is told to the agent. A new F# file is not checked, because the parser does not know all of the language.

### Language and version

LocaLM reads the language and version from the project's own files, such as `pyproject.toml`, `package.json`, `pom.xml`, `go.mod` or
`Cargo.toml`, and tells the model. In a folder without such a file it goes by the source files, and knows a version for PowerShell alone. Parts of a project in their own folders can have their own language.

Shell scripts (`.sh`, `.bash`, `.bats`) and PowerShell scripts (`.ps1`, `.psm1`, `.psd1`) have no project file. They are a language of
the project when no project file names another one and no other source file is there. Beside another language they join from five files
of a kind on, listed after it. For PowerShell the version is the newest one that
a `#Requires` line or a module manifest in the project folder asks for.

If it guesses wrong, set the language yourself, also for a single folder. You can also name the interpreter or compiler:

```bash
localm coder --model MODEL --language python@3.13 --language frontend/=typescript@5.6
localm coder --model MODEL --toolchain python=PATH_TO_PYTHON
```

The page has the same fields: **Language and version** and **Interpreter or compiler**. In the project settings, write
`language = "python@3.13"`.

If the project's Python version is not installed, LocaLM offers to download it into its own data folder. Otherwise it checks the
syntax with another version and says so.

### Lessons from earlier sessions

After a session the agent notes what it learned about the project, and uses it the next time. In privacy mode nothing is noted.
These notes are in LocaLM's data folder, not in your project. Turn them off with **Coder learns from earlier sessions** in Settings > Plugins >
Coder.

On the page, **lessons** in the setup form lists them; you can forget, restore, merge and erase them. In a terminal:

```bash
localm coder --episodes             # list the lessons of this project
localm coder --forget-episode ID    # drop one; it can be restored
localm coder --forget-episodes      # erase all of them for good
```

More options are in the [command reference](cli.md#localm-coder).

### More tools

- [MCP servers](mcp.md) connect the agent to other programs.
- [Skills](skills.md) are instructions it loads when a task needs them.
- [Browser control](network.md#the-browser-plugin) lets it open and use web pages.
- [Knowledge](rag.md) collections can be searched by the agent.

## What is saved

The agent saves its sessions by default. That differs from chat, which starts in privacy mode.

| Mode | What it keeps |
|---|---|
| `full` (default) | A log of every step, a saved session to continue, lessons, and a readable transcript in `.localcoder/sessions/` |
| `log` | The same without the transcript |
| `privacy` | Nothing by itself. The files the agent edits stay, of course. |

In the transcript, **You** is what you typed, also as an answer to a question or as a note on a plan or step you refused. **LocaLM to the model** is what LocaLM added for the model: test results, lessons, attached
files, reminders.

Choose with `--mode privacy`, or with **What is kept** in the setup form. For all sessions, set **Saved from the coder** in
Settings > Privacy & data, or **What is kept** there, which covers chat too. A running session cannot change its mode.

The page also remembers the project folders you used; turn that off with **Remember projects you have coded in**.
[Privacy](privacy.md) has the details.

## Use a cloud model or another server

Warning: with a server that is not on your computer, your messages and every file the agent reads leave your computer. OpenAI and
Anthropic also charge you for each request.

### OpenAI and Anthropic

Save the key once, in Settings > Plugins > Coder (**Anthropic API key**, **OpenAI API key**) or in a terminal. The command asks for it
without showing it:

```bash
localm config anthropic_api_key
localm config openai_api_key
```

Then start with `--anthropic` or `--online` (OpenAI):

```bash
localm coder --anthropic
localm coder --online --model gpt-6.3-astra "review this code"
```

On the page, choose **OpenAI** or **Anthropic** under **Model server**. You can also type a key there for one session.

- The key is kept in LocaLM's data folder and sent only to that company. Remove it with `localm config openai_api_key ""`.
- The variables `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` work too. A saved key wins.
- Without `--model`, the agent uses `LOCALCODER_MODEL` or the project's `model` if your key has it, else the model you picked last,
  else `claude-opus-5-6` or `gpt-6.3-astra`.
- `/model` lists the models your key offers. `/model NAME` switches and remembers the choice, except in privacy mode.
- Leave out `--seed`. Neither company's API has such an option.

### Another server

Any server with an OpenAI-compatible API works, for example Ollama:

```bash
localm coder --url http://localhost:11434/v1 --model llama3.2
```

- A server on another computer in your network is refused until you turn on `net_allow_private`, see
  [network access](network.md).
- Give a key with `--api-key`. Without it, the value of `LOCALM_API_KEY` is sent if that variable is set.
- `--native-tools` uses the server's own format for tool calls, if it has one.
- Some servers do not report their context window. The agent then assumes your `n_ctx` setting, 4096 by default. Set it to the
  window the server runs.

### Privacy mode and network settings

- In privacy mode, the page refuses a server outside your computer. The terminal warns you and goes on if you typed the option
  yourself, and refuses an address that comes from `LOCALCODER_URL`.
- If [network access](network.md) is off, all servers outside your computer are refused. The lists of allowed and blocked sites
  apply too.

## Scripts and CI

`--ci` works like `--yes`, uses no colours and never asks:

```bash
localm coder "fix the failing test" --model MODEL --ci --output-format json
```

Warning: `--ci` and `--yes` let the agent run any command except those [it refuses](#what-it-refuses). Use a container or a machine
you can lose.

Web tools and `git push` are denied in such a run while network access is on `ask`. `--allow-network` permits them for one run, and
**Network tools in unattended coder runs** in Settings > Plugins > Coder for all.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Finished. Also a run you stopped yourself, unless you used `--ci` or `--until`. |
| 1 | Not finished: turn limit, a denied tool, stuck, a file it began and never wrote, a question whose answer broke off or is missing, or a failed `--until` command that is not a test run. Without `--ci`, also when it could not start. |
| 2 | Could not start, with `--ci`. Also wrong options. |
| 3 | The work is done but tests fail |

### Output

| `--output-format` | Standard output |
|---|---|
| `text` (default) | Text for people |
| `json` | One JSON object at the end |
| `jsonl` | One JSON object per line for each event, then a last one with `"type": "final"` |

The result has these fields:

| Field | Content |
|---|---|
| `success` | `true` if the task finished |
| `end` | `finished`, `tests fail`, `not finished` or `stopped` |
| `response` | The agent's answer |
| `turns`, `total_tokens` | What the run used |
| `denied` | Tools that needed an approval, each with `tool` and `reason` |

Events have types such as `tool_call`, `tool_result`, `token`, `turn` and `info`. Events of a sub-agent carry its name in `agent`.
All other text goes to standard error.

## Reference

### Commands in a session

In the terminal:

| Command | What it does |
|---|---|
| `/help` | Lists the commands |
| `/exit` | Ends the session (also `/quit`, `/q`, `/bye`) |
| `/clear` | Clears the conversation |
| `/model [NAME]` | Shows or switches the model |
| `/mode` | Shows what the session saves |
| `/cwd`, `/cd PATH` | Shows or changes the project folder |
| `/reindex` | Reads the project's file list again |
| `/plan [on\|off]` | Plan mode |
| `/run-nothing [on\|off]` | [Starts no command and no test](#run-nothing) |
| `/approve` | Turns auto-approve on or off |
| `/verbose` | Turns full tool output on or off |
| `/changes`, `/diff [PATH]` | Changed files, and the differences |
| `/undo` | Reverts the last change to files |
| `/history` | Turns, context use and number of files |
| `/compact` | Summarises the older conversation |
| `/sessions`, `/resume [ID]` | Saved sessions of this project, and continue one |
| `/save [FILE]` | Saves the conversation as JSON (`conversation.json`) |
| `/export [FILE]` | Saves a readable transcript |
| `/memory`, `/remember TEXT`, `/forget TEXT` | Project notes |
| `/scope [GLOB]`, `/scope clear` | Limits the file tools to matching paths |
| `/verify [COMMAND\|auto\|off\|ask\|run\|tests ...\|end ...]` | The check after each task, and [which tests run](#which-tests-run) |
| `/goal [COMMAND\|auto\|off]` | Repeats a task until the command succeeds |
| `/review` | Lets a model review the changes |
| `/bg`, `/bg stop\|keep\|unkeep ID` | Background jobs |
| `/hooks [trust\|forget]` | Shows, trusts or untrusts the project's settings |
| `/doctor` | Checks server, tools, context window, git and MCP servers |

On the page: `/undo`, `/files`, `/model`, `/compact`, `/export`, `/log`, `/stop`, `/end` and `/help`. The buttons above the session do
the rest. **controls** changes the model, auto-approve, scope, check and folder of a running session.

### Built-in tools

The agent ships 50 built-in tools. "Confirms" means it asks before running the tool. "Restricted" means the tool is available to
someone who uses your server with a key that has the `coder` scope but not `coder:full`.

| Tool | What it does | Confirms | Restricted |
|---|---|---|---|
| `read_file` | Read a file, or part of a large one | no | yes |
| `list_dir` | List a folder | no | yes |
| `tree` | Folder tree with file sizes | no | yes |
| `search_files` | Find files by name pattern | no | yes |
| `grep` | Search file contents with a regular expression | no | yes |
| `outline_file` | List the classes and functions of a file, with their lines | no | yes |
| `find_references` | Find every place that calls or uses a function, method or class | no | yes |
| `read_output` | Read back a tool result that was too long to show | no | yes |
| `git_status` | Git status | no | yes |
| `git_diff` | Unstaged or staged changes | no | yes |
| `git_log` | Recent commits | no | yes |
| `set_todos` | Write the task list of the session | no | yes |
| `read_todos` | Read the task list | no | yes |
| `write_file` | Create or replace a file | yes | yes |
| `edit_file` | Replace a piece of text in a file | yes | yes |
| `edit_files` | Make the same replacement in several files, all or none | yes | yes |
| `edit_notebook_cell` | Replace a cell in a Jupyter notebook | yes | yes |
| `patch_file` | Apply a patch to a file | yes | yes |
| `search_replace` | Search and replace in many files | yes | yes |
| `read_env` | Read `.env` and environment variables; values that look secret are hidden | no | no |
| `run_shell` | Run a command (30 seconds by default; the agent can ask for more) | yes | no |
| `run_shell_background` | Start a background job | yes | no |
| `check_shell_job` | State, addresses and output of a background job | no | no |
| `kill_shell_job` | Stop a background job or sub-agent | yes | no |
| `schedule_job` | Set up a [scheduled job](jobs.md#jobs-the-coder-sets-up). It waits until you turn it on, or starts as you [chose](jobs.md#how-much-the-coder-may-schedule-on-its-own) | no | no |
| `run_tests` | Run the project's tests | yes | no |
| `git_commit` | Commit files, or every change including new files | yes | no |
| `git_create_branch` | Create a branch | yes | no |
| `git_push` | Push the current branch | yes | no |
| `spawn_agent` | Hand a task to a sub-agent and wait | yes | no |
| `spawn_agent_background` | Start a sub-agent in the background | yes | no |
| `check_agent_job` | State and result of a background sub-agent | no | no |
| `dispatch_parallel` | Run two sub-agents at once, each in its own git worktree | yes | no |
| `fetch_url` | Read a web page as text | network | no |
| `web_search` | Search the web | network | no |
| `browser_navigate` | Open a page in the controlled browser | network | no |
| `browser_click` | Click an element | network | no |
| `browser_fill` | Fill in a form field | network | no |
| `browser_read` | Read the text of the page | no | no |
| `browser_screenshot` | Save a picture of the page in the project | yes | no |
| `browser_console` | Read the page's console messages | no | no |
| `browser_network` | List the page's requests | no | no |
| `browser_close` | Close the browser | no | no |
| `generate_image` | Make or change an image (needs the image plugin) | yes | no |
| `rag_list_collections` | List Knowledge collections | no | no |
| `rag_search` | Search a Knowledge collection | yes | no |
| `ask_user` | Ask you a question (terminal sessions only) | no | no |
| `enter_plan_mode` | Switch to plan mode | no | no |
| `exit_plan_mode` | Show you the plan | no | no |
| `search_tools` | Look up how a rarely used tool works | no | no |

- **network:** asks while network access is `ask` (the default), even with auto-approve. Runs without asking when it is `allow`, and
  is refused when it is `off`. `git_push` follows the same setting, but still asks under `allow` unless auto-approved.
  A web search asks first as long as you have not chosen the search services.
- **Browser tools** need the setting `browser_enabled` and a one-time setup, see [network access](network.md#the-browser-plugin).
- **A restricted session** sees only the project folder, cannot change `LOCALCODER.md`, `.localcoder` or `.git`, and gets no MCP
  servers, plugin tools, skills or hooks. See [security](security.md).
- **A session without shell rights** (a shared key's, or a scheduled job without them) leaves LocaLM's data folder
  out, also when it lies inside the project, and does not open in a project that lies in it.

## Limits

- `--scope` and the project folder bind the file tools. A command can reach any file your account can.
- If another LocaLM server on this computer has the model loaded for a different folder, the agent offers to use it. A run that
  cannot ask uses it. Your files stay in this folder.
- On Windows, a program in the project folder has to be called as `.\name`.
- Tests run with the project's own virtual environment (`.venv`, `venv` or `env`) if it has pytest. Other test tools are taken from
  `PATH`, never from inside the project, except `mvnw` and `gradlew`.
- `/cd` keeps the MCP servers of the first folder. Those of the new folder start in the next session.

## Running only the failed tests

After a run with failures the agent can run just these: `run_tests` with `tests="failed"`, or `tests` with the names of tests, one per
line, as a run prints them. It works with pytest, unittest, cargo, Go, Maven, Gradle, .NET, CTest, Meson, Jest, Vitest, Mocha, node,
Deno, Bun, Pest, PHPUnit, RSpec, minitest and test-unit, not with make or the `test` script of Composer.

A name that matches no test is reported and does not count as passed. A green run of some tests does not
replace the run of all of them: the agent still owes that before it is done.

## Compile check

Before it is done, the agent has a change compiled where the project has a compiler: `tsc`, `go vet`, `cargo check`,
`dotnet build`, Maven, Gradle and CMake, in every part of the project (`frontend/`, `backend/`). It is asked about like a
linter, downloads nothing and changes no file of the project.

One download is possible: `dotnet build` first downloads an SDK that the project names and that is not on this computer. With
[network access](network.md) `ask`, the question about the project's checks says which SDK and from where, and your yes covers it.
With `allow` it downloads it without that line. With `off`, or with `ask` when nobody can be asked, `dotnet build` is not started.

If the changed files, or files that use what they declare, do
not compile in Go, Rust, C#, F#, Java, Kotlin, C or C++, the run ends as not finished. Errors in other files, TypeScript errors and
what could not be checked are named at the end.

`localm coder doctor` shows for each language what runs its tests and checks, and what is missing.

If a reply of the model only repeats itself, it is ended and kept up to the end of its first round, of a very long one its
start and its end. Whole calls before that are run. The model is asked once more, without thinking if it was thinking and runs
in LocaLM. If the next reply only repeats itself too, the run ends as not finished and says why.
