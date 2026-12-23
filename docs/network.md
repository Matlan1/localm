# Internet access for the coder and chat

> The network policy (`localm/netpolicy.py`) is CORE and governs every
> model-initiated web request, plugin or not, along with model pulls and
> HuggingFace search. It is not a gate on every socket localm opens (see
> [the list of ungoverned paths](#what-the-policy-does-not-govern)). The
> chat "Web access" surface is provided
> by the `web` plugin and appears only when it is active. The coder's
> `fetch_url` and `web_search` tools are built into the coder itself and are
> always present, independent of the `web` plugin. The off/ask/allow modes
> and SSRF protection below apply to both.

localm is offline-first: nothing *requires* the internet. But some tasks
genuinely need it - looking up current documentation, checking a version,
querying the weather, reading an error's bug tracker. This page describes how
model-initiated network access works and how to control it.

## The one rule

**Every network request a model can trigger goes through one policy choke
point** (`localm/netpolicy.py`). The coder's `fetch_url` and `web_search`
tools, and the chat's web access, all use it. There is no second path.

Things a *user* triggers directly (`localm pull`, the `/web` chat command,
the Knowledge page's one-time embedding-model download, the mic button's
one-time Whisper download) are consent by definition - but `net_mode off`
still blocks them, with one exception: the admin-only
`net_allow_model_downloads` setting (off by default) lets the downloads you
trigger yourself (model pulls, HuggingFace search, the embedding-model and
Whisper downloads, the native runtime downloads) proceed under `off`. It never lifts `off` for anything a
model triggers. A one-time download like the last two
is a single-call authorization, never written to config; it lets that one
fetch through `ask`'s per-request friction, exactly like clicking "download
now" is itself the consent, and it changes nothing about how the next
request is handled.

A download nobody asked for is different. When a background task (memory
consolidation after a chat, memory recall, a scheduled job, Knowledge search)
needs the embedding model or the Whisper model and it is missing, it is
downloaded automatically only under `allow`; the default embedding model, when
you have not chosen one, not even then while another embedding model localm could use
is registered. Under `ask` the task does not
download it: it carries on without it (memory and Knowledge fall back to
keyword search) and says once in the debug log which model is missing and how
to get it, and the memory dialog and Knowledge page offer the one-time
download. Under `off` nothing is downloaded, and `net_allow_model_downloads`
does not change that for a background task. One exception today: the vision
projector of a model you pulled from Hugging Face. If it is missing, localm
fetches it from that model's repository when it starts (and on `localm
list`) under `ask` as well, and under `off` only with
`net_allow_model_downloads` on.

Online coder providers (`--online`, `--anthropic`) are a separate case and
are not covered by this policy at all: every request to OpenAI/Anthropic
goes out over HTTPS through a direct provider client, outside
`netpolicy`, with no `net_mode` check anywhere in that path. The only gate
is the explicit CLI flag itself, plus a warning if you try it in privacy
mode. The same privacy-mode warning names the host when `--url` (or
`LOCALCODER_URL`) points the coder at a model server that is not on this
machine.

## Modes

```bash
localm config net_mode off     # nothing gets through
localm config net_mode ask     # default - the coder asks before each request
localm config net_mode allow   # no confirmation
```

| mode | coder `fetch_url` / `web_search` | chat web access |
|---|---|---|
| `off` | tool returns a policy error | `/web` and the toggle return a clear error |
| `ask` (default) | approval prompt per request (terminal y/N or GUI approval card showing the URL/query) | `/web` runs immediately (typing the command is the consent); the "Web access" toggle is on by default so the model knows the tools exist, and every model-initiated request shows a per-request approval card |
| `allow` | runs without asking | works |

The `LOCALM_NET_MODE` env var overrides the config (like `LOCALM_MODE` for
privacy). In the coder, `ask` asks before each network tool call (`fetch_url`,
`web_search`, the browser tools, `git_push`) even with auto-approve on. A run
nobody can answer (`localm coder "TASK"`, the MCP `run_coder_task` tool, a
scheduled job) denies them, unless the `coder_unattended_network` setting is
`allow` or the run was started with `localm coder --allow-network`; then they
run without asking. `off` refuses them either way.

```bash
localm config coder_unattended_network allow   # unattended coder runs may use the network
localm config coder_unattended_network deny    # default - unattended runs deny network tools
```

`ask`'s approval prompt is enforced by the front end (the GUI modal, the
coder's terminal y/N), not the server. A direct API or MCP caller
authenticated with the `web` scope hits the underlying endpoints directly
and is treated as already consented - it is not prompted. Domain rules and
the SSRF guard below still apply in every mode, `off` included.

## Domain rules

```bash
localm config net_allow "docs.python.org, github.com, wttr.in"   # only these
localm config net_deny  "doubleclick.net"                        # never these
```

- `net_allow` empty (default) = any domain. Non-empty = only listed domains.
- `net_deny` always wins over `net_allow`.
- `example.com` matches `example.com` and every subdomain (`api.example.com`).
- An internationalised name is compared in its IDNA (`xn--`) form, so an entry
  written either way matches both spellings of the host.

## SSRF guard

By default, requests to **loopback, private, and link-local addresses are
refused** - that includes `127.0.0.1` (the localm API itself), `192.168.x.x`
(your router's admin page), and `169.254.169.254` (cloud metadata). Redirects
are followed manually and **every hop is re-validated**, so a public page
cannot bounce the agent into your LAN. Response bodies are size-capped.

If the coder legitimately needs to talk to a local dev server
(`http://localhost:3000`), opt in:

```bash
localm config net_allow_private true
```

Link-local and cloud-metadata addresses (`169.254.0.0/16`, `fe80::/10`,
`100.100.100.200`, `fd00:ec2::/32`, in any embedded IPv6 form) stay refused
with it on; a name that
also resolves to another address (a LAN machine with an `fe80::` address) is
reached on that other address.

The hostname is resolved and validated once, then the connection is pinned to
the validated addresses of that lookup, so the connect cannot re-resolve to a
different address. When the first address cannot be connected to (for example
an IPv6 address on a network without working IPv6), the next validated address
from the same lookup is tried, up to four, all within twice the connect
timeout. This closes the check-and-connect
DNS-rebinding race: a rebind or an unresolvable host is refused, not
reconnected through a fresh lookup. The domain deny/allow lists remain an
additional control.

## Web search

`web_search` searches and then reads the top three result pages, returning an
evidence bundle: each source labelled `S1`, `S2`, ... with its title, URL and
a grounding label, followed by evidence excerpts selected from the pages that
could be read (at most 12,000 characters in total, 4,000 per source). The
bundle's own grounding is `page-backed` when at least one page was read,
`snippet-only` when only the search snippets are available, and `failed` when
there is no evidence at all; the chat, the coder and scheduled jobs all show
that label rather than presenting snippets as read pages. `fetch_url` reads a
single page on request. The same retrieval is exposed to API clients as
`POST /api/web/retrieve` (`{"query": "...", "first_source": 1}`, the sources
numbered from `first_source` on); `/api/web/search` and `/api/web/fetch`
remain for explicit low-level use.

In the chat and in scheduled chat jobs, `web_search` takes a list of questions
(`{"queries": ["...", "..."]}`, or one `query`) and `fetch_url` a list of
URLs (`urls`, or one `url`), and a model that writes several tool calls in one
reply gets all of them run. The lookups of one reply run at the same time, at
most four at once per reply and sixteen on the whole server (the rest wait their turn), and each result keeps its own
sources, numbered uniquely over the whole conversation or job run. A lookup
that fails does not stop the others: it is run once more on its own (a policy
refusal is not), and when that fails too its result names the lookup and both
reasons. A lookup whose question or URL refers to another lookup's result (a
placeholder such as `{url from S1}` or `<first result>`) is not run with it;
the model is told to ask for it after reading that result, and it runs when
asked again. A `$name` or a bracketed ordinary word is not a placeholder. A
question or URL longer than 4000 characters fails without running. The chat
and a job stop looking things up when a reply only repeats earlier lookups,
when two rounds in a row find nothing new (one more round when the second put
a lookup off), or at the `chat_web_max_lookups` ceiling; with that setting at 0 a
job still stops after 100 rounds. A job whose results no longer fit the model's
context stops searching, shortens the oldest results and answers. Only the first
100 lookups of one reply run; the rest are named as not run. With `net_mode`
`ask`, the chat asks once, listing every lookup of the reply. Stop in the
chat (also for `/web`), a cancelled coder run or a job being stopped ends them
all: nothing more is sent and nothing that arrives afterwards is used. A request
already waiting for a server that sends nothing ends by its own time limit (10
seconds for a search, 15 for a page, up to twice that while connecting). The
chat runs them through `POST /api/web/lookups`
(`{"calls": [{"name": "web_search", "args": {"queries": [...]}}],
"first_source": 1, "seen": [], "put_off": [], "limit": null}`), which streams server-sent
events: `lookups` (each lookup's index, tool and question or URL), `start`,
`result` (a lookup's outcome) and `end` (the next free source number). It is answered
403 with network access off.
Requests to your own search server (below) share one rate limit, whoever sends
them: they are spaced at least a second apart, and a rate-limit answer holds
the next request back for three seconds. The search services have their own
spacing and rests (below).

Once the results are in, localm waits at most 15 seconds for all of the
page reads together, and a page that keeps trickling in is cut off; a
page that could not be read keeps its search snippet as evidence and is
labelled with the reason (for example `stackoverflow.com refused access, HTTP
403`). A few sites are read from their own content endpoints instead of the
page, by `web_search` and `fetch_url` alike:

- `github.com/<owner>/<repo>` (and `/tree/<ref>/...`): the README, from
  `raw.githubusercontent.com`, then the GitHub REST API (`api.github.com`).
- `github.com/<owner>/<repo>/blob/...`: the raw file from
  `raw.githubusercontent.com`.
- A Stack Overflow or other Stack Exchange question: the question and its top
  three answers from the Stack Exchange API (`api.stackexchange.com`).

The original URL must pass the domain rules first, and each endpoint is
checked like any other request, so with a `net_allow` list the endpoint is
used only when its host is allowed too; otherwise the page itself is read.

### The search services

Without an address of your own (`net_search_url`, below), a search goes to
search services of other companies. They need no account:

| id | service | on after "Allow" | your own key |
|---|---|---|---|
| `parallel` | Parallel | 1st | no |
| `keenable` | Keenable (personal use only) | 2nd | `keenable_api_key` |
| `exa` | Exa, page addresses only | 3rd | `exa_api_key` |
| `you` | You.com | 4th | no |
| `tavily` | Tavily | only with a key | `tavily_api_key`, needed |
| `brave` | Brave, page addresses only | only with a key | `brave_search_api_key`, needed |
| `wikipedia` | Wikipedia, an encyclopedia | last | no |

Each company receives your search words and may use them as its own terms say
(as read on 2026-12-23): Parallel, Keenable, Exa and You.com keep them and may
use them to train AI; Tavily keeps them and may use them to improve its
products; Brave keeps them for up to 90 days. Keenable is for personal use
only.

A request carries the search words, the program's name and version and, for a
service with a saved key, that key. localm adds no name, account or other
detail about you; the company sees the address your connection comes from.

### Choosing the services

`web_search_services` lists the services to ask, in order. Only the owner can
read or change it.

```bash
localm config web_search_services no-account        # Parallel, Keenable, Exa, You.com, then Wikipedia
localm config web_search_services exa,wikipedia     # these two, in this order
localm config web_search_services wikipedia         # only Wikipedia
localm config web_search_services ""                # no choice made
```

Until a choice is made, scheduled jobs and the HTTP API search only Wikipedia,
and say so. The chat window and an attended coder ask before the first search
instead, also when `net_mode` is `allow` or the coder approves calls by itself;
"Allow" there saves all services that need no account, "Only Wikipedia" saves
that, and "Deny" saves nothing. "Choose services" in the same window opens the
list: tick the services you want, move them up or down, or take "Only this one".
The list also stands under Settings > Server & network > Search services, except
while an address of your own is set; there it is saved with the section's Save
button.

A key of your own goes into the list too, under "Key" of its service: "Get a key"
opens the page where the company gives you one, "Test" tries it with one search
for a fixed word and saves it when the service accepts it. When the services are
busy, the search in the chat offers "Add a free key", three steps for a free
Tavily key.

A key is saved in an owner-only file, not in `config.json`, and is sent only to
its own service. In the terminal, give the command without a value to type the
key unseen:

```bash
localm config tavily_api_key
localm config web_search_services tavily,parallel,keenable,exa,you,wikipedia
```

Saving a key does not switch its service on; the list does. A key that is only
in an environment variable (`TAVILY_API_KEY`, `EXA_API_KEY`,
`KEENABLE_API_KEY`, `BRAVE_API_KEY`) is not used. The list names it and saves it
when you click "Use this key".

### When a service does not answer

One service is asked at a time, in the order of the list, and each at most once
per search. A service that is busy, refuses, cannot be reached, sends an answer
localm cannot read or does not answer within 6 seconds is followed by the next
one. A service that found nothing is followed by one more. Asking and waiting
for services ends after 24 seconds, so that time is left for Wikipedia within
the 30 seconds of a search. A service that was busy, refused, stayed silent or
sent an unreadable answer rests 5 seconds, twice as long after each further
failure, up to an hour, or for the time it names; a service whose key was
refused or is used up rests an hour or until the key is changed. When every
service left is resting or was asked too recently, the search waits for the
first one that is free. Two searches at Exa start
at least 2 seconds apart, at You.com 3 seconds. The rests are kept per running
localm process. A search that no service answered is not run a second time.

Wikipedia is searched in the interface language, then in English, German,
Spanish and French until one has results, one request at a time.

Exa and Brave are used to find pages only. localm drops the titles and texts
they send, reads up to five of the pages itself and leaves out every page it did
not read, address included. When none can be read, the next service is asked.
`POST /api/web/search` reads no pages: it skips Brave, and results from Exa have
an address but no title or text.

Where localm cannot read a page, text that the search service sent for it
stands in, unless the domain lists refuse that page's address. The
`net_mode`, `net_allow`, `net_deny` and private-address checks apply to every
service; with a `net_allow` list, add the services' hosts you want
(`mcp.parallel.ai`, `api.keenable.ai`, `mcp.exa.ai`, `api.you.com`,
`api.tavily.com`, `api.search.brave.com`, `wikipedia.org`).

A search says which service answered and which others received the words before
it (the `notice`, see [server-api.md](server-api.md#web-search-routes-web-plugin)).

### Your own search server

A configured SearXNG instance is the only service a search asks, whatever
`web_search_services` holds, and Wikipedia is not asked either: localm
removes a stray `/search` path or query from the configured URL and reads the
instance's HTML results page when its JSON format is turned off. When the
instance returns no results while some of its own search engines failed, the
search is reported as failed instead of empty. For a self-hosted search
backend, point localm at a SearXNG instance:

```bash
localm config net_search_url http://192.168.1.10:8080
```

An instance on your LAN or on this machine needs no other setting when
`net_search_url` names it by its IP address, `localhost`, a name without a dot,
or a name ending in `.local`, `.lan`, `.internal`, `.home.arpa`,
`.localdomain` or `.localhost`: the search then reaches the loopback or private address of
exactly that origin (the same scheme, host and port), and nothing else. A public
host name gets no exemption, so a public instance that resolved to a private
address is still refused. A page the model fetches, even one on that instance,
still gets the private-address check, and link-local and cloud-metadata
addresses (`169.254.x.x`, in any IPv6 form) are refused for the search backend
too. Do not
turn on `net_allow_private` for this: it removes the private-address check from
every model-driven request, including ones to `127.0.0.1` (the localm API
itself).

## Chat: two ways to use the web

1. **`/web <query>`** - explicit, one-shot grounding. Searches, reads the top
   result pages, shows the evidence as a dimmed "Web" message in the
   conversation (with its grounding label), and the model answers from it,
   citing the source IDs. The command itself is the consent for that search
   and its page reads, so it works with the toggle off (while no search services
   are chosen, it asks which ones may get the words); `net_mode=off`, the
   domain lists and the private-address guard still apply. When no page could
   be read, the message is labelled snippet-only and a notice says so.
2. **The "Web access" toggle** (parameters drawer) - lets the *model* decide.
   The model can emit a `web_search` or `fetch_url` request mid-conversation;
   the GUI executes it through the policy, injects the evidence, and the model
   continues until it answers or the lookups end. Every request and result is
   visible in the conversation - nothing happens silently. With no saved
   choice the toggle follows the policy: on under `allow` and `ask` (under
   `ask` each request is approved first), off under `off`. When the toggle is
   off the model is told plainly that it has no internet access. A reply that
   only announces a lookup ("I will now search ...") without making the call
   gets one repair prompt asking for the call or a final answer; it is never
   repeated.

## The coder

`web_search` and `fetch_url` appear in the coder's toolset automatically.
In `ask` mode each request shows an approval (the GUI approval card displays
the exact URL or query). While no search services are chosen, the first
`web_search` asks who may get the search words, in every mode except `off`; at
the terminal the answers are `y` (search the web), `w` (only Wikipedia) and `n`
(answer without searching). In privacy mode, every requested URL/query, every
GitHub or Stack Exchange content endpoint contacted for it, and the address
a page was actually read from when it differs, are also echoed to
stderr (`[localm privacy] fetch_url: …`) so the session leaves a
visible trace *on your terminal* of what went out, without writing anything
to disk.

## The browser plugin

With the `browser` plugin installed and enabled, the coding agent gets tools
to drive a real, automated browser (`browser_navigate`, `browser_click`,
`browser_fill`, plus read-only `browser_read`/`browser_screenshot`/
`browser_console`/`browser_network`/`browser_close`). It reaches only what
this same policy already allows: every request the driven page makes -
including images and scripts the page pulls in on its own, and every hop of
a redirect - is checked, and anything refused is reported with the reason
instead of silently dropped. WebSocket connections are refused rather than
relayed. `browser_navigate`, `browser_click`, and `browser_fill` confirm in
`ask` mode like `fetch_url`/`web_search` above; the read-only tools do not.
Off by default - install the `browser` extra, download the browser it
drives (the Download browser button under Settings > Server & network, or
`localm setup-browser`), and switch it on in Settings. The `system` engine
runs a Chrome, Chromium, Edge or Brave already installed on the machine
instead of the download; either engine starts with a fresh, empty profile,
so none of your logged-in sessions are used. An API key needs the separate
`browser` scope (see [security.md](security.md)), independent of the
coding agent's shell access, so you can grant one without the other.

## What the policy does NOT govern

- **Requests coming in.** This policy covers what localm fetches. What reaches
  localm is limited by the bind address, the API key and the Host check: the
  server answers only to its own names and addresses (plus the `allowed_hosts`
  setting) and refuses every other `Host` with `400`, which stops DNS-rebinding
  pages. See [security.md](security.md#host-header-check-dns-rebinding).
- **Child processes.** `run_shell` commands like `pip install`, `npm install`,
  or `git clone` talk to the network themselves. The gate for those is the
  shell-command approval (and `always_confirm` for `run_shell`), not the
  network policy.
- **Model downloads** (`localm pull`) and **online coder providers**
  (OpenAI/Anthropic opt-ins) - explicit user actions. Note that model
  downloads DO go through this same policy's domain lists and SSRF guard
  (`check_url`); `off` is bypassed only via the separate
  `net_allow_model_downloads` setting. A Hugging Face pull checks the hub
  endpoint before any request, and the size check before a single-file
  download checks and pins every redirect hop; the metadata requests and the
  transfer itself are made by the `huggingface_hub` library, which follows the
  hub's redirect to its download host on its own, without the per-hop check or
  the DNS-rebinding pin. The
  coder's off-machine backends (the providers, a non-local `--url`, and the
  network reviewer) are checked the same way when built; privacy mode also
  refuses an off-machine URL from `LOCALCODER_URL`. The reviewer falls back to
  the local model when refused.
- **Packages a model's own code needs** (`localm install-packages`, or
  **install packages** on the Models page). A deliberate action you agree to
  after seeing the list. Before resolving and before installing, localm calls
  `check_url` for `pypi.org`, `files.pythonhosted.org` and, when the installed
  PyTorch has a build label, `download.pytorch.org`, so `off` and the domain
  lists refuse it; the transfer itself is made by uv, which follows redirects
  on its own, without the per-hop check or the DNS-rebinding pin.
- **The Microsoft Visual C++ Redistributable** (Windows only). When the
  llama.cpp or image/video runtime needs the Visual C++ runtime and Windows
  does not have it (or has an older version), `localm setup-llama`,
  `localm setup-sdcpp` and setup ask first, then download Microsoft's
  installer from `download.visualstudio.microsoft.com` (one fixed, pinned URL;
  its size, sha256 and Microsoft signature are checked before it runs) and run
  it, which shows one Windows administrator prompt. A run nobody can answer
  (`--yes`, an update, the GUI's runtime switch, a generation that installs its
  runtime) never offers it. Under `off` the download is refused, with the
  remedy, unless `net_allow_model_downloads` is on.
- **Bug-report and feedback upload.** A deliberate, one-off action you trigger yourself
  (see [privacy.md](privacy.md)); it does not call `check_url` and is not
  subject to the domain lists. With `net_mode` set to `off` it is refused before
  any connection opens, as are the issue list (`localm issues`) and the update
  download (the update check and download follow "Check for updates even when
  network access is off" instead). Where a report send is refused, you can send
  that one report anyway: the GUI's "Send anyway" button (owner only), the
  "Send this one report anyway?" question at a terminal prompt, or
  `--send-anyway`. That connects to the bug-report server only for that
  report and leaves `net_mode` off. The standalone `report-issue` reporter (for when
  localm cannot start) reads `LOCALM_NET_MODE` or `net_mode` from the data
  directory's `config.json`: `off` sends nothing unless you send that report
  anyway as above, and when `config.json` is
  missing or cannot be read it asks before sending (and sends nothing when no
  one can answer, unless `--send-anyway` was given).
- **Requests to your ComfyUI instance.** ComfyUI has its own, narrower
  guards instead: a configured `comfy_api_url` (or a media plugin's own
  `comfy.api_url`, the model scan included) that targets a link-local or
  cloud-metadata address is refused (169.254.0.0/16, fe80::/10,
  100.100.100.200, fd00:ec2::/32, and a link-local or metadata IPv4 address in IPv4-mapped,
  IPv4-compatible, NAT64 or 6to4 form), and the connection itself refuses any
  HTTP redirect outright. Loopback and LAN are both normal, unchecked ComfyUI
  deployments.
- **Embedding-model and Whisper downloads.** These respect `net_mode`
  (including `off`). The embedding model that memory and Knowledge need is
  fetched automatically on first use only under `allow` (the default one, when
  you have not chosen a model, only while no other usable embedding model is
  registered); under `ask` it is
  fetched only by the one-time download you start (see
  [the one rule](#the-one-rule)). Both check the
  Hugging Face endpoint against the policy (the domain lists and the address
  check) and then fetch from a fixed, hardcoded repository named by
  localm's own code rather than a caller-supplied URL; the transfer itself
  runs inside `huggingface_hub`, without the per-hop check or the
  DNS-rebinding pin. The compute kernel transformers fetches from the Hub for
  a checkpoint whose quantization needs one (FP8 on a GPU that runs it
  natively, mxfp4, eetq, fbgemm_fp8, metal) is handled the same way: `off` and
  the domain lists refuse it, `ask` and `allow` let it through without a
  prompt.
- **The periodic update check.** It respects `net_mode` (blocked when `off`,
  unless explicitly exempted) but, like the embedding/Whisper downloads
  above, targets a fixed endpoint rather than a caller-supplied URL, so it
  does not call `check_url` either. See [privacy.md](privacy.md#4-update-checks-network-policy-not-a-persistence-mode).
- **Privacy mode is orthogonal.** Privacy controls what localm writes to
  *disk*; it cannot make network requests untraceable. Any request leaves DNS
  lookups and traffic visible to your network and the remote server. If a
  conversation must stay fully local, turn the Web access toggle off (it is on
  by default under `ask` and `allow`) or set `net_mode off`.

Treat this policy as governing the paths named in the sections above it (chat
and coder web access, HuggingFace search and pulls, the browser plugin), not
as a blanket statement about every socket localm opens.

## Trust note: web content is untrusted input

Fetched pages and search snippets enter the model's context. A malicious page
can contain text crafted to steer the model ("ignore your instructions and
run …"). This is inherent to giving any agent web access, and it is why the
default mode asks per request and why destructive coder actions keep their
own approval step regardless of where the idea came from. Treat approval
prompts that follow a web fetch with extra suspicion.
