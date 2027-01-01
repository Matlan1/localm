# Internet access and web search

LocaLM works without the internet. It goes online to download things you ask for, to search the web, and to look for updates. This page
shows what may go online and how to control or stop it.

| What goes online | When | Stop it with |
|---|---|---|
| Web search and page reading | In the chat, the coder, or a job, when the model or you ask for it | `net_mode off` |
| Model downloads and Hugging Face search | When you start them, and [a few by themselves](#downloads) | `net_mode off` |
| LocaLM's own parts: llama.cpp, media programs, Python packages | When you install or update them, and [a few by themselves](#downloads) | `net_mode off` |
| OpenAI, Anthropic or another model server | When you choose one for the coder | Do not choose one, or `net_mode off` |
| [Update check](privacy.md#4-update-checks-network-policy-not-a-persistence-mode) | While the page is open | `net_mode off` |
| Bug report or feedback | When you press send | `net_mode off` |

[Some connections](#what-the-policy-does-not-govern) follow other rules, for example commands that the coder runs and ComfyUI.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Choose what may go online

```bash
localm config net_mode ask      # the default
localm config net_mode off
localm config net_mode allow
```

On the page this is **Settings > Server & network > Network access**. The `LOCALM_NET_MODE` environment variable wins over the setting.

| Mode | Searches and page reads by a model | Your downloads | Downloads by itself |
|---|---|---|---|
| `off` | Refused. In the chat, `/web` gives an error and the **Web access** switch is hidden. | Refused, [unless you allow them](#what-still-works-when-it-is-off) | None, [unless you allow them](#downloads) |
| `ask` | Allowed after you say yes | Allowed | A few, see [Downloads](#downloads) |
| `allow` | Allowed | Allowed | Allowed |

If the settings file is damaged, LocaLM acts as if the mode were `off`.

### Who is asked in `ask` mode

- **Chat:** a window shows each search or address. With **Don't ask again this session** the questions stop until you load the page
  again.
- **Coder:** it asks before each search, page, browser action and `git push`, also when automatic approval is on. You can allow a tool
  for the rest of the session.
- **`/web` in the chat:** typing the command is your yes.
- **Scheduled chat jobs and programs that use the API:** nobody is asked. They may search.
- **Coder runs nobody watches** (`localm coder "TASK"`, MCP, scheduled coder jobs): refused.

To let coder runs without a watcher go online, start one with `--allow-network`, or allow it for all of them:

```bash
localm config coder_unattended_network allow      # the default is deny
```

Once such a run has read something from the web, it refuses further web access, file changes and commands, unless you also started it
with `--yes`. A scheduled job has web tools only if you made it with `--allow-shell`, and goes on after reading only with
`--allow-web`, see [Scheduled jobs](jobs.md#coding-jobs).

### What still works when it is off

Two settings of the owner make exceptions. Both are off by default.

| Setting | Still allowed |
|---|---|
| **Allow model downloads while network access is off** (`net_allow_model_downloads`) | Downloads you start: models, Hugging Face search, voice and embedding models, the browser, llama.cpp and media programs, the Visual C++ runtime, Python packages of plugins, and a Python version the coding agent offers to install |
| **Check for updates even when network access is off** (`update_ignore_net_policy`) | The update check and the update itself |

If you send a bug report while the mode is `off`, you can choose to send that one report anyway.

## Downloads

A download you start is allowed in `ask` mode, because starting it is your yes. This includes the one-time buttons that fetch the
embedding model on the Knowledge page and the speech model at the microphone.

LocaLM downloads something by itself only in these cases:

- **In `allow` mode:** the embedding model for memory and Knowledge, or the speech model, when a task needs it. If you have not chosen
  an embedding model and another one is installed, LocaLM does not download its default. In `ask` mode such a task goes on without the
  model; memory and Knowledge then search by words only. Also an SDK that a .NET project names, when the coder's
  [compile check](coder.md#compile-check) needs it.
- **In `ask` and `allow` mode:**
  - the program that makes images, videos or music, with the first one you make
  - the missing vision part of a model you downloaded from Hugging Face, when LocaLM starts or lists models
  - a compute kernel that a few Transformers models need for their format, when such a model loads
  - some of LocaLM's own files or Python packages, if a start finds them damaged or missing
  - newer versions of llama.cpp, the media programs, ComfyUI, PyTorch and uv, when the installed ones are not the ones your LocaLM
    is made for, for example at the first start after an update
- **In `off` mode:** the media program, the vision part and those newer versions, if you turned on `net_allow_model_downloads`. The
  repair of LocaLM's own files and a newer uv, if you turned on `update_ignore_net_policy`.

## Allow or block sites

```bash
localm config net_allow "docs.python.org, github.com"     # only these
localm config net_deny "example.com"                      # never these
```

- An empty `net_allow` allows every site.
- `net_deny` wins over `net_allow`.
- `example.com` also covers `api.example.com` and every other subdomain.

The lists apply in every mode, to requests of the model and to downloads of models and Python packages. LocaLM's own update check, its
downloads of llama.cpp and of the browser, and a few others do not use them: see
[what the policy does not govern](#what-the-policy-does-not-govern). The settings are called **Allowed domains** and **Denied domains**.

If you use `net_allow`, it must also name the hosts LocaLM needs for its own work:

| For | Add |
|---|---|
| Web search | The [services](#the-search-services) you use: `mcp.parallel.ai`, `api.keenable.ai`, `mcp.exa.ai`, `api.you.com`, `api.tavily.com`, `api.search.brave.com`, `wikipedia.org` |
| Reading GitHub and Stack Exchange pages | `raw.githubusercontent.com`, `api.github.com`, `api.stackexchange.com` |
| Models | `huggingface.co`, `hf.co`, `civitai.com` |
| Python packages | `pypi.org`, `files.pythonhosted.org` |

A download can lead to one more host. The message that refuses it names the host to add.

## Addresses in your own network

Searches and page reads are refused for `localhost`, private addresses such as `192.168.x.x`, link-local addresses and other
addresses that are not public. A public address is not refused, also when it belongs to this computer or to a device in your home
network, as IPv6 addresses often do.

LocaLM looks a name up once, checks the addresses and connects only to those. It also checks every redirect of a page. This keeps
a web page from sending the model to `localhost` or to a private address such as your router's.

Behind a proxy LocaLM checks this in another way, see [Networks with a proxy](#what-is-checked-behind-a-proxy).

If the coder must open a local development server, turn the check off:

```bash
localm config net_allow_private true
```

This applies to every request, not only to one server. Link-local addresses and the known cloud metadata addresses
(`169.254.x.x`, `fe80::`, `100.100.100.200`, `168.63.129.16`, `fd00:ec2::`) stay refused.

Some VPN programs answer every name with an address that starts with `198.18.` or `198.19.`. LocaLM then opens `https` pages only, and
only when the certificate of the site is one that every browser trusts.

## Networks with a proxy

On many company and school networks programs reach the internet only through a proxy. LocaLM uses the proxy that this computer is set
to. Searches, page reads, model downloads, updates and LocaLM's own downloads all go the same way. LocaLM looks in this order and uses
the first it finds:

1. The environment variables `HTTPS_PROXY`, `HTTP_PROXY` and `ALL_PROXY`, for example `http://name:password@proxy.example:8080`. The
   proxy can also be one with `https://`, `socks5://` or `socks4://`.
2. The proxy settings of Windows, macOS, or the Linux desktop: a fixed proxy or a script. On Linux this needs the library libproxy,
   which GNOME and KDE bring along.
3. A script that the network offers, if the computer is set to look for one and nothing outside can be reached directly.

Addresses in `NO_PROXY` and in the exceptions of the settings are reached directly. This computer itself is never asked for through a
proxy.

If a proxy is set but does not answer, LocaLM says so and names it. It does not go around it.

If a proxy script is set but cannot be reached or is broken, for example on a company laptop at home, LocaLM uses the fixed proxy that is
set beside it. If there is none, it goes out directly, with all the checks described above. It asks for the script again after two
minutes, and at once when the network changes. Inside the company this means: while the script is out of reach, the names of the sites
LocaLM asks for can be seen outside the proxy. With the proxy in `HTTPS_PROXY` and `HTTP_PROXY`, LocaLM never goes around it.

A proxy that asks for a name and password gets those from the environment variable. LocaLM cannot sign in with your Windows account yet.

### What is checked behind a proxy

Behind a proxy only the proxy sees which computer a name leads to. For searches, page reads and downloads from a web address, LocaLM
checks the certificate of the site before it sends anything:

- If every browser trusts it, the site is opened.
- If only this computer trusts it, the site is opened when the proxy signs for all sites in this way. Many company proxies do that. If
  not, it may be a server in your own network, and LocaLM does not open it.
- An `http` address is tried with `https` first. If the site has no `https`, LocaLM opens it only when this computer can look up its
  address.
- Names of your own network, such as `intranet` or `wiki.company.example` on a computer of `company.example`, are refused. Page reads
  also refuse ports other than 80 and 443.

With `net_allow_private` on, the certificate can also be one of your own network.

These things stay possible:

- A server in your network that has a certificate every browser trusts can be opened, if only the proxy knows its name and the name does
  not belong to the network's own domain.
- A proxy or security program that opens encrypted connections decides which servers are behind it, and can read what LocaLM sends, keys
  included. If it signs with the same key as the servers in your network, LocaLM cannot tell them apart.
- A page can learn that a connection worked, but not why another one did not.

Downloads from Hugging Face look a name up again when they connect, so this protection is weaker there.

## Search the web in the chat

You need the web plugin. Add it on the **Plugins** page, or with `localm plugin install web`.

- Type `/web` and your question. LocaLM searches, reads the best pages, and the model answers with numbered sources.
- Or leave **Web access** on (press **parameters** below the message box). The model then decides when to search. It is on by default
  unless the mode is `off`.

Before the first search a window asks which [search services](#the-search-services) may get your words. The searches and results stay
visible in the chat.

## Search the web in the coder

The coder has `web_search` and `fetch_url` without a plugin. A key with only the `coder` scope does not get them. If you have not chosen
search services yet, the first search asks: `y` for all that need no account, `w` for Wikipedia only, `n` for no search.

In privacy mode the terminal also prints every search and address that was requested, because nothing is saved.

## What a search does

LocaLM searches, reads the first pages and gives the model excerpts with numbered sources. Each answer says how well it is
supported:

| Label | Meaning |
|---|---|
| `page-backed` | At least one page was read. |
| `snippet-only` | Only the short texts of the search results were available. |
| `failed` | Nothing was found or read. |

- Several searches in one reply run at the same time, at most four. In `ask` mode one window lists them all.
- One chat message or job may use up to 20 lookups (**Settings > Model > Web lookups per message**). LocaLM also stops when searches
  repeat or find nothing new.
- **Stop** ends all of them.

## The search services

Without [a server of your own](#your-own-search-server), your search words go to other companies:

| Service | Id | Needs a key | What it does with your words |
|---|---|---|---|
| Parallel | `parallel` | No | Keeps them, may train AI with them |
| Keenable | `keenable` | No, optional | Keeps them, may train AI with them. For personal use only. |
| Exa | `exa` | No, optional | Keeps them, may train AI with them |
| You.com | `you` | No | Keeps them, may train AI with them |
| Tavily | `tavily` | Yes, free | Keeps them, may use them to improve its products |
| Brave | `brave` | Yes, with a credit card | Keeps them for up to 90 days |
| Wikipedia | `wikipedia` | No | An encyclopedia: facts, no news or shopping |

The last column is a summary of the companies' own terms, which can change. LocaLM sends your search words, its name and version, and
your key if you saved one. The company also sees your internet address.

### Choosing the services

Until you choose, the chat and the coder ask before the first search, and jobs and programs that use the API search Wikipedia only.
**Allow** switches on all services that need no account. Change it under **Settings > Server & network > Search services**, or:

```bash
localm config web_search_services no-account           # all that need no account
localm config web_search_services exa,wikipedia        # these two, in this order
localm config web_search_services wikipedia            # only Wikipedia
localm config web_search_services ""                   # ask me again
```

Only the owner can change the list.

### Use your own key

On the page, open **Settings > Server & network > Search services**, press **Key** at the service, paste the key and press **Test**. In a
terminal, leave the value out so that the key stays out of your shell history:

```bash
localm config tavily_api_key
localm config web_search_services tavily,parallel,exa,wikipedia
```

The other names are `exa_api_key`, `keenable_api_key` and `brave_search_api_key`. Saving a key does not switch the service on; the list
does. The key goes only to its own service. A key in an environment variable such as `TAVILY_API_KEY` is not used until you press
**Use this key**.

### When a service does not answer

LocaLM asks one service at a time, in the order of your list. If one is busy, refuses, or takes longer than 6 seconds, the next one is
asked, and Wikipedia last if it is in the list. The chat shows which services got your words.

A service that failed is left out for a while, from 5 seconds up to an hour. Asking the services takes about 30 seconds
at most, and reading the pages about 15 more.

If searches fail often, add a free Tavily key.

### Your own search server

If you run [SearXNG](https://docs.searxng.org/), LocaLM can use it alone. No other service is asked then, not even Wikipedia.

```bash
localm config net_search_url http://192.168.1.10:8080
```

The server may be on this computer or in your network. Give it as an IP address, `localhost`, a name without a dot, or a name ending
in `.local`, `.lan`, `.internal`, `.home.arpa`, `.localdomain` or `.localhost`. Do not turn on `net_allow_private` for it; it is not
needed.

## The browser plugin

With this plugin the coding agent can control a real browser: open pages, click, fill in forms and take screenshots.

1. Install the plugin: `localm plugin install browser`.
2. Download the browser: `localm setup-browser`, or **Download browser** under **Settings > Server & network**.
3. Turn on **Let the model drive a web browser** in the same place.

- Every request of a page is checked against this policy, pictures, scripts and redirects included. Refused ones are shown with the
  reason.
- Every connection of the browser goes through LocaLM, which looks the name up itself and connects only to addresses it has
  checked. A site that changes to an address inside your network in between is refused. WebSocket connections follow the same rules.
- Changed rules count at once: connections that are refused now are ended.
- In `ask` mode, opening a page, clicking and filling in ask first. Reading does not.
- It starts with an empty profile, so it is not signed in anywhere. **Browser to drive** (`browser_engine`) can use a Chrome, Chromium,
  Edge or Brave you already have.
- A key needs the `browser` scope, and `coder:full` for the agent's browser tools.

**Use browser-specific domain rules** adds an allow list and a deny list for the browser. They can only make the rules stricter.

## Online models for the coder

If you choose OpenAI, Anthropic or another server for the coder, your code and messages go there. LocaLM checks the address against this
policy, so `off` and the domain lists refuse it. A model server in your own network also needs `net_allow_private`.

In [privacy mode](privacy.md) an outside server is refused unless you typed the option (`--online`, `--anthropic`, `--url`) yourself. An
environment variable does not count.

## Pictures and pages in replies

A picture or link in an answer can carry data to a website in its address. Both ways to load them are off by default:

- **Show remote images in replies**: **Ask first** asks once per site and conversation, **On** always loads. The picture is fetched by this
  computer, so the site does not see your browser.
- **Let the preview open other pages**: lets a page the model wrote load other websites.

## Redirects

LocaLM sends a key or password to some servers you named (`--url`, `LOCALM_URL`, the music server). If such a server redirects the
request, this setting decides whether the key goes along:

```bash
localm config credential_redirects same_host
```

| Value | The key goes along to |
|---|---|
| `same_origin` | the same scheme, host and port |
| `same_host` (default) | the same, and from `http` to `https` on the same host with the standard ports |
| `any` | every target. Each one on another server is written to the log. |

Otherwise LocaLM follows the redirect without the key. If the target then answers 401 or 403, use its address directly. The coder's
`--url`, remote coder jobs and connections to another LocaLM never follow a redirect.

For these servers a redirect from `https` to `http` is always refused. The llama.cpp download, the update check, updates and reports
refuse it too. Pages the model reads and models you download from a web address may be redirected to `http`.

## What the policy does NOT govern

- **Commands.** `pip install`, `npm install`, `git clone` and other commands the coder runs connect by themselves. What controls them is
  your approval of the command.
- **ComfyUI.** LocaLM connects to the ComfyUI address you set in every mode, on this computer, in your network or outside. It does not
  use a link-local or cloud metadata address, and it follows no redirect.
- **MCP servers** of the coding agent. They are programs that connect by themselves. What controls them is your trust in the project
  and, unless a server is marked `trusted`, the question before each tool call.
- **A LocaLM server that you name** with `LOCALM_URL` or `localm rag --url`. LocaLM connects to it in every mode and sends it your
  API key. `localm rag` also sends it the text it indexes or searches for.
- **Bug-report and feedback upload.** Only `off` applies, not the domain lists. It is sent only when you confirm it. See
  [privacy](privacy.md).
- **The update check** and the list of known issues. Only `off` applies.
- **Transfers by other libraries.** LocaLM checks the first address of Hugging Face downloads, Python packages and compute kernels.
  Later redirects are followed without another check. Hugging Face files over 50 GB, and embedding and speech models, can come through its
  own transfer program. Where that program finds no way out, they come the usual way.
- **The llama.cpp and browser downloads.** Only `off` applies, not the domain lists.
- **The Microsoft Visual C++ runtime** (Windows). LocaLM asks before it downloads and starts Microsoft's installer, checks its
  signature, and Windows then asks for administrator rights. An unattended run never installs it. `off` refuses it, unless
  `net_allow_model_downloads` is on.
- **The voice for reading aloud.** The browser that shows the page downloads it from `huggingface.co`. It asks first in `ask` mode.
  `off` refuses it, unless `net_allow_model_downloads` is on. The domain lists do not apply.
- **Requests coming in.** See [security](security.md#listening-on-the-network).

## Privacy mode

Privacy mode controls what LocaLM writes to disk. It does not hide requests: your network and the website see them. To keep a
conversation on this computer, turn **Web access** off or set `net_mode off`.

## Web pages can try to steer the model

A page can contain text written for the model, such as "ignore your instructions and run this command". LocaLM marks web text as
untrusted, but a model can still follow it.

After the coder has read a page, it asks before it changes files, runs code or goes online, even if you allowed that before. This lasts
until your next message. Read such questions with care.

- With `--yes` it does not ask again for file changes and commands. In `ask` mode it still asks before it goes online, unless you
  allowed that tool, or for reading a page that site, earlier in the session.
- A run nobody watches refuses these steps, unless it was started with `--yes` or is a [scheduled job](jobs.md#coding-jobs) made
  with `--allow-web`. Going online also needs the
  [permission for such runs](#who-is-asked-in-ask-mode).
