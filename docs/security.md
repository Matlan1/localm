# Security

What protects your LocaLM, who can do what with it, and what to do before you let others connect. To report a vulnerability, see
the [security policy](https://github.com/Matlan1/localm/blob/master/SECURITY.md).

- By default LocaLM listens only on this computer, and no key is needed.
- To listen on the network it needs an API key, and it uses HTTPS.
- A key can be limited to certain features. The owner key can do everything.
- The coding agent runs commands with the rights of your user account. So can everybody who holds the owner key.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Before you open LocaLM to other devices

1. Create an API key with `localm key generate`.
2. Give other people and devices [their own limited keys](#keys-for-other-people-and-devices). Keep the owner key for yourself.
3. If you do not need the page on other devices, run `localm serve` in place of `localm gui`. It starts without the page and the
   coding agent. If you later run `localm gui` in the same folder, it adds both to that server, for the network too. Use
   `localm gui --new -H 127.0.0.1` for a separate one on this computer only.
4. Allow the port in your firewall only for the devices that need it. LocaLM uses 8642, or the next free port up to 8741.
5. Behind a [reverse proxy](tls.md#put-a-reverse-proxy-in-front), set the key first. LocaLM cannot see that a proxy makes it
   public, so it does not ask for one.
6. Do not put it on the open internet. Use a private network such as [Tailscale](phone.md#away-from-home).

## Without a key

With no key set, every program on this computer can use LocaLM.

- Chat, the other model functions and the list of models are open. A request can name any installed model, and LocaLM then loads it.
- Changing settings, creating keys, installing plugins, downloading and removing models and using the coding agent need a token
  that the page gets when it opens. Web pages from elsewhere cannot get it, but any program on this computer can.
- The page opens only on this computer. Through a proxy or a tunnel such as `ssh -L` it only says that a key has to be set first. A
  forwarder that carries every port, such as a SOCKS proxy, opens everything.

When the page is opened without a key, LocaLM, unless it is open to the network, also listens on a second port on `127.0.0.1`,
20000 or 10000 above the main one, or a free one. The page gets its token there.

If other programs or users on this computer must not have this access, set a key.

## API keys

Once a key exists, every request to `/v1` and `/api` needs one, with [a few exceptions](#routes-that-work-without-a-key). Clients send
the key like this:

```text
Authorization: Bearer YOUR_KEY
```

### Create or change the owner key

```bash
localm key generate       # create a random key and show it once
localm key show           # show a shortened form
localm key show --reveal  # show the whole key
localm key clear          # remove all keys
```

On the page, the first key you make under **Settings > Security > Keys & devices** also makes the owner key and signs this browser in
with it. After that, **Owner key** (Advanced view) changes or removes it. That needs the owner key itself or a key with `admin`.

- `localm key set KEY` stores a key you chose. It needs at least 8 characters, and only letters, digits, `-` and `_`. A short or
  memorable key can be guessed, and the command stays in your shell history. Prefer `generate`.
- The `LOCALM_API_KEY` environment variable wins over the stored key. Its length is not checked, except when LocaLM is about to
  listen on the network.
- A new owner key does not sign out browsers that are signed in, and other keys keep working.
- Removing the owner key also deletes every other key and signs out every browser.
- In the launcher, emptying the key field and pressing **Launch** removes all keys, after a question.

### Keys for other people and devices

On the page, open **Settings > Security > Keys & devices**, tick what the key may do, and press **Create & show QR**. In a terminal:

```bash
localm key create laptop --scope chat --scope models:read
localm key create guest --scope chat --expires-in 86400     # valid for one day
localm key list
localm key rm KEY_ID        # the id stands in the list
```

The key is shown once. LocaLM refuses a permission it does not know, so a typing error does not create a useless key. A key that
manages keys can only hand out permissions it has itself.

### Refuse requests when no key is set

If the last key is removed, LocaLM on this computer is open again. To refuse every request in that case, turn on
**Settings > Security > Require an API key** (Advanced view) while a key is set, or run:

```bash
localm config require_auth true
```

`LOCALM_REQUIRE_AUTH=1` does the same. LocaLM also refuses requests when no key is set and its settings file is damaged.

### If a key leaked

- **The owner key:** under **Settings > Security > Owner key**, press **New key, sign out all other browsers** and copy the new key. `localm key recover` on the computer LocaLM runs on does the same.
  Other keys keep working. If the key is in `LOCALM_API_KEY`, change it there too.
- **Another key:** revoke it under **Settings > Security > Keys & devices**, or with `localm key rm`.

### When a key is revoked, expires or loses a right

Its coding sessions, open answers and running jobs end. After a revoke or an expiry its browsers are signed out too, and its
scheduled jobs are skipped. A key that lost a right can start new work with the rights it still has. **Block chat** alone ends only
a chat job of that key that is running.

These run to their end: an update of llama.cpp or ComfyUI, the setup for a new graphics card, the removal of a model, and the
download of the embedding or speech model.

### Browser login

Signing in on the page exchanges the key for a cookie. The cookie holds a random number, never the key. Scripts cannot read it, other
sites cannot use it, and over HTTPS it is sent only encrypted.

- You stay signed in until you have not used it for 30 days, and for 400 days at most.
- Another port keeps you signed in. Moving the data folder signs you out.
- Each browser has one login per LocaLM. A new login ends the earlier one.

## What a key may do

Scopes are the permissions of a key. Those marked "owner" are privileged: they are never given by accident. On the page only the
owner can grant them, and in the terminal `localm key create` needs `--allow-privileged`.

| Scope | What its holder can do |
|---|---|
| `chat` | Chat and text completion, and the saved chats and personas of this key. It sees the name of the model in use, not your other models. |
| `models:read` | See the installed models |
| `models:write` | Load, unload, download, rename and remove models |
| `image`, `video`, `music` | Generate media |
| `voice`, `tts` | Speech to text, text to speech |
| `web` | Search the web and read pages through this computer |
| `rag` | Search and add documents, remove them, and delete whole collections. This covers every collection you do not [close to it](rag.md#access-to-a-collection). A key can be limited to [folders of its own](rag.md#per-key-folder-scoping) to add files from. Files whose names say that they hold keys or passwords stay yours: such a key is not shown them and cannot remove or replace them. |
| `rag:add` | Search Knowledge, upload documents and make collections. Changes, replaces and removes only what this key added; a file whose name is taken goes in under another name. It adds folders of this computer only when it has [its own](rag.md#per-key-folder-scoping). |
| `rag:search` | Search Knowledge, nothing else |
| `memory` | Read and change its own memory, separate from yours |
| `jobs` | Schedule tasks. Each kind of task needs its own scope too (`chat`, `coder`, `memory`, `rag`). |
| `browser` | Open and control a browser on this computer |
| `mcp` | The MCP server interface |
| `coder` | The coding agent for reading and editing files of the project LocaLM was started in, without commands |
| `coder:full` (owner) | The whole coding agent, commands included |
| `config:read`, `plugins:read` | See settings and plugins |
| `config:write` (owner) | Change settings, except those only the owner may change. Also restart or stop LocaLM, install the newest update and send bug reports. |
| `plugins:admin` (owner) | Install, switch on and remove plugins |
| `keys:admin` (owner) | Create and revoke keys |
| `admin` (owner) | Everything, like the owner key |

You can let an existing key chat, or stop it: press **Allow chat** or **Block chat** beside it under **Settings > Security > Keys &
devices**, or run `localm key chat ID on` or `off`. **Change** beside it, or `localm key change ID`, changes its name, rights and
expiry. The phone or browser that uses it stays signed in. Only the owner and `admin` keys can do this.

A third-party plugin adds a scope with its own name. Embeddings and reranking work with any valid key.

There is no sandbox. `coder:full`, `plugins:admin` and `admin` let the holder run programs as you, so give them only to people you
trust with your computer. Limiting a coding session to certain files (`--scope`) does not limit the commands it runs.

A plain `coder` key has these limits:

- It cannot run commands, tests, Git hooks or sub-agents, and it cannot use the web or the browser.
- It does not start MCP servers, plugin tools or skills of the project, and it cannot change `.localcoder` or `LOCALCODER.md`.
- It can use this LocaLM, Claude or OpenAI as its model, never another address.
- It cannot ask for a less private mode than yours. In [privacy mode](privacy.md) it stays on this LocaLM.

### Which files a key can reach

Only a key with `--fs-access host` can do the following. The owner key and every key with `admin` always can.

- browse folders on this computer,
- add a model from a path here, look for ComfyUI models, or download one into ComfyUI,
- point a model at a file that moved,
- move generated media out of the data folder.

The coding agent does not need it: `coder` reads and edits the files of the project LocaLM was started in, and `coder:full` reaches
every file your account can.

Without it, `models:write` can only download from Hugging Face, CivitAI or a web address, within the
[network rules](network.md).

Some features read or write files by their own rules:

- **Knowledge** (`rag`) adds files from your home folder, the folder LocaLM was started in, and folders you allowed. What LocaLM
  keeps for itself in its data folder, such as chats and logs, only you can add and find. If you set **Indexing folder rule** to **All but denied folders**, every folder is allowed
  except those you denied. `--rag-root` replaces all this with the folders you name for that key. See [Knowledge](rag.md).
- **Folders such as `~/.ssh`** are always refused for Knowledge. Files that look like keys or passwords can be added and found only
  by the owner, except those a key uploaded itself. If the owner uploaded the same file under the same name before, only the owner
  and that key find it.
- **Media** reads a source picture only from the uploads folder and the galleries, and refuses files that are not pictures. These
  folders are shared: a media key can use a picture that another key made.
- **The MCP image tool** writes only new picture files, into its own folder or the image gallery.

### Your Claude and OpenAI keys

Only you can use the Claude and OpenAI keys you saved. To let another key spend them, also one with `admin`, tick **May use my Claude
and OpenAI keys** for that key, or use `--allow-owner-provider-keys` with `localm key create` or `localm key change`.

- People with their own LocaLM key can save their own Claude or OpenAI key on the Coder page. It is used only for their work, before
  yours, and is deleted when their LocaLM key ends. If that fails, LocaLM says so.
- Saved keys are stored unencrypted in the data folder. Anyone with `coder:full` or `admin` can read them there.

## Listening on the network

LocaLM listens on the network when you start it with `-H 0.0.0.0` or set **Settings > Server & network > Bind address**. The
connection is then [encrypted](tls.md).

### When LocaLM refuses to listen on the network

It needs an owner key of at least 8 characters. A named key alone is not enough.

| You set the address | Without such a key |
|---|---|
| With `-H` | LocaLM does not start and says how to create a key. |
| In the settings | LocaLM starts on this computer only and says why, on the console and on the **Companion app** card. |

The same happens when HTTPS cannot be set up or the address does not exist on this computer.

`--insecure` starts it without a key. Anyone who can reach the port can then use your models. Use it only in a network that nobody
else is in. Settings and the coding agent stay closed, on this computer too, until you set a key. There is no setting for
`--insecure`.

While LocaLM listens on the network, the page and the API refuse to remove the last key. In a terminal, `localm key clear` and
`localm key rm` remove it after asking. Every request is then refused until you set a key, unless LocaLM runs with `--insecure`.

### Host header check (DNS rebinding)

If LocaLM answers `Host not allowed`, you reached it by a name it does not know. Add that name and restart LocaLM:

```bash
localm config allowed_hosts nas.example.com
```

You can also set it under **Settings > Server & network > Allowed host names** (Advanced view), or in `LOCALM_ALLOWED_HOSTS`.
Separate several names with commas. `*.example.com` covers one level, and `*` turns the check off.

LocaLM accepts these names without a setting:

- always: `localhost`, names ending in `.localhost`, and loopback addresses such as `127.0.0.1`,
- on the network also: any IP address, this computer's name, its `.local` and Tailscale names, and the names in its certificate.

`host.docker.internal` is never accepted on its own. The check stops DNS rebinding, where a web page points its own name at your
computer to get past the browser's protection.

## Other web pages in your browser

A page from another site, or from another program on this computer, cannot change anything in LocaLM. The model functions are the
exception: pages served from this computer (`localhost`, `127.0.0.1`) may use them, so that local web apps work. They still need the
key if you set one. While no key is set, they get answers without your memory.

To let a web app at another address use LocaLM, or a local one do more, name its address:

```bash
localm config cors_origins https://app.example.com
```

Restart LocaLM afterwards. Your list replaces the permission for pages served from this computer, so name local web apps that you
still use too, separated by commas.

A web app still needs a key to change anything. Do not use `*`: every website you visit could then read
answers from your LocaLM, also when LocaLM listens only on this computer.

In the page itself, text from a model is cleaned before it is shown. The browser is also told not to run scripts from it and not to
send forms.

The preview, which shows a page the model wrote, does run that page's scripts. They run in a closed frame without access to LocaLM or
the network. **Let the preview open other pages** (`canvas_allow_navigation`, off by default) lets the frame load any web page;
the address of such a page can carry data out.

## Models

- A program that connects to LocaLM can only name models you added. It cannot point LocaLM at a folder. Two settings of the owner do
  take a path: the draft model and the coder's local reviewer. In a terminal you can name a path yourself.
- Some models bring their own Python code. By default LocaLM does not run it. It uses the support built into Transformers, or refuses
  the model and says why. If you trust a model, turn on **Settings > Model > Allow model-bundled custom code**. A few kinds of model
  never use their own code.
- A download is refused if a file name could point outside the models folder, hide a file or stand for another file. For a whole
  repository every name is checked first, and without a readable list nothing is downloaded.

[Supported models](models.md) describes how LocaLM looks for known risks in model files.

## Plugins

Third-party plugins run unsandboxed in-process, so install only code you trust. A plugin can do everything your user account can do.

- LocaLM refuses a plugin folder that contains links.
- When LocaLM listens on the network, installing a plugin from the page needs `plugins:admin` and access to the files of this
  computer. A path on a network share is refused.

## Projects you open with the coder

A project from somebody else can contain things that run programs or steer the agent. LocaLM asks before it uses them:

- **The `.localcoder` folder:** until you trust the project, LocaLM ignores its hooks, MCP servers, automatic approval, check command,
  model, instructions, memory and skills, and a mode that saves more than yours. A change in them asks again.
  - Other settings there, such as the turn limit, apply without trust. Read `.localcoder/config.toml` yourself before you start the
    coder in a project you do not know, and again after you update it.
  - Scheduled jobs and tasks from other programs (MCP) never take automatic approval from the project.
- **`LOCALCODER.md`** is given to the model without asking, and LocaLM says so. If the project has something to trust and you have
  not trusted it, the model is told to read the file as information.
- **Tests and linters of the project** run after a task only if you agreed, once per folder. Your yes also covers checks that are
  added later, for example by `git pull`. A run that nobody watches starts them only with `--yes`, or as a scheduled job that
  may run commands. If you said no, they do not run even then, until you change it with `/verify ask`.
- **Git settings of the project** can start programs, for example a filter such as `git-crypt`. A clone does not bring them, but a
  downloaded archive with its `.git` folder does.
  - LocaLM's own look at a repository starts none of them. The question before a commit, a push or parallel sub-agents names them. For a
    push this includes the hooks of a target folder on this computer or on a network drive.
  - A run that nobody watches commits or pushes in such a repository only with `--yes`, or as a scheduled job that may run commands.
- **Links to another computer.** A project can hold links to a network share, for example a `package.json` that really lies there.
  - Until you say yes, LocaLM does not follow them: not when it reads the project by itself, not when it looks whether a command
    only reads, not for `/undo` and not where it shows what a session changed.
  - The model's file tools and a file you name with `@` stay inside the project folder, so they read nothing behind such a link
    whatever you answered. After a no they do not look there, and a search or a listing says which links it left out.
  - `read_env` without a path is the one exception: after a yes it reads a linked `.env`.
  - One question names them and the share: in a terminal session before the project is read, on the page on a card when the first
    task starts. On the page only the owner is asked. It covers links in the project folder and in the folders directly in it. A
    deeper link is not named, and LocaLM follows it only when you said yes to the share it leads to.
  - Your answer holds for this session, and as long as it is open also for others on the same folder, or, if you say so, until the
    links change. `--trust-hooks` says yes. Files left out are named once per session.
  - A job and `--ci` ask nothing: they use a yes you kept. A job that the server runs also uses a "this session" answer while
    the session that gave it is open.
  - Once they are read, a `mode` the project pins that keeps less holds for the session from then on.
  - Not covered: programs that LocaLM starts in the project, a command the coder runs among them, such as a test runner, a
    linter or git. They follow links whatever you answered.
- **C and C++ files:** on Windows the coder checks their syntax with the project's compiler.
  - When an include leads to a share you did not say yes to, the same question names the file and the share before the check runs.
  - Where nobody can be asked, also in a sub-agent, the compiler is not started and the note names the share.
  - For an include that a macro names, LocaLM looks into the files the macros name. It reads the text and does not run the
    preprocessor, so a name that only the preprocessor builds, for example from pieces, is not recognised.
  - On the page, **hooks** lists the answers you kept for such shares and can forget them.
- **Network paths that the settings or build files of a project name**, for example a build folder on another computer, are not opened
  by LocaLM's own look at the project. If the git settings of a project lead there, LocaLM does not run git in it and says which setting it is. The share the
  project itself is on works as usual.

[The coding agent](coder.md) has the details.

## Other LocaLM servers on this computer

LocaLM can use a model that another LocaLM on this computer has loaded. It first checks that the program there is that LocaLM and runs
under your user account. Nothing is sent to another computer, and redirects are not followed. The other server's key is kept in memory
only.

## Internet access

[Internet access](network.md) explains what LocaLM may fetch and how to switch it off. Three points matter for security:

- `net_mode off` stops requests a model starts. Your own downloads still work if you turned on `net_allow_model_downloads`, and
  [some connections are not covered](network.md#what-the-policy-does-not-govern).
- Behind a proxy only the proxy sees where a name leads. LocaLM checks the certificate of a site instead, and
  [a few things stay possible](network.md#what-is-checked-behind-a-proxy).
- Text from the web can try to give the model orders. Read approval questions with care after the model has read a page.

## Updates

LocaLM never updates itself. You start each [update](updating.md).

- An update must be signed with LocaLM's release key. Without a valid signature nothing is unpacked or run.
- The download uses HTTPS only.
- A normal update never installs an older version.
- Your models, settings and chats are not part of an update. If the new version does not start, the previous one is put back.

The release key can be replaced by an update. The new key must be signed by two of three recovery keys that are kept offline. A
damaged key file in the data folder stops updates and is not ignored.

Two limits:

- If a release key is replaced because it leaked, an installation accepts the old key until it has installed the update that
  replaces it. If you then go back to an older version, the old key counts again for any other data folder you use with this
  installation, until you update again.
- A backup that an update by LocaLM 0.3.2 to 0.3.4b4 left on your disk is restored without a signature check, because nothing is
  downloaded.

### Installing an older or unverified version

`localm update --to VERSION` installs exactly the version you name. If its signature does not verify, LocaLM says why and installs it
only after you confirm, and only the file you confirmed.

Before it installs an older version, LocaLM saves a copy of your data in `updates/` in the data folder. It holds settings, the model
list, named keys, logins, jobs, memory, plugins, coding sessions and Knowledge collections, but not models or chats.

Only you can add files of such a copy to [Knowledge](rag.md). The copy is limited to your user account. On a drive without permissions (FAT, exFAT) it is as readable as the data folder, and
LocaLM warns you.

### What is checked when LocaLM downloads programs

| Download | Check |
|---|---|
| LocaLM itself | Signature |
| Python packages, by setup or an update | Exact version and SHA-256 from the `uv.lock` file of the release. If that file is missing, setup installs the newest versions and says so. |
| Python packages of a plugin | The same, if `uv.lock` and uv are there. Otherwise HTTPS only, and LocaLM says so. |
| PyTorch, and the packages of the managed ComfyUI | HTTPS only |
| llama.cpp, the release LocaLM is made for | SHA-256 built into LocaLM |
| llama.cpp, another release (`--tag`) | SHA-256 from GitHub's release list. If there is none, LocaLM warns. You can give one with `--sha256`. |
| llama.cpp from your own address (`--url`) | Only what you give with `--sha256`. Without it, LocaLM warns. |
| stable-diffusion.cpp, KoboldCpp, the installer of uv | SHA-256 built into LocaLM |
| Embedding models from LocaLM's own list | SHA-256 built into LocaLM |
| Microsoft Visual C++ runtime (Windows) | SHA-256 built into LocaLM, and Microsoft's signature |
| The browser for the browser plugin | None by LocaLM. Playwright downloads it. |

## Verifying a release

You can check that a file was built from the LocaLM repository. With the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify localm-VERSION.zip --repo Matlan1/localm --signer-workflow Matlan1/localm/.github/workflows/release-attest.yml
```

This works for the zip, the `.tar.gz`, the `.whl` and the list of components (SBOM, `localm-VERSION-sbom.cdx.json`). It fails if the file was
changed or built elsewhere. To check on a computer without a connection, download `localm-VERSION.intoto.jsonl` too, and on a connected computer run
`gh attestation trusted-root > trusted_root.jsonl` (in Windows PowerShell 5:
`gh attestation trusted-root | Out-File -Encoding ascii trusted_root.jsonl`). On the other computer add
`--bundle localm-VERSION.intoto.jsonl --custom-trusted-root trusted_root.jsonl`.

For the package on PyPI:

```bash
pip install pypi-attestations
pypi-attestations verify pypi --repository https://github.com/Matlan1/localm pypi:localm-VERSION-py3-none-any.whl
```

To check the zip against the update signature, download `localm-VERSION.zip.sig` too and run this in a LocaLM folder:

```bash
python scripts/verify_release.py localm-VERSION.zip
```

Use the Python that LocaLM was installed with. A `git clone` is not signed this way; it relies on GitHub and HTTPS.

## Log of logins and key changes

In log and full mode LocaLM records keys created, changed and revoked, refused logins, saved settings, plugin changes and updates in
`logs/management.jsonl` in the data folder. It holds names, never keys or values.

For a refused login it says whether it came
from this computer, not which device it was. A login through a proxy counts as this computer when the proxy runs here and sends no
`X-Forwarded-For` header, and as another one when it sends that header.

In privacy mode, the default, nothing is recorded.

## What LocaLM does not protect against

- Other programs that run under your user account. They can read your data folder.
- People who hold the owner key, `admin`, `coder:full` or `plugins:admin`.
- The open internet. LocaLM does not limit login attempts or the number of requests.

## Routes that work without a key

With a key set, these still answer without it:

| Route | Why |
|---|---|
| `GET /health` | Status and model name, for monitoring |
| `GET /whoami` | Tells which LocaLM this is |
| `GET /localm-ca.crt` | The certificate that devices need to trust |
| `GET /`, `HEAD /` | The page. With `localm serve`: a redirect, or a short page if the server is open to the network. The page's files are public too; the page then asks for the key. |
| `GET /api/session`, `POST /api/session`, `POST /api/session/logout` | Sign in and out |
| `POST /v1/surfaces/gui`, `GET /v1/instances/status`, `POST /v1/instances/status`, `POST /v1/instances/vouch`, `POST /v1/instances/cooperate-unload` | Used between LocaLM servers on this computer. They check the caller in their own way. |

While LocaLM listens only on this computer, the API description (`/openapi.json`, `/docs`) is open too.

### Routes that other web pages may call

Pages served from this computer may call these, with the key if you set one. A page from another address needs an entry in
`cors_origins` first. Only these exact paths are open:

- OpenAI: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`,
  `/v1/audio/speech`, `/v1/images/generations`
- Anthropic: `/v1/messages`, `/v1/messages/count_tokens`
- Ollama: `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/show`
- Between LocaLM servers, refused if the request comes from a web page: `/v1/instances/status`, `/v1/instances/vouch`,
  `/v1/instances/cooperate-unload`. `/v1/surfaces/gui` needs the server's own token or the owner key.

### What other web pages may read while no key is set

Pages of other local programs get no settings, keys, files, chats or [memory](memory.md#privacy). They can read:

- the list of models: `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/models/{id}/hold`, `GET /v1/models/{id}/peer-offer`
- the Ollama lists: `GET /api/tags`, `GET /api/ps`, `GET /api/version`
- the state of the server: `GET /health`, `GET /api/session`

Pages from websites can read none of this unless you add them to `cors_origins`.
