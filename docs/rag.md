# Knowledge: chat with your documents

LocaLM can answer from your own files: manuals, notes, papers, code. Everything runs on your computer.

There are two ways:

- **One document, one chat.** Attach it with the paperclip in [Chat](gui.md). Its text belongs to that chat only.
- **A collection.** Index files or folders once, then use them in any chat. The rest of this page is about collections.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Ask your documents

Install the Knowledge plugin on the **Plugins** page, or in a terminal:

```bash
localm plugin install rag
```

Then, on the **Knowledge** page:

1. Under **Embedding model**, press **Set up / apply**. This downloads a small model once (about 24 MB) that finds text by
   meaning. Without it, only words that match are found.
2. Under **New collection**, enter a name and press **Create**.
3. Press **add docs** in its row and pick files or folders. You can also drop files on the row.
4. Open **Chat**, press **parameters**, and choose the collection under **Knowledge**.

Each question is now looked up in the collection first. The best excerpts go to the model, which cites them as `[1]`, `[2]`.
You see the excerpts, with file name and line, in the chat.

If nothing in the collection fits the question, the chat says so and the model answers without it.

### In a terminal

The `localm rag` commands work without the plugin:

```bash
localm rag add manuals ~/Documents/manuals
localm rag query manuals "how do I replace the toner"
```

`query` shows the matching excerpts. It does not ask a model. By default the terminal indexes and searches by words only. Add
`--embed` to use the embedding model as well, which needs a running LocaLM server.

| Command | What it does |
|---|---|
| `localm rag list` | Lists the collections |
| `localm rag docs NAME` | Lists the documents of one collection |
| `localm rag docs NAME --left-out` | Lists what was left out, with the reason |
| `localm rag rm-doc NAME PATH` | Removes one document. Copy `PATH` from `rag docs` |
| `localm rag rm NAME` | Deletes the collection, after asking |

Removing a document or a collection never touches your files. All options are in the [command reference](cli.md).

### In the coding agent

The [coding agent](coder.md) can search your collections during a task. By default it asks you before a search. It searches by
words only.

## Keep it current

LocaLM does not watch your folders. After files changed, do one of these:

- On the Knowledge page, add the same folder again.
- In a terminal, run `localm rag resync NAME`.
- Let a [scheduled job](jobs.md#keeping-an-indexed-folder-current) do it every night.

If you upload a file and the collection holds another text under its name, the page asks first: keep both, replace, or cancel.
LocaLM keeps only the text of an uploaded file, so replacing deletes the earlier one.

Only new and changed files are read again. If a collection was indexed with the embedding model, use
`localm rag resync NAME --embed`, or new documents are found by words only. The Knowledge page and scheduled jobs need
no option: they use the embedding model if one is installed.

- **Deleted files:** `resync` marks the document as missing. It stays searchable, and the mark goes away if the file comes back.
  Add `--prune-missing` to remove such entries.
- **On the page,** adding a folder again does not notice deleted files.
- **Documents you removed** stay out when their folder is read again. **info** lists them with a button to add them, and
  `localm rag docs NAME --left-out` does in a terminal. Adding the file itself takes it in again.
- **A folder that cannot be reached** is skipped and left as it was.
- **A new spelling:** a folder renamed from `docs` to `Docs` on Windows or a Mac stays the same folder, and its documents keep
  the name they were added under.

| You want to | Run |
|---|---|
| Use a different embedding model | Choose it on the Knowledge page (it has to be a single GGUF file), then press **compute the search anew** for each collection |
| Do that in a terminal | `localm setup-embeddings --model NAME`, then `localm rag reembed COLLECTION` |
| Read every file again | `localm rag repair COLLECTION --embed` |

`reembed` works from the stored text and does not need the original files. `repair` needs them. Without `--embed`, `repair` and
`rag add --force` drop the embeddings of a collection, and ask you first.

## What can be indexed

| Kind | Files | Note |
|---|---|---|
| Text and code | `.txt`, `.md`, `.csv`, `.json`, `.py` and most others | Any file that holds plain text |
| Documents | `.pdf`, `.docx`, `.html`, `.ipynb` | |
| Archives | `.zip`, `.tar`, `.gz`, `.bz2`, `.xz` | The text files inside are read |
| Images and scanned PDF pages | `.png`, `.jpg`, `.webp`, `.gif`, `.pdf` | A model describes them; see below |
| Audio | `.mp3`, `.wav`, `.ogg`, `.opus`, `.flac`, `.m4a`, `.aac` | Indexed by its transcript; see below |

**Images and scanned pages** need an installed model that can read images. They are read only when you add them on the Knowledge
page or over the HTTP API. The terminal commands and scheduled jobs skip images and say so.

**Audio** needs the Voice plugin. The Knowledge page uses its speech model or, if its packages are missing, an installed model
that hears audio. Terminal commands use the speech model only.

Without the plugin's packages, files over 25 MB are skipped. Scheduled jobs do not transcribe audio, and audio inside archives is
never transcribed.

## What is left out

- Video, programs, databases, model files and other files without text.
- Folders such as `.git`, `node_modules`, `.venv`, `__pycache__`, `dist` and `build` inside a folder you add. To index one,
  add it itself.
- The folders `.ssh`, `.aws`, `.gnupg`, `.kube`, `.docker` and `.azure`, always, wherever they are.
- Network addresses such as `\\server\share`. A share with a drive letter works, unless **Allow network drives as filesystem
  locations** is off.
- Files that look like keys or passwords, unless you choose them.

After an add, the page and the terminal say how many files were left out and why. **info** on a collection shows the list.
`localm rag add` exits with 1 if a file failed, or if a file you named was not added.

### Files that look like keys, passwords or certificates

Such a file is added only when you choose it. Adding its folder leaves it out and lists it by name.

- **On the page:** the line under the log has a button to add them all. **info** lets you add single files.
- **In a terminal:** name the file, or use `--key-files` to add all of them in the folders and archives you name.

A file is recognised by its name only. A password inside `notes.txt` is not noticed. These names count, also with `.gz`, `.bz2`
or `.xz` at the end:

- `.env`, `.env.*`, `*.env` and `*.env.*`, but not templates such as `.env.example` or `example.env`, or a document or script
  such as `prod.env.sh`
- SSH keys: `id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519`, also with an addition such as `id_rsa_work`, but not `*.pub`
- keys and certificates: `.pem`, `.key`, `.crt`, `.cer`, `.der`, `.p7b`, `.p7c`, `.p8`, `.p12`, `.pfx`, `.pk8`, `.pkcs12`,
  `.ppk`, `.pvk`, `.gpg`, `.asc` (unless it is an AsciiDoc text)
- key stores and others: `.jks`, `.jceks`, `.bks`, `.keystore`, `.truststore`, `.kdb`, `.kdbx`, `.ovpn`, `.token`, `.tfstate`,
  `.tfstate.backup`, `.tfvars`, `.tfvars.json`
- `.netrc`, `_netrc`, `.pgpass`, `.htpasswd`, `.git-credentials`, `.npmrc`, `.pypirc`, `.dockercfg`, `.s3cfg`, `.boto`,
  `.envrc`, `auth.json`, `client_secret*.json`, `service-account*.json`, `model_source_credentials.json`
- files called only `password`, `passwords`, `passwd`, `secret`, `secrets`, `credential`, `credentials` or `kubeconfig`, or a
  German, Spanish or French word for these
  - without an ending, or ending in `.txt`, `.csv`, `.json`, `.yaml`, `.yml`, `.toml`, `.ini`, `.cfg`, `.conf` or `.xml`
- in LocaLM's own data folder: the files with keys, settings and scheduled jobs

Only the owner can add such files from this computer, and only the owner finds them in a search. For any other API key, a search
leaves out the whole document, and the whole archive if one is inside it. The lists on the page and the result of a scheduled
job leave such a file out for that key as well.

Another key cannot remove or replace such a file either, and a wrong name and a hidden one get the same answer. If it deletes the
collection, your file stays, and the collection with it. A file it uploads whose name looks like credentials goes in with a code,
for example as `prod (a3f1).env`.

This does not cover:

- Files that another key uploads itself. They go in whole, and every key that can use the collection finds them. If the owner
  uploaded the same file before, or if it was uploaded with version 0.3.6, only the owner and the key that sends it find it.
- Copies of the text elsewhere, such as in a saved chat.

## What another key may do

| Right | Under **Keys & devices** | What the key can do |
|---|---|---|
| `rag` | Knowledge | Everything, for every collection: also change and delete what others added |
| `rag:add` | Knowledge: search and add | Search, upload documents, make collections. It changes, replaces and removes only what was added with it |
| `rag:search` | Knowledge: search only | Search |

If a key with `rag:add` uploads `plan.md` and somebody else's `plan.md` is there, its file goes in as `plan (2).md`. Documents added
before version 0.3.8 belong to nobody: only you and keys with `rag` can remove them. What such a key adds is always made
searchable by meaning when an embedding model is there, and a file you removed stays out, also when the key names it.

## Access to a collection

Every key with a right to Knowledge can use every collection, also a new one. You can change that for each collection: click
**info** in its row on the Knowledge page and choose under **Access to this collection**

- **All keys with access to Knowledge**
- **Only me**
- **Selected keys only**, tick them, and choose beside each one **read** or **read and write**

A key that may only read finds and reads what is in the collection. It cannot add, upload, replace, remove, compute, repair,
re-sync or delete anything there, also not what it added itself. **Read and write** never gives more than the key's own right: a key
with `rag:add` still changes only what was added with it, and one with `rag:search` only reads.

The choice is there when you have such a key. In a terminal it is `localm rag access NAME` with `--everyone`, `--only-me` or
`--key KEYNAME read` and `--key KEYNAME write`.

The collection stays hidden from all other keys: in the list, a search, a chat, the coder and a scheduled job. This holds at
once, and so does "read": what such a key is adding right now stops at its next step. Text that is already in a chat stays there.

If a key wants to make a collection with that name, it is told that the name is not available. So is a key that may only read one in
which nothing is shown to it, such as one with only your key files. A key you make later gets such a collection only when you tick it, and if the file that says who may use it is damaged, only you can.

Two kinds of keys reach every collection and can change it, whatever you choose here: those with `admin`, and those with
`coder:full`, which can read and change every file on this computer through commands.

LocaLM moves such a collection to `rag/closed.d` in its data folder. Version 0.3.7 and older do not look there: after going back to
one of them nobody sees the collection, and it is there again with the newer version. If you made one with the same name in the
meantime, that one is called `NAME (2)`. Version 0.3.8 does not know "read": there a key that may only read does not see the collection.

## Which folders can be indexed

The Knowledge page and the HTTP API can read your home folder, the folder LocaLM was started in, and the folders you allow.
If you pick another folder, the page offers to add it to the allowed ones.

To change this, open **Settings > Plugins > Knowledge (RAG)**:

- **Indexing folder rule** `whitelist` (default): only the folders above and those under **Allowed folders**.
- `blacklist`: every folder except those under **Denied folders**.

`localm rag add` in a terminal is not bound by these lists.

LocaLM's own data folder is not excluded for you. If it lies in a folder you index, saved chats and the logs in it are indexed too.
Only you can add and find what LocaLM keeps there for itself: chats, memory, logs, collections and the rest. A search with any
other API key leaves them out. Such a key can add and find:

- the pictures, music and videos it made itself,
- files in `uploads` if it may change settings,
- files from a folder in there that you gave it with `--rag-root`.

Other files of your own in the data folder are like any others, unless they lie in a folder with the name of one of LocaLM's, such
as `logs` or `models`.

### Per-key folder scoping

An API key can be limited to folders of its own:

```bash
localm key create dashboard --scope rag --rag-root /srv/docs/manuals --rag-root /srv/docs/public
```

On the page this is **Folders for Knowledge** under **Settings > Security > Keys & devices**, also for a key that exists.

These folders replace the rule above for that key: it can add files only from them, and its re-sync or repair reads only files in
them. They hide no collection. Who may use one is chosen under [Access to a collection](#access-to-a-collection).

Files the key uploads do not come from a folder, so they are not limited by this. The owner key is never limited.

## Better answers: a reranker

A reranker is a second small model. It reads the best matches again and puts the most useful ones first. In a chat, it also
leaves out what does not fit well enough. It runs on your computer and makes each search take a little longer.

On the Knowledge page, under **Reranking**, press **Download the reranker**. In a terminal:

```bash
localm pull ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF:qwen3-reranker-0.6b-q8_0.gguf
```

It is used as soon as it is installed. With several rerankers, choose one in the list. Until you do, none is used. The switch
**Rerank Knowledge results** turns reranking off.

| Setting | Default | What it does |
|---|---|---|
| **Reranker candidates** | 20 | How many matches it reads, 5 to 100. More takes longer. |
| **Reranker minimum score** | blank | The score an excerpt needs to reach a chat. Blank uses a value that fits the model. |

## How it works

1. A document is cut into pieces of about 1200 characters.
2. A question is compared with every piece by its words (BM25). Small words such as "the" or "ich" do not count in an
   English, German, French or Spanish text. If the collection has embeddings, also by meaning. The two
   scores count equally. If fewer than 80% of the pieces have embeddings, only the words count. The page shows
   **keywords and meaning** or **keywords only** for each collection.
3. If a reranker is installed, it scores the best pieces again.
4. Pieces that do not fit the question well enough are dropped. Up to four go to the model. A piece fits when its meaning is
   close to the question, or when it holds enough of the question's words. When a question is about one word ("What does it say
   about treacle?"), every piece with that word fits, but a number alone is not enough. A reranker with a minimum score decides this by its score instead.

Without an embedding model, a question has to use words of the document, in every language. The two small embedding models know
only English. A question in German, French or Spanish is looked up by its words first, and by meaning only when no piece fits,
which finds little. So use words of the document there, too.

The search on the Knowledge page and `localm rag query` skip step 4 and show the best matches however weak they are.
`localm rag query --relevant-only` applies it.

The embedding model runs separately from your chat model, which cannot do this job. Collections are stored in the `rag` folder
of your [data folder](data.md), in every session mode, privacy mode included.

## Limits

| What | Limit |
|---|---|
| Text per document | 8,000,000 characters |
| PDF | 5,000 pages or 30 seconds of reading; 200 scanned pages |
| Archive | 5,000 files, 500 MB unpacked, 80 MB per file |
| Upload from a browser | 30 MB per file, 50 files and 100 MB at once |

A document that reaches one of the first three limits is indexed up to that point. An upload over its limit is refused.

Search reads every piece, so a collection with very many documents answers more slowly.

## Problems

| What you see | What to do |
|---|---|
| Nothing is found | Use words from the document, or set up the embedding model and press **compute the search anew**. Check with `localm rag docs NAME` that the file is there. |
| The page shows **keywords only** or **compute the search anew** | Press **compute the search anew**, or run `localm rag reembed NAME`. |
| "Searched by keywords only" with a reason | The stored embeddings are damaged. Run `localm rag reembed NAME`. |
| **index damaged** | Press **repair**. Documents you uploaded cannot be repaired; upload them again. |
| "is being written by another localm process" | Something else is indexing this collection. Wait for it, then run the command again. Nothing was changed. |
| A scanned PDF or an image was not added | Install a [model that reads images](managing-models.md), then add the file again on the Knowledge page. |

A command waits 30 seconds for another process that is writing to the collection. `LOCALM_RAG_LOCK_WAIT` changes this number.

The routes of this page are in [the API guide](server-api.md).
