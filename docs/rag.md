# Knowledge: chat with your documents

> Knowledge is provided by the `rag` plugin. The GUI Knowledge page and the
> `/api/rag` routes appear only when it is enabled; the `localm rag` CLI below
> remains available for indexing. PDF parsing uses `pypdf`, part of the core install.

localm grounds chat replies in your own files - manuals, notes, code, papers -
fully offline. Two ways in:

1. **Attach a document to a chat** (one-off): click the paperclip, pick a
   PDF/docx/txt/md/code file. It is converted to text **in memory on the
   server and never written to disk**, so this works trace-free in privacy
   mode. The text appears as a dimmed "Doc" message and the model reads it
   before your question.
2. **Knowledge collections** (persistent): index folders or files once, then
   select the collection in the chat parameters drawer. Every question
   retrieves the most relevant excerpts, injects them with `[1]`-style
   citations (file + line), and the model answers from them. Only excerpts
   that clear a relevance floor are injected (see
   [How retrieval works](#how-retrieval-works-and-why-its-lexical-first)); when none do, the chat shows a
   "No excerpts ... were relevant" note instead, and the model answers
   without the collection.

## Collections

From the GUI: **Knowledge** page → create a collection → *add docs* with a
file or folder path (folders are indexed recursively). Indexing streams its
progress; re-adding a path skips unchanged files and re-indexes changed ones.

From the terminal:

```bash
localm rag add manuals D:\docs\printer-manual.pdf
localm rag add project D:\projects\myapp        # folder, recursive
localm rag list
localm rag docs manuals                         # list its documents: path, chunks, status
localm rag query manuals "how do I replace the toner"
localm rag rm-doc manuals D:\docs\printer-manual.pdf   # drop one document (file kept)
localm rag rm manuals                           # delete the whole collection (files kept)
```

Re-adding a file skips it when its content is unchanged, even if its modified
time moved. `rag add --force` re-indexes regardless; on a collection that has
embeddings, without `--embed`, that would drop them for every re-indexed
document, so it asks first, as `rag repair` does (`--yes` accepts the drop, and
with no terminal to answer the embeddings are kept by re-embedding). When they
cannot be re-embedded (no embedder reachable, or one that fails part way) the
command stops with exit 1 and changes nothing: the collection keeps every
embedding it had. Only `--yes` without `--embed`, or an answered yes, drops them.

An add reports what it left out apart from what failed. A file with no text to
index (binary data such as audio or compiled kernels, a format localm does not
read, an empty file) is **skipped**: the result counts it under skipped, by reason
("200 binary or unsupported format (.opus)", "80 empty file"). Below the folder you
picked, a folder walk does not enter the usual tool folders (`.git`, `.venv`,
`node_modules`, `__pycache__`, `dist`, `build` and the like), counted by kind
("3 __pycache__ folder (not searched)"), or program runtime folders (localm's
`localm_llama_runtime`, the `runtimes` folder of a localm data directory, a Python
environment's `site-packages`), each listed once as "runtime folder not searched".
Only folders below the one you picked are matched: a folder you pick inside one
named `build` or `dist` is indexed.
A file that could not be read or parsed (a corrupt document, a permission error)
is **failed** and listed with its error. `localm rag add` and `localm rag repair`
exit 1 when any file failed and 0 when files found in a folder were only skipped, so
a script can tell a real failure from a folder that holds files with nothing to
index. A file you name on the `rag add` command line that is not added (an audio
file, an empty file) is printed as "not added" with its reason, and the command
exits 1.

`rag repair` and `rag resync` say so when a document's source file is gone:
`repair` lists the vanished sources and leaves their chunks in the index,
`resync` flags them as missing on every run until the file returns or
`--prune-missing` removes them.

`rag rm-doc` matches PATH against the index's stored key exactly, so copy it
from `rag docs`'s own output rather than retyping it - a path that is
otherwise equivalent but spelled differently (forward vs backward slashes, a
different but equal-looking absolute form) is reported as not in the
collection.

`rag docs` flags a document `(missing)` when its source file is no longer on
disk (see [Keeping an index current](#keeping-an-index-current)), and
`(uploaded)` when it was added via the GUI/API upload path rather than a file
path - `rag repair`/`rag resync` cannot re-read an uploaded document from disk,
so only `rag rm-doc` can remove it.

From the coder: two built-in tools let the agent search your Knowledge
collections mid-task - `rag_list_collections` lists what is available,
`rag_search` searches a named collection for matching excerpts. Search asks for confirmation by
default (collection content is not scoped to the project the way file reads
are), and retrieved text goes through the same sanitiser used for any other
untrusted content before it reaches the model. Search is lexical only for
now, not the hybrid/embedding search the Knowledge page itself can do. A
restricted (shared, non-owner) coder session cannot use either tool.

Collections live in `<data dir>/rag/<name>/` - plain JSON, no database.
Deleting a collection removes only the index; your files are untouched.
Creating or indexing a collection is an explicit action, so it writes to disk
in every session mode; the privacy contract governs *automatic* traces, not
things you ask for.

### Where localm may index from

Indexing through the GUI or the HTTP API is confined by a folder policy
(Settings): **whitelist** mode (the default) allows only your home folder, the
working directory, and any folders you add to it; **blacklist** mode allows
everywhere except the folders you deny. In both modes well-known credential
folders (`.ssh`, `.aws`, `.gnupg`, ...) are always refused, wherever they
appear in the path, and UNC and device paths are always refused. Files that look
like keys, passwords or certificates have
[a rule of their own](#files-that-look-like-keys-passwords-or-certificates). A Windows
drive mapped to a network share (`net use Z:
\\host\share`) is treated as an ordinary local folder unless you turn off
**Settings > Security > Allow network drives as filesystem locations**.
The localm data directory
is NOT specially excluded from that confinement - if it falls within
an allowed folder, its contents are indexable like any other file, since the
owner already has direct filesystem access to their own data; this is a
deliberate choice for a local, single-user tool, not an oversight. Its files that
hold keys, settings or jobs follow the rule for key files. Picking a
folder outside the whitelist offers an "add this folder and continue" prompt
rather than a dead end. The local CLI (`localm rag add`) is not bound by the
folder policy: the person running it can already read their own files. It still
refuses the well-known credential folders (and skips any file under one when it
walks a folder), UNC and device paths, and mapped network drives when **Allow
network drives as filesystem locations** is off.

### Files that look like keys, passwords or certificates

Such a file goes into a collection when you choose it, not because it lies in a
folder you added. Adding a folder leaves it out and lists it by name; you then
add all of them, some or none. A link counts by its own name and by that of the
file it leads to. Once in, it is kept up to date by a re-sync like
any other document. One that turns up later is listed, never added by itself,
also in a folder you added with all its key files.

- **Knowledge page:** after an add, a line under the log names the files left out,
  with a button to add them all. **Info** on the collection lists them, a list of
  more than 20 by folder: add one, all of such a folder, or all, and see what was
  left out for other reasons. **Look again**
  brings the list up to date and indexes nothing.
- **Terminal:** `localm rag add` prints the names. `--key-files` adds them all;
  a file you name is added without it. `localm rag docs NAME --left-out` prints
  the list again, with everything else that was left out and why.
- **API:** the owner's `GET /api/rag/collections/{name}` carries `left_out`.
  `.../add` takes the ones named in `paths`, and with `key_files` all of them;
  `.../look` brings `left_out` up to date.

Archives (`.zip`, `.tar` and the like) follow the same rule: naming an archive
does not name the key files inside it. They are listed with the archive, name it
with `--key-files` (`key_files`) to add them all, and
adding them leaves what is already indexed from it as it is. Ones in a folder of the
archive that localm skips (`.config`, `node_modules`) are not listed. localm does not keep an uploaded archive, so
its key files are added by uploading it again with `key_files`; the line
after the upload does that by itself, **Info** asks for the file.

Only the owner can add such files. Any other API key is refused one it names, and
never gets one out of a folder or an archive, and its adds, repairs and re-syncs
leave your key files and the archives you added some from as they are. It can still
remove a document, as it can any other in the collection. What another key uploads
itself goes in whole.

Only you can search them: a search with any other key, and so a chat that uses the
collection with that key, leaves out your key files and every archive that holds
some, as a whole. That does not cover copies of their text outside the
collections, such as a saved chat, and a key you gave `coder:full` can read the
files on this computer themselves.

What counts, by name (a `.gz`, `.bz2` or `.xz` at the end does not matter):

- `.env`, `.env.*`, `*.env` and `*.env.*`, but not `.env.example`,
  `.env.template`, `.env.sample`, `.env.dist`, a name such as `example.env`, or a
  document or script such as `prod.env.sh`
- SSH keys: `id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519` and one of them
  followed by `.`, `_` or `-` and more (`id_rsa_work`), but not `*.pub` or a
  document such as `id_rsa_howto.md`
- the endings `.pem`, `.key`, `.crt`, `.cer`, `.der`, `.p7b`, `.p7c`, `.p8`,
  `.p12`, `.pfx`, `.pk8`, `.pkcs12`, `.ppk`, `.pvk`, `.jks`, `.jceks`, `.bks`,
  `.keystore`, `.truststore`, `.gpg`, `.kdb`, `.kdbx`, `.ovpn`, `.token`,
  `.tfstate`, `.tfstate.backup`, `.tfvars` and `.tfvars.json`; `.asc` when the
  file is a PGP file and not AsciiDoc (any other API key is refused every `.asc`)
- `.netrc`, `_netrc`, `.pgpass`, `.htpasswd`, `.git-credentials`, `.npmrc`, `.pypirc`,
  `.dockercfg`, `.s3cfg`, `.boto`, `.envrc`, `auth.json`, `client_secret*.json`,
  `service-account*.json`
- a file called nothing but `password`, `passwords`, `passwd`, `secret`,
  `secrets`, `credential`, `credentials` or `kubeconfig`, or in German, Spanish
  or French `Passwort`, `Passwörter`, `Kennwort`, `Kennwörter`, `Zugangsdaten`,
  `contraseña`, `contraseñas`, `credenciales`, `mot de passe`, `mots de passe`,
  `identifiants` (also without the accents and umlauts), without an ending or as `.txt`, `.csv`, `.json`, `.yaml`,
  `.yml`, `.toml`, `.ini`, `.cfg`, `.conf` or `.xml`. `secrets.md` is a document.

By place, the files of the localm data directory that hold keys, settings or jobs:
`auth.key`, `auth.json`, `auth.kdf.json`, `sessions.json`, `config.json`,
`model_source_credentials.json` (this one counts anywhere), `coder-hook-trust.json`,
`tls/ca.key`, `tls/server.key`, everything in `run` and `jobs`, and copies of them
such as `config.json.bak`. In an archive the same names count in a folder that holds
both `config.json` and `registry.json`.

What a file says does not matter: a password inside `notes.txt` is not recognised.
What a collection already holds stays in it.

### Per-key folder scoping

A named API key's RAG reach can be set to a specific set of folders of its
own. Those folders replace the global policy above for that key (its allowed
and denied lists do not apply to it); the always-refused credential folders
and key files still are. Mint one with:

```bash
localm key create dashboard --scope rag --rag-root D:\docs\manuals --rag-root D:\docs\public
```

Any `--rag-root` grant REPLACES the key's RAG reach with exactly those
folders, instead of falling back to your home dir, working dir, and the
configured allowed roots. Omit `--rag-root` to leave the key unrestricted (it
still obeys the global folder policy above). The confinement covers every
collection route:

- **Indexing** (`POST /api/rag/collections/{name}/add`) refuses a path
  outside the granted roots.
- **Adding and uploading** (`.../add`, `.../upload`) are refused (403) for a
  collection that already holds any document indexed from outside the
  granted roots, so such a key cannot add to it or replace an uploaded
  document in it.
- **Listing** (`GET /api/rag/collections`) leaves out a collection that
  holds any document from outside the granted roots entirely, rather than
  showing a name the key cannot then use.
- **Querying, detail, delete, removing a document, repair and re-embed**
  (`.../query`, `GET .../{name}`, `DELETE .../{name}`, `.../remove-doc`,
  `.../repair`, `.../reembed`) are all refused (403) for a collection that
  holds any document indexed from outside the granted roots, even one added
  by a different, less-restricted key.
- **Scheduled re-syncs** (`POST /api/jobs` and `PUT /api/jobs/{id}` with
  `task_kind: rag`) are refused (403) for such a collection; a scheduled run
  re-syncs only within the creating key's granted roots and is not run once
  they no longer cover the collection.

A document added through `.../upload` (bytes from the caller's own device,
never a host filesystem read) is not itself path-confined - it never named a
host path to confine. For any key but the owner's, `.../repair` re-checks every
recorded source against that key's indexing policy (the folder policy above, or
the key's own `rag_roots`) and skips a source that policy refuses, naming it in
the job log; the owner's repair, like `localm rag repair`, applies only the hard
floor. Only the owner key (or a key holding `admin`) may set `rag_roots` on another key
over the API (`POST /v1/keys`), and `localm key create --rag-root` from this
machine's terminal; the owner's own reach, and open mode
(no key configured), are never confined by it. See
[cli.md](cli.md#api-keys).

## Supported file types

- Plain text & code (stdlib): `.txt .md .rst .csv .json .yaml .toml .py .js
  .ts .java .c .cpp .go .rs .sh .sql …`
- `.html` / `.htm` (tags stripped), `.docx` (stdlib zip+xml), `.ipynb` (cells)
- `.pdf` - read with `pypdf`, part of the core install. A scanned page (no text
  layer, only an image) is read like an image file below when a model that can
  read images is installed, up to 200 scanned pages per PDF. Without one, a PDF
  that is scanned throughout is skipped as "scanned PDF, no text layer", and a
  PDF with some text keeps its text and notes which scanned pages were not read.
  The job log names each page as it is described ("describing page 3 of 120"),
  and cancelling the job stops between two pages. A page whose text is longer
  than one answer of the vision model is continued with follow-up requests; a
  page still cut short is indexed with a note saying so and listed under "cut
  short" in the job's summary.
- **Archives** `.zip` / `.tar` (and `.gz .bz2 .xz .tgz .tbz .txz`) are unpacked in
  memory and each text member is indexed.
- **Images** `.png .jpg .jpeg .webp .gif` are indexed by their description: localm
  asks the active model to describe the image, and routes to an installed
  vision-capable model (or one with an mmproj projector) when the active one
  cannot read images. Only when no installed model can read images is the
  image skipped, with a message to pull a vision model or give a model its
  projector. A vision model that would read its weights from disk is not used.
  When loading the vision model would unload your chat model while you are
  using it (it is answering, or answered in the last two minutes), the job
  waits until it is idle and says so in its log; a reply is never cut off.
  Images, PDFs and audio are read before the collection is locked for writing,
  so a long description or transcription does not hold up other changes to it.
- **Audio** `.mp3 .wav .ogg .oga .opus .flac .m4a .aac` is indexed by its
  transcript. From the Knowledge page the transcript comes from Whisper or an
  installed model that hears audio (the same engines as
  `/v1/audio/transcriptions`), and, as with images, the job waits instead of
  unloading your chat model while you are using it. `localm rag add`, `repair`
  and `resync` use Whisper only. A recording is decoded and transcribed in
  five-minute parts, so its length does not matter; decoding needs PyAV (part of
  the `voice` extra), and without it a file over 25 MB is skipped without being
  read; a PyAV that is installed but cannot load skips audio files with one
  warning in the log. Without a speech model the file is skipped without being
  read (from the command line: when faster-whisper is not installed), and when
  the network mode keeps the Whisper model from being downloaded it is skipped
  with how to download it. A recording with no speech is skipped as "audio with
  no speech". A recording with no speech, or one that cannot be decoded, is
  remembered by its content and not transcribed again until the file changes or
  you repair the collection; a transcription that failed (a timeout, the speech
  model not loading) is tried again on the next add or re-sync. A scheduled
  re-sync does not transcribe: audio it indexed before stays indexed and counts
  as unchanged, and audio inside an archive is not transcribed.
  Video files are not indexed.
- A file with an unfamiliar extension is content-sniffed: if its bytes decode as
  text it is indexed as text, otherwise a genuinely binary file is refused rather
  than indexed as mojibake.

### Document format labels

Every chunk is tagged with the format of its source document (`json`, `yaml`,
`python`, `markdown`, `text`, `image`, `archive`, ...). The label is derived
heuristic-first and free: a known file extension is authoritative, then a
structural sniff of the content. Only when both are inconclusive (an odd extension
whose shape is unclear) does localm consult the loaded chat model as a one-off
tie-break, cached per extension so it fires at most once per indexing run, and
never at all when no chat model is loaded. So an embedding-only index never stalls
on a chat call. Turn the tie-break off entirely with `localm config
rag_classify_unknown_files false` (it is on by default); unclassifiable chunks then fall back to the `text`
label.

## How retrieval works (and why it's lexical-first)

Semantic vectors come from a small dedicated embedding model, never from the chat
model. A chat model is a decoder LLM trained to predict the next token, not to
place related texts near each other, so pooling its hidden states yields vectors
that look fine (non-zero, normalised) but barely separate related from unrelated
text: measured on this codebase, Qwen2.5-0.5B's highest cosine among genuinely
*unrelated* pairs (0.7523) came out higher than its lowest cosine among
genuinely *related* pairs (0.7518), so no threshold separates the two, while
`bge-small` leaves a comfortable 0.29 margin. The bundled
GGUF runtime cannot embed a chat model at all; a HuggingFace-format chat model
technically can, and used to, which is why localm now routes it to the dedicated
embedder too rather than quietly returning those vectors.

- **BM25** over ~1200-character paragraph-aware chunks is the always-on
  baseline - pure stdlib, deterministic, fast at home scale.
- **Embeddings** use a small dedicated on-device embedding model (default
  `bge-small-en-v1.5`). Install it with
  `localm setup-embeddings`. When it is present and you index with vectors
  enabled, chunk vectors are stored and queries score as an equal blend of
  normalised BM25 and cosine similarity. The Knowledge page shows `hybrid` vs
  `BM25` per collection. It otherwise loads on demand, on whichever request
  needs it first; Settings has a "Warm up now" button that loads it up front
  instead, with a live status line through resolving, downloading if needed,
  freeing VRAM, and loading (already-loaded shows "Already warm"). Changing
  which model is used (Knowledge page, `PATCH /v1/config`, or
  `localm setup-embeddings --model NAME`) requires an owner (admin-scoped) key;
  a scoped `rag` key can index and query but not switch models. Every one of
  those writers reports which existing collections have vectors and what they
  were built with BEFORE the switch happens (the exact dimension impact is
  only known once the new model is actually loaded); `setup-embeddings` also
  asks you to confirm when it would change the model, and `-y`/`--yes` skips
  that confirmation.
- Embedding failures **degrade, never break**: indexing falls back to
  lexical-only. Indexing (`add`/`upload`) and embedding setup always run as a
  background job, on `localm gui` and a headless `localm serve` alike:
  `POST /api/rag/collections/{name}/add` and `.../upload` return
  `{"job_id": ...}` immediately, and any degrade-to-lexical fallback is noted
  in that job's log - follow it with `GET /api/jobs/{id}/events`, the same way
  the GUI does. A headless caller that needs to confirm a document was
  actually vectored (not just indexed) can compare the collection's
  `has_vectors` stat from `GET /api/rag/collections/{name}` before and after,
  or just read the job's own outcome. A query that cannot use its vectors
  falls back to BM25 and records the reason on the collection's status (a
  corrupt or dimension-mismatched vector sidecar is also logged at WARNING).

- **Relevance floor.** Ranking is relative: the best chunk for a question
  always ranks first, however weakly it matches. Before chat injects excerpts
  it therefore also checks each of the top hits against an absolute floor and
  drops the ones below it. With vectors from `bge-small-en-v1.5` or
  `nomic-embed-text-v1.5`, a hit passes on a strong cosine similarity alone,
  or on a moderate one when it also contains enough of the question's
  distinctive words. Without vectors, for a passage indexed without one, or
  with vectors from any other embedding model, a hit passes only when it
  contains most of the question's words, not counting question and
  conversation words such as "how", "explain" or "tell me about", and
  matching simple plural and tense forms ("resynced" matches "resync"), and
  at least two of them unless the question is a single word, so a greeting
  that happens to share one word with the collection brings in nothing. This
  keyword-only check cannot tell a chatty question that happens to share
  words with the collection from a real one, so installing the embedding
  model makes the floor noticeably sharper. A question that points back at
  the conversation ("why did that search fail?", "your previous answer",
  "the second one", "the thing you said") gets excerpts only on a strong
  cosine match, and none from the keyword-only check, unless the caller sends
  the user's previous message as `context`: chat does, and such a question is
  then searched together with that message and judged like any other. The
  Knowledge page's search box, `localm rag query` and the coder's search tool
  show the plain ranking; `localm rag query --relevant-only` and the API's
  `"relevant_only": true` apply the floor. Each injected excerpt is the whole
  chunk.
- **Reranking.** The first search ranks every chunk with a cheap score, so the
  best excerpt is often present but not first. When a reranker model is
  installed, the best 20 hits (Settings > Plugins > Knowledge (RAG) > Reranker candidates, 5 to
  100) are re-scored by it against the question and the top few are kept, each
  carrying a `rerank_score` next to its `score`. It runs on this machine and
  adds a fraction of a second to a second per question; more candidates find
  answers that ranked lower and take proportionally longer.
  Install a reranker such as Qwen3-Reranker-0.6B or bge-reranker-v2-m3 with
  `localm pull` (for example
  `localm pull ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF:qwen3-reranker-0.6b-q8_0.gguf`
  or `localm pull gpustack/bge-reranker-v2-m3-GGUF:bge-reranker-v2-m3-Q8_0.gguf`).
  For exactly those two files, `relevant_only` (what chat uses) asks the
  reranker instead of the floor: every candidate is scored, on every question,
  and only hits scoring at least 0.5 (Qwen3, a probability) or -1.5 (bge, a
  logit) are kept. A paraphrased question the keyword and cosine floor would
  drop then still finds its answer, and an unrelated question still returns
  nothing. A short question with no context of its own ("How do I connect a
  phone?") can leave the reranker unsure, so a hit the reranker still gives
  at least 0.05 (Qwen3) or -2.5 (bge) is kept when the other signals agree on
  it: its cosine reaches the embedding model's lower floor, and every word of
  the question occurs somewhere in the collection. A question about something
  the collection never mentions is not rescued this way. Setting another
  minimum score turns this off. Any other reranker file leaves the floor in charge, applied to the
  candidates before the reranker sees them, as does a question that points back
  at the conversation (with no `context`) and a reranker that fails.
  To gate on the reranker score for another reranker, or with another cut-off,
  set Settings > Plugins > Knowledge (RAG) > Reranker minimum score (`rag_rerank_min_score`) to
  the lowest score an excerpt may have, in that reranker's own scale (the
  Qwen3-Reranker score is a probability from 0 to 1; bge-reranker gives a
  logit); blank keeps the measured value, or the floor.
  It is on by default (the `rag_rerank` setting, or the toggle on the Knowledge
  page) but does nothing while no reranker is installed. With several installed,
  pick one from the list on that card, or name it in
  `rag_rerank_model`. Chat, `localm rag query` (`--rerank` or
  `--no-rerank` to override the setting) and the query API
  (`"rerank": true` or `false` to override it for one request) all use it. If
  the reranker cannot load or score, the query keeps the unreranked order and
  says so: the API reports it in `rerank_note`, the CLI prints it and the GUI
  shows a message. Query responses add `reranked`, `rerank_model` and
  `rerank_note`; `GET /api/rag/rerank` reports the current state.

By default CLI indexing is lexical-only (no running engine); pass `--embed` to
`localm rag add` / `query` / `resync` / `repair` to compute vectors via a
running localm server (`--url` to point at a specific one), matching the GUI.
`localm rag reembed` always needs an embedder - there is no lexical form of it.

## Keeping an index current

Indexing a folder records the folder itself, not just the files it held at the
time, so the index can be brought back in line with the disk later:

```bash
localm rag resync NAME                     # by hand
localm job add sync-NAME --rag --collection NAME --cron "0 3 * * *"   # scheduled
```

A re-sync re-walks each indexed folder and re-indexes incrementally: new files
are added, changed files re-indexed, unchanged files skipped by content hash.
There is no filesystem watcher and there will not be one - a watcher daemon
would break the self-contained design - so a schedule is how an index stays
fresh.

A document whose source file has vanished is **flagged, not deleted**
(`missing` in the collection's document list, counted as `n_missing` in its
stats): its chunks stay searchable and the flag clears by itself if the file
returns, so a moved file or an unplugged drive cannot silently destroy part of
an index. A scheduled re-sync lists the missing documents on every run, not only
the run that flagged them, until the file returns or they are removed. Pass `--prune-missing` to actually remove those entries. A folder that
is not reachable at run time is reported and skipped whole - nothing under it is
indexed, flagged, or pruned. A document whose source lies under a credential
folder (for example one indexed before that folder was refused) is removed from
the index on the next re-sync. Scheduled re-syncs run under the same indexing
policy as an interactive add. Full details in
[docs/jobs.md](jobs.md#keeping-an-indexed-folder-current).

## Limits worth knowing

- Retrieval quality is bounded by BM25 unless an embedding model is installed
  (`localm setup-embeddings`) - exact words matter more than synonyms in lexical mode.
- Chunks are capped (4 × ~1200 chars injected per question) to fit small
  context windows; the dynamic context growth and auto-compaction handle the
  rest.
- A recently queried collection stays in memory, so the next query skips
  re-reading its files and rebuilding its index. That cache holds at most
  256 MiB across all collections and at most 8 collections (the least
  recently used one is dropped first), and a collection is read again whenever
  its files change. Scoring
  still visits every chunk, so retrieval is brute force by design: fast at home
  scale (thousands of chunks), but query latency grows with collection size and
  it is not built for millions of chunks.
- **One writer per collection at a time, enforced.** Writes to a collection are
  serialised both inside a localm process and BETWEEN processes, so the server's
  API adds, its scheduled re-syncs and a hand-run `localm rag add|resync|repair|rm`
  cannot lose each other's changes. Every file is rewritten atomically too, so a
  concurrent query always sees a consistent snapshot, and queries never wait for a
  writer at all. The two cases wait differently, on purpose. Two writers *inside
  one localm process* (say two indexing jobs started from the Knowledge page)
  simply queue: the one holding the collection is getting on with it, so waiting
  always ends and the work still happens. A writer in *another process* cannot be
  trusted that way, since it may be hung or already gone, so it waits a bounded 30
  seconds, says so while it waits, and then REFUSES with a message naming the
  process that holds the collection rather than interleaving with it. A refused
  command has changed nothing. Over the API, create, delete and remove-doc answer
  409; add, upload, repair and re-embed have already returned their job id, and
  the job ends `failed` with the same message as an `error:` line. Deleting a
  collection also waits a bounded 30 seconds for a writer in its own process
  and then refuses. There is no wall-clock
  limit on how long a collection may be HELD, so an hours-long index of a big
  folder is safe: the holder keeps reporting in, and only a holder that stops
  reporting (a crash, a killed process) has its lock reclaimed. Collections are
  independent, so work on a different one never waits.
- Extraction is capped per document: 8,000,000 characters of text, and for a PDF
  5,000 pages or 30 seconds, whichever comes first (a PDF or archive cut short
  keeps the text read so far plus a truncation note). An archive is read for at
  most 5,000 members and 500 MB of decompressed data.
- `POST .../add` accepts up to 50 paths per request (a path may itself be a
  folder); `POST .../upload` accepts up to 50 files per request, 30 MB each
  and 100 MB total. Split a larger batch across multiple calls.

## Troubleshooting

- **No embeddings? It still works.** Retrieval degrades to lexical-only (BM25)
  automatically (see above). Run `localm setup-embeddings` to install the
  on-device embedding model (default `bge-small-en-v1.5`), then
  `localm rag reembed NAME` to add vectors to what is already indexed, without
  re-reading the source files.
- **A query returns nothing.** No chunk matched: broaden or rephrase the query
  (exact words matter in lexical mode), or confirm the collection
  indexed the files (re-index if a source changed).
- **`rag repair` refuses a collection built entirely from uploads.** An
  uploaded document has no server-side source file to re-read - the bytes were
  never retained - so `repair` cannot rebuild it and says so rather than
  reporting a false "0 re-indexed" success. A mixed collection repairs
  whatever has a real source and names the uploaded documents it left alone;
  re-upload those, or remove them with `rag rm-doc`.
- **Indexing failed.** An index is saved as one change: a run that fails, or a
  process killed in the middle of it, even while the files are being written,
  leaves the collection as it was before or as it was saved, never a mix of the
  two. Check the error in the GUI/CLI and `--debug` log; common causes
  are an unreadable or encrypted file.
- **"Collection X is being written by another localm process".** Something else
  is indexing that collection right now, most often a scheduled re-sync or an add
  from the Knowledge page, and the command you ran waited for it and then stood
  down without changing anything. The message names the process holding it and
  how long it has been running. Let that run finish and repeat the command; a
  scheduled job that hits this says so in its output and picks the folder up on
  its next run. If the holder is gone (the machine lost power mid-index, say), the
  lock is reclaimed by itself, so with the default wait a crash cannot wedge a
  collection. A waiting command takes it over only after it has watched the
  holder stay silent for fifteen seconds (a running localm keeps watching across
  its own attempts), and once the holder has been silent for twenty seconds when
  localm can see that process has exited, or for a minute otherwise (including a
  server that restarted in place on Linux). A holder that keeps reporting is never
  taken over, whatever the system clock does. If the clock was set back after the
  holder stopped, a holder localm cannot check keeps the lock until the clock
  catches up, or until one wait, or the attempts of one running localm together,
  have watched it for more than a minute. Time the computer spends asleep does
  not count as watching. A holder localm can see is
  still holding the lock keeps it even when it has stopped reporting (suspended,
  or paused in a debugger); the message shows how long ago it last reported, and
  ending that process releases the lock. The one case that needs you is a lock file
  localm cannot even read the timestamp of, which means something is wrong with
  the file itself (permissions, a damaged filesystem): the message then names the
  file, and deleting it releases the collection once you are sure no localm
  process is using it. Two environment variables tune this for unusual setups:
  `LOCALM_RAG_LOCK_WAIT` (seconds to wait before refusing, default 30; below 15 a
  command run on its own never takes a lock over, and its refusal says so) and
  `LOCALM_RAG_LOCK_STALE` (seconds without a heartbeat before a holder localm
  cannot check counts as crashed, default 60; raise it on a very slow or heavily
  contended disk).
- **"Semantic search is degraded".** localm checked the stored vector index
  against the chunks and refused to use it (unreadable, malformed, or no longer
  lining up), and answered lexically instead. Nothing is deleted to make that go
  away: the vector file is kept as it is, or moved aside to
  `vectors.json.rejected` in the collection folder if the chunks were rewritten
  in the meantime, and the reason is repeated by the Knowledge page, `rag resync`
  and every scheduled run until you clear it with `localm rag reembed NAME`
  (recomputes every chunk's vector from what is already indexed, no source
  files needed) or `localm rag repair NAME --embed` (re-reads from source
  too, needed if the chunks themselves are also suspect). Only a pass that
  covers **every** chunk clears it. Indexing one more document meanwhile does
  not, even with embeddings on: that leaves the older chunks without vectors,
  which is a thinner index than you had, not a repaired one. Each incident keeps its own set-aside copy
  (`vectors.json.rejected`, then `.rejected.2`, and so on), and they stay after a
  successful rebuild as a record of what happened - delete them yourself if you
  want the space back. The one time localm removes them is when the collection
  has no documents left at all, since stored vectors are positional and there is
  then nothing they could ever be matched back up with.
