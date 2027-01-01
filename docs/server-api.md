# HTTP API

LocaLM's server speaks the OpenAI, Anthropic and [Ollama](ollama-api.md) APIs, and has its own endpoints for models, settings,
plugins and everything the web page does.

```bash
localm pull llama3.2-3b      # once
localm serve llama3.2-3b
```

Then send it a message. A request needs the model's full name, as `localm list` shows it:

```bash
curl http://127.0.0.1:8642/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Llama-3.2-3B-Instruct-Q4_K_M", "messages": [{"role": "user", "content": "Say hello."}]}'
```

The address is `http://127.0.0.1:8642`, or the one LocaLM prints when that port is taken. `localm gui` serves the same API and
adds the routes of the web page and of coder sessions.

To set up an existing program, read [Connect other programs](connect-apps.md). This page is the reference. In the examples,
`MODEL` is a name from `localm list` and `KEY` is an API key.

## Endpoints

| Endpoint | What it does | Scope |
|---|---|---|
| [`POST /v1/chat/completions`](#post-v1chatcompletions) | Chat (OpenAI) | `chat` |
| [`POST /v1/completions`](#post-v1completions) | Continue a text (OpenAI) | `chat` |
| [`POST /v1/messages`](#post-v1messages) | Messages API (Anthropic) | `chat` |
| [`POST /v1/messages/count_tokens`](#post-v1messagescount_tokens) | Count the tokens of a request | `chat` |
| [`POST /v1/responses`](#post-v1responses) | Responses API (OpenAI) | `chat` |
| [`POST /v1/embeddings`](#post-v1embeddings) | Turn text into vectors | any key |
| [`POST /v1/rerank`](#post-v1rerank) | Sort documents by relevance | any key |
| [`POST /v1/audio/transcriptions`](#post-v1audiotranscriptions) | Speech to text | `voice` |
| [`POST /v1/audio/speech`](#post-v1audiospeech) | Text to speech | `tts` |
| [`POST /v1/images/generations`](#post-v1imagesgenerations) | Make images | `image` |
| [`GET /v1/models`](#get-v1models) | List models | `models:read`, or `chat` for the model in use |
| [`GET /health`](#get-health) | Is the server up | none |
| `/api/chat`, `/api/generate`, ... | [Ollama API](ollama-api.md) | |

The rest is for managing LocaLM:

| Section | Routes |
|---|---|
| [Load, unload and rename models](#load-unload-and-rename-models) | `/v1/models/load`, `unload`, `rename`, `peer-route` |
| [Stop and restart the server](#stop-and-restart-the-server) | `/v1/server/...` |
| [Settings](#settings) | `/v1/config`, `/v1/media/config`, `/v1/tts/config`, `/v1/plugins/settings`, `/v1/comfy/...` |
| [Keys and sign-in](#keys-and-sign-in) | `/v1/keys`, `/api/auth/key/...`, `/api/session` |
| [Plugins](#plugins) | `/api/plugins` |
| [Running operations](#running-operations) | `/api/activity`, `/api/jobs/{id}/events` |
| [Updates and integrity](#updates-and-integrity) | `/api/update/...`, `/api/integrity`, `/api/changelog` |
| [Bug reports and feedback](#bug-reports-and-feedback) | `/api/bug-report`, `/api/feedback`, `/api/issues` |
| [Metrics](#get-metrics) | `/metrics` |
| [Knowledge](#knowledge-rag-plugin), [memory](#memory-memory-plugin), [web search](#web-search-routes-web-plugin) | `/api/rag`, `/api/memory`, `/api/web` |
| [Coder](#coder-coder-plugin), [images, video and music](#images-video-and-music) | `/api/coder`, `/api/imagine`, `/api/video`, `/api/music` |
| [Chats and personas](#chats-and-personas-chat-plugin), [the page's own routes](#routes-of-the-web-page) | `/api/conversations`, `/api/models`, ... |

[API reference](api-reference.md) explains how to get the machine-readable description (OpenAPI).

## Keys

LocaLM asks for a key as soon as one exists: an owner key, a key made with `localm key create`, or `LOCALM_API_KEY`. Send it
like this:

```bash
curl http://127.0.0.1:8642/v1/models -H "Authorization: Bearer KEY"
```

- `x-api-key: KEY` works too. If both are sent, `Authorization` counts.
- The web page uses a session cookie. A change made with the cookie also needs the `X-CSRF-Token` header, see
  [Sign in](#sign-in-and-out).
- A server opened to the network without a key refuses every request with `401`, except `/health` and `/whoami`. Starting it
  with `--insecure` lifts that.

Once a key exists, every route needs it (as a header or the session cookie) except these:

- `GET /` and `HEAD /` (the page with its files; with `localm serve` a redirect to `/docs`, or a short page if the server is open
  to the network)
- `GET /health`, `GET /whoami` and `GET /localm-ca.crt` (the certificate to trust for `https`)
- `GET /api/session`, `POST /api/session` and `POST /api/session/logout`
- `POST /v1/surfaces/gui`, `GET /v1/instances/status`, `POST /v1/instances/status`, `POST /v1/instances/vouch` and
  `POST /v1/instances/cooperate-unload`. LocaLM servers on one computer use these between themselves, with credentials of
  their own.

The API description (`/openapi.json`, `/docs`) is open too while LocaLM listens only on this computer. `/docs` lists the
calls except a few that LocaLM uses itself, such as sign-in, and works without the internet. You can try a call there: press
**Authorize** first if LocaLM has a key. Without one, calls that manage LocaLM are refused.

Most authenticated routes also need a scope: `chat` for chat, `models:write` to load models, and so on. It is named with each
route here. The scope `admin` includes all others. In this page, **owner** means the owner key, a key with `admin`, or the
local page in open mode. [Security](security.md) explains all scopes.

### Without a key (open mode)

As long as no key exists, any program on this computer can use the endpoints of the first table. Everything that manages
LocaLM still needs the web page itself, or a key: loading models, settings, plugins, updates and all other `/api/` routes. Such
a request gets a `403`:

```text
Open-mode management requires the localm GUI shell on this machine, or an API key (run 'localm key generate').
```

To manage LocaLM from a script, make an owner key with `localm key generate`.

### Calls from web pages

A page in the browser may call the endpoints for models, but not those for management:

- **Allowed from local pages:** the ten `POST` endpoints of the first table under `/v1`, and the Ollama routes for chat,
  embeddings and `/api/show`.
- **Refused with `403`:** every other change, and reading `/api/fs/`, `/whoami` and `/metrics`, from any other origin.

A page can read answers only if it is served from this computer. To allow other origins, set `cors_origins` to a list of them,
or to `"*"` for all. A list replaces the permission for pages from this computer.

### Host names

The server answers only to its own names: `localhost`, loopback addresses, and on a network its addresses, host name and
certificate names. Any other `Host` gets a `400` that names it. Add names for a reverse proxy or a container to the setting
`allowed_hosts` or to `LOCALM_ALLOWED_HOSTS`, then restart. See [Docker](docker.md#host-names).

## Errors

An error carries its message in `detail`. Routes under `/v1/` add OpenAI's error object:

```json
{"detail": "Key lacks required scope: chat",
 "error": {"message": "Key lacks required scope: chat", "type": "...", "param": null, "code": null}}
```

| Status | Meaning |
|---|---|
| `400` | The request asks for something LocaLM cannot do, or the host name is not allowed |
| `401` | The key is missing or wrong |
| `403` | The key lacks the scope, the CSRF token is missing, or the request comes from another origin |
| `404` | No such model or object. For a model, the message lists the registered ones. |
| `409` | It conflicts with the current state, for example a name that is taken |
| `413` | Too large. A request may have at most 160 MB. |
| `422` | A field has the wrong type or value. `errors` lists each field. |
| `500` | A fault in LocaLM. The cause is in the server's log, not in the answer. |
| `503` | Not possible now: no model is loaded, or the server is busy. Follow `Retry-After` if it is there. |
| `504` | It took too long |

These answer in the format of the API they follow, and use `400` in place of `422`: the Ollama routes, `/v1/messages` and
`/v1/responses`.

A `503` with `Retry-After` can come from any route, when the disk is too busy to read LocaLM's settings. Nothing was done, so
you can send the request again.

### Failed replies

Check `finish_reason`, not only the status. A generation that fails after it started is a `200` with the reason as its text:

```json
{"choices": [{"message": {"role": "assistant", "content": "\n[inference error: REASON]"}, "finish_reason": "error"}]}
```

This is how `/v1/chat/completions` and `/v1/completions` report failures, streamed or not:

| When it fails | What you get |
|---|---|
| The request is refused before generation starts | `400`: unsupported input, an unreadable image, a bad grammar or tool list. `413`: the prompt does not fit the context window, or too many or too large images. `501`: the server cannot decode the image or audio format. `503`: too busy to check a grammar trigger. |
| Generation started and then failed | `200` with `finish_reason` `"error"`, for example when video memory ran out |

A stream may open before the request is checked, because the model has to load first. A refusal then arrives in the stream:
`finish_reason` is `"error"`, and the chunk has `localm_error` with the `status` it would have been and the `detail`.

`/v1/messages` answers a failed generation with a `500`, and `/v1/responses` with `"status": "failed"`.

## Response headers

| Header | Meaning |
|---|---|
| `X-Localm-Model-Routing` | Another model answered, or the model lacks something, see [Which model answers](#which-model-answers) |
| `X-Localm-Model-In-Use` | On a `503`: the model that would have to be unloaded is in use |
| `X-Localm-Context-Compacted` | `1`: older messages were summarised to fit |
| `X-Localm-Samplers` | Which [optional samplers](#optional-samplers) were used |
| `X-Localm-Thinking` | With `use_saved`: whether thinking was `on`, `off`, or left to the model (`auto`) |
| `X-Localm-Memory` | Which memories were used, see [Memory](#memory-memory-plugin) |
| `X-Localm-Refusal` | What was refused: `image`, `audio`, `body-size`, or `input` for text the model cannot read (`input-latest`: in the newest message) |

A stream that opened early cannot set headers any more. It sends them in one chunk with an empty `delta` and an object
`localm_headers`, before the reply.

## Which model answers

`model` takes a name from `localm list`. Leave it out, or send `localm`, for the model that is loaded. A named model is loaded
when needed. An unknown name is a `404`.

A model you name is the one that answers. A request without a name can move to another installed model:

- By default this happens only for an image or audio clip that the loaded model cannot read.
- With the setting `model_autoswitch` on `auto`, it also happens for a conversation longer than the model supports, and for
  what you list in `required_capabilities`.

The other model is loaded for that request only. `model` in the reply says which one answered. These fields change the choice:

| Field | What it does |
|---|---|
| `pin_model` | `false`: `model` is only a preference. `true`: never use another model, also without a name. |
| `required_capabilities` | What the model must have: `vision`, `audio_input`, `tool_use`, `reasoning`. Images, audio and length are noticed without it. |
| `min_context` | Tokens the model's trained context window must hold |
| `context_reserve` | Tokens the loaded window should hold. Does not affect the choice; it counts when the model loads next. |
| `model_autoswitch` | The mode for this request: `off`, `image`, `ask`, `loaded`, `auto` or `eager` |
| `route_without_asking` | `true`: use a model that would normally need your consent, see below |
| `load_model` | `false`: load nothing for this request, see below. `true` and leaving it out are the same: a model is loaded when needed. |

With `load_model: false` a loaded model answers, or a model that another LocaLM on this computer answers with. Otherwise the reply
is a `409` that names the model, and nothing is loaded. It also works on `/v1/completions`, `/v1/messages`,
`/v1/messages/count_tokens`, `/v1/responses` and Ollama's `/api/chat` and `/api/generate`. The routes for embeddings, reranking
and speech do not take it: they load their model as always.

A `/v1/chat/completions` or `/v1/messages/count_tokens` request with the header `X-Localm-Follow-Model: 1` is answered by
the model in use, whatever it names, and does not change which model that is. The coder sends it for a session that
follows the loaded model.

The modes:

| Mode | Moves a request |
|---|---|
| `off` | never |
| `image` (default) | for an image or audio clip only |
| `ask` | never, but the header names the better model in `suggested` |
| `loaded` | only to a model that is already loaded |
| `auto` | when the current model is known to lack something |
| `eager` | also when that is unknown |

Some models are only suggested: loading them would unload a model you chose, they would run on the processor alone, or their
fit cannot be measured.

`route_without_asking` is meant for programs that run unattended. It uses such a model anyway, but never one that would have to
read from disk. If the model to unload is answering or was used in the last two minutes, the request gets a `503` with
`Retry-After` and `X-Localm-Model-In-Use`.

If no model has everything, an image, audio clip or long conversation still goes to one that can take it.

The header `X-Localm-Model-Routing` is there when a request moved or the model lacks something:

```json
{"resolved": "vision-model", "requested": "localm", "routed": true,
 "pinned": false, "gaps": {"vision": "absent"}, "unmet": []}
```

| Field | Meaning |
|---|---|
| `resolved`, `requested` | The model that answered, and the one it would have been |
| `gaps` | What the requested model lacks: `absent`, or `unknown` when it was never inspected |
| `unmet` | What the answering model still lacks |
| `suggested`, `ask_reason` | A better model that was not used, and why |
| `evicts`, `configured_layers`, `disk_read_gb` | The figures behind `ask_reason`: the loaded models it would unload, the GPU layers its setting allows, and the GB it would read from disk while answering |
| `accepted` | `true` when `route_without_asking` used it |
| `fit` | How the model fits: `resident`, `gpu`, `experts_in_ram`, `partial`, `cpu_only`, `unsized` or `disk` |
| `load_errors`, `skipped`, `note` | Models that failed to load, or were left out because they failed before |
| `placement` | `gpu_layers` and `total_layers`, when the model runs partly on the processor |

### Use a model another LocaLM has loaded

If a second LocaLM on this computer has a model loaded, this one can forward requests to it and save the memory. You have to
accept that first. The page offers it when you pick such a model.

| Route | Scope | What it does |
|---|---|---|
| `GET /v1/models/{model}/peer-offer` | `models:read` | Is there one? Returns `available` and `peer` |
| `POST /v1/models/{model}/peer-route` | `models:write` | Accept. Body `{"instance_id": "...", "api_key": "..."}` |
| `DELETE /v1/models/{model}/peer-route` | `models:write` | Stop forwarding. Returns `was_routed`. |

`peer` has `instance_id`, `host`, `port`, `scheme`, `model`, `requires_key` and, for the owner, `root_dir` (its project
folder). `api_key` is a key of the other LocaLM, or empty if it has none.

| Status of `peer-route` | Meaning |
|---|---|
| `400` | No model or an empty `instance_id` |
| `403` | The other LocaLM refused the key or did not answer |
| `409` | It is gone, has unloaded the model, is not on this computer, or would save more of the chat than you allow here |
| `504` | The check took too long (`peer-offer` too) |

- Models are matched by their file, or by name when the files cannot be compared.
- A chat is never recorded more than your own session mode allows. LocaLM asks the other one before every request and answers
  `409` if it would.
- When the other LocaLM stops or refuses the key, one request gets a `502`. The next loads the model here.
- Routes are forgotten when the server restarts.

## `POST /v1/chat/completions`

Scope: `chat`. Answers a conversation, as OpenAI's endpoint does.

```json
{
  "model": "MODEL",
  "messages": [
    {"role": "system", "content": "Answer in one sentence."},
    {"role": "user", "content": "What is the capital of France?"}
  ],
  "temperature": 0.8,
  "max_tokens": 200
}
```

The reply, shortened:

```json
{
  "id": "...", "object": "chat.completion", "created": 1700000000, "model": "MODEL",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 25, "completion_tokens": 3, "total_tokens": 28,
            "ttft_ms": 181.4, "tokens_per_sec": 38.2, "context_capacity": 8192}
}
```

With `"stream": true` the reply comes as server-sent events and ends with `data: [DONE]`.

### Request fields

These work as with OpenAI, with the differences given here:

| Field | Notes |
|---|---|
| `messages` | Roles `system`, `developer` (read as `system`), `user`, `assistant`, `tool`. See [Images and audio](#images-and-audio) for other content. |
| `stream`, `stream_options` | `{"include_usage": true}` puts the usage into a last chunk of its own. Without it, the chunk with `finish_reason` has it. |
| `max_tokens`, `max_completion_tokens` | The longest reply. Without it, or with 0, the setting applies (4096). With `tools` the setting counts only when it was changed: at 4096 there is no limit, and the reply ends when the model stops or the context is full. Two different values are a `400`. |
| `no_reply_limit` | `true`: without a `max_tokens` the reply has no limit, whatever the setting |
| `temperature`, `top_p`, `seed` | The same seed repeats the same random choices. A reply can [still differ](#behaviour-notes). |
| `stop` | A string or up to 16, each up to 1024 characters. The reply is cut before the first match. Not applied inside reasoning. |
| `presence_penalty`, `frequency_penalty` | -2 to 2. GGUF models look at the last 64 tokens. A text diffusion model answers `400` to these and to `min_p`. |
| `logprobs`, `top_logprobs` | GGUF only, up to 20, see [Log probabilities](#log-probabilities) |
| `response_format` | See [Structured output](#structured-output) |
| `tools`, `tool_choice`, `parallel_tool_calls` | See [Tool calling](#tool-calling) |
| `reasoning_effort` | `"none"` turns reasoning off. Other levels change nothing. |
| `user`, `metadata`, `store`, `service_tier`, `prediction`, `verbosity`, `prompt_cache_key`, `safety_identifier` | Accepted, no effect |

These are a `400` that names the field:

- `n` other than 1
- `logit_bias` that is not empty
- `functions`, and `function_call` other than `"none"` (use `tools`)
- `audio`, `web_search_options`, and `modalities` other than `["text"]`

LocaLM adds these fields. A client library sends them through its option for extra fields, such as `extra_body`:

| Field | What it does |
|---|---|
| `top_k`, `min_p` | More sampling controls. `min_p` (0 to 1) drops tokens less likely than that share of the most likely one. |
| `repeat_penalty` | Without it, the setting applies: 1.1, or 1.0 for coding (see below) |
| `dry_multiplier`, `xtc_probability`, `mirostat`, ... | [Optional samplers](#optional-samplers) |
| `sampler_options` | Use the samplers saved in Settings, see [Optional samplers](#optional-samplers) |
| `grammar` | A GBNF grammar the reply must follow, see [Grammars](#grammars) |
| `chat_template_kwargs` | `{"enable_thinking": false}` turns reasoning off, `true` turns it on where the model can switch. Other keys are ignored. |
| `cache_prompt` | `false`: reuse nothing from earlier requests, see [Behaviour notes](#behaviour-notes). Default `true`. |
| `pin_model`, `required_capabilities`, `min_context`, `context_reserve`, `model_autoswitch`, `route_without_asking`, `load_model` | [Which model answers](#which-model-answers) |

A request counts as coding, for `repeat_penalty`, when it has `tools` that may be called, or when the model's name marks it as a
code model (`coder`, `codellama`, `codestral`, `devstral` and similar). The setting for it is `coding_repeat_penalty`.

### The reply

- `message.reasoning_content` holds the reasoning of a reasoning model. `content` has only the answer. In a stream, `delta` has
  the same two fields.
- `stop_sequence` beside `finish_reason` names the stop sequence that ended the reply, or is `null`.
- `finish_reason` is `stop`, `length`, `tool_calls` or [`error`](#failed-replies).
- A reply that only repeats itself is ended with `length`: in the reasoning once the same text stands there five times and fills
  1,000 characters, in the answer once its last 20,000 characters are one text over and over. `localm_repeating` at the top level,
  or in the last chunk of a stream, then says how many characters of `content` stand before the second round.

The usage has more than OpenAI's:

| Field | Meaning | Where |
|---|---|---|
| `ttft_ms` | Milliseconds to the first token | chat; streamed completions |
| `tokens_per_sec` | Speed of writing | chat; streamed completions |
| `context_capacity` | The model's context window in tokens | chat |
| `mtp`, `speculation` | How [drafting](#drafting-in-the-usage) went | chat, when it is on |

### Progress in a stream

While a reply is prepared, a stream sends chunks whose `delta` has `status` (a text in English) and `status_code` (a stable id):

| Code | Meaning | Values in `status_args` |
|---|---|---|
| `waiting` | Other requests are running on this model | |
| `loading_model` | The model is loading | |
| `loading_routed` | Another model loads for this request, because the current one lacks something | `model`, `current`, `needs` (words), `caps` (names, comma-separated) |
| `loading_beside` | It loads beside models that could not be unloaded, so part of it runs on the processor | `model`, `resident` |
| `load_degraded` | It runs partly on the processor or from disk, so it is slow | `model`, `offloaded`, `total` |
| `compacting` | Older messages are being summarised | |
| `growing_context` | The context window is being made larger | |
| `replacing_runtime` | The llama.cpp runtime is being updated or switched; the request waits and is answered afterwards, so keep the connection open | |
| `window_short` | The context window could not grow as far as asked | `have`, `wanted` |
| `kv_in_ram` | The conversation no longer fits in video memory, so replies are slower | `tokens` |
| `vram_taken` | Another program took video memory, so part of the model moved to system memory | `mib` |
| `evicted_reload` | The model reloads to get its video memory back | `mib` |
| `evicted_reload_timed` | The same, with the time the last load took | `mib`, `seconds` |
| `recalling_memory` | Memories are being looked up | |
| `checking_memory` | The model says what the message wants remembered | |
| `downloading_embedder` | The model for that is being downloaded, once | |
| `chat_hooks` | Plugins are working on the request | |
| `checking_grammar` | The grammar is being checked | |
| `processing` | The prompt is being read | |
| `processing_progress` | How many of its tokens are read | `done`, `total` |
| `processing_layers` | The same in model layers, for a Hugging Face model | `done`, `total` |
| `encoding_image`, `encoding_image_gpu`, `encoding_image_cpu` | An image is being read | |
| `encoding_audio_gpu`, `encoding_audio_cpu` | An audio clip is being read | |
| `vision_cpu_retry`, `audio_cpu_retry` | It is read again on the processor | |
| `generating` | The reply begins | |

A streaming request that is compacted has the header `X-Localm-Context-Compacted: 1`. If the conversation still does not fit
after that, the refusal arrives in the stream, as described under [Failed replies](#failed-replies).

### Long conversations

The context window grows on its own as far as video memory and system memory allow, or up to `n_ctx_max` when the setting
`ctx_auto` is off. See [model tuning](model-tuning.md).

When a conversation of more than four messages (not counting the system prompt) no longer fits, the server summarises its older
part for this request and keeps the recent part. A shorter one that does not fit is a `413`. Your copy of the conversation is not
changed. To avoid doing this again every turn, shorten your copy when you see the header.

### Extra fields of a message

| Field | What it does |
|---|---|
| `untrusted_spans` | `[[start, end], ...]`: character ranges of `content` that came from elsewhere, such as a web page. Control tokens in them count as plain text. |
| `origin` | `"tool"` or `"client"`: the user did not write this message. It is not used to look up memories, and not saved as the user's words. |
| `user_spans` | `[[start, end], ...]`: the only parts of a mixed `user` message the user wrote. Works like `origin` for the rest. |
| `again` | `true` on the last `user` message when it was sent before, for a reply made anew. Memory does not learn from it twice. |
| `turns` | Names of the messages answered now, on the last `user` message. A client that stores its chats with `PUT /api/conversations/{id}` gives each `user` message there the same name as `turn`; memory then finds it in the stored chat. Up to 20 texts of letters, digits, `.`, `_` and `-`, each up to 40 characters; anything else is ignored. |

### Images and audio

Send `content` as a list of parts:

```json
[
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]
```

**Images** need a model that reads them, see [Managing models](managing-models.md).

- PNG, JPEG, WebP, GIF, BMP, TIFF and AVIF, up to 50 megapixels each.
- A request may have up to 64 images with 800 megapixels in all.
- An `http` or `https` address works too. The server fetches it, up to 25 MB, under the [network rules](network.md).

**Audio** needs a model that hears it, such as Qwen3-ASR. It can write down the clip or answer questions about it.

```json
{"type": "input_audio", "input_audio": {"data": "BASE64", "format": "wav"}}
```

- From 0.1 seconds to 10 minutes, up to 50 MB.
- WAV always works. MP3, FLAC, OGG and others need the [voice extra](install.md#extras) for a GGUF model.

If the loaded model cannot take an image or clip and you did not name a model, LocaLM looks for an installed one that can.
Otherwise the request is a `400`.

### Structured output

`response_format` makes the reply valid JSON:

```json
{"response_format": {"type": "json_schema", "json_schema": {"name": "city", "strict": true, "schema": {
  "type": "object",
  "properties": {"name": {"type": "string"}, "population": {"type": "integer"}},
  "required": ["name", "population"]}}}}
```

| `type` | The reply is |
|---|---|
| `text` | not limited |
| `json_object` | one JSON object |
| `json_schema` | JSON that fits the schema. The [Ollama page](ollama-api.md#json-output) lists the keywords it can use. |

- With `"strict": true`, a keyword that cannot be enforced (such as `pattern`) is a `400`. Without it, that keyword is left out
  and the rest is enforced.
- A keyword that decides the shape, such as `type` or `properties`, is never left out. If it cannot be used, the request is a
  `400` in both cases.
- A reasoning model answers without reasoning, unless you send `enable_thinking: true`. Its reasoning is then limited to 1900
  characters.
- With `tools` and `tool_choice: "auto"`, the reply is either calls or the JSON. With a forced call, the format does not apply.
- It cannot be combined with `grammar`, and a model that cannot apply grammars answers `400`.

### Tool calling

`tools` takes OpenAI function tools and works with any chat model:

```json
{
  "model": "MODEL",
  "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}]
}
```

The calls come back in `message.tool_calls`, with `finish_reason` `"tool_calls"`. A stream sends each call whole, in one
`delta.tool_calls` entry. A reply can have text before its calls, and more than one call.

Send the assistant message with its `tool_calls` back, followed by one `tool` message per result.

| `tool_choice` | The model |
|---|---|
| `auto` (default) | decides. Some models never call; use `required` for them. |
| `none` | does not see the tools |
| `required` | makes one or more calls |
| `{"type": "function", "function": {"name": "..."}}` | calls this function |

- `parallel_tool_calls: false` limits the reply to one call.
- At most 64 tools, with parameter schemas of 64 KB together. Names have 1 to 64 letters, digits, `_`, `-` or `.`.
- The arguments follow the `parameters` schema. A keyword that cannot be enforced is left out.
- A model whose chat template teaches Qwen's or Gemma 4's form of calls (`tool_format` is `qwen3_coder_xml` or `gemma4`) is
  asked for calls in that form, so code and quotes arrive as the model wrote them. Every other model is asked for JSON. Your
  program sees no difference.
- Such a model is asked for JSON too when its form cannot carry one of the tools: its parameters are not one
  object, or the schema holds a mark of the form (`</parameter>`, `<|"|>`). With Qwen's form also when a parameter's
  name has other characters than letters, digits, `_`, `-` and `.`.
- **Unfinished arguments.** A model can break a call, for example with a quote it did not escape, or reach the limit inside
  one. The call then comes with `arguments` as far as they were written, which do not parse as a JSON object, and the reply
  ends with it (`finish_reason` `"tool_calls"`, or `"length"` at the limit). A program that sees this can answer with a `tool`
  message that says so; the model then writes the call again.
- A reply ends at the 8th identical call, at 64 calls, and when it writes blanks or one short piece (at most 16 characters)
  over and over for 4096 characters. The calls up to there are sent; a reply that ends this way without a call has
  `finish_reason` `"length"`.
- With a forced call the model does not reason first.
- `stop` applies to the text, not to calls. A call after a stop sequence is dropped.
- A call to a function you did not offer stays in the text.
- `tools` cannot be combined with `grammar` (`400`).
- A model that cannot apply grammars still works with `auto`. `required` and a named function are a `400`.
- An old llama.cpp build refuses `auto`. Run `localm setup-llama` to replace it.

### Grammars

`grammar` limits the reply to a GBNF grammar, on models that support it.

`grammar_lazy: true` leaves the reply free until it matches one of `grammar_triggers`, a list of patterns. It needs both
`grammar` and `grammar_triggers`.

If a lazy grammar (or a tool call with `auto`) could not be applied, the reply is made without it and has
`"localm_grammar": "dropped"` at its top level, or in the last chunk of a stream. No such field means the grammar was
applied. A grammar that is not lazy makes the request fail instead. If the fault was in llama.cpp, that model refuses grammars
until LocaLM restarts.

### Optional samplers

These are off unless a request sets them. They have the names and values of llama.cpp's server. They also work on
`/v1/completions`, `/v1/responses` and `/v1/messages`.

| Field that switches it on | What it does | Goes with (default) |
|---|---|---|
| `dry_multiplier` above 0 | DRY: stops repeated phrases | `dry_base` (1.75; less than 1 counts as 1.75), `dry_allowed_length` (2), `dry_penalty_last_n` (64; -1 for all), `dry_sequence_breakers` (newline, `:`, `"`, `*`) |
| `xtc_probability` above 0 | XTC: sometimes skips the most likely words | `xtc_threshold` (0.1; above 0.5 switches it off) |
| `typical_p` below 1 | Keeps words of ordinary likelihood | |
| `top_n_sigma` above 0 | Keeps words close to the most likely one | |
| `dynatemp_range` above 0 | Varies the temperature by this much | `dynatemp_exponent` (1) |
| `adaptive_target` from 0 | Prefers words near a chosen likelihood | `adaptive_decay` (0.9) |
| `mirostat` 1 or 2 | Keeps the surprise of the text steady | `mirostat_tau` (5), `mirostat_eta` (0.1) |

- GGUF models can use all of them. A Hugging Face model can use `typical_p`, an ExLlama or diffusion model none. A field the
  model cannot use is a `400`.
- DRY needs a llama.cpp build that `localm setup-llama` installed.
- At temperature 0 only DRY has an effect. With a grammar, DRY looks at the reply only.
- The other fields of a sampler that is off are not checked.
- Mirostat replaces `top_k`, `top_p` and `min_p`. Together with XTC, `typical_p`, `top_n_sigma`, `dynatemp_range` or
  `adaptive_target` it is a `400`.

`sampler_options`, only on `/v1/chat/completions`, has three switches:

- `{"use_saved": true}` adds the samplers saved in Settings, which otherwise apply only to LocaLM's own chat. They are left out
  for coding requests and for a fixed answer format.
- `{"skip_unsupported": true}` leaves out what the model cannot use, instead of a `400`.
- `use_saved` also brings the setting **Thinking**, if the request does not say itself whether the model thinks.
  `{"saved_thinking": false}` leaves that setting out: the model then does what it does by itself.

If another LocaLM answers, its saved values count. The header `X-Localm-Samplers` says what happened, for `min_p` too:

```json
{"used": ["dry"], "skipped": {"xtc": "temperature"}}
```

| Reason in `skipped` | Meaning |
|---|---|
| `temperature` | No effect at temperature 0 |
| `mirostat` or another sampler | Cannot run beside it |
| a field name | The value of this field switches the sampler off |
| `coding`, `format` | A saved value, left out for such a request |
| `model`, `runtime` | The model or the installed llama.cpp cannot use it |
| `peer` | Another LocaLM answered that is too old to know it |

Streams of `/v1/messages`, `/v1/responses` and Ollama that opened early have the same in `localm_samplers`, in their last
object.

### Log probabilities

`logprobs: true` adds the log probability of each token to `choices[0].logprobs.content`. `top_logprobs` adds that many
alternatives, the most likely first:

```json
{"token": " blue", "logprob": -0.12, "bytes": [32, 98, 108, 117, 101],
 "top_logprobs": [{"token": " blue", "logprob": -0.12, "bytes": [32, 98, 108, 117, 101]},
                  {"token": " red", "logprob": -2.31, "bytes": [32, 114, 101, 100]}]}
```

- The values are the model's own, before temperature, penalties, other samplers and grammars. The chosen token can therefore
  rank below others.
- Only tokens of the answer are listed, not those of reasoning or tool calls.
- A character spread over several tokens shows as U+FFFD in `token`. Join `bytes` to get it.
- `-9999.0` means too unlikely to measure.
- Only GGUF models can do this. Others answer `400`, as does a stream that a plugin rewrites. If a plugin rewrote a reply that is
  not streamed, `logprobs` is `null`.
- It slows down writing, most with small models.

### Drafting in the usage

With drafting on (the settings `mtp_enabled` or `spec_source`), the usage has `speculation`, and `mtp` for Multi-Token
Prediction:

```json
{"speculation": {"source": "ngram", "state": "on", "drafted": 96, "accepted": 71, "paused_steps": 0, "reason": null}}
```

`drafted` and `accepted` count tokens. `paused_steps` counts steps without drafting because it was slower. `source` is `mtp`,
`ngram` or `draft`.

| `state` | Meaning |
|---|---|
| `on` | The reply used drafting. `reason` is `draft-on-cpu` when the draft model runs on the processor. |
| `paused` | Drafting was slower than writing normally, most of the time |
| `stopped` | It stopped partway. `reason` says why. |
| `off` | Not possible for this reply. `reason` is `image` or `audio`. |
| `idle` | Nothing was drafted, for example in a short reply. `not-paying`: it would have been slower. |
| `unavailable` | The model cannot do it. `reason` says why. |

Reasons for `unavailable`:

| `reason` | Meaning |
|---|---|
| `rewind-unsupported` | The model's cache cannot take back a rejected draft |
| `ngram-cannot-pay`, `draft-cannot-pay` | Measured as too slow to help |
| `draft-model-missing`, `draft-not-gguf`, `draft-load-failed`, `draft-context-refused` | The draft model could not be loaded |
| `draft-unsupported-role`, `draft-vocab-mismatch`, `draft-rewind-unsupported` | The draft model does not suit this model |

## More text endpoints

### `POST /v1/completions`

Scope: `chat`. The model continues `prompt` as it is, without chat template, system prompt or changes by plugins:

```json
{"model": "MODEL", "prompt": "def add(a, b):", "max_tokens": 64}
```

The text is in `choices[0].text`. Works with GGUF, Transformers, EXL2 and EXL3 models; others answer `400`.

| Field | Notes |
|---|---|
| `prompt` | A string, or a list with exactly one string |
| `echo` | `true` puts the prompt in front of the reply |
| `logprobs` | 0 to 20, GGUF only. Returns `tokens`, `token_logprobs`, `top_logprobs` and `text_offset` for the reply. |
| `max_tokens`, `no_reply_limit`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `cache_prompt`, `load_model`, `stream`, `stream_options` | As on chat |
| `grammar`, `grammar_lazy`, `grammar_triggers`, [optional samplers](#optional-samplers) | As on chat |

- `tools`, `response_format`, `chat_template_kwargs` and the other fields for [choosing a model](#which-model-answers) are ignored.
- These are a `400` that names the field: more than one prompt, token ids as prompt, `n` other than 1, `best_of` other than 1,
  a `logit_bias` that is not empty, `suffix`, and `echo` together with `logprobs`.

### `POST /v1/messages`

Scope: `chat`. Anthropic's Messages API. Point an Anthropic client at `http://127.0.0.1:8642`, without `/v1`:

```bash
curl http://127.0.0.1:8642/v1/messages \
  -H "Content-Type: application/json" -H "x-api-key: KEY" \
  -d '{"model": "MODEL", "max_tokens": 200, "messages": [{"role": "user", "content": "Say hello."}]}'
```

```json
{"id": "msg_...", "type": "message", "role": "assistant", "model": "MODEL",
 "content": [{"type": "text", "text": "Hello!"}],
 "stop_reason": "end_turn", "stop_sequence": null,
 "usage": {"input_tokens": 12, "output_tokens": 3, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}
```

It works like chat for long conversations, tools and response headers. Of the fields for
[choosing a model](#which-model-answers) only `load_model` has an effect here. `anthropic-version` and `anthropic-beta` are not needed.

| Field | Notes |
|---|---|
| `max_tokens` | Required |
| `messages` | Roles `user`, `assistant` and `system`. Blocks: `text`, `image` (`base64` or `url`), `tool_use`, `tool_result`. Earlier `thinking` blocks are dropped. Turns of the same role in a row are joined. |
| `system` | A string or a list of text blocks |
| `stop_sequences`, `temperature`, `top_p`, `top_k` | Applied |
| `tools`, `tool_choice` | Your own tools, as in [Tool calling](#tool-calling). `auto`, `any`, `tool`, `none`, and `disable_parallel_tool_use`. |
| `thinking` | `enabled` (or `adaptive`, `between_tools`) returns the reasoning as a `thinking` block with an empty `signature`. Without it the model does not reason. `budget_tokens` has no effect. |
| `output_config` | A `format` of type `json_schema` limits the reply, like a strict [`response_format`](#structured-output). `effort` has no effect. |
| `stream` | Anthropic's events, see below |
| `cache_prompt`, `load_model`, [optional samplers](#optional-samplers) | LocaLM's own fields, as on chat |
| `metadata`, `service_tier`, `cache_control`, `inference_geo` | Accepted, no effect |

These are a `400`: `mcp_servers`, `container`, Anthropic's own tools (web search, code execution), and other block types such as
documents.

`stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` or `tool_use`.

A stream sends `message_start`, `ping`, the content blocks, `message_delta` and `message_stop`. `message_start` says 0 input
tokens; `message_delta` has the real numbers. A tool call's input comes in one `input_json_delta`. A generation that fails ends
with an `error` event.

A tool call the model broke is never sent as `tool_use`: the request ends with an error that names the tool, status `500` or an
`error` event. A call that `max_tokens` cut is left out.

Errors use Anthropic's shape:

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

The `type` follows the status: `authentication_error` (401), `permission_error` (403), `not_found_error` (404),
`request_too_large` (413), `rate_limit_error` (429) and `overloaded_error` (503, 529). Every other 4xx is
`invalid_request_error`, and anything else is `api_error`.

### `POST /v1/messages/count_tokens`

Scope: `chat`. Counts the tokens of a `/v1/messages` request, tools included. `max_tokens` is not needed.

```json
{"input_tokens": 512, "localm_exact": true}
```

- `localm_exact` is `false` when the number is an estimate, because the model is not loaded or stayed busy for 30 seconds.
- A model you name is loaded if necessary, not with `load_model: false`. Without a name, only models that are already loaded are used.

### `POST /v1/responses`

Scope: `chat`. OpenAI's Responses API, with the address `http://127.0.0.1:8642/v1`:

```bash
curl http://127.0.0.1:8642/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "MODEL", "input": "Say hello."}'
```

The reply has `status` and a list `output`, whose items are of type `message`, `function_call` or `reasoning`. It works like
chat for long conversations, tools, choosing a model and response headers.

| Field | Notes |
|---|---|
| `input` | A string or a list of items: messages, `function_call`, `function_call_output`. `reasoning` items are dropped. |
| content of a message | `input_text`, `output_text`, `input_image` with an `image_url`, `input_audio` |
| `instructions` | A system message for this request only |
| `tools`, `tool_choice`, `parallel_tool_calls` | Function tools, as in [Tool calling](#tool-calling), and groups of them, see below |
| `text.format` | `text`, `json_object` or `json_schema`, as [`response_format`](#structured-output) |
| `max_output_tokens`, `temperature`, `top_p` | Applied |
| `reasoning.effort` | `none` turns reasoning off. Others change nothing. The reasoning comes back in full; its `summary` is empty. |
| `previous_response_id` | Continues an earlier response, see below |
| `store` | `false`: do not keep this response |
| `stream` | OpenAI's events, each with a `sequence_number` |
| `include` | `message.output_text.logprobs` adds [log probabilities](#log-probabilities). `reasoning.encrypted_content` and entries for built-in tools have no effect. |
| `top_logprobs` | 0 to 20 alternatives per token, with that `include` |
| `truncation` | `auto` or `disabled`. A long conversation is summarised either way. |
| `metadata` | Returned as sent |
| `user`, `prompt_cache_key`, `safety_identifier`, `service_tier`, `max_tool_calls` | Accepted, no effect |

These LocaLM fields work as on chat: `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`,
`stop`, `cache_prompt`, `chat_template_kwargs`, `grammar` with its two companions, the [optional samplers](#optional-samplers),
`pin_model`, `required_capabilities`, `min_context`, `context_reserve` and `load_model`. Other unknown fields have no effect.

These are a `400` that names the field: `background`, `conversation`, `prompt`, `text.verbosity` other than `medium`,
`input_file` and `item_reference`, tools of another type than below, and any other `include`.

**Groups of tools.** Programs such as Codex send some functions in a group: a tool with `"type": "namespace"`, a `name` and
its functions in `tools`. The model sees each as a function named `<group>__<name>`. A call of one comes back as your program
knows it, with the group in `namespace` and the function in `name`. `tool_choice` and earlier calls name them the same way.

- A joined name over 64 characters is shortened for the model.
- Each function of a group counts towards the 64 tools of a request.
- A `function_call_output` that has a `name` but no `call_id` answers no call. The model gets it as a tool result with
  that name.

**Tools that are left out.** `web_search`, `file_search`, `code_interpreter`, `image_generation` and `mcp` run on OpenAI's
servers, not in LocaLM. They are left out and the request goes on without them, and so is `tool_search`, the search for
further tools. `tools` in the response lists the ones that were offered to the model.

**Stored responses.** Responses are kept in memory only, for `previous_response_id`:

- They last an hour, and are lost when the server restarts.
- Only the key that made one can continue it.
- There is room for 256 responses and 64 MB. After that the oldest ones go, starting with the key that has the most.
- A response too large to keep comes back with `"store": false`.
- They cannot be read, listed or deleted through the API.

In a stream, the last event is `response.completed`, `response.incomplete` when the token limit was reached, or
`response.failed`. A function call comes whole in one `response.function_call_arguments.delta`.

Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`. The types are `authentication_error` (401),
`permission_error` (403) and `not_found_error` (404, also for an unknown `previous_response_id`). Every other 4xx is
`invalid_request_error`, and anything else is `server_error`.

### `POST /v1/embeddings`

Any valid key. Turns text into vectors, for search and comparison.

```json
{"model": "MODEL", "input": ["text one", "text two"]}
```

```json
{"object": "list", "model": "MODEL",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.01, -0.02]}, {"object": "embedding", "index": 1, "embedding": [0.03, 0.01]}],
 "usage": {"prompt_tokens": 6, "total_tokens": 6}}
```

- `encoding_format` is `float` (default) or `base64` (little-endian 32-bit numbers).
- With an embedding model, the token counts are an estimate.
- If you name a GGUF chat model, LocaLM's embedding model answers. `model` in the reply names it, and the headers
  `x-localm-embedding-model` and `x-localm-requested-model` name both. A Hugging Face chat model makes the vectors itself.

| Status | Meaning |
|---|---|
| `400` | No `model` given and none is active, or the text cannot be read by the model |
| `413` | Too much for a Hugging Face model. The settings `hf_embed_max_texts` (256) and `hf_embed_max_chars` (200000) set the limit. |
| `422` | The model cannot make embeddings, or the embedding model is not installed (`localm setup-embeddings`) |
| `503` | The embedding model failed |

### `POST /v1/rerank`

Any valid key. Sorts documents by how well they answer a query. You need a reranker model, such as bge-reranker-v2-m3 or
Qwen3-Reranker as GGUF.

```json
{"model": "bge-reranker", "query": "what is a panda?",
 "documents": ["The giant panda is a bear.", {"text": "Pandas is a Python library."}],
 "top_n": 2, "return_documents": false}
```

```json
{"object": "list", "model": "bge-reranker",
 "usage": {"prompt_tokens": 61, "total_tokens": 61},
 "results": [{"index": 0, "relevance_score": 2.24}, {"index": 1, "relevance_score": -1.58}]}
```

- `index` is the position in your list. A higher score is better, but scores of different models cannot be compared.
- `top_n` keeps the best ones. `return_documents` adds `"document": {"text": "..."}` to each result.
- A document longer than the model's window is cut, and its result has `"truncated": true`.
- A model with several outputs also returns `label_scores`.
- `model` can be left out when you have one reranker. Only one is loaded at a time.

| Status | Meaning |
|---|---|
| `400` | The query is empty or too long, or several rerankers and no `model` |
| `404` | No such model, or no reranker at all |
| `422` | Not a reranker, its file is missing, no documents, or `top_n` below 1 |
| `503` | The model could not be loaded or failed |

## Speech and images

### `POST /v1/audio/transcriptions`

Scope: `voice`. Needs the voice plugin. Turns speech into text.

```bash
curl http://127.0.0.1:8642/v1/audio/transcriptions -H "Authorization: Bearer KEY" -F file=@speech.wav
```

```json
{"text": "Hello there."}
```

Send `multipart/form-data`. The audio stays in memory and is never saved.

| Field | Notes |
|---|---|
| `file` | Required, at most 25 MB: WAV, MP3, M4A, OGG, FLAC, WebM and others |
| `model` | `whisper-1`, or an installed model that hears audio. Can be left out. |
| `language` | A code such as `en`. Without it, the setting `voice_stt_language` applies, or the language is detected. |
| `prompt` | Names and terms that may occur, at most 8192 characters |
| `response_format` | `json` (default), `text`, `srt`, `vtt` or `verbose_json` |
| `temperature` | 0 to 1 |
| `timestamp_granularities[]` | `segment`, `word` or both, with `verbose_json` |
| `spare_models_in_use` | `true`: answer `503` with `Retry-After` when a model in use would have to be unloaded |

Whisper answers unless you name another model, or Whisper is not installed (`localm plugin install voice`). Another model, such
as Qwen3-ASR, differs from Whisper:

- The header `X-Localm-Transcription-Model` names it. Whisper sends no such header.
- It gives `json` and `text` only.
- Clips may last 10 minutes at most.
- `language` and `prompt` go into its instruction. A pure speech model ignores them.

A recording without speech is a `200` with an empty text.

| Status | Meaning |
|---|---|
| `400` | A bad field, an unreadable file, or `include[]`, `chunking_strategy`, `known_speaker_*` or `stream=true`, which are not supported |
| `403` | A web page of another origin sent it |
| `404` | No such model |
| `409` | Whisper's model has to be downloaded, and [network access](network.md) does not allow it |
| `413` | Too large, or too long for the model |
| `415` | Not `multipart/form-data` |
| `500` | The audio could not be decoded |
| `501` | No speech package and no model that hears audio, or it cannot decode this format |
| `502` | The transcription failed, or did not end within the reply limit |
| `503`, `504` | The speech engine could not start, or hung and was restarted |

### `POST /v1/audio/speech`

Scope: `tts`. Needs the text-to-speech plugin and a speech model:

```bash
localm pull ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF:Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf
```

```bash
curl http://127.0.0.1:8642/v1/audio/speech -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"input": "Hello there."}' -o hello.wav
```

The answer is the whole audio file. It is never saved on the server. Closing the connection stops the work.

| Field | Notes |
|---|---|
| `input` | Required, 1 to 4096 characters |
| `model` | A speech model. Without it, or with `localm`, `tts-1`, `tts-1-hd` or `gpt-4o-mini-tts`, your only one is used. With several, name one. |
| `voice` | `default`, or `NAME` for a recording `NAME.wav` in the `voices` folder of the [data folder](data.md) |
| `voice_file` | A WAV recording of the voice to imitate, at most 30 seconds and 16 MB. Needs `multipart/form-data`. Not together with a named `voice`. |
| `response_format` | `wav` (default; 16-bit mono, 24 kHz) or `pcm` (the same without a header, only for models that speak at 24 kHz) |
| `language` | A code or name, such as `en` or `english` |
| `seed` | 0 to 4294967294. The header `X-Localm-Seed` says which one was used. |

`speed` other than 1.0, `instructions`, `stream_format` other than `audio`, and the formats `mp3`, `opus`, `aac` and `flac` are a
`400`.

| Status | Meaning |
|---|---|
| `400` | A bad field, text or recording, or an unknown voice (the message lists yours) |
| `403` | A web page of another origin sent it |
| `404` | No such model |
| `409` | Cancelled |
| `413` | The recording or the request (256 KB as JSON) is too large |
| `422` | Not a speech model, or its second file (mmproj) is missing |
| `501` | The installed llama.cpp cannot speak. Run `localm setup-llama`. |
| `502`, `503`, `504` | It failed, the model could not be loaded, or it hung and was stopped |

### `POST /v1/images/generations`

Scope: `image`. Needs the image plugin, see [Make images](native-image.md).

```bash
curl http://127.0.0.1:8642/v1/images/generations -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "a lighthouse at dusk", "size": "1024x1024", "response_format": "b64_json"}'
```

```json
{"created": 1700000000, "data": [{"b64_json": "..."}]}
```

The answer comes when the image is done. `warnings` lists anything that went wrong on the way.

| Field | Notes |
|---|---|
| `prompt` | Required, up to 32000 characters |
| `n` | 1 to 4 images, made one after another |
| `size` | `WIDTHxHEIGHT`, each side 64 to 2048 and a multiple of 8. `auto` or nothing leaves it to the workflow. A workflow that cannot take a size fails and says so. |
| `response_format` | `b64_json` or `url` |
| `output_format` | `png` only |
| `model`, `quality`, `style`, `user` | Accepted, no effect. The settings choose the model. |

- **In privacy mode**, nothing is kept. The image comes as `b64_json`, and `url` is a `400`.
- **Otherwise**, every image is kept in the gallery, with its prompt in a file beside it. A key makes no difference here.
- **With a key set up**, `response_format` defaults to `url`. Fetch the address with the same key.
- **Without a key**, it defaults to `b64_json`, and `url` is a `400`.

An image is returned only when the prompt was removed from its file and, where ComfyUI's own copy has to go, that copy was
deleted. Otherwise the request is a `502` and nothing is kept.

| Status | Meaning |
|---|---|
| `400` | A bad prompt, size or format |
| `409` | Cancelled |
| `422` | `n` is not 1 to 4, or another field has the wrong type |
| `500` | In privacy mode: the image could not be deleted afterwards, so it is not returned |
| `502` | The generation failed. `detail` says why. |
| `503` | The server cannot run jobs or does not know its own address |

## Models and health

### `GET /v1/models`

Scope: `models:read`. Lists your models, without support files such as projectors and LoRAs.

```json
{"object": "list", "data": [{"id": "MODEL", "object": "model", "created": 1700000000, "owned_by": "localm",
  "loaded": true, "active": true, "vision": false, "audio_input": false}]}
```

`active` is the model that answers when a request names none. `vision` and `audio_input` are left out when the files could not be
inspected.

A key with `chat` but without `models:read` gets only the model that answers it, and `"limited": true`. So do `/v1/models/{id}` and
`/api/models`, and without that mark `/api/tags` and `/api/show`. Asked for any other name they answer `403`. Such a key can still name another
registered model in a request, and the model is loaded for it.

`GET /v1/models/{id}` returns one model, of any type. An unknown one is a `404`. It has these fields besides those above:

| Field | Meaning |
|---|---|
| `path` | The file name, without its folder |
| `source`, `revision` | Where it came from |
| `sha256`, `size_bytes` | Of the file |
| `aliases` | Its other names |
| `model_type` | Such as `llm`. `model_type_recorded` is `false` when this is only assumed. |
| `integrity` | The result of the model scan: `state`, and `verdict` (`clean`, `partial`, `findings`, `incomplete`), `severity`, `findings`, `finding_codes` (the kind of each finding), `finding_count` (all of them; the first 20 are listed), `incomplete`, `not_judged`, `scanned_at`, `acknowledged` |
| `adapters` | The LoRA adapters in use |
| `peer_route` | Set when [another LocaLM](#use-a-model-another-localm-has-loaded) answers for it |

### `GET /health`

No key needed.

```json
{"status": "ok", "model": "MODEL", "loaded": true}
```

- `loaded: false` means the model was unloaded and comes back with the next request.
- `"loading": true` means it is being loaded.
- `503` means that no model is loaded, loading or remembered.

### Load, unload and rename models

Scope: `models:write`. Send the values in the address or as a JSON body. If both are there, the address counts.

```bash
curl -X POST http://127.0.0.1:8642/v1/models/load -H "Authorization: Bearer KEY" -d '{"model": "MODEL"}'
```

| Route | Values | What it does |
|---|---|---|
| `POST /v1/models/load` | `model` | Loads a model. Without a name: the active or default one. |
| `POST /v1/models/unload` | `model`, `force`, `media` | Frees the memory of one model, or of everything |
| `POST /v1/models/rename` | `model`, `new_name` | Renames a model. It stays loaded, and what refers to it follows. The old name stops working. |

All three answer `404` for an unknown model and `400` for a field they do not know. Loading is a `503` when there is no model to
load.

**The answer of load:**

```json
{"status": "loaded", "model": "MODEL", "gpu_layers_offloaded": 24, "gpu_layers_total": 32, "degraded": true}
```

`status` can also be `already_loaded` or `peer_routed`. The other fields come with GGUF models:

| Field | Meaning |
|---|---|
| `gpu_layers_offloaded`, `gpu_layers_total` | How much of the model is on the graphics card |
| `degraded` | `true` when a part is not. The model works, but slower. |
| `moe_cpu_layers`, `moe_ram_read_bytes` | Layers whose experts are in system memory, and how much is read there |
| `held_by` | `{"port", "model"}` of another LocaLM on this computer that holds the graphics card, when that is why layers are not on it |
| `parallel_slots` | How many requests it answers at once, when more than one |
| `adapters` | The LoRA adapters applied |
| `use_mmap`, `mmap`, `mmap_from_disk`, `mmap_cpu_from_disk` | How the file is read (memory mapping) |
| `mmap_note`, `mmap_ram_short`, `mmap_read_beyond_ram`, `mmap_read_failed` | Only there when something is worth knowing, mostly that system memory is short |
| `mmap_cpu_read_bytes`, `mmap_ram_available_bytes`, `mmap_headroom_bytes` | The sizes behind that warning |

**The answer of unload.** Without `model`, everything is unloaded, also the embedding, reranker and speech models and idle media
programs (`media=false` leaves those):

```json
{"status": "in_use", "model": "none", "unloaded_models": [], "unloaded_other": [],
 "embedder_unloaded": false, "skipped_in_use": ["MODEL"],
 "confirm_required": {"MODEL": "1 other active request"}}
```

| Field | Meaning |
|---|---|
| `status` | `unloaded`, `already_unloaded`, or `in_use` when nothing could be freed |
| `unloaded_models`, `unloaded_other` | What was freed |
| `embedder_unloaded` | Whether an embedding, reranker or speech model was |
| `skipped_in_use`, `confirm_required` | What is still loaded, and who uses it |
| `media_left_running` | Media programs still running: `busy`, or `failed` when they could not be stopped |

With `model`, `status` is `unloaded` (with `was_active`), `already_unloaded`, `confirm_required` (a chat model in use, with
`detail`) or `in_use` (another kind of model in use).

- Only `unloaded` and `already_unloaded` mean the model is gone.
- A model in use gets a moment to finish and then stays loaded. `force=true` unloads it anyway and cuts off its replies. It
  does not stop a media program that is running a job.
- `vram_freed`, `vram_before_bytes` and `vram_after_bytes` show the effect. `vram_reading_uncertain` with `vram_note` says
  when these numbers cannot be trusted.
- The next request for an unloaded model loads it again.

**The answer of rename** has `new_name` as LocaLM stored it, and `notes`. A name that is taken is a `409`.

## Stop and restart the server

Scope: `config:write`.

| Route | What it does |
|---|---|
| `POST /v1/server/restart` | Unloads all models and restarts on the same port. Returns `{"restarting": true}`. |
| `POST /v1/server/shutdown` | Unloads all models and ends. Returns `{"stopping": true}`. `wait_s` and `exit_wait_s` are the seconds it may still need. |
| `GET /v1/server/saving` | Files the [app window](native-app.md) is saving: `{"count", "failed"}`. Any valid key; `config:write` also gets their names in `files`. |
| `POST /v1/server/saving/cancel` | Cancels those and removes the partial files |

Both answer at once and act a moment later. They do not wait for files being saved, so look at `saving` first.

## Settings

Reading needs `config:read`, changing needs `config:write`.

| Route | What it does |
|---|---|
| `GET /v1/config` | All settings and some values of the running server. With `chat` but without `config:read`: only what a chat needs, such as the context size and the session mode, and `"limited": true`. |
| `PATCH /v1/config` | Changes settings |
| `GET /v1/config/schema` | What each setting is: label, help, type, limits, value. Returns `{"fields": [...]}`. |
| `GET /v1/media/config` | The settings of images, music and video |
| `POST /v1/media/config/{name}` | Changes them, for `image`, `music` or `video` |
| `GET /v1/tts/config`, `POST /v1/tts/config` | The settings of the text-to-speech plugin |
| `GET /v1/plugins/settings` | The settings that other active plugins add |
| `POST /v1/plugins/{name}/settings` | Changes them |
| `GET /v1/comfy/status` | Is ComfyUI running: `alive`, `launched_by_localm`, and `port_held` when another program has its port |
| `POST /v1/comfy/stop`, `POST /v1/comfy/restart` | Stops or restarts it. Returns `ok` and `message`. |

### Read and change settings

```bash
curl -X PATCH http://127.0.0.1:8642/v1/config \
  -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"temperature": 0.7}'
```

A change is saved at once, and the answer is the whole configuration. Settings of the engine, such as context size and GPU
layers, apply when a model loads next. [All settings](settings.md) lists the names.

`GET` adds these read-only values. `PATCH` ignores them, so you can send back what you read:

| Value | Meaning |
|---|---|
| `effective_mode`, `effective_chat_mode`, `effective_coder_mode` | The session mode in force for the server, chat and coder |
| `effective_net_mode`, `net_mode_from_env` | The network mode in force, and whether `LOCALM_NET_MODE` sets it. Owner only. |
| `effective_ctx_max`, `effective_ctx_model`, `effective_ctx_model_key` | The largest context window now, and the model it is for. `?refresh=1` measures again. |
| `tool_format`, `tool_call_markers` | How the loaded model writes tool calls: `json`, `qwen3_coder_xml`, `harmony`, `llama3_json`, `kimi_k2` or `gemma4`, and the texts around a call |
| `chat_template_reasoning` | Whether the model can reason, or `null` if unknown |
| `sampler_start` | The values an optional sampler starts with in Settings |
| `instance_id`, `instance_port` | This installation, and the port in use |

If changing `embedding_model` would make existing Knowledge collections unusable, nothing is changed at first. You get
`{"needs_confirm": true, "model", "collections", "note"}`. Send the request again with `"confirm": true`. The answer has
`warnings` when a value was saved but may not work.

| Status | Meaning |
|---|---|
| `400` | An unknown setting, a bad value, a model your Claude or OpenAI key does not have, or `require_auth` while no key exists |
| `403` | A setting only the owner may change, or a reviewer that would use the owner's Claude or OpenAI key |
| `409` | The settings file or the file with saved keys cannot be read |
| `500` | The file with saved keys could not be written |
| `504` | Saving took too long |

The routes for media, text-to-speech and plugins use the same codes. `404` means no such plugin. An empty value removes a
plugin's own value, so the general one applies.

### Settings only the owner can change

These settings widen a trust boundary. Only the owner sees and changes them:

| Area | Settings |
|---|---|
| Keys and tokens | `hf_token`, `civitai_api_key`, `anthropic_api_key`, `openai_api_key`, `tavily_api_key`, `exa_api_key`, `keenable_api_key`, `brave_search_api_key` |
| Server | `bind_host`, `allowed_hosts`, `cors_origins`, `require_auth`, `tls_enabled`, `tls_cert`, `tls_key`, `metrics_enabled` |
| Network | `net_mode`, `net_allow`, `net_deny`, `net_allow_private`, `net_allow_model_downloads`, `net_search_url`, `web_search_services`, `credential_redirects`, `allow_network_drives` |
| Privacy | `mode`, `chat_mode`, `coder_mode`, `privacy_keep`, `keep_diagnostics`, `memory_recall_in_privacy`, `memory_recall_in_privacy_chat`, `memory_recall_in_privacy_coder`, `temp_location` |
| Models | `hf_trust_remote_code`, `embedding_model`, `spec_draft_model`, `binary_dir`, `llama_runtime_pin`, `llama_runtime_history` |
| Coder | `coder_reviewer`, `coder_reviewer_model`, `coder_anthropic_model`, `coder_openai_model`, `coder_unattended_network`, `coder_untrusted_provenance`, `coder_background_servers`, `coder_schedules`, `coder_tests_while_working`, `coder_tests_at_end`, `coder_background_jobs_per_run`, `coder_background_jobs_per_server` |
| Browser | `browser_enabled`, `browser_engine`, `browser_allow`, `browser_deny`, `browser_custom_domain_rules` |
| Knowledge | `rag_allowed_roots`, `rag_denied_roots`, `rag_indexing_mode` |
| ComfyUI | `comfy_api_url`, `comfy_launch_cmd`, `comfy_workdir`, `comfy_output_dir` |
| Page | `gui_preview_enabled`, `gui_preview_owner_only`, `gui_proxy_remote_images`, `canvas_allow_navigation`, `settings_view`, `settings_custom`, `settings_help` |
| Updates and reports | `update_url`, `update_token`, `update_allow_prerelease`, `update_ignore_net_policy`, `bugreport_upload_url`, `bugreport_upload_token` |

Two further keys, `plugins` and `plugins_enabled`, can be changed here only by the owner. Use the plugin routes for them.
Both can be read; of `plugins`, a key that is not the owner's gets only the values that a settings field describes and that
are neither owner-only nor secret.

No answer holds the value of a plugin's secret setting, the owner's included. The block of a plugin that is not loaded is
left out, except the picture, music, video and speech blocks. Changing `plugins` merges at every depth: what you do not
send stays, and `null` removes a plugin's block or one of its values.

The eight keys of the first row are kept in a file of their own. `update_token` and `bugreport_upload_token` are in `config.json`
with the other settings.

## Keys and sign-in

### Keys for programs and people

Scope: `keys:admin`.

| Route | What it does |
|---|---|
| `GET /v1/keys` | Lists the keys, never their values |
| `POST /v1/keys` | Makes a key |
| `PATCH /v1/keys/{key_id}` | Lets a key chat with `{"chat": true}`, or stops it with `false`. Or changes its `name`, its `scopes` (the whole list; with `scopes_before` only if it still holds just those) and its expiry (`expires_in` seconds, or `"expires": null` for never), or whose `memory` it uses, or `fs_access`, `rag_roots` (`[]` for the general rule; with `rag_roots_before` only if it still has just those) and `owner_provider_keys`. When it loses a scope other than `chat` or reaches less than before, what runs under it ends. Owner or `admin` only. |
| `DELETE /v1/keys/{key_id}` | Removes a key. With `?forget=true` also what its own memory holds. |
| `GET /v1/keys/{key_id}/memory` | How many `entries` the key's own memory holds. Owner or `admin` only. |
| `DELETE /v1/keys/{key_id}/memory` | Deletes them for good. Owner or `admin` only. |
| `DELETE /v1/keys/{key_id}/provider-keys` | Deletes the Claude and OpenAI keys this key saved for itself. Owner only. |

```bash
curl -X POST http://127.0.0.1:8642/v1/keys \
  -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"name": "editor", "scopes": ["chat", "models:read"], "expires_in": 2592000}'
```

The answer has the new key in `key`. It is shown only this once.

| Field | Notes |
|---|---|
| `name`, `scopes` | The scopes are a list. An unknown one is a `400` that suggests the closest. |
| `expires_in`, `expires` | Seconds from now, or a Unix time. Without either the key does not expire. |
| `fs_access` | `host` lets the key browse this computer's files. Default `none`. |
| `rag_roots` | The only folders the key may add files to Knowledge from |
| `owner_provider_keys` | `true` lets it use your Claude and OpenAI keys, at your cost |
| `memory` | `own` (default) gives the key a [memory](memory.md) of its own, `owner` lets it use yours. Owner or `admin` only. |

- Only the owner can grant `admin`, `plugins:admin`, `keys:admin`, `config:write`, `coder:full`, `fs_access` and `rag_roots`. In
  open mode these are refused too, so make an owner key first.
- Another key can only grant scopes it has itself.
- The first key made from the local page also makes an owner key and signs that browser in. The answer then has
  `owner_key_created`.
- `warnings` says when a scope belongs to a plugin that is not ready.
- `can_chat` in the answer says whether the key can chat. An empty list of scopes makes a key that cannot.

`GET /v1/keys` returns `keys`, `presets`, `is_owner`, `may_grant_owner_keys` and `owner_key_warning` (the key file is there but
empty). Each key has `id`, `name`, `scopes`, `can_chat`, `created`, `expires`, `last_used`, `fs_access`, `rag_roots`,
`owner_provider_keys` and `own_provider_keys` (the providers it saved a key for).

**Letting a key chat** changes nothing else about it. It counts from the key's next request on, also in a browser that is signed in
with the key. A reply that is being written is finished. The answer has `id`, `scopes` and `can_chat`. A key with `admin` can always
chat, so stopping it is a `400`.

**Removing a key** also ends what it runs: browser sessions, coder sessions, running jobs and open streams. The answer lists its
`jobs` with `cancelled` and `ended`. An update of llama.cpp or ComfyUI and the removal of a model run to their end. A key that
was removed in a terminal, or expired, is noticed within about five seconds.

| Status | Meaning |
|---|---|
| `400` | A field has the wrong type |
| `403` | You may not grant this |
| `404` | No such key |
| `409` | The key file cannot be read, or this is the last key of a server that is open to the network |

### The owner key

Scope: `admin`.

| Route | What it does |
|---|---|
| `POST /api/auth/key/rotate` | Makes a new owner key, or sets the one in `{"key": "..."}` |
| `POST /api/auth/key/clear` | Removes the owner key and every other key, and signs out every browser |

**rotate** returns `rotated`, `key` (shown once), `active` and `warnings`. `active` is `false` when the server still uses another
key, for example the one in `LOCALM_API_KEY`. Browsers stay signed in. If somebody else had the key, use `localm key recover`
in a terminal or send `"sign_out": true` too: both sign them out, and `signed_out` is how many (`null`: nobody, try again). A key that is too short or has unusual characters is a `400`.

**clear** returns `cleared`, `warnings` and `still_protected`. `cleared` is `true` only if all keys and sessions are gone.
`still_protected` is `null` when the server is now open, `"key"` when a key is left, for example the one in `LOCALM_API_KEY`, or
`"require_auth"`. On a server open to the network the answer is a `409`, unless `LOCALM_API_KEY` is set.

If `require_auth` is on, removing the last key locks everybody out. An optional body of **clear** prevents that:

| Body | What happens |
|---|---|
| `{"last_key": "ask"}` | Answers `409` and removes nothing. The header `X-Localm-Last-Key` names what demands a key: `setting` or `environment` (`LOCALM_REQUIRE_AUTH`). |
| `{"last_key": "open"}` | Also turns the setting off. If the environment demands a key, it is refused as above. |

`DELETE /v1/keys/{key_id}?last_key=ask` asks in the same way before the last named key goes.

### Sign in and out

The web page signs in with a cookie. These routes need no key:

| Route | What it does |
|---|---|
| `GET /api/session` | `authed`, `scopes`, `required` (is a key needed), `csrf`, `session_mode`, and `config_unreadable` |
| `POST /api/session` | Signs in with `{"key": "..."}` and sets the cookie. Returns `authed`, `scopes` and `csrf`. |
| `POST /api/session/logout` | Signs out. `warnings` says when the server could not end the session. |

With the cookie, send `csrf` as the header `X-CSRF-Token` on every request that changes something. Without it the answer is a
`403`.

Signing in answers `401` for a wrong key and `503` when the session could not be stored. In open mode there is nothing to sign
in to: `400` from the local page, `403` from elsewhere.

## Plugins

Scope: `plugins:read` for the list, `plugins:admin` for the rest. [Using plugins](using-plugins.md) explains the terms.

| Route | What it does | Returns |
|---|---|---|
| `GET /api/plugins` | Lists all plugins | `plugins`, `errors`, `suggest_plugins`, `auto_install_plugin_deps` |
| `POST /api/plugins/{name}/install` | Installs and enables one | `status`, `name`, `enabled`, `note`, `detail` |
| `POST /api/plugins/{name}/uninstall` | Removes it. `?delete_data=true` also deletes its data. | `status`, `name`, `left_in_place`, `detail` |
| `POST /api/plugins/{name}/enable`, `.../disable` | Switches it on or off | `status`, `name` |
| `POST /api/plugins/{name}/refresh` | Repairs an old installed copy of a built-in plugin. Does not reload code. `404` for a plugin of your own. | `refreshed` or `up-to-date` |
| `POST /api/plugins/refresh` | The same for all built-in plugins | `status`, `refreshed`, `failed` |
| `POST /api/plugins/install-external` | Installs your own from a folder: `{"source": "PATH", "force": false}` | `status`, `name`, `version`, `enabled`, `note` |
| `POST /api/plugins/{name}/install-deps` | Installs the Python packages it needs | `status`, `missing`, `lines` |
| `GET /api/plugins/{name}/install-deps/events` | Follows that installation | [Events](#follow-an-installation) |

- After an install, `enabled` is `false` when another plugin it needs is missing. `detail` says which.
- A plugin from a folder is loaded the next time you get the list.
- Reading the list also takes over changes made in a terminal.

Each plugin in the list has:

- **State:** `installed`, `enabled`, `active`, `available`, `loaded`, `error`, `builtin`, `protected`
- **What it is:** `name`, `version`, `description`, `scope`, `label`, `icon`, `group`, `tab`, `commands`, `tool_exports`
- **What it needs:** `requires`, `requires_extras`, `missing_requires`, `missing_deps`, `extra`, `not_runnable_reason`
- **For the page:** `client_entry`, `assets_base`

| Status | Meaning |
|---|---|
| `400` | The install, uninstall or switch failed, or the folder has no `plugin.toml` |
| `403` | On a server open to the network: installing packages without the owner key, or from a folder without file access |
| `404` | No such plugin |
| `409` | It is not installed, or it is the chat plugin, which cannot be switched off |
| `500` | Files or settings could not be read or written |

### Follow an installation

The `events` routes for plugin and model packages send server-sent events, from the beginning:

```text
data: {"type": "log", "line": "..."}
data: {"type": "end", "ok": true, "installed": [...], "failed": [...], "error": ""}
```

They are a `404` when nothing was installed.

## Running operations

Downloads, image generation, indexing and similar work run in the background. The request that starts one returns a `job_id`.
Any valid key can use these routes, but sees only the operations it started. The owner sees all.

| Route | What it does |
|---|---|
| `GET /api/activity` | Lists what runs, and what finished in the last hour or so |
| `GET /api/jobs/{job_id}/events` | Follows one, as server-sent events |
| `POST /api/jobs/{job_id}/cancel` | Stops one |

```json
{"now": 1700000100.0, "stalls": [], "operations": [
  {"id": "...", "kind": "pull", "label": "MODEL", "status": "running", "created_at": 1700000000.0,
   "finished_at": null, "cancellable": true, "pct": 42, "phase": "..."}]}
```

- `pct`, `phase` and `detail` are missing until there is something to report. `label` can be `null`; show `kind` then.
- Work out an age with `now`, not with your own clock.
- An entry with `note: true` is a notice. Cancelling it marks it as read (`shown`).
- `status` is `interrupted` when the server ended before the operation did.
- `stalls` lists moments when the server itself stood still.

**Events** start with what happened so far, up to 10,000 events, and end with one of type `end`. Each has a number `seq`. After a
lost connection, add `?after=SEQ` with the last number you got.

**Cancel** answers `cancelling`, or `not_running` with the final `state`. Work on a Knowledge collection stops at its
next step. Installing or loading an embedding model runs to its end even so.

[Scheduled jobs](jobs.md) also use the path `/api/jobs`, but they are something else and have other ids.

## Updates and integrity

Reading needs `config:read`, changing needs `config:write`. Routes marked "owner" also refuse a key without `admin` (`403`).
[Update and uninstall](updating.md) explains what they do.

| Route | What it does |
|---|---|
| `GET /api/update/check` | Is there a newer version? |
| `GET /api/update/releases` | The versions you can install: `current`, `releases` |
| `POST /api/update/apply` | Installs the newest version and restarts |
| `GET /api/update/parts` | Which version each part is at |
| `POST /api/update/repair` | Brings all parts to the installed version. Owner. |
| `GET /api/update/rollback` | Can you go back, and to what: `available`, `version`, `current`, `backup`, `reinstall` |
| `POST /api/update/rollback` | Goes back to the version before the last update. Owner. |
| `GET /api/changelog` | The changes of released versions: `version`, `markdown`. Works offline. |
| `GET /api/integrity` | The last check of LocaLM's own files |
| `POST /api/integrity/check` | Checks them now. `{"full": true}` reads every file in full. |
| `POST /api/integrity/keep` | Keeps files you changed: `{"paths": [...]}`, or all. Owner. |
| `POST /api/integrity/repair` | Restores files from the signed release: `{"paths": [...]}`, or all. Owner. |

### Check and install an update

`GET /api/update/check` returns:

```json
{"available": true, "current": "0.3.6", "latest": "0.3.7", "newer": true, "comparable": true,
 "notes": "...", "published_at": "...", "asset": {}, "signature": "..."}
```

`available` is `false` when no update server is set up. A failed check is a `200` with `error`, also when
[network access](network.md) is off and `update_ignore_net_policy` is too. Look for `error`, not only at the status.

`POST /api/update/apply` answers `"applied": true` with `version`, `restarting`, `handed_off`, `verified`, `verify_reason`,
`downgrade`, `edited` and `notes`. When nothing was installed, `applied` is `false`:

| Answer | What to do |
|---|---|
| `reason` | You have the newest version, or LocaLM could not compare the versions |
| `error` | The update was not started. Nothing changed. |
| `needs_confirmation: "processes"` | Other LocaLM programs are running, listed in `processes`. Send the same request again within 10 minutes to end or restart them. Owner. |
| `needs_confirmation: "unverified"` | The signature could not be verified. Send it again with `allow_unverified: true` and the `sha256` you got, if you trust it. |

To install a certain version, also an older one, send `{"version": "0.3.6"}` (owner).

| Status | Meaning |
|---|---|
| `400` | No update server is set up, there is no build for this version, or a bad `version` or `sha256` |
| `409` | Another update is being started |
| `502` | The update server did not answer or does not have this version |

`POST /api/update/rollback` restores the backup of the last update. If the update left none, it downloads and installs the
earlier version, with the answers of `apply`. It returns `rolled_back` and `backup` for a restored backup, and `applied`,
`version` and `restarting`. A `409` means there is no usable backup or an update is running. A `500` means it failed partway,
and the backup is kept.

`GET /api/update/parts` returns `app`, `install_record`, `install_record_matches`, `install_record_problem`, `deps_problems`,
`runtime`, `components`, `problems`, `consistent` and `last_steps` (the results of the last day). `repair` returns `repaired` with
`notes` and `restarting`, or with `error`.

### Integrity

`GET /api/integrity` returns the settings `at_start` and `notice`, then `pending`, `running` and `result`. A result, as `check`
returns it, has:

| Field | Meaning |
|---|---|
| `available`, `reason` | `false` with a reason when there is nothing to compare with |
| `version`, `checked`, `hashed`, `count`, `full`, `at` | What was checked and when |
| `differ`, `missing`, `unreadable` | Files that are changed, gone, or cannot be read |
| `kept` | Changed files you chose to keep |
| `runtime` | The same for llama.cpp |

`keep` returns `kept` and `result`. A path that is not part of the release is a `400`.

`repair` returns `repaired`, `files`, `failed` (with a `reason` each), `runtime` and `result`, or `"repaired": false` with `error`.
Without `paths` it also installs llama.cpp again if its files differ. `runtime` then has `needed`, `repaired`, `backend`, `build`,
`files`, `error`, `fix` and `note`.

## Bug reports and feedback

Scope: `config:write`, for `/api/issues` `config:read`. A report is only saved at first. It leaves your computer
with a second request, after you have read it. [Privacy](privacy.md) says what is in it.

| Route | What it does |
|---|---|
| `POST /api/bug-report` | Saves a bug report |
| `POST /api/bug-report/edit` | Saves it again with changed texts |
| `POST /api/feedback` | Saves feedback or a suggestion |
| `POST /api/bug-report/send` | Sends a saved one, as an issue on GitHub |
| `POST /api/bug-report/attachments` | Adds a file: `{"name", "data_b64"}` |
| `GET /api/bug-report/attachments?group=` | The files added so far |
| `DELETE /api/bug-report/attachments/{id}` | Takes one away |
| `GET /api/bug-report/attachments/capability` | What can be sent: `text`, `images`, `reason`, `max_files`, `max_text_bytes`, `max_image_bytes` |
| `GET /api/issues` | The last 30 reports you sent, and their state |

### Write a report

`POST /api/bug-report` takes:

| Field | Notes |
|---|---|
| `description` (or `message`), `what_happened` | One of them is required |
| `what_i_expected` | |
| `include_log` | `true` adds the end of the log to the owner's report; another caller's answer says in `log_left_out` that it is not included |
| `client` | Facts about the browser. Unknown ones are dropped. |
| `attachment_ids` | Up to 5 files added before |

`POST /api/feedback` takes `kind` (`feedback` or `suggestion`), `text` and `attachment_ids`.

Both return:

| Field | Meaning |
|---|---|
| `saved`, `filename`, `path`, `files_folder` | Where it is |
| `report_markdown`, `report_sha256` | The text to read, and its checksum for sending |
| `sections` | Bug reports only: its parts, as `heading`, `text`, `place` (`issue`, `freeze` or `log`) and `fenced` |
| `maintainer` | The address you can write to instead |
| `can_send_anyway` | `true` for the owner while network access is off |

For everyone but the owner, paths on this computer are shortened to the file name, in the report too.

**Change it.** For a bug report, send `filename`, `sha256` and `texts` (one per section, in order) to `.../edit`. For feedback, send
the whole text with `"edited": true` and `"replaces": {"filename", "sha256"}`. If the answer has `"text_changed": true`,
something private was removed, so read it again. `replaced` is `false`, with `replace_error`, when the old draft could not be
deleted.

### Send it

`POST /api/bug-report/send` takes `filename` and `sha256`. It sends only the text you saw: if the file changed since, the answer
is a `409`. While network access is off, the owner can add `"send_anyway": true` for this one report.

| Answer | Meaning |
|---|---|
| `uploaded: true` | Sent. `issue_url` is its address. |
| `uploaded: false` | Not sent, still saved. See `upload_stage`, `upload_message` and `upload_error`. |
| `rate_limited: true` | Try again after `retry_after` seconds |

### Files

A text file may have 1 MB and a picture 5 MB. Both are cleaned of private data when you add them. The answer shows the result in
`preview`, and how much was removed in `redactions`. The files stay in memory until the report is saved, 30 minutes at most.

- `group` (up to 16 lowercase letters) keeps files of several drafts apart. `replaces` names a file this one takes the place of.
- `sendable` is `false`, with a `reason`, while the report server cannot take the file.
- The other fields are `id`, `name`, `kind`, `mime`, `bytes`, `sha256`, `note` and `checked`.

| Status, for all these routes | Meaning |
|---|---|
| `400` | A field is missing or wrong, a file cannot be attached, or `upload` was set |
| `404` | No such report |
| `409` | The report or a picture changed since you saw it |
| `500`, `504` | It could not be saved, or not in time |

`GET /api/issues` returns `available`, `issues`, `persisted` and `issues_url`. Each issue has `number`, `title`, `state`,
`closed_at` and `html_url`, or an `error` when it could not be looked up. `persisted` is `false` in privacy mode, where the list
is kept only until the server ends.

## `GET /metrics`

Scope: `admin`. Metrics for Prometheus. They are off until you turn on `metrics_enabled` and restart:

```bash
localm config metrics_enabled true
```

`LOCALM_METRICS=1` does the same for one start. While they are off, the route is a `404`.

```yaml
scrape_configs:
  - job_name: localm
    authorization:
      credentials: KEY
    static_configs:
      - targets: ["127.0.0.1:8642"]
```

This needs an owner key or a key with `admin`, also on this computer.

| Metric | Type | Labels |
|---|---|---|
| `localm_http_requests_total` | counter | `method`, `route`, `status` |
| `localm_http_request_duration_seconds` | histogram | `method`, `route` |
| `localm_http_requests_in_flight` | gauge | |
| `localm_prompt_tokens_total`, `localm_generated_tokens_total` | counter | |
| `localm_time_to_first_token_seconds`, `localm_tokens_per_second` | histogram | |
| `localm_inference_queue_depth` | gauge | |
| `localm_models_loaded` | gauge | |
| `localm_vram_used_bytes`, `localm_vram_total_bytes` | gauge | |

- No metric has a prompt, a reply, a model name or a path. `route` is the pattern, such as `/v1/models/{model_id}`, or `other`.
- `status` is `499` when the client left before an answer. A reply that was stopped counts with the tokens written so far.
- `localm_inference_queue_depth` counts requests waiting for a loaded model.
- The memory metrics are missing until a reading succeeds.
- Counters start at zero with every start of the server.

## Knowledge (rag plugin)

Scope: `rag`, or a [smaller one](rag.md#what-another-key-may-do): `rag:search` for the lists, the details and the search, `rag:add` also to
create, upload, add, remove and delete, of its own only. These routes exist while the plugin is active. [Knowledge](rag.md) explains collections.

| Route under `/api/rag` | What it does |
|---|---|
| `GET /collections` | Lists the collections |
| `POST /collections` | Makes an empty one: `{"name"}` |
| `GET /collections/{name}` | One collection with its documents in `docs` |
| `DELETE /collections/{name}` | Deletes it and its index. 409 and nothing is deleted while a file of it is in use (Windows). `note` when some files could not be removed from the disk yet; LocaLM tries again with the next list or delete. |
| `PUT /collections/{name}/access` | Sets who may use it: `who` is `all`, `owner` or `keys`. With `keys`, the field `keys` has the id of each [key](#keys-for-programs-and-people) with `read` or `write`, such as `{"ID": "read"}`. Owner only. With `before`, the `access` you last saw, it answers 409 with `reason: "changed_elsewhere"` and changes nothing when that has changed since. |
| `POST /collections/{name}/add` | Adds files and folders of this computer. Runs as a job. |
| `POST /collections/{name}/upload` | Adds files you send. Runs as a job. If a document with another text has the name of one of them, it answers 409 with `reason: "same_name"`, `names` and `seen`, and adds nothing. Send it again with `same_name`: `replace` deletes the earlier text, `keep` saves the new file as `name (2).txt`. With `seen` it asks again if such a document changed meanwhile. For the owner, `into` names the document that the one file is meant for, such as `upload:bundle (2).zip`; a file that another document was made from is refused with 409 and `reason: "other_document"`. |
| `POST /collections/{name}/query` | Searches it |
| `POST /collections/{name}/remove-doc` | Removes one document: `{"path"}` |
| `GET /collections/{name}/gone` | What is no longer on this computer: `folders` (each with its `docs`), `docs`, `drives`, the drives of these paths that are not there, and `unsure`, the folders that did not answer |
| `POST /collections/{name}/remove-gone` | Removes the named `docs` and `folders`, each only when it is still gone. Answers `removed` and `kept`; 409 while another run works on the collection. |
| `POST /collections/{name}/reembed` | Makes the vectors new with the current embedding model. Runs as a job. |
| `POST /collections/{name}/repair` | Reads the documents again: `embed`, `confirm`. Runs as a job. Uploaded files cannot be read again. |
| `POST /collections/{name}/look` | Looks for files that were left out. Owner. Runs as a job. |
| `POST /extract` | The text of a file: `filename`, `content_b64`, `max_chars` |
| `GET /embedding` | The embedding model: `model`, `status` (`ready`, `not_installed`, `unknown`), `dim`, `error`, `can_download` and others |
| `POST /embedding` | Changes it: `model`. Without `confirm: true` it only says what would be affected. Runs as a job, one at a time (`409`). Owner. |
| `POST /embedding/download` | Downloads the chosen one, as a job, or answers `already_installed`. A download that you started and that is still running is given back, and one that was stopped goes on. Also needs `config:write`. `409` when network access is off or LocaLM has no download for this model. |
| `GET /rerank` | Whether results are reranked: `enabled`, `installed`, `model`, `candidates`, `note`, `configured`, `can_change` |

Routes that run as a job return `{"job_id"}`. [Follow it](#running-operations) under that id.

The list and the details show the owner who may use a collection as `access`, with `who` and `keys`. Each key has its `id`, `name` and

- `right`: `rag`, `rag:add`, `rag:search` or null.
- `may`: `read`, `write` or null. With `who` `keys` it is what you chose, with `all` what the key can do there now. `write` never gives more
  than `right`, and a key with `rag:search` always has `read`.

Any other key finds `may_write` in the list and the details: whether it may change the collection. If it may not, the routes that change
one answer 403.

### Search a collection

```bash
curl http://127.0.0.1:8642/api/rag/collections/manuals/query \
  -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"query": "How do I reset the device?", "k": 4}'
```

| Field | Notes |
|---|---|
| `query` | Required |
| `k` | How many results, 1 to 20. Default 4. |
| `relevant_only` | `true` drops weak results, so an unrelated question gets none |
| `context` | The user's previous message, up to 600 characters. Used with `relevant_only` when the query refers back to it. |
| `rerank` | `true`, `false`, or `null` for the setting `rag_rerank` |

The answer has `hits`, `collection`, `query`, `relevant_only`, `reranked`, `rerank_model`, `rerank_note` and `context_used`.

### Add documents

| Field | For | Notes |
|---|---|---|
| `paths` | `add` | Up to 50 files or folders |
| `files` | `upload` | Up to 50 of `{"filename", "content_b64"}`, each up to 30 MB, 100 MB together |
| `embed` | both | Make vectors. Default `true`. Without an embedding model only words are searched. |
| `reindex` | both | `true` also reads unchanged files again |
| `key_files` | both | `true` includes files that look like keys or passwords. Owner. |
| `confirm` | both | `true` agrees to lose existing vectors |

Sometimes nothing is changed, and the answer asks you first:

| Answer | Meaning |
|---|---|
| `409` with `needs_confirm`, `reason: "drops_embeddings"` | Existing vectors would be lost. Send it again with `confirm: true`. |
| `409` with `needs_consent`, `reason: "outside_allowed"` | The folder is outside those allowed. `addable` lists what the owner can allow. Other keys get a `403`. |
| `200` with `needs_confirm` | From `repair`, for the same loss of vectors, and always from `embedding`, with the `collections` a new model affects |

### What the answers have

- A collection: `name`, `created`, `n_docs`, `n_missing`, `n_roots`, `n_chunks`, `has_vectors`, `vector_dim`, `corrupt`,
  `chunks_bad_lines`, `vector_degrade_reason` and `dim_mismatch` (made with another embedding model).
- A document: `path` and `chunks`, with `missing`, `missing_since` or `uploaded` where they apply. The owner also gets size, time,
  checksum, and `only_for_owner` for files with keys. `sent_by` is the number of other keys that uploaded the same file.
- For the owner `path` is the path on the disk. For any other key it is a name, the indexed folder's own name and the path
  inside it (`notes/plans/harbour.md`), with a short code in front when two documents would be named alike. Search hits
  (`source`), the gone list and job lines name documents the same way, and `remove-doc` and `remove-gone` take that name.
- For the owner, a collection has `left_out`: files left out as `keys` or for `other` reasons, and documents that were `removed`,
  with `at` and `recorded`.
- For any other key, the list and its numbers leave out the owner's files with keys. The results of its own jobs do not give the
  number of all passages.
- A job of the owner reports key files it left out in an event `{"type": "left_out", "keys": [...]}`.

| Status | Meaning |
|---|---|
| `400` | A bad name, no files or more than 50, an empty query, or a path that is denied or does not exist |
| `403` | Owner only, outside the key's [folders](rag.md#per-key-folder-scoping), or not allowed |
| `404` | No such collection or document |
| `409` | The name exists, another program is writing the collection, or an answer from the table above |
| `413` | A file or the request is too large |
| `422` | No text could be read from the file (`extract`) |
| `503`, `504` | No jobs possible, or the embedding model did not answer |

## Memory (memory plugin)

Scope: `memory`. These routes exist while the plugin is active. In privacy mode facts can be read and deleted, and every other change
is refused (`403`).
[Memory](memory.md) explains the terms.

| Route under `/api/memory` | What it does | Returns |
|---|---|---|
| `GET` | All facts, and suggested corrections | `text`, `items`, `corrections`, `writable`, `recall`, `limit` and others |
| `PUT` | Saves an edited list: `{"text", "base"}` | `status`, `count`, `kept_newer` |
| `POST /append` | Adds one: `{"text"}` | `status` (`appended` or `exists`), `id` |
| `PATCH /{id}` | Changes its `text` or `importance`. A changed text counts as typed by you. With `base`, the text you started from, a fact that was changed meanwhile stays (`409`, with the fact in `changed`). | `status`, `item` |
| `DELETE /{id}` | Deletes it. Works in privacy mode. | `status` (`deleted` or `absent`), `id`, `item`, `next` |
| `POST /back` | Undoes a delete. Send the fields of the `item` that `DELETE` returned, and its `next`. | `status` (`back` or `exists`), `item` |
| `POST /{id}/both` | Makes the earlier wording `{"text"}` of a fact a fact of its own | `status` (`split`), `item` |
| `POST /corrections/{id}/accept`, `.../reject` | Applies or drops a suggestion. With `{"base"}`, the text of the fact you were shown, `accept` changes nothing when the fact says something else by now (`409`). | `status`, `id`, `target_id`, `action` |
| `POST /consolidate` | Finds new facts in what is new in `messages`, or in the saved chats. Needs a loaded model. | `status`, `added`, `updated`, `deleted`, `proposed`, `read`, `more` and others |
| `GET /forgotten` | Facts that were archived. Works in privacy mode. | `items` |
| `POST /forgotten/{id}/restore` | Brings one back | `status`, `item` |

- For `PUT`, `base` is the `text` you got before editing, and it is required (`422`). Facts added in the meantime are kept, and
  facts you did not change are not touched. A line that begins with two spaces belongs to the fact above it.
- An item has `id`, `text`, `earlier`, `importance`, `source`, `kind`, `uses`, `created` and `updated`. `earlier` lists what the fact said
  before, the newest first, each with `text` and `at`, since when it was known (`0`: not known). The `item` of `DELETE` is in the form
  that `POST /back` takes, with these wordings in `meta`. A correction has `id`, `action`,
  `proposed_text`, `target_id`, `target_text`, `confidence`, `created` and `target_updated`.
- `recall` says whether chats get the facts. That is a setting, and privacy mode has one of its own. `limit` is the number of characters
  a fact can have.
- `learning` in the list says what this memory learns from by itself: `logs` (all that is said to this server) or `saved` (the owner's
  saved chats, the terminal and the coder). Or why it does not: `not_kept` (what this key says is not kept for it), `recall_off`,
  `grow_off` or `privacy`.
- `embedder_missing` in the list names an embedding model that is not installed. `knowledge` is `install` or `enable` when the
  Knowledge plugin has to come first, otherwise empty. `embedder_bytes` is its size, and `embedder_partial` how
  many bytes of it a stopped download has left.
- `POST /consolidate` with `messages` leaves out what LocaLM has already learned from. When nothing is left, `status` is `ask`. Send
  `again: true` to have it read once more; facts that were deleted can come back then.
- One request reads up to about 8,000 characters. `more` in the answer says that some is left. `read` holds a mark for each user message
  that was read. Send all marks you got for this chat as `read` with the next request, and those messages are not read again. For a second
  reading, begin with an empty `read` and `again: true`, and send both on until `more` is `false`.
- Deleting a fact, with `DELETE` or `PUT`, deletes the suggestions about it, too. If a file of the suggestions was damaged, what could
  not be read in it is deleted, and the answer has `suggestions_lost: true`.
- `POST /consolidate` also returns `evicted_user`, how many facts you entered went to the archive because the memory was full. If the
  archive cannot be written, it returns `archive_failed: true` and drops nothing. With `"status": "skipped"` and `"reason": "archive"`
  it did not start for that reason. Both come with a sentence in `warning`.

| Status | Meaning |
|---|---|
| `400` | The text is empty |
| `404` | No such fact, earlier wording, correction or archived fact |
| `409` | Another program is writing, or uses a file of the memory, or the fact was changed meanwhile. Nothing was changed. |
| `413` | More than 256 facts, or a fact over 20,000 characters. Nothing was saved. A list that is already over 256 may be edited, but not made longer. |
| `500` | The old value could not be archived, or the model gave no usable list |
| `503` | No model is loaded |

For a fact that is too long, the answer also has `too_long` with `chars` (its length), `limit` and `begins` (its first words).

When a chat uses memories, the reply has the header `X-Localm-Memory` with JSON of at most 4 KB: `n` (how many), `items`,
`degrade` (why the search was limited) and `saved`.

The items are the memories the model got. `fp` is a fingerprint of the stored text. A memory given in part has `of`, its length in
characters, and `parts`, the ranges that were given. When these do not fit, `parts` is one range from 0 that is as long as all of
them. `earlier` lists the earlier wordings the model got with a memory.

| `degrade` | Meaning |
|---|---|
| `no_embedder` | No embedding model is installed |
| `embedder_failed` | The embedding model is installed but could not be loaded |
| `no_vectors`, `low_coverage` | None, or too few, of the memories are prepared for search by meaning yet |
| `dim_mismatch` | The embedding model changed |
| `model_language` | The embedding model was made for English, and the message is in German, French or Spanish |
| `query_embed_failed` | This message could not be embedded |

`saved` says what became of a "remember this". It is `{"text", "status"}`, or `{"status", "facts": [...]}` for several facts.
`status` is `saved`, `exists`, `full`, `too_long`, `failed` or `off`. `too_long` comes with `chars` and `limit`. `rest` with a `text` is what
the message went on with after the fact and was not saved, up to the next question or task for the model.

## Web search routes (web plugin)

Scope: `web`. [Network access](network.md) decides whether they may go online and which services they ask. Without a choice of
services they search only Wikipedia.

| Route under `/api/web` | Body | What it does |
|---|---|---|
| `POST /search` | `query`, `max_results` (5) | Finds pages: `results` with `title`, `url`, `snippet` |
| `POST /fetch` | `url`, `max_chars` (8000; 500 to 60000) | Reads one page: `url`, `text`, `truncated` |
| `POST /retrieve` | `query`, `first_source` (1) | Searches and reads the best pages: `sources`, `chunks`, `prompt_text` and others |
| `POST /lookups` | `calls` and others | Several at once, as server-sent events |
| `GET /services` | | Which services get your words |
| `POST /services/key` | `service`, and `key` or `from_environment` | Tests a service's key with one search and saves it. Owner. |

Text from the web is untrusted. `untrusted_fields` names the fields that hold it.

An empty query is a `400`, a refusal by the network settings a `403`, and a failed search or page a `502`. `/retrieve` reports a
failed search in `search_status` and `search_error`.

`notice` in the answers says who got your words. It is `null` with your own search server:

```json
{"chosen": true, "services": ["parallel", "keenable"], "wikipedia": true,
 "answered": "keenable", "answered_label": "Keenable", "only_wikipedia": false,
 "asked": [{"service": "parallel", "label": "Parallel", "reason": "busy", "got_words": true}],
 "text": "Answered by Keenable. Parallel was busy; it got your search words too."}
```

`asked` lists services without a result. `reason` is `busy`, `silent`, `unreachable`, `unreadable`, `refused`, `denied`, `no_key`,
`bad_key`, `used_up`, `nothing` or `no_page`.

**`/lookups`** takes `calls`, for example `[{"name": "web_search", "args": {"query": "..."}}, {"name": "fetch_url", "args": {"url":
"..."}}]`. It runs at most 100. `first_source` numbers the sources, `limit` is how many may start, and `seen` and `put_off` name
lookups to leave out. The events are `lookups`, `start`, `result`, and `end` or `error`. Closing the connection stops it.

**`/services`** returns `own_server`, `net_off`, `chosen`, `services`, `needs_key`, `wikipedia` and `can_change`. For each service,
`words` says what the company may do with your words: `train`, `improve` or `keep`. The owner also gets `order`, `own_address` and
`all`, never a key.

**`/services/key`** returns `ok` and `reason`. A service without keys or a malformed key is a `400`, and settings that cannot be read
are a `503`.

## Coder (coder plugin)

Scope: `coder`. [The coding agent](coder.md) explains the terms.

- A key with only `coder` works in the project folder and cannot run commands. `coder:full` lifts both.
- Every key sees only its own sessions. The owner sees all.

### Sessions

These routes need the [web page](#routes-of-the-web-page): start LocaLM with `localm gui`. A plain `localm serve` answers `503`.

| Route under `/api/coder` | What it does |
|---|---|
| `GET /sessions` | Lists the open sessions |
| `POST /sessions` | Starts one. Only `cwd` (the folder) is required. |
| `DELETE /sessions/{id}` | Ends it |
| `POST /sessions/{id}/message` | Sends a task: `{"text"}` |
| `GET /sessions/{id}/events` | Follows it, as server-sent events. New events carry a number, `seq`. `?replay=true` sends the earlier ones first, without numbers; the `seq` of `replay_done` is where they end. `?after=N` carries on after number N. If that is no longer possible, `reset` comes first, then the same as with `replay`. With either, the stream ends when you read so slowly that events were lost. |
| `POST /sessions/{id}/confirm` | Answers a question: `confirm_id`, `approved`, `always_allow` and others |
| `POST /sessions/{id}/stop` | Stops the current task |
| `GET /sessions/{id}/result` | The result of the last task |
| `POST /sessions/{id}/keep-fixing` | Goes on with the last task until its tests pass: `{"id"}`, the id of the newest `keep_fixing` event. 409 when that offer is gone. |
| `POST /sessions/{id}/kept-asks` | Answers the line about tools that went missing from the project's `always_confirm` (`asks_kept` of the session): `{"put_back": true}` writes them into the file again, `false` lets them no longer ask. 403 for a shared key's session. |
| `POST /sessions/{id}/estimate` | A plan for a task, without doing it: `{"text"}` |
| `POST /sessions/{id}/settings` | Changes `auto_approve`, `scope`, `verify`, `auto_verify`, `plan_mode`, and for the project `tests_working` (`changed`, `all`) and `tests_end` (`changed`, `all`, `none`), `null` for the choice in the settings |
| `POST /sessions/{id}/model`, `.../cwd` | Changes the model or the folder |
| `POST /sessions/{id}/undo`, `.../compact` | Undoes the last change, or shortens the conversation |
| `GET /sessions/{id}/files`, `.../files/diff`, `.../files/download` | The files it changed |
| `GET /sessions/{id}/patch`, `.../patch/download` | The changes of a session in patch mode |
| `GET /sessions/{id}/log`, `.../background` | Its log and background jobs |
| `GET`, `POST /sessions/{id}/memory`, `POST .../memory/forget` | The project's notes |

`POST /sessions` also takes `model`, `mode`, `auto_approve`, `max_turns` (else what the project says, else 40; 0 for no limit), `scope`, `dry_run`, `patch_mode`,
`verify`, `auto_verify`, `verify_max_retries`, `language`, `toolchains`, `temperature`, `max_tokens`, `seed`, `resume`,
`resume_checkpoint_id`, `custom_instructions`, `interactive_confirm` and `native_tools`. For another model server use `backend`
(`local`, `url`, `openai`, `anthropic`), `backend_url`, `backend_model` and `backend_api_key`.

With `pin: false`, `model` is only preferred: another installed model may answer ([Which model answers](#which-model-answers)),
and a session that is open already keeps its model.

A key that may not switch models gets the loaded one, also when another one is loaded later. It may name a model that another
LocaLM answers with. When that LocaLM ends, such a session gets no answer until the model is there again; nothing is loaded for
it.

A `409` means the session is busy or closed, or loading the model needs your consent (`confirm_required`). To agree, send the
request again with the field named under [Agree to a load](#agree-to-a-load).

### Earlier sessions and lessons

These are for the owner. Other keys get empty lists, a `403` or a `404`. `cwd` is the project's folder. The `POST` and `DELETE`
routes take their values as a JSON body.

| Route under `/api/coder` | What it does |
|---|---|
| `GET /dormant` | The conversations you can continue, by project |
| `GET /resumable?cwd=PATH` | Whether this project has one |
| `DELETE /checkpoints` | Deletes one conversation: `cwd`, `checkpoint_id` |
| `DELETE /projects` | Removes a project from the list and deletes its saved conversations: `path`. The project folder stays. |
| `GET /history`, `GET /history/{name}` | Saved logs |
| `GET /episodes?cwd=PATH`, `GET /episodes/archive?cwd=PATH` | The lessons of a project, and the archived ones |
| `POST /episodes/{id}/forget`, `.../restore` | Archives a lesson, or brings it back: `cwd` |
| `POST /episodes/consolidate` | Lets the model merge related lessons: `cwd`, optional `model` (else the loaded one). The old ones are archived. Needs the web page, like sessions. |
| `DELETE /episodes` | Deletes all lessons of a project, the archived and the unfinished ones too: `cwd` |

What a `DELETE` route removed cannot be restored.

### Programming languages

For the owner and `coder:full`.

| Route under `/api/coder` | What it does |
|---|---|
| `GET /languages?cwd=PATH` | The languages found in a project, and the Python versions installed |
| `POST /languages/probe` | Runs a compiler or interpreter to read its version: `language`, `path` |
| `POST /languages/install-python` | Installs a Python version: `version`. Owner. |

### How much the coder may schedule on its own

For the owner; others get `403`. The answer for everything is the setting `coder_schedules`.

| Route | What it does |
|---|---|
| `GET /api/coder/schedule-choices` | `general` (`ask`, `risky` or `start`), `folders` with their own answer (`folder`, `choice`, and `state`: `ok`, `missing` or `replaced`), `on`: how many jobs the coder set up are on, and `jobs`: whether the Jobs plugin is on. `null` where an answer cannot be read. With `?folder=PATH` also `answer`, the one that counts for that folder, and `without`, the one that would without its own |
| `PUT /api/coder/schedule-choices` | Keeps the answer of one folder: `folder`, `choice`. Without `choice` the folder uses the general one again |
| `POST /api/coder/schedule-choices/discard` | Empties the folders' answers when they cannot be read |
| `POST /api/coder/schedule-choices/turn-off` | Turns off the jobs the coder set up |

Each answers with the same fields. The coder decides by them when it sets up a job; a change does not touch jobs that are there.

### Hooks and tool servers of a project

For the owner. Others get `"configured": false`, or a `404`.

| Route | What it does |
|---|---|
| `GET /api/coder/hooks?cwd=PATH` | What the project wants to run, and whether you trust it: `trusted`, `digest`, `project`, `hooks`, `mcp_servers`, `warnings` |
| `POST /api/coder/hooks/trust` | Trusts it: `cwd` and the `digest` you were shown |
| `POST /api/coder/hooks/forget` | Takes that back: `cwd` |

- A hook has `event`, `index`, `label`, `matcher`, `command`, `timeout` and `error`. A tool server has `name`, `argv`, `env`,
  `trusted_calls` and `line`.
- `404` means that there is nothing to trust, `409` that it changed since you saw it, and `422` that the project's settings
  cannot be read.

### Cloud models

| Route | What it does |
|---|---|
| `GET /api/coder/provider-keys` | Whether this LocaLM key has saved a Claude or OpenAI key. Never the key itself. |
| `PUT /api/coder/provider-keys/{provider}` | Saves one: `{"api_key"}`. Empty removes it. The owner uses Settings (`409`). |
| `POST /api/coder/providers/{server}/models` | The models of `openai`, `anthropic` or a `url`: `models`, `problem`. Not a `url` for a key with only `coder`. |
| `GET /api/coder/model-suggestions/{setting}` | The models the Settings page offers. Owner. |

The body of the third can have `backend_api_key`, `backend_url`, `mode` or `session_id`.

### Background jobs

These are shell commands the coder left running. They need the owner or `coder:full`. A key sees its own jobs and those of its
sessions.

| Route under `/api/coder/jobs` | What it does |
|---|---|
| `GET` | Lists them. `?owner=` limits it to one run. |
| `POST` | Starts one |
| `DELETE` | Clears finished ones: `cleared` |
| `GET /{id}` | One job. `?output_chars=N` adds the end of `stdout` and `stderr`. |
| `POST /{id}/stop` | Stops it |
| `POST /{id}/disposition` | `keep` lets it run until the server stops, `with_run` ends it with its run |
| `GET /lease?owner=` | Keeps a run open while connected. Its jobs stop 10 seconds after the last connection ends. |
| `POST /release` | Ends a run: `{"owner"}`. Returns `stopped`. |

To start one, send `argv` (a list, or a command line on Windows), `cwd` and `owner` (the run it belongs to). `env`, `label`,
`run_label` and `disposition` are optional. If that run already runs the same command there, you get that job with
`"duplicate": true`. A `409` means the limit of jobs is reached, and a `400` that it could not start.

`stop` and `disposition` take a `scope`: `job`, `session` or `project`. With the last two the answer also counts for later jobs.
`answer` says whether it was remembered.

A job has `id`, `kind`, `label`, `state`, `pid`, `owner`, `run_label`, `cwd`, `disposition`, `ports`, `started_at`,
`finished_at`, `elapsed`, `result`, `error` and `warnings`. A port has `port`, `host`, `url` and `proven`. `proven: false` means
that it may belong to another program. `ports_stale` means that the ports could not be read now.

## Images, video and music

The scopes are `image`, `video` and `music`. A generation runs as a job: the answer is `{"job_id"}`, and you
[follow it](#running-operations) under that id.

```bash
curl http://127.0.0.1:8642/api/video -H "Authorization: Bearer KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "a boat on a calm lake", "seconds": 5}'
```

| Images | Video | Music | What it does |
|---|---|---|---|
| `POST /api/imagine` | `POST /api/video` | `POST /api/music` | Starts a generation |
| `GET /api/imagine/history` | `GET /api/video/history` | `GET /api/music/history` | The last 100 results |
| `GET /api/imagine/file/{name}` | `GET /api/video/file/{name}` | `GET /api/music/file/{name}` | Gets a file |
| `DELETE /api/imagine/file/{name}` | `DELETE /api/video/file/{name}` | `DELETE /api/music/file/{name}` | Deletes it |

All three have these too, after `/api/imagine`, `/api/video` or `/api/music`:

| Route | What it does |
|---|---|
| `POST /file/{name}/rename`, `POST /file/{name}/move` | Renames a file (`new_name`) or moves it to a folder (`dest`) |
| `GET /backend` | What makes the result: `choice`, `active`, `note` |
| `GET /native-models` | The models of the built-in engine |
| `GET /comfy-models`, `GET /comfy-inputs`, `PUT /comfy-inputs/shown` | The models and fields of the ComfyUI workflow |
| `POST /comfy-launch` | Starts ComfyUI |

Images also have `POST /api/imagine/file/{name}/upscale` (`upscaler`, a model's name), and `POST /api/imagine/import-params`, which
reads the settings out of an image file.

**What to send:**

| | Required | Common | More |
|---|---|---|---|
| Image | `prompt` | `negative_prompt`, `size`, `seed`, `steps`, `cfg`, `guidance`, `batch` (1 to 16) | [Images](native-image.md) |
| Video | `prompt` | `negative_prompt`, `seconds` (5; up to 20), `fps` (the model's own; up to 60), `width`, `height`, `seed`, `steps`, `cfg`, `input_image`, `end_image` | [Video](video.md) |
| Music | `tags` | `lyrics`, `duration_seconds` (120; up to 3600), `seed`, `steps`, `cfg`, `bpm`, `keyscale`, `language` | [Music](native-music.md) |

While the plugin is active, `/openapi.json` of your LocaLM lists every field, see [API reference](api-reference.md).

**Workflows.** `/api/image/`, `/api/video/` and `/api/music/` each have `native-workflows` for the built-in engine, described under
[Saved workflows](native-workflows.md). They also have `workflows` for ComfyUI:

| Route after `/api/image`, `/api/video` or `/api/music` | What it does |
|---|---|
| `GET /workflows` | Lists them: `workflows`, `selected` |
| `POST /workflows` | Saves one: `name`, `workflow` (ComfyUI's API format), `activate` |
| `POST /workflows/select` | Chooses one: `name` |
| `DELETE /workflows/{name}` | Deletes one |

A bad or unknown workflow is a `400`, and so is deleting the selected one. A request that takes too long is a `504`.

## Chats and personas (chat plugin)

Scope: `chat`. In privacy mode chats are not saved: the list has `"enabled": false`, and the other chat routes are a `403`.

| Route | What it does |
|---|---|
| `GET /api/conversations` | Lists saved chats, newest first. `?meta=true` leaves out the messages; with it, `?q=` searches titles and messages. `?limit=` and `?offset=` page. Without them you get at most 200. |
| `GET /api/conversations/{id}` | One chat. A deleted one is a `410`. |
| `PUT /api/conversations/{id}` | Saves one: `title`, `messages`, `base_rev` and others. Returns its new `rev`. |
| `DELETE /api/conversations/{id}` | Deletes one |
| `GET /api/prompts` | Lists the personas |
| `PUT /api/prompts/{name}`, `DELETE /api/prompts/{name}` | Saves one (`system`, `params`) or deletes it |
| `POST /api/chat/extract` | The text of a file: `filename`, `content_b64` (30 MB), `max_chars` (500 to 200000). Nothing is saved. |

When you save a chat, `base_rev` is the `rev` you last saw. If somebody else changed the chat since, nothing is written and you
get a `409` with the current `rev`. A chat may have 96 MB (`413`).

## Voice, speech and browser plugins

| Route | Scope | What it does |
|---|---|---|
| `GET /api/voice/status` | `voice` | Can speech be turned into text now, and if not, why |
| `POST /api/voice/transcribe` | `voice` | The microphone button: `audio_b64` (25 MB), `language` |
| `POST /api/voice/model/download` | `voice` and `config:write` | Downloads Whisper's model |
| `GET /api/tts/status`, `GET /api/tts/config` | `tts` | The voice that reads replies aloud in the browser |
| `GET /api/browser/engine` | `browser` | Is a browser installed |
| `POST /api/browser/download` | `browser` and `config:write` | Downloads one |
| `POST /api/browser/session` | `browser` | Opens a browser on this computer |
| `GET /api/browser/state`, `POST /api/browser/view`, `POST /api/browser/stop` | `browser` | Its state, its picture, and closing it |
| `POST /api/browser/navigate`, `click`, `scroll`, `key`, `type` | `browser` | Controls it |
| `GET /api/browser/agent`, `POST /api/browser/agent` | `browser` | Watches the browser the coder uses |

## Routes of the web page

These exist while the page is served: with `localm gui`, or after `localm gui` joined a running `localm serve`.

### Manage models

| Route | Scope | What it does |
|---|---|---|
| `GET /api/models` | `models:read`, or `chat` for the model in use | All models with every detail the page shows. `?type=` filters. |
| `GET /api/models/shortcuts`, `GET /api/models/roles` | `models:read` | The starter models, and what models are used for |
| `POST /api/models/pull` | `models:write` | Downloads one: `spec`, and `name`, `mmproj`, `sha256`, `model_type`. Returns `job_id`. |
| `GET /api/models/pulls/interrupted`, `POST .../{id}/resume`, `/delete`, `/dismiss` | `models:write` | Downloads that stopped |
| `POST /api/models/pull/discard`, `POST /api/models/pulls/orphans/{id}/delete` | `models:write` | Deletes parts of a download |
| `POST /api/models/load`, `POST /api/models/unload` | `models:write` | As the `/v1` routes, but [asks first](#agree-to-a-load) |
| `POST /api/models/alias`, `/rename`, `/type`, `/relocate` | `models:write` | `alias`; `new_name`; `model_type`; `new_path` |
| `POST /api/models/remove` | `models:write` | Removes `model` or `models` and deletes the files that are in LocaLM's own folder, see below. Returns `job_id`. |
| `GET /api/models/off-list`, `POST /api/models/put-back` | `models:read`, `models:write` | Models taken off the list |
| `POST /api/models/scan` | `models:write` | Finds the models of a ComfyUI folder: `workdir`, `dry_run` |
| `POST /api/models/convert` | `models:write` | Converts a model llama.cpp cannot read: `mode` is `copy` or `in_place`. Returns `job_id`. |
| `POST /api/models/adapters/attach`, `/detach` | `models:write` | LoRA adapters: `adapter`, `base`, `scale` |
| `POST /api/models/integrity/keep` | `models:write` | Keeps a model despite what the scan found |
| `POST /api/models/packages/plan`, `/install`, `GET .../install/events` | `plugins:admin` | [Python packages](#python-packages) a Hugging Face model needs |
| `GET /api/discover/search`, `GET /api/discover/files` | `models:read` | Searches Hugging Face or CivitAI |
| `POST /api/models/comfy-source/lookup`, `POST /api/models/pull-comfy-source` | `models:write` | Finds and downloads a model a ComfyUI workflow needs |
| `POST /api/media/{kind}/preflight` | `models:write` | Models missing for an image, video or music job |
| `POST /api/embedding/warmup` | `models:write` | Loads the embedding model |
| `GET /api/gpus`, `GET /api/vram-estimate` | `models:read` | Graphics cards, and the memory a model needs |
| `GET /api/load-notices`, `POST /api/load-notices/dismiss` | `models:read`, `models:write` | Loads that failed |
| `GET /api/media/runtimes`, `POST /api/media/runtimes/unload` | `models:read`, `models:write` | Media programs in memory |

- `remove` keeps the files with `delete_file: false`. `true` also deletes them in a shared models folder (owner). `preview: true`
  only shows what would happen. A loaded model is a `409`.
- A model that must be converted has `conversion: "needed"` in the list. Converting is a `409` when it is not needed or already
  running.
- `relocate`, `scan`, and pulling a path of this computer also need [file access](#files-and-this-computer).

#### Agree to a load

If loading a model needs your consent, the answer has `"status": "confirm_required"`, a `detail` and mostly a `reason`. Nothing was
loaded. Send the request again with one more field:

| `reason` | Send |
|---|---|
| `unload_choice` | `keep_others: true` to load it beside the others, or `force: true` to unload them |
| `ram_short` | `ram_ok: true`. The model then reads from disk and is slow. |
| `not_chat_model` | `as_chat: true`. This marks the model as a chat model. |
| `needs_conversion` | Nothing. Convert the model first. |
| another one, or none | `force: true`. If another model has to be unloaded, the reply it is writing is cut off. |

`/api/models/unload` asks in the same way when the model is in use. `force: true` unloads it anyway.

#### Python packages

A model that needs packages has `packages` in the list: `missing`, `addable`, `installable`. `plan` takes `model` and
returns a `plan_id` and what it would install in `adds`. `install` takes that `plan_id`, which works once, for 15 minutes. A `409`
means nothing can be done or another install runs. [Follow it](#follow-an-installation) with the events route.

On a server open to the network these routes need the owner key or a key with `admin`, else they are a `403`. The same holds for the
packages of a plugin. A server without a key (`--insecure`) then installs none.

### Files and this computer

File access means the owner or a key with `fs_access: host`.

| Route | Needs | What it does |
|---|---|---|
| `GET /api/fs/places`, `GET /api/fs/dirs` | file access | Folders for the file picker. Never the content of files. |
| `POST /api/fs/mkdir`, `POST /api/fs/rename` | `config:write`, file access | Makes a folder, or renames something |
| `POST /api/fs/save-text` | `config:write`, file access | Saves a text file: `path` (folder), `name`, `content` |
| `POST /api/logs/export` | `config:write`, file access | Copies the logs to a folder: `dest` |
| `POST /api/upload` | `config:write` | Stores files in the data folder (`multipart/form-data`, 100 MB) |
| `GET /api/uploads`, `DELETE /api/uploads/{name}` | `config:read`, `config:write` | Lists or deletes them |

`save-text` accepts `.md`, `.txt`, `.json` and `.patch`, up to 64 MB. It never overwrites: if the name is taken it adds `-2` to
`-99`, and then answers `409`. It returns `path`, `parent` and `name`.

### Status, runtime and other devices

| Route | Scope | What it does |
|---|---|---|
| `GET /api/live` | any key | Hardware load and activity, as server-sent events |
| `GET /api/watch` | any key | Several event streams on one connection, for the web page: `s=live`, `s=coder:ID:N`, `s=job:ID:N`, each as if asked for alone after number N. The line `event:` says which of them an event belongs to, counted from 0. With `hold=0` it brings what is new and ends. |
| `GET /api/stats` | any key | Hardware load, once |
| `GET /api/capabilities` | any key | What this key may use |
| `GET /api/doctor`, `POST /api/doctor/run` | `config:read`, `config:write` | The last checkup, or a new one: `self_checks`, `scan_models` |
| `GET /api/backend`, `GET /api/runtime/check` | `config:read` | The installed llama.cpp build, and whether another is available |
| `POST /api/runtime/update`, `POST /api/runtime/keep` | `config:write` | Installs one, or keeps the current one |
| `GET /api/comfy/managed-status` | `config:read` | LocaLM's own ComfyUI |
| `POST /api/comfy/setup`, `/repair`, `/update`, `/remove` | `config:write` | Manages it |
| `GET /api/instances` | `config:read` | LocaLM servers running on this computer |
| `POST /api/instances/{id}/stop`, `GET .../saving`, `POST .../saving/cancel` | `admin` | Stops one, or lists or cancels the files it is saving |
| `GET /api/companion` | `config:read` | The addresses a phone can use |
| `GET /api/pairing/qr`, `POST /api/pairing/qr` | `admin`, `keys:admin` | A QR code with a key, for a phone |
| `GET /api/share/pending`, `POST /api/share/clear`, `POST /share-target` | any key | Things shared to LocaLM from a phone |
| `POST /api/handover`, `POST /api/handover/{id}`, `DELETE /api/handover/{id}` | any key | What a page holds while it loads anew, kept in memory for the same key |
| `GET /api/image-proxy` | `chat` | Loads a picture in a reply through the server, if the settings allow it |
| `POST /api/app/rebuild-launcher`, `POST /api/comfyui/create-launcher` | `config:write` | Makes the start programs |
| `GET /api/update/old-backup`, `POST /api/update/old-backup/remove` | `config:read`, owner | A backup left by the update of a very old version |
| `POST /api/gui-error` | any key | Writes an error of the page to the log |

For finding faults, every server has `GET /debug/stacks` (file access) and `GET /v1/server/stall-stacks` (`admin`). They work only
on this computer.

## Behaviour notes

- **Several requests at once:** a GGUF model answers up to 4 at the same time, fewer when video memory is short, and one while
  drafting is on. The setting `parallel_slots` (1 to 16) changes that. More requests wait in line. Other models answer one at a
  time.
- **Shared context:** requests that run together share one context window. One that does not fit waits.
- **Images and `cache_prompt: false`:** these run alone, after the replies already running.
- **The same request can get another reply,** even with a `seed` or temperature 0. A GGUF model reuses what it read for earlier
  requests, which changes the numbers slightly. So do replies written at the same time, and drafting.
- **To repeat a reply exactly,** turn drafting off and send `cache_prompt: false`. The model then computes everything new. The
  reply can still differ if the context window had to grow in between.
- **What is saved:** requests to the API are saved, or not, as the session mode says. See [Privacy](privacy.md).
