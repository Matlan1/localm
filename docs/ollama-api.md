# Ollama API

LocaLM answers the Ollama API, so a program made for Ollama can use your models. It runs on the same address and port as the
rest of the server. No setting turns it on.

```bash
localm pull llama3.2-3b      # once
localm serve llama3.2-3b --port 11434
```

Port 11434 is Ollama's own, for programs that do not let you change it. Otherwise leave `--port` out and point the program at
`http://127.0.0.1:8642`. A request needs the model's full name, as `localm list` shows it:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "Llama-3.2-3B-Instruct-Q4_K_M",
  "messages": [{"role": "user", "content": "Say hello."}],
  "stream": false
}'
```

The reply, without its timing fields:

```json
{"model": "Llama-3.2-3B-Instruct-Q4_K_M", "created_at": "...",
 "message": {"role": "assistant", "content": "Hello!"},
 "done": true, "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 3}
```

A client in Python is in [Connect other programs](connect-apps.md).

## What works

| Route | What it does |
|---|---|
| `POST /api/chat`, `POST /api/generate` | [Chat and complete text](#chat-and-generate), with images, tools and JSON output |
| `POST /api/embed`, `POST /api/embeddings` | [Embeddings](#embeddings) |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | [List and inspect models](#list-and-inspect-models) |
| `POST /api/copy` | Give a model a second name |
| `POST /api/pull`, `/api/push`, `/api/create`, `DELETE /api/delete`, `/api/blobs/{digest}` | Not served: `501` with the LocaLM command to use |

The `ollama` command-line tool can talk to LocaLM too. It checks for a server with `HEAD /`, which LocaLM answers. `HEAD` also
works on `/api/version`, `/api/tags` and `/api/ps`.

## Keys

Send the key as `Authorization: Bearer KEY`. Most Ollama clients have a field for it, and the Python client also reads
`OLLAMA_API_KEY`.

| Route | Needs |
|---|---|
| `POST /api/chat`, `/api/generate` | `chat` |
| `POST /api/embed`, `/api/embeddings`, `GET /api/version` | any valid key |
| `GET /api/tags`, `POST /api/show` | `models:read`. With `chat` alone, only the model in use. |
| `GET /api/ps` | `models:read` |
| `POST /api/copy`, `POST /api/pull`, `/api/push`, `/api/create`, `DELETE /api/delete`, `/api/blobs/{digest}` | `models:write` |

In open mode (no key is set up) any program on this computer can use all routes except those in the last row.

## Chat and generate

`POST /api/chat` and `POST /api/generate` stream one JSON object per line. Send `"stream": false` for a single object.

| Field | What it does |
|---|---|
| `model` | Required. `name:latest` works for a model called `name`. |
| `messages` | `/api/chat`: the conversation. Roles are `system`, `user`, `assistant` and `tool`. |
| `prompt`, `system` | `/api/generate`: sent to the model as a chat with one message. |
| `raw` | `/api/generate`: `true` sends `prompt` as it is, without the chat template. |
| `images` | Base64 images, on a message or on `/api/generate`. Needs a model that reads images. |
| `tools` | `/api/chat`: function tools, see [Tools](#tools). |
| `format` | `"json"` or a JSON schema, see [JSON output](#json-output). |
| `think` | `true` or a level returns the reasoning in `thinking`. `false`, `"off"` or `"none"` turns reasoning off. |
| `keep_alive` | See [Load and unload](#load-and-unload). |
| `load_model` | LocaLM's own field. `false`: load nothing for this request, else a `409`, see [Which model answers](server-api.md#which-model-answers). |
| `options` | See below. |

These `options` are applied:

| Option | What it does |
|---|---|
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Sampling |
| `typical_p`, `mirostat`, `mirostat_tau`, `mirostat_eta` | [Optional samplers](server-api.md#optional-samplers) |
| `repeat_penalty` | Without it the setting applies: 1.1, or 1.0 for a request with tools or a code model |
| `num_predict` | The most tokens to write. With -1 or -2 there is no limit: the reply ends when the model stops or its context is full. Without it, the setting `max_tokens` applies (4096; 0 is no limit). With `tools` it applies only when it was changed. |
| `stop` | A string or a list. The reply is cut before the first match. |

Every other option is ignored, `num_ctx` included. LocaLM sizes the context window itself, see
[model tuning](model-tuning.md). Unknown request fields are ignored too.

With `raw: true`, `system`, `template` and `think` are ignored.

### The reply

Each object has `model`, `created_at`, `done`, and the text in `message` (chat) or `response` (generate). The last one adds:

| Field | Meaning |
|---|---|
| `done_reason` | `stop`, or `length` when the limit was reached |
| `prompt_eval_count`, `eval_count` | Tokens read and written |
| `total_duration`, `prompt_eval_duration`, `eval_duration` | Nanoseconds. `prompt_eval_duration` is the time to the first token. |
| `localm_samplers` | Which optional samplers were used, in a stream that opened before the header could say it |

A field that could not be measured is left out. `load_duration` is never sent.

The [`X-Localm-*` headers](server-api.md#response-headers) are sent too. They are missing when a stream had to open before
they were known.

### Tools

Tools work with any chat model, as described in [Tool calling](server-api.md#tool-calling). The model always decides itself
whether to call one.

- Calls come back in `message.tool_calls`, with `function.name`, `function.arguments` (an object), `function.index` and `id`.
- A streamed call is a line of its own before the `done` line. `done_reason` is `stop`.
- A call the model broke is never sent: the request ends with an `error` that names the tool. One that `num_predict` cut is
  left out, with `done_reason` `length`.
- Send earlier calls and their `tool` messages back in order. `tool_name` is accepted and not needed.

### JSON output

`"format": "json"` gives one JSON object. A JSON schema gives JSON that fits the schema. The reply ends where the value ends.

These schema keywords are enforced:

- `type`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, and `$ref` inside the schema (recursion works)
- objects: `properties`, `required`, `additionalProperties`
- arrays: `items`, `prefixItems`, `minItems`, `maxItems`
- strings: `minLength`, `maxLength`, `format` (`date`, `time`, `date-time`, `uuid`)
- integers: `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`

Properties come in the order the schema lists them. An object has no others unless `additionalProperties` allows it.

Any other keyword, such as `pattern`, `multipleOf`, `not` or limits on a non-integer number, is a `400` that names it. These are
ignored: `uniqueItems`, other values of `format`, and descriptions such as `title` or `default`.

### Load and unload

Send `/api/chat` without messages, or `/api/generate` without a prompt and images, to load or unload a model:

```bash
curl http://127.0.0.1:11434/api/generate -H "Authorization: Bearer KEY" \
  -d '{"model": "Llama-3.2-3B-Instruct-Q4_K_M", "keep_alive": 0}'
```

- `keep_alive` of 0 (also `"0"` or `"0s"`) unloads the model. Anything else loads it.
- The reply has `"done": true` and `done_reason` `load` or `unload`.
- Unloading needs a key with the scope `models:write`. Without any key set up, it is refused.
- A model in use is a `409` and stays loaded. `"force": true` unloads it anyway and cuts off replies that are being written.
- A model that another LocaLM serves is a `409` on unload.

On a normal request, a `keep_alive` of 0 unloads the model after the reply. Without `models:write` the model stays loaded, and
the header `x-localm-keep-alive` says so. Other values are ignored: the setting `idle_unload_seconds` decides how long a
model stays loaded.

## Embeddings

Install an embedding model once with `localm setup-embeddings`. Then:

```bash
curl http://127.0.0.1:11434/api/embed -d '{"model": "MODEL", "input": ["text one", "text two"]}'
```

- `POST /api/embed` takes `input`, a string or a list. It returns `model`, `embeddings`, `total_duration` and, if known,
  `prompt_eval_count`. With LocaLM's embedding model that count is an estimate.
- `POST /api/embeddings` takes `prompt` and returns `{"embedding": [...]}`.
- `dimensions` is a `400`. `truncate` is ignored.
- The vectors are returned as the model produces them. They are not normalised.
- An empty `input` list returns an empty `embeddings` list.

## List and inspect models

| Route | Returns |
|---|---|
| `GET /api/tags` | `models`: every chat and embedding model with `name`, `model`, `size`, `modified_at`, `digest` and `details` |
| `GET /api/ps` | `models`: the loaded ones, with `expires_at` and `context_length` in place of `modified_at` |
| `POST /api/show` | One model, named in `model` or `name`: `details`, `model_info`, `modified_at`, `capabilities` |
| `GET /api/version` | `{"version": "..."}`, the version of LocaLM |

- `details` holds `format`, `family`, `families`, `parameter_size` (such as `8B`) and `quantization_level` (such as `Q4_K_M`).
  The last two are read from the file or folder name and are empty when it does not say. `parent_model` is always empty.
- `digest` is the file's SHA-256 when it is recorded, or else an ID that stays the same when you rename the model.
- `size` is 0 and `modified_at` is `1970-01-01T00:00:00Z` when the file cannot be read.
- `expires_at` is when the setting `idle_unload_seconds` unloads the model. If that is 0 (the default), it is a date in 2318.
- `size_vram` is not reported.
- `capabilities` can be `completion`, `tools`, `thinking`, `vision` and `embedding`.
- In `/api/show`, `modelfile`, `parameters` and `template` are empty. `verbose` is ignored.

## Copy a model

`POST /api/copy` with `source` and `destination` gives a model a second name for the same file. Nothing is copied. The name may
have letters, digits, `.`, `_` and `-`.

## Errors

An error is `{"error": "MESSAGE"}`. A stream that fails after it started ends with such a line.

| Status | Meaning |
|---|---|
| `400` | A malformed request, or something LocaLM cannot do for you (see below) |
| `401`, `403` | The key is missing or wrong, or lacks the scope |
| `404` | No such model |
| `409` | The model is in use, or the new name is taken |
| `413` | The prompt is longer than the context window |
| `422` | The model cannot do this, for example a reranker asked for embeddings |
| `500` | The generation failed |
| `501` | Downloading, creating and deleting models. Use `localm pull` and `localm rm`. |
| `502` | The model gave an unusable answer |
| `503` | The model cannot be loaded now |

`/api/generate` refuses these with a `400` that names the field: `suffix`, a `template` without `raw`, a `context` that is not
empty, and `images` together with `raw`. `/api/chat` ignores `suffix`, `template` and `context`.
