# Connect other programs

Programs written for OpenAI, Anthropic or Ollama can use your local models. You give them three things: an address, a key and
a model name.

First download a model and start LocaLM. The page (`localm gui`) serves the API too, so you do not need both:

```bash
localm pull llama3.2-3b      # once
localm serve llama3.2-3b
```

## Address, key and model

| The program speaks | Address | Key |
|---|---|---|
| OpenAI | `http://127.0.0.1:8642/v1` | `Authorization: Bearer KEY` |
| Anthropic | `http://127.0.0.1:8642` | `x-api-key: KEY` |
| Ollama | `http://127.0.0.1:8642` | `Authorization: Bearer KEY` |

- **Address:** if port 8642 is taken, LocaLM uses another one. It prints the address when it starts, and `localm status`
  shows it.
- **Key:** without a key set up in LocaLM, programs on this computer need none. If the program insists on one, type anything.
- **Model:** the full name, as `localm list` shows it. The model above is called `Llama-3.2-3B-Instruct-Q4_K_M` there. The name
  `localm` means the model that is loaded. While none is loaded, such a request is refused.

Some programs only accept fixed names, such as `gpt-4o`. Give your model that name as a second one:

```bash
localm alias Llama-3.2-3B-Instruct-Q4_K_M gpt-4o
```

## Examples

### curl

```bash
curl http://127.0.0.1:8642/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Llama-3.2-3B-Instruct-Q4_K_M", "messages": [{"role": "user", "content": "Say hello."}]}'
```

In Windows PowerShell:

```powershell
$body = '{"model": "Llama-3.2-3B-Instruct-Q4_K_M", "messages": [{"role": "user", "content": "Say hello."}]}'
$reply = Invoke-RestMethod http://127.0.0.1:8642/v1/chat/completions -Method Post -ContentType application/json -Body $body
$reply.choices[0].message.content
```

### OpenAI client (Python)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8642/v1", api_key="KEY")
reply = client.chat.completions.create(
    model="Llama-3.2-3B-Instruct-Q4_K_M",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(reply.choices[0].message.content)
```

The client also reads the environment variables `OPENAI_BASE_URL` and `OPENAI_API_KEY`. Use them for a program that has no
field for the address.

### Anthropic client (Python)

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8642", api_key="KEY")
reply = client.messages.create(
    model="Llama-3.2-3B-Instruct-Q4_K_M",
    max_tokens=500,
    messages=[{"role": "user", "content": "Say hello."}],
)
print(reply.content[0].text)
```

The environment variables are `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`.

### Ollama client (Python)

```python
from ollama import Client

client = Client(host="http://127.0.0.1:8642", headers={"Authorization": "Bearer KEY"})
reply = client.chat(
    model="Llama-3.2-3B-Instruct-Q4_K_M",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(reply.message.content)
```

Some programs always look for Ollama on port 11434. Start LocaLM there:

```bash
localm serve llama3.2-3b --port 11434
```

## Make a key for a program

Set an owner key first. As soon as any key exists, the page and every program need one, and the owner key is the one that may
do everything:

```bash
localm key generate
```

Then make a key that can only chat and list the models. Without `models:read` the program sees only the model in use:

```bash
localm key create "my editor" --scope chat --scope models:read
```

LocaLM shows the key once. `localm key list` shows all keys, and `localm key rm ID` removes one.

| The program needs to | Scope |
|---|---|
| Chat or complete text | `chat` |
| List the models | `models:read` |
| Load or unload models | `models:write` (refused while no key is set up) |
| Get embeddings or rerank | none, any key works |
| Turn speech into text | `voice` |
| Turn text into speech | `tts` |
| Make images | `image` |

[Security](security.md) lists every scope.

## From another computer

LocaLM answers only this computer until you open it to the network. That needs an owner key, made as above:

```bash
localm stop                              # if one is running
localm serve llama3.2-3b -H 0.0.0.0
```

It now uses `https`, with a certificate it made itself. Use the address it prints. The other computer has to trust that
certificate once. Download it from LocaLM, and give the program its path:

Linux and macOS:

```bash
curl -k https://ADDRESS:8642/localm-ca.crt -o localm-ca.crt
export SSL_CERT_FILE="$PWD/localm-ca.crt"
```

Windows PowerShell:

```powershell
curl.exe -k https://ADDRESS:8642/localm-ca.crt -o localm-ca.crt
$env:SSL_CERT_FILE = "$PWD\localm-ca.crt"
```

`SSL_CERT_FILE` works for the Python clients above. For curl use `--cacert localm-ca.crt`. [HTTPS](tls.md) explains how to
trust the certificate for a whole computer.

## From a program in Docker

Inside a container, `127.0.0.1` is the container itself. Use this address for a LocaLM on the same computer:

```text
http://host.docker.internal:8642/v1
```

LocaLM refuses names it does not know, so allow this one and restart it:

```bash
localm config allowed_hosts host.docker.internal
```

This replaces the names set before. Separate several names with commas. On Linux, also start the container with
`--add-host=host.docker.internal:host-gateway`.

If the program still cannot connect, open LocaLM to the network [as above](#from-another-computer). It then uses `https`, and its
certificate does not cover `host.docker.internal`. Use this computer's IP address instead (`https://ADDRESS:8642/v1`), with the
certificate and your key.

[Docker](docker.md) covers LocaLM itself in a container.

## If it does not work

| Answer | Do this |
|---|---|
| Connection refused | Check that LocaLM runs, and the port |
| `400` Host not allowed | Add the name to `allowed_hosts` and restart |
| `401` | The key is missing or wrong |
| `403` Key lacks required scope | Make a key with the scope it names |
| `404` Model is not registered | Use a name from `localm list`, or add it with `localm alias` |
| `413` | The conversation is longer than the model's context window |

## More

- [HTTP API](server-api.md): every endpoint and field, and what differs from OpenAI and Anthropic
- [Ollama API](ollama-api.md)
- [MCP](mcp.md): use LocaLM as a tool in an assistant such as Claude Desktop
