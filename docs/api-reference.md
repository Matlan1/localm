# API reference

The routes of a plain `localm serve` with their parameters and schemas, generated from the server's OpenAPI description. For what
an endpoint does, its limits and examples, read the [HTTP API guide](server-api.md).

If you read this file on GitHub, the list below is empty: it is filled in when the documentation website is built. The website has
the same description as JSON, in `openapi.json` next to this page. You can also get it yourself.

From a running LocaLM, including the routes of the plugins you enabled:

```bash
curl http://127.0.0.1:8642/openapi.json -o openapi.json
```

This works on the computer LocaLM runs on. A server opened to the network answers `404`.

From a clone with the [development setup](https://github.com/Matlan1/localm/blob/master/docs/development.md), without starting a
server:

```bash
python scripts/export_openapi.py --out openapi.json
```

This one, like the list below, has only the chat plugin. It lacks the routes of the web page and of plugins you have to enable,
such as Knowledge and memory. A few others, such as sign-in and metrics, are in no description. The [guide](server-api.md) covers
those.

You can open the file in any OpenAPI viewer, or generate a client from it.

<!-- openapi-reference -->
