# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a browser gets from the API itself: the list of all calls at /docs, drawn
by the Swagger UI files that ship with localm, and a short page at / of an API-only
server that other computers can reach."""

from __future__ import annotations

from html import escape
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

_VENDOR = Path(__file__).resolve().parents[2] / "plugins" / "gui" / "static" / "vendor"

#: The Swagger UI files by address, as (file, media type).
DOCS_FILES = {
    "/docs/swagger-ui.js": (_VENDOR / "swagger-ui-bundle.js", "text/javascript"),
    "/docs/swagger-ui.css": (_VENDOR / "swagger-ui.css", "text/css"),
}


def heading(path: str) -> str:
    """The heading a call is listed under, from its path: the first part after
    ``/v1`` or ``/api``. ``/v1/chat/completions`` and ``/api/chat`` are "Chat"."""
    parts = [part for part in path.split("/") if part]
    name = parts[1] if len(parts) > 1 and parts[0] in ("v1", "api") else (parts or ["other"])[0]
    words = name.replace("-", " ")
    return words[:1].upper() + words[1:]


def _describe(schema: dict) -> dict:
    """*schema* with a heading for every call and the API key as an optional login."""
    for path, calls in schema["paths"].items():
        for call in calls.values():
            call.setdefault("tags", [heading(path)])
    schema.setdefault("components", {})["securitySchemes"] = {
        "API key": {"type": "http", "scheme": "bearer"}}
    schema["security"] = [{"API key": []}, {}]
    return schema


def add_api_docs(app: FastAPI) -> None:
    """Serve /docs with its files, send /redoc there, and give the schema its
    headings and the key."""
    generate = app.openapi

    def openapi() -> dict:
        return app.openapi_schema or _describe(generate())

    app.openapi = openapi

    async def docs(request: Request) -> HTMLResponse:
        root = request.scope.get("root_path", "").rstrip("/")
        page = bytes(get_swagger_ui_html(
            openapi_url=root + "/openapi.json", title="LocaLM API",
            swagger_js_url=root + "/docs/swagger-ui.js",
            swagger_css_url=root + "/docs/swagger-ui.css",
            swagger_favicon_url="data:,",
            swagger_ui_parameters={"validatorUrl": None}).body).decode()
        return HTMLResponse(page.replace(
            "<script>", f'<script nonce="{request.state.csp_nonce}">'))

    async def docs_file(request: Request) -> FileResponse:
        path, media_type = DOCS_FILES[request.url.path]
        return FileResponse(path, media_type=media_type)

    async def redoc(request: Request) -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    app.add_route("/docs", docs, include_in_schema=False)
    app.add_route("/redoc", redoc, include_in_schema=False)
    for address in DOCS_FILES:
        app.add_route(address, docs_file, include_in_schema=False)


_NETWORK_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LocaLM is running</title>
<style>
:root { color-scheme: light dark; }
body { font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 3rem auto; padding: 0 1rem; }
code { font-size: 1.05em; overflow-wrap: anywhere; }
</style>
</head>
<body>
<h1>LocaLM is running</h1>
<p>This server has no page for a browser. Programs use it with one of these addresses:</p>
<ul>
<li>Programs made for OpenAI: <code>@ADDRESS@/v1</code></li>
<li>Programs made for Ollama or Anthropic: <code>@ADDRESS@</code></li>
</ul>
<p>If this LocaLM has an API key, the program needs it too.</p>
<p>The list of all calls opens only on the computer LocaLM runs on.</p>
</body>
</html>
"""


def network_page(request: Request) -> HTMLResponse:
    """The page at / of an API-only server that other computers can reach."""
    address = str(request.base_url).rstrip("/")
    return HTMLResponse(_NETWORK_PAGE.replace("@ADDRESS@", escape(address)))
