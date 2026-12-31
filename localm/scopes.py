# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Capability / permission scopes for localm.

A *scope* is a single capability string that an API key (permission system) can
be granted, and that a route, plugin, or chat tool can require. Every plugin
owns a scope equal to its name (the coder plugin -> "coder"); cross-cutting
kernel capabilities have explicit scopes ("models:write", "config:write", ...).

This module is the single source of truth shared by the permission system, the
plugin engine, and the chat control surface.
"""

from __future__ import annotations

# --- Kernel capabilities (not owned by any one plugin) --------------------- #
MODELS_READ   = "models:read"     # list / inspect models
MODELS_WRITE  = "models:write"    # load / unload / pull / remove / alias models
CONFIG_READ   = "config:read"     # read settings
CONFIG_WRITE  = "config:write"    # change settings
PLUGINS_READ  = "plugins:read"    # list / inspect plugins
PLUGINS_ADMIN = "plugins:admin"   # enable/disable/install/uninstall (privileged)
KEYS_ADMIN    = "keys:admin"      # create / scope / revoke API keys (privileged)
ADMIN         = "admin"           # wildcard owner scope: implies every scope

# First-party plugin capabilities (each == the plugin's name). A third-party
# plugin registers its own scope at install time via is_valid_scope(extra=...).
CHAT  = "chat"     # the built-in, always-enabled chat plugin
CODER = "coder"            # restricted coder: read + confined edit, no shell
CODER_FULL = "coder:full"  # unrestricted coder (shell exec); PRIVILEGED, owner-only to mint
IMAGE = "image"
MUSIC = "music"
VIDEO = "video"
RAG   = "rag"
RAG_ADD = "rag:add"        # Knowledge: search, and add, change or remove only what the key added
RAG_SEARCH = "rag:search"  # Knowledge: search only
WEB   = "web"
VOICE = "voice"
MCP   = "mcp"
BROWSER = "browser"
JOBS = "jobs"
MEMORY = "memory"
TTS = "tts"
EXLLAMA = "exllama"

KERNEL_SCOPES: dict[str, str] = {
    MODELS_READ:   "List and inspect installed models",
    MODELS_WRITE:  "Load, unload, download, remove, or alias models",
    CONFIG_READ:   "Read settings",
    CONFIG_WRITE:  "Change settings",
    PLUGINS_READ:  "List and inspect plugins",
    PLUGINS_ADMIN: "Enable, disable, install, or uninstall plugins (privileged)",
    KEYS_ADMIN:    "Create, scope, and revoke API keys (privileged)",
    ADMIN:         "Full access - implies every other capability",
}

# First-party plugin scopes shipped in-tree (third-party add their own at install).
BUILTIN_PLUGIN_SCOPES: dict[str, str] = {
    CHAT:  "Chat (built-in, always enabled)",
    CODER: "AI coding agent - restricted: read + edit files (no shell)",
    IMAGE: "Image generation",
    MUSIC: "Music generation",
    VIDEO: "Video generation",
    RAG:   "Knowledge base / retrieval",
    WEB:   "Web search and fetch",
    VOICE: "Speech-to-text",
    MCP:   "MCP server interface",
    BROWSER: "Automated web browser (navigate, read, click, fill)",
    JOBS:  "Scheduled recurring tasks",
    MEMORY: "Durable chat memory",
    TTS:   "Text-to-speech",
    EXLLAMA: "EXL2 and EXL3 models through ExLlama (no routes of its own)",
}

# Capability variants that are not a plugin name of their own.
EXTRA_SCOPES: dict[str, str] = {
    CODER_FULL: "AI coding agent - FULL: shell execution + edits (privileged)",
    RAG_ADD: "Knowledge base - search and add; changes only what the key added",
    RAG_SEARCH: "Knowledge base - search only",
}

# The wider scopes that include a scope, besides ADMIN.
_INCLUDED_IN: dict[str, tuple[str, ...]] = {
    CODER: (CODER_FULL,),
    RAG_ADD: (RAG,),
    RAG_SEARCH: (RAG_ADD, RAG),
}

# Scopes that are never granted implicitly or to an untrusted key.
PRIVILEGED_SCOPES = frozenset(
    {PLUGINS_ADMIN, KEYS_ADMIN, CONFIG_WRITE, ADMIN, CODER_FULL})


def all_known_scopes() -> set[str]:
    """Every scope localm ships with (kernel + first-party plugins + variants)."""
    return set(KERNEL_SCOPES) | set(BUILTIN_PLUGIN_SCOPES) | set(EXTRA_SCOPES)


def is_valid_scope(scope: str, *, extra: set[str] | None = None) -> bool:
    """True if *scope* is a known kernel/first-party scope, a registered
    third-party scope (*extra*), or a well-formed plugin-name scope."""
    if not isinstance(scope, str) or not scope:
        return False
    if scope in all_known_scopes():
        return True
    if extra and scope in extra:
        return True
    # plugin-name scope: a bare identifier (a plugin owns the scope == its name)
    return scope.replace("-", "_").isidentifier()


def unknown_scope_refusal(scope_list, installed=()) -> str | None:
    """Why a key must not be minted with *scope_list*, or None when every scope
    in it is localm's own or one of the *installed* plugin scopes. Names each
    unknown scope with the closest known one."""
    import difflib
    known = all_known_scopes() | set(installed or ())
    named: list[str] = []
    for sc in normalize(scope_list or ()):
        if sc in known:
            continue
        sc = sc.encode("utf-8", "backslashreplace").decode("utf-8")
        close = difflib.get_close_matches(sc, sorted(known), n=1, cutoff=0.6)
        named.append(f"{sc} (did you mean '{close[0]}'?)" if close else sc)
    if not named:
        return None
    return (f"Unknown scope(s): {', '.join(named)}. A key can hold localm's own "
            "scopes and those of installed plugins.")


def core_reads(granted) -> dict:
    """What a caller may open of the page's own tabs, ``granted(scope)`` saying what it
    holds: ``{"chat", "models", "plugins", "settings"}``."""
    return {"chat": granted(CHAT), "models": granted(MODELS_READ),
            "plugins": granted(PLUGINS_READ), "settings": granted(CONFIG_READ)}


def grants(held: set[str], required: str) -> bool:
    """Does a key holding *held* scopes satisfy *required*? ADMIN implies every
    scope; a wider scope includes the smaller ones of the same plugin
    (``_INCLUDED_IN``), so a coder:full key passes routes gated on plain coder."""
    return (ADMIN in held or required in held
            or any(wider in held for wider in _INCLUDED_IN.get(required, ())))


def knowledge_right(held: set[str]) -> str | None:
    """The widest right to Knowledge that *held* grants (RAG, RAG_ADD or RAG_SEARCH), None
    when it grants none."""
    return next((right for right in (RAG, RAG_ADD, RAG_SEARCH) if grants(held, right)), None)


def knowledge_choice(held: set[str], may: str | None) -> str | None:
    """*may*, what a collection lets a key do ("read", "write" or None), as far as its scopes
    *held* go: "read" for "write" at one that only searches."""
    return "read" if may and knowledge_right(held) == RAG_SEARCH else may


def is_part_of(smaller: str, scope: str) -> bool:
    """Whether *smaller* is one of localm's smaller variants of *scope*."""
    return scope in _INCLUDED_IN.get(smaller, ())


def normalize(scopes) -> list[str]:
    """De-dupe and sort a scope iterable into a stable list (drops blanks)."""
    return sorted({s.strip() for s in scopes if isinstance(s, str) and s.strip()})
