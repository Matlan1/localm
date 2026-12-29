# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Plugin contract (v1): the interface every localm plugin implements, plus the
host API the engine provides to it.

This is a SUPERSET of the legacy CLI manifest in localm/plugins/loader.py. A
plugin may still expose a Click command (``cli_entry = "module:attr"``), but it
can also contribute a *server surface* via ``register(host)``: routes, a GUI
tab, a settings section, and a capability scope. Built-in (in-tree) plugins and
third-party (<data dir>/plugins) plugins use the same contract. Chat is the
canonical built-in, *protected* plugin (cannot be disabled or uninstalled).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, runtime_checkable

#: The sentence shown at every place a third-party plugin is installed.
UNSANDBOXED_NOTICE = ("Third-party plugins run unsandboxed in-process, so "
                      "install only code you trust.")

#: Host<->plugin contract version. Bump on breaking changes; a plugin declares
#: the api_version it targets and the engine refuses incompatible plugins.
API_VERSION = 1

#: Every key a plugin.toml [plugin] table may carry, across BOTH manifest
#: formats: this engine contract (parsed by engine.parse_spec) and the legacy
#: CLI format (parsed by loader.parse_manifest; its own keys are name/version/
#: description/entry plus the separate [tools] table). Both formats share the
#: installed dir; each parser tolerates the other format's keys and warns only
#: on a key known to NEITHER.
KNOWN_PLUGIN_KEYS = frozenset({
    "name", "version", "api_version", "description", "scope",
    "requires_extras", "requires", "capabilities", "data_subdir",
    "protected", "default_enabled", "cli", "register",
    "entry",                                 # legacy CLI manifest key
})


@dataclass
class Surface:
    """A plugin's GUI contribution: a tab in the SPA and/or a settings section."""
    tab_id: str = ""            # "" = no tab (settings-only or headless plugin)
    label: str = ""
    icon: str = ""              # emoji or static-asset name
    assets_dir: str = ""        # static frontend assets, relative to the plugin;
                                # served at /plugins/<name>/ when set
    client_entry: str = ""      # ES module under assets_dir the SPA import()s on
                                # boot for an active plugin (e.g. "tts.js"); the
                                # module exports register(ctx) - a headless plugin
                                # can ship client-side behaviour with no tab
    settings_group: str = ""    # group label for this plugin's settings section
    group: str = ""             # nav category id (e.g. "studio"); the SPA collapses
                                # tabs sharing a group under one parent when 2+ are
                                # enabled, and shows a flat tab when exactly one is


#: The keys a plugin.toml [surface] table understands, derived from the Surface
#: dataclass. An unknown or misspelled key warns; it never fails.
KNOWN_SURFACE_KEYS = frozenset(Surface.__dataclass_fields__)


@dataclass
class ModelRoleDescriptor:
    """Descriptor for a model role a plugin registers and consumes."""
    role_id: str          # e.g. 'image-unet'
    label: str            # e.g. 'Diffusion model (UNet)'
    model_type: str       # one of MODEL_TYPES
    plugin_name: str = "" # filled in by the host/engine at registration time
    required: bool = True
    description: str = ""


@dataclass(frozen=True)
class InferenceBackendDescriptor:
    """An inference backend a plugin offers for a model shape core does not load.

    ``claims(model_path) -> bool`` says whether this backend runs the model at
    *model_path* (a file or a folder). It must be cheap (read a small file at
    most) and must not raise; an exception is logged and read as "not claimed".
    It is asked only for a path the built-in backends would refuse: a ``.gguf``
    file and a Hugging Face folder the HF backend loads never reach it.

    ``create(model_path, **opts) -> BaseBackend`` builds the backend without
    loading it. *opts* carries ``device`` and ``n_ctx`` (either may be None);
    ignore any key you do not use. The backend must run its model in its own
    child process and satisfy ``localm.inference.backends.base.BaseBackend``.

    ``refusal(model_path) -> Optional[str]``, when given, returns the sentence
    a load of *model_path* would be refused with on this machine (wrong
    operating system, no suitable GPU, runtime not installed), or None when it
    could load. It must be cheap, must not start the model's process, and must
    not raise; an exception is logged and read as None. ``localm add`` prints
    it when registering a claimed model.

    ``plugin_name`` is stamped by the host at registration; a value set here is
    replaced.
    """
    name: str
    claims: Callable[[str], bool]
    create: Callable[..., Any]
    label: str = ""
    plugin_name: str = ""
    refusal: Optional[Callable[[str], Optional[str]]] = None


@dataclass
class PluginSettingField:
    """One field a plugin contributes to its own settings section via
    ``host.add_settings()``.

    Stored under ``config["plugins"][<plugin>][key]``, read and written through
    the same ``plugin_config()`` / ``save_plugin_config()`` block the plugin
    already uses; GET/POST ``/v1/plugins/<name>/settings`` is the generic write
    surface, and the GUI renders each field with its per-widget control.
    ``widget`` must be one of ``localm.settings_schema.Widget``'s values, and a
    value that is not raises at ``register()`` time.

    ``default`` is shown and used only until the user (or a config import) sets
    an explicit value in the plugin's own block; it is never written to disk by
    itself. A blank or None save clears an override back to it.
    """
    key: str
    widget: str
    label: str
    help: str = ""
    options: Optional[list] = None       # for widget=SELECT
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    default: Any = None
    # Requires an owner (ADMIN) principal to see or set - use for a field that
    # widens a trust boundary (a shell command, a script/network URL, a host
    # path).
    admin_only: bool = False
    # A widget=SECRET field's value/default are never included in GET/POST
    # /v1/plugins/<name>/settings, regardless of admin_only. Derived from the
    # widget alone, not from a separate flag.


@dataclass
class PluginSpec:
    """Validated manifest of a plugin (superset of loader.PluginManifest)."""
    name: str
    version: str = "0.0.0"
    api_version: int = API_VERSION
    description: str = ""
    scope: str = ""                          # capability scope; defaults to name
    requires_extras: list = field(default_factory=list)   # pip extras to install
    environment: Optional[Any] = None        # own_env.EnvSpec of an [environment] table
    requires: list = field(default_factory=list)          # other plugins this needs
    capabilities: list = field(default_factory=list)      # declared in the manifest; informational
    data_subdir: str = ""                    # one folder name; "" = none
    builtin: bool = False                    # ships in-tree
    protected: bool = False                  # cannot be disabled/uninstalled (chat)
    default_enabled: bool = False            # auto-enabled on first run (preinstalled #0)
    surface: Surface = field(default_factory=Surface)
    cli_entry: str = ""                      # legacy "module:attr" Click command
    register_entry: str = ""                 # "module:attr" -> register(host)
    entry: str = ""                          # legacy "module:attr" entry module that
                                             # holds the [tools] exports
    tool_exports: list = field(default_factory=list)      # [tools] exports: coder
                                             # agent tools a third-party plugin
                                             # exports (loader.PluginManifest's
                                             # key, carried here too)
    path: Optional[str] = None               # plugin directory (third-party)

    def __post_init__(self) -> None:
        if not self.scope:
            self.scope = self.name

    @property
    def tools_only(self) -> bool:
        """True when the manifest declares ``entry`` and no ``register``: the
        coder's tool loader owns it and the engine has nothing to load."""
        return bool(self.entry) and not self.register_entry

    def compatible(self) -> bool:
        """True when this plugin targets an api_version the engine supports."""
        return self.api_version == API_VERSION


@runtime_checkable
class Host(Protocol):
    """The API the engine hands a plugin at register() time. The plugin attaches
    itself through this object.

    What is enforced: a plugin module may not call ``update_config`` (a test
    fails the build), so a plugin writes its own settings block through
    :meth:`save_plugin_config` and any other global config key through
    :meth:`set_global_config`, which applies the settings schema's owner tier to
    the request's caller. What is not enforced: a plugin can still import and
    read ``localm.config`` or the HTTP server module; reading is not restricted.
    """

    api_version: int

    def mount_router(self, router: Any, scope: str | None = None) -> None:
        """Mount *router*; every route needs the plugin's scope, or *scope*, a smaller
        variant of it (``"<scope>:<variant>"``) that the plugin's scope includes."""
    def mount_static(self, directory: str, *, url_prefix: str = "") -> str: ...
    # fields is a list[PluginSettingField]. Rendered/validated generically by
    # GET/POST /v1/plugins/<name>/settings - see PluginSettingField above.
    def add_settings(self, fields: list[PluginSettingField]) -> None: ...
    def data_dir(self) -> Any:
        """The plugin's own data folder as a ``pathlib.Path``, created if
        missing: ``<data dir>/plugin-data/<name>/<data_subdir>`` for a
        third-party plugin (``<data dir>/<data_subdir>`` for a first-party one).
        An uninstall that deletes the plugin's data removes this folder. Raises
        ValueError when the manifest declares no ``data_subdir``."""
        ...
    def register_tab(self, surface: Surface) -> None: ...
    # Config r/w is CONFINED to the plugin's own block; a different name is
    # refused. name is optional and defaults to the plugin's own.
    def plugin_config(self, name: Optional[str] = ...) -> dict: ...
    def save_plugin_config(self, name: Optional[str] = ..., cfg: Optional[dict] = ...) -> None: ...
    def set_global_config(self, request: Any, key: str, value: Any) -> None:
        """Write the global config key *key*. A key the settings schema reserves
        for the owner (an owner-tier or engine-managed key) raises
        ``PermissionError`` unless the caller of *request* is the owner; an
        unknown key or a value the schema rejects raises ``ValueError``."""
        ...
    def caller_is_owner(self, request: Any) -> bool:
        """True when the caller of *request* (a route's ``Request``) is the
        owner: open mode, or an ADMIN/owner key or session."""
        ...
    def caller_principal(self, request: Any) -> Optional[str]:
        """An opaque, stable identity for the key behind *request*, or None in
        open mode or with no valid key. Store it with a resource the caller
        creates and pass it to :meth:`caller_owns` later."""
        ...
    def caller_owns(self, request: Any, owner: Optional[str]) -> bool:
        """Whether the caller of *request* may act on a resource created by
        *owner*: True for a None *owner*, for the owner, and for the same
        principal."""
        ...
    def engine(self) -> Any: ...                          # inference engine handle
    def audit(self, event: str, data: dict) -> None: ...
    def browse_dirs(self, path: str, request: Any) -> dict:
        """Server-side folder picker. Raises PermissionError unless the caller of
        *request* has host filesystem access."""
        ...
    def track(self, stop_callable: Callable[[], None]) -> None:
        """Run *stop_callable* when this plugin is unmounted (disable, uninstall
        or a failed load). Use it to stop a thread or timer the plugin started."""
        ...
    def register_model_role(self, descriptor: ModelRoleDescriptor) -> None:
        """Declare a model slot this plugin needs, by registry ``model_type``.

        ``descriptor.model_type`` must be one of the registry's ``MODEL_TYPES``;
        anything else raises here, at ``register()`` time, rather than surfacing
        later as a role that silently matches nothing. ``plugin_name`` is stamped
        from this plugin's own spec, so a descriptor cannot claim another
        plugin's roles. The host drops them with everything else when the plugin
        is disabled or uninstalled.

        This is a DECLARATION, not an allocation: nothing is reserved or loaded,
        and a user's choice is never restricted to the declared type. What reads
        the declarations is ``GET /api/models/roles`` and the media plugins'
        model picker, which joins them to the active ComfyUI workflow's slots and
        to the registry's own models of each type (``plugins/media_roles.py``).
        See docs/plugins.md, "Model roles"."""
        ...

    def register_inference_backend(self, descriptor: InferenceBackendDescriptor) -> None:
        """Offer a backend for model files or folders the built-in GGUF and
        Hugging Face backends refuse (see :class:`InferenceBackendDescriptor`).

        Registered backends are asked store-installed plugins first, then
        third-party ones, each group in registration order, and the first whose
        ``claims`` returns True builds the backend; the built-ins are always
        asked first, so a registered backend never replaces one. The host drops
        the descriptor when the plugin is disabled or uninstalled, the model's
        refusal returns unchanged, and a running server unloads the models
        loaded on that backend. A plugin that registers one declares
        ``capabilities = ["inference-backend"]`` in its manifest, which lets an
        in-process load (``localm run --no-server``) find it without starting
        the server; in that load there is no server app, so the plugin's
        routes, static mounts and chat hooks are skipped. Raises ValueError for
        a descriptor without a name or with a ``claims``/``create`` that is not
        callable."""
        ...


    def register_chat_hook(self, phase: str, fn: Any, *,
                           priority: int = 0) -> None:
        """Register a transform run on every ``/v1/chat/completions`` turn.

        *phase* is one of:
          - ``"inlet"``  - ``fn(messages, ctx) -> messages`` (sync or async),
            run before token counting and inference.
          - ``"stream"`` - ``fn(token, ctx) -> token`` (SYNC; per streamed text
            piece on the hot path - an async fn is skipped).
          - ``"outlet"`` - ``fn(text, messages, ctx) -> text`` (sync or async),
            run on the final reply.

        Returning None from a hook keeps the prior value (mutate-in-place is
        fine). Lower *priority* runs first; ties keep registration order. A hook
        that raises is logged and skipped, never breaking the turn. The engine
        removes this plugin's hooks automatically on disable/uninstall.

        Hooks are transforms, not controls: a hook that raises is skipped, and
        only the ``/v1/chat/completions`` and ``/v1/completions`` handlers run
        them (not the ``localm run`` REPL, a turn forwarded to a peer, jobs, the
        MCP chat tool, the coder's own engine calls or background generation).
        The routes that answer through the chat handler (``/v1/messages``,
        ``/v1/responses``, Ollama ``/api/chat`` and ``/api/generate``) run
        them too. Do not rely on a hook to enforce a
        privacy or security rule.

        Hooks see scrubbed content text, not model control markers. In a
        streaming turn the outlet runs after all chunks have been sent (for
        record/side-effects only); use a stream hook to rewrite streamed output.
        """
        ...


@runtime_checkable
class Plugin(Protocol):
    """What a plugin module/object exposes. ``register`` / ``unregister`` are
    required. Optional lifecycle hooks: ``on_install`` (called once at every
    install, from any install path; a str it returns is shown to the installer),
    ``on_uninstall(delete_data)`` (called at uninstall), and ``on_first_use``
    (called once the FIRST time the plugin is loaded/activated, persisted so it
    never re-fires on a later server start) are invoked if present."""

    def register(self, host: Host) -> None: ...
    def unregister(self) -> None: ...
