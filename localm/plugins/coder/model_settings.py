# SPDX-License-Identifier: AGPL-3.0-or-later
"""The settings that name a provider's or the reviewer's model: the check of a
provider model name when it is saved, and the ids each setting's box offers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from localm.netpolicy import NetworkPolicyError
from localm.remotegate import OffMachineModelRefused

from . import model_catalog

if TYPE_CHECKING:
    from .backends.http import HTTPBackend

KEYS = {"coder_anthropic_model": "anthropic", "coder_openai_model": "openai"}
REVIEWER_KEY = "coder_reviewer_model"


def _withheld(name: str) -> str:
    """Why provider *name* is not asked with the owner's key here, or "" when it
    may be."""
    from localm.config import owner_keys_withheld
    from .providers import PROVIDERS
    if not owner_keys_withheld():
        return ""
    return f"this key may not use the owner's {PROVIDERS[name].label} API key"


def _provider_backend(name: str,
                      updates: Optional[dict] = None,
                      page: bool = False) -> Optional[HTTPBackend]:
    """A backend for provider *name*, or None without a key. The key is the one
    *updates* is about to save, else the saved or environment one; a key
    *updates* removes leaves the environment one. None too where the owner's
    keys are withheld (``config.withheld_owner_keys``) and *updates* holds none.
    Raises as the off-machine gate does."""
    from .backends.http import make_anthropic_backend, make_openai_backend
    from .providers import PROVIDERS, Payer, saved_key
    factory = (make_openai_backend if name == "openai"
               else make_anthropic_backend)
    new = (updates or {}).get(PROVIDERS[name].credential_key)
    if not str(new or "").strip() and _withheld(name):
        return None
    backend = factory(api_key=saved_key(name, Payer(page=page)) if new is None
                      else str(new).strip() or None, gate_mode=None)
    key = backend.provider_key_source()
    if key is None or key[1] is None:
        return None
    return backend


class NoKey(RuntimeError):
    """There is no key to ask the provider with."""


def pick(setting: str) -> str:
    """List the models of the provider *setting* names, ask for one and save it.
    Returns it, "" when nothing was picked. Raises :class:`NoKey` without a key,
    and as the off-machine gate does."""
    from .cli.repl import ask_for_model
    from .providers import PROVIDERS
    provider = PROVIDERS[KEYS[setting]]
    backend = _provider_backend(provider.name)
    if backend is None:
        raise NoKey(f"No {provider.label} API key: save one with "
                    f"localm config {provider.credential_key}.")
    return ask_for_model(provider, backend, False,
                         "Which model (number or name, blank to keep it as it is)")


def check_saved(updates: dict) -> tuple:
    """``(refusal, warnings)`` for settings about to be saved. A provider model
    name the key does not have is refused; one that cannot be asked about is
    saved, with a warning. Nothing is asked for a blank name or without a key."""
    warnings: list = []
    for setting, name in KEYS.items():
        model = str(updates.get(setting) or "").strip()
        if not model:
            continue
        try:
            backend = _provider_backend(name, updates, page=True)
        except (OffMachineModelRefused, NetworkPolicyError) as e:
            warnings.append(f"{model} was not checked: {e}")
            continue
        if backend is None:
            if _withheld(name):
                warnings.append(f"{model} was not checked: {_withheld(name)}.")
            continue
        result = backend.provider_model_check(model)
        if result.found is False:
            return model_catalog.unknown(
                name, model, backend.provider_models()), warnings
        if result.found is None:
            warnings.append(f"{model} was not checked: {result.problem}")
    return "", warnings


def _offer(models: list, problem: str = "") -> dict:
    return {"models": models, "problem": problem}


def _listed(backend) -> dict:
    listed = backend.provider_models()
    return _offer([entry.id for entry in listed.entries], listed.problem)


def _served(url: str) -> dict:
    """The model ids an OpenAI-compatible server at *url* lists."""
    from localm.bindhost import is_loopback_host
    from localm.netpolicy import check_url_shape

    from .backends.http import HTTPBackend
    leaves = not is_loopback_host(check_url_shape(url))
    found = HTTPBackend(url.rstrip("/"), "-", pinned=leaves,
                        gate_mode=None).probe()
    if found["models"] is None:
        why = (f"HTTP {found['status']}" if found["status"] else "no answer")
        return _offer([], f"The reviewer server's model list could not be read ({why}).")
    return _offer(found["models"])


def _reviewer_offer() -> dict:
    """The ids of the configured reviewer target: a provider's, a server URL's,
    or the installed models for ``local``. Nothing for the agent's own model."""
    from localm.config import load_config
    target = str(load_config().get("coder_reviewer") or "").strip()
    low = target.lower()
    if low == "local":
        from localm.config import load_registry
        return _offer(sorted(load_registry()))
    if low in ("openai", "anthropic"):
        backend = _provider_backend(low, page=True)
        return (_listed(backend) if backend is not None
                else _offer([], _withheld(low)))
    if low.startswith(("http://", "https://")):
        return _served(target)
    return _offer([])


def suggestions(setting: str) -> dict:
    """``{"models": [ids], "problem": str}`` for the box of *setting*; empty for
    a setting that names no model. Never raises."""
    try:
        if setting == REVIEWER_KEY:
            return _reviewer_offer()
        name = KEYS.get(setting)
        if name is None:
            return _offer([])
        backend = _provider_backend(name, page=True)
        return (_listed(backend) if backend is not None
                else _offer([], _withheld(name)))
    except (OffMachineModelRefused, NetworkPolicyError) as e:
        return _offer([], str(e))
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("coder: model ids for %s not read: %s",
                       setting, type(e).__name__)
        return _offer([], f"The list could not be read ({type(e).__name__}).")


def register() -> None:
    """Have the settings save checks ask :func:`check_saved`."""
    from localm import settings_schema
    settings_schema.add_save_check(check_saved)


def unregister() -> None:
    from localm import settings_schema
    settings_schema.remove_save_check(check_saved)
