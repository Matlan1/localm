# SPDX-License-Identifier: AGPL-3.0-or-later
"""The online model providers the coder can use, and where each one's saved key
is kept. The only place a provider's base URL and default model are written."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Optional


@dataclass(frozen=True)
class Provider:
    name: str             # "openai" or "anthropic"
    label: str            # the company's name, for messages
    base_url: str
    credential_key: str   # its key in localm.model_source_credentials
    preferred: tuple      # model ids shown first; the first is the default
    key_url: str          # the page where a key is made

    @property
    def default_model(self) -> str:
        return self.preferred[0]


PROVIDERS: dict[str, Provider] = {
    "openai": Provider(
        name="openai", label="OpenAI", base_url="https://api.openai.com/v1",
        credential_key="openai_api_key",
        preferred=("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"),
        key_url="https://platform.openai.com/api-keys"),
    "anthropic": Provider(
        name="anthropic", label="Anthropic", base_url="https://api.anthropic.com/v1",
        credential_key="anthropic_api_key",
        preferred=("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"),
        key_url="https://platform.claude.com/keys/api-keys"),
}


def by_base_url(url: str) -> Optional[Provider]:
    """The provider whose base URL *url* is (a trailing slash ignored), else None."""
    wanted = str(url or "").rstrip("/")
    for provider in PROVIDERS.values():
        if provider.base_url.rstrip("/") == wanted:
            return provider
    return None


@dataclass(frozen=True)
class Payer:
    """Who a run spends Claude and OpenAI money for: the owner, or the LocaLM
    key that started the run."""

    key_hash: Optional[str] = None  # sha256 of that LocaLM key; None is the owner
    page: bool = False              # refusals are shown on a page, so name no command

    def is_owner(self) -> bool:
        from localm import auth
        return self.key_hash is None or auth.is_owner_identity(self.key_hash)

    def may_use_owner_keys(self) -> bool:
        """True for the owner, and for a live LocaLM key that was created with
        the permission. Asked again on every use."""
        from localm import auth
        return self.is_owner() or auth.may_use_owner_provider_keys(self.key_hash)


OWNER = Payer()


class SavedKey:
    """Provider *name*'s key for *payer*, read when called: its own saved key, else
    the owner's (saved, then environment) if it may use them, else "". "" too when
    its saved keys cannot be read."""

    def __init__(self, name: str, payer: Payer = OWNER):
        self.provider = PROVIDERS[name]
        self.payer = payer

    def _own(self) -> tuple:
        """``(value, read_ok)`` of the payer's own saved key; the owner has none."""
        if self.payer.is_owner():
            return None, True
        from localm import auth
        key_id = auth.live_key_id(self.payer.key_hash)
        if key_id is None:
            return None, True
        from localm.model_source_credentials import own_credential
        return own_credential(key_id, self.provider.credential_key)

    def __call__(self) -> str:
        value, read_ok = self._own()
        if not read_ok:
            return ""
        if value:
            return value
        if not self.payer.may_use_owner_keys():
            return ""
        from localm.model_source_credentials import get_credential
        return get_credential(self.provider.credential_key) or ""

    def source(self) -> Optional[str]:
        """"own", "saved", "env" (the last two the owner's), "unreadable" or None."""
        value, read_ok = self._own()
        if not read_ok:
            return "unreadable"
        if value:
            return "own"
        if not self.payer.may_use_owner_keys():
            return None
        from localm.model_source_credentials import get_credential_source
        source = get_credential_source(self.provider.credential_key)
        return "saved" if source == "stored" else source

    def advice(self) -> str:
        """What to do about a missing or refused key, as a sentence or two."""
        from localm.model_source_credentials import credentials_path, env_name
        variable = env_name(self.provider.credential_key)
        unreadable = self.source() == "unreadable"
        if not self.payer.is_owner():
            if unreadable:
                return ("The file with the saved keys cannot be read. Type a key "
                        "for this session.")
            return "Type one for this session or save yours in the Coder tab."
        if unreadable:
            fix = ("type a key for this session" if self.payer.page
                   else f"set the {variable} environment variable")
            return (f"The saved keys cannot be used: {credentials_path().name} "
                    f"cannot be read. Repair or remove that file, or {fix}.")
        if self.payer.page:
            return ("Type one for this session, or save one in Settings > "
                    "Plugins > Coder.")
        return (f"Save a valid key with `localm config "
                f"{self.provider.credential_key}`, or set the {variable} "
                "environment variable.")


def saved_key(name: str, payer: Payer = OWNER) -> SavedKey:
    """A function returning provider *name*'s key for *payer* as it is now."""
    return SavedKey(name, payer)


def in_payers_environment(method):
    """Run *method* with the server's provider variables left out of every
    program it starts, when the agent's payer may not use the owner's keys, and
    with each command it waits for as one of the agent's run (:mod:`.leftovers`). The
    first argument is the Agent, or an object whose ``agent`` is."""
    @wraps(method)
    def run(self, *args, **kwargs):
        from localm.config import withheld_owner_keys
        from .leftovers import of_run
        agent = getattr(self, "agent", self)
        with withheld_owner_keys(getattr(agent, "_provider_env_withheld", False)), \
                of_run(getattr(agent, "job_owner", None)):
            return method(self, *args, **kwargs)
    return run
