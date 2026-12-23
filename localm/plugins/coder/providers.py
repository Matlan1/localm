# SPDX-License-Identifier: AGPL-3.0-or-later
"""The online model providers the coder can use, and where each one's saved key
is kept. The only place a provider's base URL and default model are written."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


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


def saved_key(name: str) -> Callable[[], str]:
    """A function returning provider *name*'s key as it is now (the saved one,
    else its environment variable), "" when there is none."""
    credential_key = PROVIDERS[name].credential_key

    def read() -> str:
        from localm.model_source_credentials import get_credential
        return get_credential(credential_key) or ""

    return read
