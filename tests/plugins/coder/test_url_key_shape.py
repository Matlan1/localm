"""A key for a server given by address that cannot go into a header is never
printed back."""

from __future__ import annotations

import pytest

from localm.plugins.coder.backends.http import HTTPBackend

SECRET = "sk-fake-FIRSTPART"


@pytest.mark.parametrize("key", [f"{SECRET}\nSECONDPART", f"{SECRET}\r\nX-Evil: 1", f"{SECRET}\u0142"],
                         ids=["line-break", "header-injection", "not-latin-1"])
@pytest.mark.parametrize("anthropic", [False, True], ids=["bearer", "x-api-key"])
def test_the_error_never_holds_the_key(key, anthropic):
    backend = HTTPBackend("http://127.0.0.1:9/v1", "m", api_key=key, anthropic=anthropic)
    with pytest.raises(Exception) as raised:
        backend.chat([{"role": "user", "content": "hi"}])
    said = f"{raised.value!s} {raised.value!r}"
    print(type(raised.value).__name__, "|", said[:300])
    assert "FIRSTPART" not in said and "SECONDPART" not in said
