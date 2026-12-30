# SPDX-License-Identifier: AGPL-3.0-or-later
"""The address of the owner's ComfyUI is told to the owner only: whoever reaches that address
drives ComfyUI without a key."""
from __future__ import annotations

import json

import pytest

from tests.test_comfy_start_words_by_caller import PAGES, _bearer, _outcome, served  # noqa: F401

ADDRESS = "127.0.0.1:1"


@pytest.mark.parametrize("outcome", ["up", "nothing to launch"])
@pytest.mark.parametrize("plugin", PAGES)
def test_only_the_owner_is_told_the_address(served, monkeypatch, plugin, outcome):  # noqa: F811
    _app, client, keys, folder = served
    _outcome(monkeypatch, "up", folder)
    monkeypatch.setattr("localm.media.comfy_client._comfy_alive", lambda *a, **k: outcome == "up")
    prefix = PAGES[plugin][0]
    for method, route in (("GET", "comfy-models"), ("POST", "comfy-launch")):
        owner = client.request(method, f"/api/{prefix}/{route}", headers=_bearer(keys["owner"]))
        other = client.request(method, f"/api/{prefix}/{route}", headers=_bearer(keys[plugin]))
        assert owner.status_code == 200 and other.status_code == 200, (owner.text, other.text)
        assert ADDRESS in owner.json()["api_url"], route
        assert "api_url" not in other.json() and ADDRESS not in json.dumps(other.json()), (route, other.text)
