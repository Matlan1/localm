# SPDX-License-Identifier: AGPL-3.0-or-later
"""The address of the owner's ComfyUI is told to the owner only: whoever reaches that address
drives ComfyUI without a key."""
from __future__ import annotations

import json
import urllib.error

import pytest

from localm.media.comfy_client import _with_warning
from localm.pathscrub import OwnerText, scoped_path_scrubber
from tests.test_comfy_start_words_by_caller import PAGES, _bearer, _fresh, _outcome, served  # noqa: F401

ADDRESS = "127.0.0.1:1"


@pytest.mark.parametrize("outcome", ["up", "ends"])
@pytest.mark.parametrize("plugin", PAGES)
def test_only_the_owner_is_told_the_address(served, monkeypatch, plugin, outcome):  # noqa: F811
    _app, client, keys, folder = served
    # "ends": no ComfyUI answers, and the program a launch starts ends at once.
    _outcome(monkeypatch, outcome, folder)
    if outcome == "up":
        monkeypatch.setattr("localm.media.comfy_client._comfy_alive", lambda *a, **k: True)
    prefix = PAGES[plugin][0]
    for method, route in (("GET", "comfy-models"), ("POST", "comfy-launch"), ("GET", "comfy-inputs")):
        owner = client.request(method, f"/api/{prefix}/{route}", headers=_bearer(keys["owner"]))
        other = client.request(method, f"/api/{prefix}/{route}", headers=_bearer(keys[plugin]))
        assert owner.status_code == 200 and other.status_code == 200, (owner.text, other.text)
        assert ADDRESS in owner.json()["api_url"], route
        assert "api_url" not in other.json() and ADDRESS not in json.dumps(other.json()), (route, other.text)


@pytest.mark.parametrize("plugin", PAGES)
def test_the_events_of_a_job_that_finds_no_comfyui_name_it_to_the_owner_only(served, monkeypatch, plugin):  # noqa: F811
    _app, client, keys, folder = served
    route, body = PAGES[plugin]
    for who in (plugin, "owner"):
        _fresh()
        _outcome(monkeypatch, "cannot-start", folder)
        job = client.post(f"/api/{route}", json=body, headers=_bearer(keys[who]))
        assert job.status_code == 200, job.text
        events = client.get(f"/api/jobs/{job.json()['job_id']}/events", headers=_bearer(keys[who])).text
        assert '"comfy_missing"' in events, events
        assert (ADDRESS in events) is (who == "owner"), events


@pytest.mark.parametrize("plugin", PAGES)
def test_a_submission_that_does_not_arrive_names_it_to_the_owner_only(served, monkeypatch, plugin):  # noqa: F811
    _app, client, keys, _folder = served
    route, body = PAGES[plugin]

    def refused(*a, **k):
        raise urllib.error.URLError("refused")

    for who in (plugin, "owner"):
        _fresh()
        monkeypatch.setattr("localm.media.comfy_client._comfy_alive", lambda *a, **k: True)
        monkeypatch.setattr("localm.media.comfy_client._comfy_urlopen", refused)
        job = client.post(f"/api/{route}", json=body, headers=_bearer(keys[who]))
        assert job.status_code == 200, job.text
        events = client.get(f"/api/jobs/{job.json()['job_id']}/events", headers=_bearer(keys[who])).text
        assert "Could not connect to ComfyUI" in events, events
        assert (ADDRESS in events) is (who == "owner"), events


def test_a_warning_added_to_a_text_for_the_owner_keeps_the_words_for_others():
    said = _with_warning(OwnerText("at http://10.0.0.9:1", "public words"), "WARNING: a copy stays.")

    assert said == "at http://10.0.0.9:1\nWARNING: a copy stays."
    assert scoped_path_scrubber()(said) == "public words\nWARNING: a copy stays."

