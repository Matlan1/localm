# SPDX-License-Identifier: AGPL-3.0-or-later
"""Settings that only the owner may see are not told to a key with config rights, neither by
the settings schema nor in the text of a bug report."""
from __future__ import annotations

from localm.debuglog import install_ring_buffer, logger
from tests.test_comfy_start_words_by_caller import _bearer, served  # noqa: F401


def test_the_schema_tells_the_owner_only_the_media_settings(served):  # noqa: F811
    _app, client, keys, _folder = served
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {}).setdefault("image", {})["comfy"] = {
        "workdir": "OwnerPrivate-media", "launch_cmd": "OwnerPrivate-start.bat"}
    save_config(cfg)

    for who in ("config", "owner"):
        answer = client.get("/v1/config/schema", headers=_bearer(keys[who]))
        assert answer.status_code == 200, answer.text
        told = [word for word in ("OwnerPrivate-media", "OwnerPrivate-start") if word in answer.text]
        assert len(told) == (2 if who == "owner" else 0), (who, told)


def test_a_bug_report_lists_owner_only_settings_for_the_owner_only(served):  # noqa: F811
    _app, client, keys, _folder = served
    from localm.config import update_config
    update_config(lambda c: c.__setitem__("llama_runtime_pin", "b1234567"))

    for who in ("config", "owner"):
        answer = client.post("/api/bug-report", json={"description": "x"}, headers=_bearer(keys[who]))
        assert answer.status_code == 200, answer.text
        text = answer.json()["report_markdown"]
        assert "## Configuration (safe subset)" in text, text
        told = [word for word in ("comfy_launch_cmd", "--owner-flag", "comfy_workdir", "b1234567") if word in text]
        assert len(told) == (4 if who == "owner" else 0), (who, told)


def test_a_bug_report_holds_the_server_log_for_the_owner_only(served):  # noqa: F811
    _app, client, keys, _folder = served
    install_ring_buffer()   # the recent activity a server keeps
    logger.warning("owner-only-log-line-zq")

    for who in ("config", "owner"):
        answer = client.post("/api/bug-report", json={"description": "x", "include_log": True},
                             headers=_bearer(keys[who]))
        assert answer.status_code == 200, answer.text
        text, said = answer.json()["report_markdown"], answer.json().get("log_left_out")
        if who == "owner":
            assert "owner-only-log-line-zq" in text and said is None and "is not included" not in text, text
        else:
            assert "owner-only-log-line-zq" not in text and "## Recent" not in text, text
            assert said and said in text, (said, text)

