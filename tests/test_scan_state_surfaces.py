# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every scan state shows the same way wherever the scan state of a model is
shown: the model detail route (``/v1/models/{id}``) carries the stored scan
summary the model list carries, and ``localm list`` names the state in a Scan
column. Each of the nine states a model can be in is built once and read back
from each place."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.model_manager import model_scan
from tests.test_gguf_integrity_scan import basic_tensors, write_gguf

ACK_AT = "2026-12-10T00:00:00Z"

pytestmark = pytest.mark.usefixtures("loader_accepts")

# state name -> (Scan column text, tone)
EXPECTED = {
    "not-scanned": ("not scanned", "dim"),
    "changed-since": ("not scanned", "dim"),
    "not-finished": ("scan not finished", "dim"),
    "unreadable": ("scan record unreadable", "warn"),
    "clean": ("checked, nothing found", "ok"),
    "incomplete": ("scan incomplete", "warn"),
    "kept": ("kept as is", "warn"),
    "unsafe-file": ("unsafe file", "bad"),
    "check-file": ("check file", "warn"),
}


def _scanned(path: Path, **record) -> dict:
    report = model_scan.scan_model_path(path)
    rec = model_scan.result_record(report, model_scan.file_stamp(path))
    rec.update(record)
    return rec


def build_entries(tmp_path: Path) -> dict:
    """name -> (registry entry, file path), one per state."""
    out: dict = {}

    def add(state: str, path: Path, record) -> None:
        entry = {"path": str(path), "source": "local", "model_type": "llm"}
        if record is not None:
            entry[model_scan.INTEGRITY_KEY] = record
        out[state] = entry

    def gguf(name: str, **kw) -> Path:
        return write_gguf(tmp_path / f"{name}.gguf", basic_tensors(), template="{{ messages }} " + name, **kw)

    p = gguf("not-scanned")
    add("not-scanned", p, None)
    p = gguf("changed-since")
    add("changed-since", p, _scanned(p))
    p.write_bytes(p.read_bytes() + b"\x00" * 64)
    p = gguf("not-finished")
    add("not-finished", p, model_scan.pending_record(model_scan.file_stamp(p)))
    p = gguf("unreadable")
    add("unreadable", p, "garbage")
    p = gguf("clean")
    add("clean", p, _scanned(p))
    p = write_gguf(tmp_path / "incomplete.gguf", basic_tensors() + [("odd.weight", (64,), 142, b"\x01" * 64)])
    add("incomplete", p, _scanned(p))
    p = gguf("kept", trailing=b"MZ\x90\x00" + bytes(range(256)) * 64)
    rec = _scanned(p)
    add("kept", p, rec)
    out["kept"]["integrity_ack"] = {"codes": rec["codes"], "stamp": model_scan.file_stamp(p), "at": ACK_AT}
    p = gguf("unsafe-file", trailing=b"MZ\x90\x00" + bytes(range(256)) * 64)
    add("unsafe-file", p, _scanned(p))
    p = gguf("check-file", trailing=b"MZ\x90\x00" + bytes(range(256)) * 64)
    add("check-file", p, _scanned(p, severity="medium"))
    return out


@pytest.fixture
def entries(tmp_path):
    return build_entries(tmp_path)


def test_the_fixture_puts_every_model_in_the_state_it_is_named_for(entries):
    seen = {}
    for name, entry in entries.items():
        summary = model_scan.integrity_summary(entry, Path(entry["path"]))
        seen[name] = (summary["state"], summary.get("verdict"), summary.get("severity"),
                      bool(summary.get("acknowledged")))
    assert seen == {
        "not-scanned": ("missing", None, None, False),
        "changed-since": ("stale", None, None, False),
        "not-finished": ("pending", None, None, False),
        "unreadable": ("unreadable", None, None, False),
        "clean": ("fresh", "clean", None, False),
        "incomplete": ("fresh", "incomplete", None, False),
        "kept": ("fresh", "findings", "high", True),
        "unsafe-file": ("fresh", "findings", "high", False),
        "check-file": ("fresh", "findings", "medium", False),
    }


# ---- the model detail route ------------------------------------------------

@pytest.fixture
def v1_client():
    from localm.inference.http_server import create_app
    engine = type("E", (), {"display_name": "none", "loaded": False})()
    app = create_app(engine)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.shell_token}"}) as client:
        yield client


@pytest.mark.parametrize("state", sorted(EXPECTED))
def test_the_model_detail_route_carries_the_scan_summary_the_list_carries(v1_client, entries, state):
    entry = entries[state]
    with patch("localm.config.load_registry", return_value={state: entry}):
        data = v1_client.get(f"/v1/models/{state}").json()
    assert data["integrity"] == model_scan.integrity_summary(entry, Path(entry["path"]))


def test_a_folder_has_an_integrity_field_only_when_the_scan_covers_it(v1_client, tmp_path):
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / "config.json").write_text("{}")
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "tokenizer_config.json").write_text("{}")
    models = {n: {"path": str(tmp_path / n), "source": "local"} for n in ("voice", "hf")}
    with patch("localm.config.load_registry", return_value=models):
        assert "integrity" not in v1_client.get("/v1/models/voice").json()
        assert v1_client.get("/v1/models/hf").json()["integrity"] == {"state": "missing"}


def test_a_model_the_scan_does_not_cover_has_no_integrity_field(v1_client, tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 16)
    reg = {"a": {"path": str(f), "source": "local", "model_type": "llm"}}
    with patch("localm.config.load_registry", return_value=reg):
        data = v1_client.get("/v1/models/a").json()
    assert "integrity" not in data


def test_a_scan_record_that_cannot_be_read_does_not_fail_the_detail_route(v1_client, entries):
    entry = entries["clean"]
    with patch("localm.config.load_registry", return_value={"clean": entry}), \
            patch("localm.model_manager.model_scan.integrity_summary", side_effect=ValueError("bad record")):
        res = v1_client.get("/v1/models/clean")
    assert res.status_code == 200
    assert res.json()["integrity"] == {"state": "unreadable"}


# ---- localm list -----------------------------------------------------------

def _list_rows(monkeypatch, entries) -> dict:
    import localm.model_manager as mm
    import localm.model_manager.registry as registry_mod
    monkeypatch.setattr(mm, "load_registry", lambda: dict(entries))
    rows: list = []
    monkeypatch.setattr(registry_mod.Table, "add_row", lambda self, *cells, **kw: rows.append(cells))
    cols: list = []
    real_add_column = registry_mod.Table.add_column
    monkeypatch.setattr(registry_mod.Table, "add_column",
                        lambda self, header, *a, **kw: (cols.append(header), real_add_column(self, header, *a, **kw))[1])
    registry_mod.list_models()
    assert "Scan" in cols, cols
    at = cols.index("Scan")
    return {str(cells[0]).replace("[red]", "").replace("[/red]", ""): cells[at] for cells in rows}


@pytest.mark.parametrize("state", sorted(EXPECTED))
def test_localm_list_names_every_scan_state(monkeypatch, entries, state):
    label, tone = EXPECTED[state]
    cell = _list_rows(monkeypatch, entries)[state]
    assert label in cell, cell
    colour = {"bad": "red", "warn": "yellow", "ok": "green", "dim": "dim"}[tone]
    assert cell.startswith(f"[{colour}]"), cell


def test_localm_list_shows_no_scan_text_for_a_model_the_scan_does_not_cover(monkeypatch, tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 16)
    cell = _list_rows(monkeypatch, {"a": {"path": str(f), "source": "local", "model_type": "llm"}})["a"]
    assert cell == "-"


# ---- the MCP list_models tool ---------------------------------------------

def _mcp_lines(entries) -> dict:
    from tests.test_mcpserver import _req, _server
    server, _ = _server()
    with patch("localm.config.load_registry", return_value=dict(entries)):
        resp = _req(server, "tools/call", {"name": "list_models", "arguments": {}})
    return {line.split()[0]: line for line in resp["result"]["content"][0]["text"].splitlines()}


@pytest.mark.parametrize("state", sorted(EXPECTED))
def test_the_mcp_model_list_names_every_scan_state(entries, state):
    assert f"scan: {EXPECTED[state][0]}" in _mcp_lines(entries)[state]


def test_the_mcp_model_list_has_no_scan_text_for_a_model_the_scan_does_not_cover(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 16)
    assert "scan:" not in _mcp_lines({"a": {"path": str(f), "source": "local"}})["a"]


# ---- the shared wording ----------------------------------------------------

def test_a_fresh_record_with_a_verdict_this_localm_does_not_write_is_never_clean():
    summary = {"state": "fresh", "verdict": "something-new", "severity": None, "acknowledged": None}
    assert model_scan.state_words(summary) == ("scan record unreadable", "warn")


def test_state_words_is_none_for_a_model_the_scan_does_not_cover():
    assert model_scan.state_words(None) is None


# ---- the model list of the GUI (the pick-lists read it) --------------------

PROBLEM_KEY = {
    "unsafe-file": "unsafe-file", "check-file": "check-file", "incomplete": "incomplete",
    "unreadable": "unreadable", "kept": "kept", "not-finished": "not-finished",
}


@pytest.fixture
def gui_rows(tmp_path, monkeypatch):
    import localm.config as cfg
    from fastapi import FastAPI
    from localm.plugins.gui.web import attach_gui
    home = tmp_path / ".localm"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    built = build_entries(tmp_path)
    cfg.update_registry(lambda reg: reg.update(built))
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: {"status": "loaded", "model": name},
               active_model=lambda: "")
    with TestClient(app) as client:
        yield {m["name"]: m for m in client.get("/api/models").json()["models"]}


@pytest.mark.parametrize("state", sorted(EXPECTED))
def test_a_gui_model_row_names_its_scan_problem_only_when_it_has_one(gui_rows, state):
    assert gui_rows[state].get("scan_problem") == PROBLEM_KEY.get(state)


@pytest.mark.parametrize("state", sorted(WARNING_TEXT := {
    "unsafe-file": "its integrity scan found", "check-file": "its integrity scan found",
    "incomplete": "could not check everything", "not-finished": "did not finish",
    "unreadable": "scan record unreadable; details: the info button on the Models page",
    "kept": "kept as is; details: the info button on the Models page"}))
def test_a_gui_model_row_carries_the_warning_the_load_prints_with_the_page_s_own_way_to_more(gui_rows, state):
    assert WARNING_TEXT[state] in gui_rows[state]["load_warning"]
    assert gui_rows[state]["load_warning"].endswith("details: the info button on the Models page")


@pytest.mark.parametrize("state", ["not-scanned", "changed-since", "clean"])
def test_a_gui_model_row_without_a_problem_has_no_warning(gui_rows, state):
    assert "load_warning" not in gui_rows[state]


def test_the_row_warning_is_the_text_the_engine_logs_at_load(entries):
    for state in ("unsafe-file", "incomplete", "not-finished"):
        entry = entries[state]
        path = Path(entry["path"])
        assert model_scan.load_warning_for(entry, path, state) == model_scan.pick_warning(entry, path, state)
        with patch("localm.config.load_registry", return_value={state: entry}):
            assert model_scan.unchecked_load_warning(path, state, log=False) == \
                model_scan.load_warning_for(entry, path, state)


def test_problem_state_names_the_six_problems_and_nothing_else(entries):
    seen = {}
    for state, entry in entries.items():
        problem = model_scan.problem_state(model_scan.integrity_summary(entry, Path(entry["path"])))
        seen[state] = problem[0] if problem else None
    assert seen == {s: PROBLEM_KEY.get(s) for s in EXPECTED} | {"not-finished": "not-finished"}
    assert model_scan.problem_state(None) is None
    assert model_scan.problem_state({"state": "fresh", "verdict": "something-new"})[0] == "unreadable"
