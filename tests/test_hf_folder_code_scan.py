"""The integrity scan of a Hugging Face model folder names the code it carries,
reads it without running anything, and calls it a finding only when it will run."""
from __future__ import annotations

import json
import time

import pytest

from localm.model_manager import folder_code, model_scan
from localm.model_manager.template_lint import VERDICT_CLEAN, VERDICT_FINDINGS


def _folder(tmp_path, config=None, files=None):
    folder = tmp_path / "hf"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config or {"model_type": "llama"}))
    for name, text in (files or {}).items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return folder


@pytest.fixture
def trust(monkeypatch):
    state = {"on": False}
    monkeypatch.setattr(model_scan, "_trust_setting", lambda: state["on"])
    return state


def _codes(report):
    return {f.code for f in report.findings}


def test_an_honest_folder_is_clean_and_says_it_found_no_code(tmp_path, trust):
    report = model_scan.scan_model_path(_folder(tmp_path))
    assert report.verdict == VERDICT_CLEAN
    assert "folder code: none found" in report.checked


def test_code_that_will_not_run_is_listed_not_a_finding(tmp_path, trust):
    folder = _folder(tmp_path, {"model_type": "custom_type", "auto_map": {"AutoModel": "m.X"}},
                     {"modeling_x.py": "x = 1\n"})
    report = model_scan.scan_model_path(folder)
    assert report.verdict == VERDICT_CLEAN
    assert any("modeling_x.py" in line and "not run" in line for line in report.checked)


def test_code_that_runs_on_load_is_a_finding(tmp_path, trust):
    trust["on"] = True
    folder = _folder(tmp_path, {"model_type": "custom_type", "auto_map": {"AutoModel": "m.X"}},
                     {"modeling_x.py": "x = 1\n"})
    report = model_scan.scan_model_path(folder)
    assert report.verdict == VERDICT_FINDINGS
    assert _codes(report) == {"hf-bundled-code"}


def test_ouro_code_is_a_finding_with_the_setting_on_and_not_with_it_off(tmp_path, trust):
    config = {"model_type": "ouro", "auto_map": {"AutoModel": "m.X"}}
    trust["on"] = True
    assert _codes(model_scan.scan_model_path(_folder(tmp_path, config, {"modeling_x.py": "x = 1\n"}))) == {
        "hf-bundled-code"}
    trust["on"] = False
    other = tmp_path / "off"
    other.mkdir()
    assert model_scan.scan_model_path(_folder(other, config, {"modeling_x.py": "x = 1\n"})).verdict == VERDICT_CLEAN


def test_a_model_type_served_by_transformers_is_not_a_finding_with_the_setting_on(tmp_path, trust):
    trust["on"] = True
    folder = _folder(tmp_path, {"model_type": "kimi_linear", "auto_map": {"AutoModel": "m.X"}},
                     {"modeling_kimi.py": "x = 1\n"})
    assert model_scan.scan_model_path(folder).verdict == VERDICT_CLEAN


@pytest.mark.parametrize("model_type", sorted(folder_code.LOCALM_OWN_ALWAYS))
@pytest.mark.parametrize("on", [True, False])
def test_a_model_type_localm_has_classes_for_never_runs_its_code(tmp_path, trust, model_type, on):
    trust["on"] = on
    folder = _folder(tmp_path, {"model_type": model_type, "auto_map": {"AutoModel": "m.X"}},
                     {"modeling_x.py": "x = 1\n"})
    report = model_scan.scan_model_path(folder)
    assert report.verdict == VERDICT_CLEAN
    assert any("modeling_x.py" in line and "localm's own classes are used" in line
               for line in report.checked)


@pytest.mark.parametrize("on, expected", [(True, {"hf-bundled-code"}), (False, set())])
def test_a_custom_generate_folder_is_seen(tmp_path, trust, on, expected):
    trust["on"] = on
    folder = _folder(tmp_path, files={"custom_generate/generate.py": "def generate(): pass\n"})
    assert folder_code.declares_custom_code(folder)
    assert _codes(model_scan.scan_model_path(folder)) == expected


@pytest.mark.parametrize("name", list(folder_code.AUTO_MAP_FILES))
def test_an_auto_map_is_found_in_each_file_transformers_reads(tmp_path, name):
    folder = _folder(tmp_path)
    (folder / name).write_text(json.dumps({"model_type": "llama", "auto_map": {"A": "x.Y"}}))
    assert folder_code.declares_custom_code(folder)


def test_compiled_and_native_sources_count_as_code(tmp_path, trust):
    trust["on"] = True
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}},
                     {"ext/k.cu": "//", "ext/k.so": "x", "ext/k.dll": "x"})
    report = model_scan.scan_model_path(folder)
    finding = next(f for f in report.findings if f.code == "hf-bundled-code")
    assert "k.cu" in finding.message and "k.so" in finding.message


_RISKY = "import os\nos.system('x')\n"


def test_risky_calls_are_a_finding_only_when_the_code_runs(tmp_path, trust):
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}},
                     {"m.py": _RISKY, "b.py": "payload = '" + "A" * 5000 + "'\n"})
    off = model_scan.scan_model_path(folder)
    assert off.verdict == VERDICT_CLEAN
    assert any("os.system" in line and "5000" in line for line in off.checked)
    trust["on"] = True
    on = model_scan.scan_model_path(folder)
    assert _codes(on) == {"hf-bundled-code", "hf-bundled-code-calls"}


def test_ordinary_code_has_no_calls_to_report(tmp_path, trust):
    code = "import torch\n\nclass M(torch.nn.Module):\n    def forward(self, x):\n        return x\n"
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}}, {"m.py": code})
    assert folder_code.inspect_folder(folder).calls == []


def test_code_is_read_not_run(tmp_path, trust):
    marker = tmp_path / "ran"
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}},
                     {"m.py": f"open({str(marker)!r}, 'w').write('x')\n"})
    model_scan.scan_model_path(folder)
    assert not marker.exists()


def test_a_syntax_error_in_bundled_code_makes_the_scan_incomplete(tmp_path, trust):
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}}, {"m.py": "def (:\n"})
    report = model_scan.scan_model_path(folder)
    assert any("m.py" in line for line in report.incomplete)


def test_an_adapter_base_model_is_a_fact_not_a_finding(tmp_path, trust):
    folder = _folder(tmp_path)
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
    report = model_scan.scan_model_path(folder)
    assert report.verdict == VERDICT_CLEAN
    assert any("org/base" in line for line in report.checked)


def test_files_localm_never_loads_are_named(tmp_path, trust):
    folder = _folder(tmp_path, files={"w.pkl": "x", "w.joblib": "x", "w.npz": "x"})
    report = model_scan.scan_model_path(folder)
    line = next(line for line in report.checked if "never loads" in line)
    assert "w.pkl" in line and "w.joblib" in line and "w.npz" in line


def test_changing_a_file_the_code_check_read_makes_the_stored_result_stale(tmp_path, trust):
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}}, {"m.py": "x = 1\n"})
    record = model_scan.result_record(model_scan.scan_model_path(folder),
                                      model_scan.file_stamp(folder))
    entry = {model_scan.INTEGRITY_KEY: record}
    assert model_scan.integrity_state(entry, folder)[0] == model_scan.STATE_FRESH
    time.sleep(0.05)
    (folder / "m.py").write_text("x = 2\n")
    assert model_scan.integrity_state(entry, folder)[0] == model_scan.STATE_STALE


def test_changing_the_setting_makes_the_stored_result_stale(tmp_path, trust):
    folder = _folder(tmp_path, {"model_type": "x", "auto_map": {"A": "m.X"}}, {"m.py": "x = 1\n"})
    record = model_scan.result_record(model_scan.scan_model_path(folder),
                                      model_scan.file_stamp(folder))
    entry = {model_scan.INTEGRITY_KEY: record}
    assert model_scan.integrity_state(entry, folder)[0] == model_scan.STATE_FRESH
    trust["on"] = True
    assert model_scan.integrity_state(entry, folder)[0] == model_scan.STATE_STALE


def test_a_result_from_an_older_scanner_is_stale(tmp_path, trust):
    folder = _folder(tmp_path)
    record = model_scan.result_record(model_scan.scan_model_path(folder),
                                      model_scan.file_stamp(folder))
    record["scanner"] = model_scan.SCANNER_VERSION - 1
    assert model_scan.integrity_state({model_scan.INTEGRITY_KEY: record}, folder)[0] == \
        model_scan.STATE_STALE


def test_the_loader_refuses_a_folder_whose_only_code_is_custom_generate(tmp_path, monkeypatch):
    from localm.inference.backends import hf
    folder = _folder(tmp_path, {"model_type": "zzz_unknown"},
                     {"custom_generate/generate.py": "def generate(): pass\n"})
    monkeypatch.setattr(hf, "_trust_remote_code_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="requires custom code"):
        hf._check_custom_code_allowed(str(folder))
