# SPDX-License-Identifier: AGPL-3.0-or-later
"""HuggingFace models load without kernels from the Hub, on the installed transformers."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("kernels")

_ROOT = str(Path(__file__).resolve().parents[1])
_TINY = """
    from transformers import LlamaConfig, LlamaForCausalLM
    LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2,
                                 num_key_value_heads=2)).save_pretrained("tiny")
"""


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny")
    _run(_TINY, folder)
    return folder


def _run(code, cwd, *argv):
    env = dict(os.environ, PYTHONPATH=_ROOT, HF_HUB_OFFLINE="1", LOCALM_HOME=str(cwd / "home"),
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="-1")
    env.pop("USE_HUB_KERNELS", None)
    cmd = [sys.executable, "-c", textwrap.dedent(code)] if code else [sys.executable, *argv]
    out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""


def test_a_model_loads_behind_the_closed_gate_with_and_without_our_arguments(tiny):
    seen = json.loads(_run("""
        import json
        from localm.inference.backends import _hf_hub_gate, _hf_worker
        _hf_hub_gate.close_hub_gate()
        import torch, transformers
        ours = _hf_worker._build_load_kwargs(transformers, {"device_map": "cpu"}, torch.float32, False)
        load = transformers.AutoModelForCausalLM.from_pretrained
        print(json.dumps([type(load("tiny", **ours)).__name__, type(load("tiny")).__name__]))
    """, tiny))
    assert seen == ["LlamaForCausalLM", "LlamaForCausalLM"]


def test_our_arguments_keep_kernels_out_while_the_gate_is_open(tiny):
    used = json.loads(_run("""
        import json, torch, transformers
        from localm.inference.backends import _hf_worker
        ours = _hf_worker._build_load_kwargs(transformers, {"device_map": "cpu"}, torch.float32, False)
        print(json.dumps(transformers.AutoModelForCausalLM.from_pretrained("tiny", **ours).use_kernels))
    """, tiny))
    assert used is False


def test_a_model_with_code_in_its_own_folder_loads_with_our_arguments(tiny, tmp_path):
    folder = tmp_path / "tiny"
    shutil.copytree(tiny / "tiny", folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config.update(model_type="own_tiny", architectures=["OwnTiny"],
                  auto_map={"AutoConfig": "modeling_own.OwnConfig",
                            "AutoModelForCausalLM": "modeling_own.OwnTiny"})
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "modeling_own.py").write_text(textwrap.dedent("""
        from transformers import LlamaConfig, LlamaForCausalLM
        class OwnConfig(LlamaConfig):
            model_type = "own_tiny"
        class OwnTiny(LlamaForCausalLM):
            config_class = OwnConfig
    """), encoding="utf-8")
    seen = json.loads(_run("""
        import json
        from localm.inference.backends import _hf_hub_gate, _hf_worker
        _hf_hub_gate.close_hub_gate()
        import torch, transformers
        ours = _hf_worker._build_load_kwargs(transformers, {"device_map": "cpu"}, torch.float32, True)
        model = transformers.AutoModelForCausalLM.from_pretrained("tiny", **ours)
        out = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2, do_sample=False)
        print(json.dumps([type(model).__name__, type(model).__module__.split(".")[0], out.shape[1] > 3]))
    """, tmp_path))
    assert seen == ["OwnTiny", "transformers_modules", True]


def test_the_model_scan_builds_a_model_while_kernels_is_installed(tiny):
    line = _run(None, tiny, "-m", "localm.inference.backends._hf_dry_load", "tiny")
    assert line.startswith("RESULT "), line
    assert json.loads(line[len("RESULT "):])["unexpected_keys"] == []


def test_opening_the_gate_gives_the_switch_back(tmp_path):
    for before in (None, "YES"):
        seen = json.loads(_run(f"""
            import json, os
            from localm.inference.backends import _hf_hub_gate as gate
            before = {before!r}
            if before: os.environ[gate.KERNELS_SWITCH] = before
            gate.close_hub_gate(); closed = os.environ.get(gate.KERNELS_SWITCH)
            gate.open_hub_kernels()
            print(json.dumps([closed, os.environ.get(gate.KERNELS_SWITCH)]))
        """, tmp_path))
        assert seen == ["NO", before]
