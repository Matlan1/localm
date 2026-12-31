# SPDX-License-Identifier: AGPL-3.0-or-later
"""The exllama plugin (EXL2 / EXL3 through ExLlama), tested without CUDA.

The ExLlama runtimes, torch and transformers are replaced by small fake packages
written into tmp_path; they run in this process for the worker's own logic and
in a real spawned worker for the load / stream / cancel / crash / unload path.
"""

from __future__ import annotations

import importlib
import json
import struct
import sys
import textwrap
import types
from pathlib import Path

import pytest

from localm.inference.backends.base import (
    ChatTemplateMissingError,
    ContextCapacityExceededError,
    GrammarUnsupportedError,
    ModelRefusedError,
    UnsupportedInputError,
)
from localm.model_manager.exl_layout import runtime_format
from localm.model_manager.unsupported import hf_folder_refusal
from localm.plugins.builtin.exllama import backend as exl_backend
from localm.plugins.builtin.exllama import plug as exl_plug
from localm.plugins.builtin.exllama import worker as exl_worker

# Verbatim quantization_config blocks from the public repositories named.
EXL2_QUANT = json.loads(
    '{"quant_method":"exl2","version":"0.1.7","bits":4.0,"head_bits":6,'
    '"calibration":{"rows":115,"length":2048,"dataset":"(default)"}}')  # turboderp/...-exl2 @4.0bpw
EXL3_QUANT = json.loads(
    '{"quant_method":"exl3","version":"0.0.0","bits":4.0,'
    '"calibration":{"rows":100,"cols":2048}}')  # turboderp/...-exl3 @4.0bpw
AWQ_QUANT = json.loads(
    '{"bits":4,"group_size":128,"modules_to_not_convert":null,"quant_method":"awq",'
    '"version":"gemm","zero_point":true}')  # Qwen/Qwen2.5-0.5B-Instruct-AWQ
LLAMA_SHAPE = {"architectures": ["LlamaForCausalLM"], "hidden_size": 2048,
               "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 16,
               "max_position_embeddings": 131072, "eos_token_id": [128001, 128009]}


def _model_dir(d: Path, quant: dict | None, extra: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    config = dict(LLAMA_SHAPE, **(extra or {}))
    if quant is not None:
        config["quantization_config"] = quant
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"\0" * 1000)
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    (d / "generation_config.json").write_text('{"eos_token_id": 128008}', encoding="utf-8")
    return d


def _weights(d: Path, *names: str) -> Path:
    header = json.dumps({n: {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]}
                         for i, n in enumerate(names)}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * len(names))
    return d


EXL2_NAMES = ("model.layers.0.self_attn.q_proj.q_weight", "model.layers.0.self_attn.q_proj.q_scale_max")
EXL3_NAMES = ("model.layers.0.self_attn.q_proj.trellis", "model.layers.0.self_attn.q_proj.sv")


# --------------------------------------------------------------------------- #
#  claims
# --------------------------------------------------------------------------- #

class TestClaims:
    def test_an_older_upload_is_exl2_by_its_weight_names(self, tmp_path):
        d = _weights(_model_dir(tmp_path / "m", None), *EXL2_NAMES)
        assert runtime_format(d) == "exl2"
        assert exl_plug.claims(str(d)) is True
        refusal = hf_folder_refusal(d)
        assert "EXL2" in refusal and "ExLlamaV3" in refusal

    @pytest.mark.parametrize("quant,names", [
        (None, EXL3_NAMES), (None, ("model.layers.0.self_attn.q_proj.weight",)),
        ({"quant_method": "gptq"}, EXL2_NAMES),
    ])
    def test_weight_names_decide_only_for_exl2_and_only_without_a_declaration(self, tmp_path, quant, names):
        d = _weights(_model_dir(tmp_path / "m", quant), *names)
        assert runtime_format(d) == ""
        assert exl_plug.claims(str(d)) is False

    @pytest.mark.parametrize("quant,fmt", [
        (EXL2_QUANT, "exl2"), (EXL3_QUANT, "exl3"),
        (dict(EXL2_QUANT, quant_method="EXL2"), "exl2"),
    ])
    def test_exllama_folders_are_claimed(self, tmp_path, quant, fmt):
        d = _model_dir(tmp_path / "m", quant)
        assert runtime_format(d) == fmt
        assert exl_plug.claims(str(d)) is True

    @pytest.mark.parametrize("quant", [
        None, AWQ_QUANT, {"quant_method": "gptq", "bits": 4},
        {"quant_method": 2}, {"quant_method": "exl2", "load_in_4bit": True},
        {"quant_method": " exl2"}, "exl2",
    ])
    def test_other_folders_are_not(self, tmp_path, quant):
        d = _model_dir(tmp_path / "m", quant)
        assert exl_plug.claims(str(d)) is False

    def test_unreadable_configs_and_files_are_not_claimed(self, tmp_path):
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "config.json").write_text("{not json", encoding="utf-8")
        listed = tmp_path / "listed"
        listed.mkdir()
        (listed / "config.json").write_text("[1]", encoding="utf-8")
        f = tmp_path / "m.gguf"
        f.write_bytes(b"GGUF")
        for p in (bad, listed, f, tmp_path / "missing"):
            assert exl_plug.claims(str(p)) is False

    @pytest.mark.parametrize("quant", [
        EXL2_QUANT, EXL3_QUANT, dict(EXL2_QUANT, quant_method="EXL2"), AWQ_QUANT, None,
        {"quant_method": "exl2", "load_in_8bit": True}, {"quant_method": " exl2"},
    ])
    def test_claimed_exactly_when_core_names_exllama(self, tmp_path, quant):
        d = _model_dir(tmp_path / "m", quant)
        refusal = hf_folder_refusal(d) or ""
        assert exl_plug.claims(str(d)) == ("only ExLlama" in refusal)


# --------------------------------------------------------------------------- #
#  refusals in the parent, before any worker exists
# --------------------------------------------------------------------------- #

class _Detection:
    def __init__(self, vendors, state):
        self.vendors, self.gpu_state, self.driverless = vendors, state, []
        self.cuda_caps = []


@pytest.fixture
def no_spawn(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a worker was started")
    monkeypatch.setattr(exl_backend, "HFRunner", refuse)


class TestParentRefusals:
    @pytest.mark.parametrize("vendors,state,have", [
        (["amd"], "found", "an AMD GPU"), (["intel"], "found", "an Intel GPU"),
        (["amd", "intel"], "found", "AMD and Intel GPUs"), ([], "none", "no GPU"),
    ])
    def test_no_nvidia_gpu_is_refused(self, tmp_path, monkeypatch, no_spawn,
                                      vendors, state, have):
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection(vendors, state))
        b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL2_QUANT)), fmt="exl2")
        with pytest.raises(ModelRefusedError) as exc:
            b.load()
        assert f"this machine has {have}." in str(exc.value)
        assert "EXL2" in str(exc.value) and "NVIDIA" in str(exc.value)
        assert not b.loaded

    def test_another_system_is_refused(self, tmp_path, monkeypatch, no_spawn):
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection(["nvidia"], "found"))
        monkeypatch.setattr(exl_backend.sys, "platform", "darwin")
        b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL3_QUANT)), fmt="exl3")
        with pytest.raises(ModelRefusedError, match="on Windows and Linux with an NVIDIA GPU only"):
            b.load()

    def test_missing_packages_are_refused_with_the_install_command(
            self, tmp_path, monkeypatch, no_spawn):
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection(["nvidia"], "found"))
        monkeypatch.setattr("localm.hwdetect.system_too_old", lambda: "")
        monkeypatch.setattr(exl_backend.sys, "platform", "linux")
        monkeypatch.setattr(exl_backend, "packages_folder", lambda: None)
        b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL3_QUANT)), fmt="exl3")
        with pytest.raises(ModelRefusedError) as exc:
            b.load()
        assert "its own packages are not installed" in str(exc.value)
        assert "localm plugin install-deps exllama" in str(exc.value)

    @pytest.fixture
    def installed(self, tmp_path, monkeypatch):
        """A Linux x86-64 computer with an NVIDIA GPU and the plugin's packages in a folder."""
        folder = tmp_path / "packages"
        folder.mkdir()
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection(["nvidia"], "found"))
        monkeypatch.setattr("localm.hwdetect.system_too_old", lambda: "")
        monkeypatch.setattr("localm.hwdetect.machine_arch", lambda: "x64")
        monkeypatch.setattr("localm.plugins.catalog.card_obstacle", lambda entry: "")
        monkeypatch.setattr(exl_backend.sys, "platform", "linux")
        monkeypatch.setattr(exl_backend, "packages_folder", lambda: folder)
        return folder

    def test_an_exl2_folder_without_any_tokenizer_is_refused(self, tmp_path, installed, no_spawn):
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        (d / "tokenizer.json").unlink()
        with pytest.raises(ModelRefusedError, match="neither a tokenizer.json nor a tokenizer.model"):
            exl_backend.ExllamaBackend(str(d), fmt="exl2").load()
        (d / "tokenizer.model").write_bytes(b"pieces")
        assert exl_plug.DESCRIPTOR.refusal(str(d)) is None
        exl3 = _model_dir(tmp_path / "three", EXL3_QUANT)
        (exl3 / "tokenizer.json").unlink()
        assert exl_plug.DESCRIPTOR.refusal(str(exl3)) is None

    def test_the_descriptor_refusal_is_the_load_refusal(self, tmp_path, monkeypatch, no_spawn):
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection(["amd"], "found"))
        d = str(_model_dir(tmp_path / "m", EXL2_QUANT))
        with pytest.raises(ModelRefusedError) as exc:
            exl_backend.ExllamaBackend(d, fmt="exl2").load()
        assert exl_plug.DESCRIPTOR.refusal(d) == str(exc.value)
        assert exl_plug.DESCRIPTOR.refusal(str(_model_dir(tmp_path / "awq", AWQ_QUANT))) is None

    def test_no_descriptor_refusal_where_every_check_passes(self, tmp_path, monkeypatch):
        for name in ("_gpu_refusal", "_platform_refusal", "_runtime_refusal"):
            monkeypatch.setattr(exl_backend, name, lambda fmt: None)
        assert exl_plug.DESCRIPTOR.refusal(str(_model_dir(tmp_path / "m", EXL3_QUANT))) is None

    def test_an_unanswered_gpu_probe_is_left_to_the_worker(self, monkeypatch):
        monkeypatch.setattr("localm.hwdetect.detect", lambda: _Detection([], "unknown"))
        assert exl_backend._gpu_refusal("exl2") is None

    def test_this_machine_refuses_unless_it_has_an_nvidia_gpu(self, tmp_path, no_spawn):
        from localm.hwdetect import detect
        if "nvidia" in detect().vendors:
            pytest.skip("this machine has an NVIDIA GPU")
        b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL2_QUANT)), fmt="exl2")
        with pytest.raises(ModelRefusedError):
            b.load()

    def test_images_and_grammars_are_refused_before_the_worker(self, tmp_path):
        b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL2_QUANT)), fmt="exl2")
        image = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
        with pytest.raises(UnsupportedInputError):
            list(b.chat_stream(image))
        with pytest.raises(GrammarUnsupportedError):
            list(b.chat_stream([{"role": "user", "content": "hi"}], grammar="root ::= \"a\""))
        with pytest.raises(GrammarUnsupportedError):
            b.validate_grammar("root ::= \"a\"")


# --------------------------------------------------------------------------- #
#  VRAM sizing
# --------------------------------------------------------------------------- #

class TestVramSizing:
    def test_cache_tokens_round_up_to_a_page_and_cap_at_the_model(self, tmp_path):
        d = _model_dir(tmp_path / "m", EXL2_QUANT, {"max_position_embeddings": 3000})
        assert exl_backend.cache_tokens_for(str(d), 1000) == 1024
        assert exl_backend.cache_tokens_for(str(d), 1024) == 1024
        assert exl_backend.cache_tokens_for(str(d), 100000) == 2816
        tiny = _model_dir(tmp_path / "tiny", EXL2_QUANT, {"max_position_embeddings": 100})
        assert exl_backend.cache_tokens_for(str(tiny), 4096) == 256

    def test_cache_tokens_default_to_the_n_ctx_setting(self, tmp_path, monkeypatch):
        monkeypatch.setattr("localm.config.load_config", lambda: {"n_ctx": 5000})
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        assert exl_backend.cache_tokens_for(str(d), None) == 5120

    def test_full_offload_need_is_weights_plus_fp16_cache(self, tmp_path):
        from localm.inference.residency import model_footprint_bytes
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        b = exl_backend.ExllamaBackend(str(d), n_ctx=4096, fmt="exl2")
        # 4096 tokens x 16 layers x 8 kv heads x 64 head dim x (K, V) x 2 bytes
        assert b.full_offload_vram_bytes() == (
            model_footprint_bytes(d) + 4096 * 16 * 8 * 64 * 2 * 2)

    def test_need_is_unknown_without_the_attention_shape(self, tmp_path):
        d = tmp_path / "m"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"quantization_config": EXL2_QUANT}))
        assert exl_backend.ExllamaBackend(str(d), n_ctx=4096).full_offload_vram_bytes() is None

    def test_a_nested_text_config_is_read(self, tmp_path):
        d = tmp_path / "m"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "quantization_config": EXL3_QUANT,
            "text_config": {"num_hidden_layers": 2, "num_key_value_heads": 1,
                            "head_dim": 128, "num_attention_heads": 4}}))
        assert exl_backend.kv_cache_bytes(str(d), 256) == 256 * 2 * 1 * 128 * 2 * 2


# --------------------------------------------------------------------------- #
#  fake runtimes
# --------------------------------------------------------------------------- #

FAKES = {
    "torch/__init__.py": '''
        import os

        class _Version:
            hip = os.environ.get("FAKE_TORCH_HIP") or None
            cuda = "12.8"

        version = _Version()

        class _Cuda:
            @staticmethod
            def is_available():
                return os.environ.get("FAKE_TORCH_CUDA", "1") == "1"

            @staticmethod
            def device_count():
                return 2

            @staticmethod
            def get_device_name(i):
                return f"Fake NVIDIA {i}"

            @staticmethod
            def empty_cache():
                pass

        cuda = _Cuda()
        long = "long"

        class Tensor:
            def __init__(self, data):
                self.data = data
                self.shape = (len(data), len(data[0]) if data else 0)

            def to(self, device):
                return self

        def tensor(data, dtype=None):
            return Tensor(data)

        def ones_like(t):
            return Tensor([[1] * t.shape[-1]])
    ''',
    "transformers/__init__.py": '''
        class _Encoded(dict):
            def to(self, device):
                return self

        class _Tokenizer:
            eos_token_id = 2

            def __init__(self, template):
                self.chat_template = template

            def apply_chat_template(self, messages, tokenize=False,
                                    add_generation_prompt=True, **kwargs):
                out = []
                for m in messages:
                    c = m["content"]
                    if not isinstance(c, str):
                        c = "".join(p["text"] for p in c)
                    out.append(f"<{m['role']}>{c}")
                return "".join(out) + ("<assistant>" if add_generation_prompt else "")

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) for ch in text]

            def __call__(self, text, return_tensors=None, add_special_tokens=False,
                         split_special_tokens=False):
                ids = [ord(ch) for ch in text]
                if return_tensors == "pt":
                    import torch
                    return _Encoded(input_ids=torch.tensor([ids]))
                return {"input_ids": ids}

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(path, trust_remote_code=None):
                import os
                if trust_remote_code is not False:
                    raise AssertionError("trust_remote_code must be False")
                return _Tokenizer(os.environ.get("FAKE_CHAT_TEMPLATE", "{{ messages }}"))
    ''',
    "_fake_exl.py": '''
        import json
        import os
        from pathlib import Path

        REPLY = ["Hello", " there", "!"]

        def log(event, **kw):
            path = os.environ.get("FAKE_EXL_LOG")
            if path:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": event, **kw}) + "\\n")

        def mode():
            path = os.environ.get("FAKE_EXL_MODE_FILE")
            if path and Path(path).is_file():
                return Path(path).read_text().strip()
            return "reply"

        class Generator:
            def __init__(self, **kw):
                self.kw = kw
                self.jobs = []

            def enqueue(self, job):
                job.step = 0
                self.jobs.append(job)

            def num_remaining_jobs(self):
                return len(self.jobs)

            def cancel(self, job):
                log("cancel")
                if job in self.jobs:
                    self.jobs.remove(job)

            def iterate(self):
                job = self.jobs[0]
                m = mode()
                job.step += 1
                if job.step == 1:
                    return [{"job": job, "stage": "prefill", "eos": False}]
                n = job.step - 1
                if m == "crash" and n == 2:
                    os._exit(3)
                if m == "endless":
                    import time
                    time.sleep(0.02)
                    if n >= 50:
                        self.jobs.remove(job)
                        return [{"job": job, "stage": "streaming", "eos": True,
                                 "eos_reason": "max_new_tokens", "text": "x"}]
                    return [{"job": job, "stage": "streaming", "eos": False, "text": "x"}]
                last_word = n >= len(REPLY)
                last_budget = n >= job.max_new_tokens
                r = {"job": job, "stage": "streaming", "eos": last_word or last_budget,
                     "text": REPLY[n - 1]}
                if r["eos"]:
                    r["eos_reason"] = "max_new_tokens" if last_budget and not last_word else "stop_token"
                    self.jobs.remove(job)
                return [r]

        class Job:
            def __init__(self, input_ids, max_new_tokens, seed=None, stop_conditions=None,
                         sampler=None, gen_settings=None):
                self.max_new_tokens = max_new_tokens
                sampling = sampler.kw if sampler is not None else dict(vars(gen_settings))
                log("job", n_prompt=input_ids.shape[-1], max_new_tokens=max_new_tokens,
                    seed=seed, stop=list(stop_conditions or []), sampling=sampling)
    ''',
    "exllamav3/__init__.py": '''
        import json
        import types
        from pathlib import Path

        from _fake_exl import Generator as _Gen, Job, log

        class Config:
            @staticmethod
            def from_directory(d):
                log("v3_config", path=d)
                config = Config()
                config.directory = d
                read = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
                config.rope_settings = types.SimpleNamespace(rope_scaling=read.get("rope_scaling"))
                return config

        class Model:
            @staticmethod
            def from_config(c):
                log("v3_model", rope_scaling=c.rope_settings.rope_scaling)
                return Model()

            def load(self, device=None, **kw):
                log("v3_load", device=device)

            def unload(self):
                log("v3_unload")

        class Cache:
            def __init__(self, model, max_num_tokens):
                log("v3_cache", tokens=max_num_tokens)

        class Tokenizer:
            @staticmethod
            def from_config(c):
                log("v3_tokenizer", path=c.directory)
                return Tokenizer()

        class Generator(_Gen):
            pass
    ''',
    "exllamav3/architecture/__init__.py": "",
    "exllamav3/architecture/architectures.py": '''
        def get_architectures():
            return {"LlamaForCausalLM": {}, "LlavaForConditionalGeneration": {}}
    ''',
    "exllamav3/generator/__init__.py": "",
    "exllamav3/generator/sampler.py": '''
        class ComboSampler:
            def __init__(self, **kw):
                self.kw = kw
    ''',
}

_FAKE_NAMES = ("torch", "transformers", "_fake_exl", "exllamav3", "exllamav3.generator",
               "exllamav3.generator.sampler", "exllamav3.architecture",
               "exllamav3.architecture.architectures")


def _write_fakes(root: Path) -> Path:
    for rel, body in FAKES.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(body), encoding="utf-8")
    return root


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """The fake packages on sys.path (for a spawned worker) and, for this
    process, under their real names in sys.modules until the test ends."""
    root = _write_fakes(tmp_path / "fakes")
    log = tmp_path / "exl.log"
    mode = tmp_path / "mode.txt"
    monkeypatch.setenv("FAKE_EXL_LOG", str(log))
    monkeypatch.setenv("FAKE_EXL_MODE_FILE", str(mode))
    saved = {n: sys.modules.get(n) for n in _FAKE_NAMES}
    for n in _FAKE_NAMES:
        sys.modules.pop(n, None)
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()

    class Env:
        def events(self):
            if not log.is_file():
                return []
            return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

        def set_mode(self, value):
            mode.write_text(value, encoding="utf-8")

    yield Env()
    for n in _FAKE_NAMES:
        if saved[n] is None:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = saved[n]


def _worker(d: Path, fmt: str = "exl3", cache_tokens: int = 1024, device=None):
    w = exl_worker.ExllamaWorker(model_path=str(d), fmt=fmt, cache_tokens=cache_tokens,
                                 device=device)
    w.load()
    return w


HI = [{"role": "user", "content": "hi"}]


class TestWorkerInProcess:
    def test_exl3_loads_streams_and_unloads(self, tmp_path, fakes):
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        w = _worker(d, "exl3", cache_tokens=2048, device="cuda:1")
        assert w.context_capacity == 2048 and w.resolved_device == "cuda:1"
        statuses = []
        out = "".join(w.chat_stream(HI, max_tokens=64, temperature=0.5, top_p=0.9, top_k=20,
                                    repeat_penalty=1.05, min_p=0.1, presence_penalty=0.2,
                                    frequency_penalty=0.3, seed=7, on_status=statuses.append))
        assert out == "Hello there!"
        assert w.last_finish_reason == "stop"
        assert statuses == ["Processing prompt..."]
        w.unload()
        events = fakes.events()
        assert {"event": "v3_cache", "tokens": 2048} in events
        assert {"event": "v3_load", "device": "cuda:1"} in events
        job = next(e for e in events if e["event"] == "job")
        assert job["seed"] == 7 and job["n_prompt"] == len("<user>hi<assistant>")
        assert job["stop"] == [2, 128001, 128008, 128009]
        assert job["sampling"] == {"rep_p": 1.05, "pres_p": 0.2, "freq_p": 0.3,
                                   "temperature": 0.5, "min_p": 0.1, "top_k": 20, "top_p": 0.9}
        assert events[-1] == {"event": "v3_unload"}
        assert not w.loaded

    @pytest.fixture
    def added(self, fakes, monkeypatch):
        """Stand-ins for the files the worker adds to ExLlamaV3, recording their use."""
        used = []
        parts = {
            "exl2_file": "reader", "exl2_kernel": "kernel",
            "exl2_layer": types.SimpleNamespace(add_exl2=lambda reader, kernel: used.append((reader, kernel))),
            "families": types.SimpleNamespace(
                add_families=lambda: used.append("families"),
                FAMILIES={"LlavaForConditionalGeneration": types.SimpleNamespace(text_types=("llama",))}),
        }
        monkeypatch.setattr(exl_worker, "_beside", parts.__getitem__)
        return used

    def test_the_device_auto_leaves_the_placement_to_exllamav3(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3", device="auto")
        assert {"event": "v3_load", "device": None} in fakes.events()
        assert w.resolved_device.startswith("cuda") and w.resolved_device != "auto"

    @pytest.mark.parametrize("fmt, quant", [("exl2", EXL2_QUANT), ("exl3", EXL3_QUANT)])
    @pytest.mark.parametrize("scaling, kept", [
        ({"type": "dynamic", "factor": 4.0}, None),
        ({"rope_type": "dynamic", "factor": 4.0}, None),
        ({"type": "linear", "factor": 4.0}, {"type": "linear", "factor": 4.0}),
        (None, None),
    ])
    def test_dynamic_rope_scaling_is_dropped_and_other_scaling_kept(
            self, tmp_path, fakes, added, fmt, quant, scaling, kept):
        d = _model_dir(tmp_path / "m", quant)
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        (d / "config.json").write_text(json.dumps({**config, "rope_scaling": scaling}), encoding="utf-8")
        _worker(d, fmt)
        assert {"event": "v3_model", "rope_scaling": kept} in fakes.events()

    def test_exl2_loads_through_exllamav3_with_the_layer_and_families_added(self, tmp_path, fakes, added):
        w = _worker(_model_dir(tmp_path / "m", EXL2_QUANT), "exl2", cache_tokens=4096, device="cuda:1")
        assert added == [("reader", "kernel"), "families"]
        assert "".join(w.chat_stream(HI, max_tokens=64)) == "Hello there!"
        events = fakes.events()
        assert {"event": "v3_load", "device": "cuda:1"} in events
        assert {"event": "v3_cache", "tokens": 4096} in events

    def test_a_folder_with_only_tokenizer_model_loads_through_the_built_tokenizer(
            self, tmp_path, fakes, added, monkeypatch):
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        (d / "tokenizer.json").unlink()
        (d / "tokenizer.model").write_bytes(b"pieces")
        built = tmp_path / "built"
        built.mkdir()
        parts = {
            "exl2_file": "reader", "exl2_kernel": "kernel",
            "exl2_layer": types.SimpleNamespace(add_exl2=lambda reader, kernel: None),
            "families": types.SimpleNamespace(add_families=lambda: None, FAMILIES={}),
            "spm_tokenizer": types.SimpleNamespace(built_folder=lambda folder: str(built)),
        }
        monkeypatch.setattr(exl_worker, "_beside", parts.__getitem__)
        _worker(d, "exl2")
        assert {"event": "v3_tokenizer", "path": str(built)} in fakes.events()
        config = next(e for e in fakes.events() if e["event"] == "v3_config")
        assert config["path"] == str(d)

    def test_a_folders_own_tokenizer_json_wins(self, tmp_path, fakes, added):
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        (d / "tokenizer.model").write_bytes(b"pieces")
        _worker(d, "exl2")
        assert {"event": "v3_tokenizer", "path": str(d)} in fakes.events()

    def test_exl3_adds_nothing(self, tmp_path, fakes, added):
        _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        assert added == []

    @pytest.mark.parametrize("fmt,arch,said", [
        ("exl2", "GPT2LMHeadModel", "This model's family is GPT-2, and LocaLM cannot run it in EXL2 yet. "
                                    "A GGUF of the same family runs."),
        ("exl2", "GemmoeForCausalLM",
         "This model's family is Gemmoe, and LocaLM cannot run it in EXL2 yet."),
        ("exl3", "SomethingNewForCausalLM",
         "This model's family is SomethingNewForCausalLM, and LocaLM cannot run it in EXL3 yet."),
    ])
    def test_a_family_that_cannot_run_is_named(self, tmp_path, fakes, added, fmt, arch, said):
        quant = EXL2_QUANT if fmt == "exl2" else EXL3_QUANT
        d = _model_dir(tmp_path / "m", quant, {"architectures": [arch]})
        with pytest.raises(ModelRefusedError) as exc:
            _worker(d, fmt)
        assert str(exc.value) == said
        assert not any(e["event"] == "v3_config" for e in fakes.events())

    def test_a_llava_text_model_of_another_kind_is_refused(self, tmp_path, fakes, added):
        d = _model_dir(tmp_path / "m", EXL2_QUANT, {"architectures": ["LlavaForConditionalGeneration"],
                                                    "text_config": {"model_type": "qwen2"}})
        with pytest.raises(ModelRefusedError, match="Llava with a qwen2 text model"):
            _worker(d, "exl2")

    def test_the_token_budget_ends_with_length(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        assert "".join(w.chat_stream(HI, max_tokens=2)) == "Hello there"
        assert w.last_finish_reason == "length"

    def test_unlimited_tokens_resolve_to_the_room_left(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3", cache_tokens=256)
        list(w.chat_stream(HI, max_tokens=0))
        job = next(e for e in fakes.events() if e["event"] == "job")
        assert job["max_new_tokens"] == 256 - len("<user>hi<assistant>")

    def test_a_cancel_stops_the_job(self, tmp_path, fakes):
        import threading
        fakes.set_mode("endless")
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        cancel = threading.Event()
        got = []
        for piece in w.chat_stream(HI, max_tokens=500, cancel_event=cancel):
            got.append(piece)
            if len(got) == 3:
                cancel.set()
        assert got == ["x", "x", "x"]
        assert {"event": "cancel"} in fakes.events()
        assert w.last_finish_reason == "stop"

    def test_a_prompt_that_fills_the_cache_is_refused(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3", cache_tokens=10)
        with pytest.raises(ContextCapacityExceededError):
            list(w.chat_stream(HI))
        assert not any(e["event"] == "job" for e in fakes.events())

    def test_media_parts_and_grammars_are_refused(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        audio = [{"role": "user", "content": [{"type": "text", "text": "a"},
                                              {"type": "input_audio", "input_audio": {}}]}]
        with pytest.raises(UnsupportedInputError):
            list(w.chat_stream(audio))
        with pytest.raises(GrammarUnsupportedError):
            list(w.chat_stream(HI, grammar="root ::= \"a\""))

    def test_a_raw_prompt_is_tokenised_without_the_template(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        assert "".join(w.chat_stream([], raw_prompt="def f():", max_tokens=64)) == "Hello there!"
        job = next(e for e in fakes.events() if e["event"] == "job")
        assert job["n_prompt"] == len("def f():")

    def test_an_empty_raw_prompt_is_refused(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        with pytest.raises(UnsupportedInputError):
            list(w.chat_stream([], raw_prompt=""))
        assert not any(e["event"] == "job" for e in fakes.events())

    def test_text_parts_render_through_the_template(self, tmp_path, fakes):
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        parts = [{"role": "user", "content": [{"type": "text", "text": "a"},
                                              {"type": "text", "text": "b"}]}]
        assert w.count_messages_tokens(parts) == len("<user>ab<assistant>")
        assert w.count_tokens("abc") == 3

    def test_chat_template_json_is_used_when_the_tokenizer_has_no_template(
            self, tmp_path, fakes, monkeypatch):
        monkeypatch.setenv("FAKE_CHAT_TEMPLATE", "")
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        (d / "chat_template.json").write_text(json.dumps({"chat_template": "{{ from_json }}"}),
                                              encoding="utf-8")
        w = _worker(d, "exl3")
        assert w._tokenizer.chat_template == "{{ from_json }}"
        assert list(w.chat_stream(HI))

    def test_chat_template_json_with_a_byte_order_mark_is_read(self, tmp_path, fakes, monkeypatch):
        monkeypatch.setenv("FAKE_CHAT_TEMPLATE", "")
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        (d / "chat_template.json").write_text(json.dumps({"chat_template": "{{ from_json }}"}),
                                              encoding="utf-8-sig")
        assert _worker(d, "exl3")._tokenizer.chat_template == "{{ from_json }}"

    def test_a_tokenizers_own_template_wins_over_chat_template_json(self, tmp_path, fakes):
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        (d / "chat_template.json").write_text(json.dumps({"chat_template": "{{ from_json }}"}),
                                              encoding="utf-8")
        assert _worker(d, "exl3")._tokenizer.chat_template == "{{ messages }}"

    def test_a_text_part_reaches_a_template_under_both_names(self):
        parts = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]
        said = exl_worker._template_messages(parts)[0]["content"]
        assert said == [{"type": "text", "text": "a", "content": "a"}]

    def test_a_missing_chat_template_is_refused(self, tmp_path, fakes, monkeypatch):
        monkeypatch.setenv("FAKE_CHAT_TEMPLATE", "")
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        with pytest.raises(ChatTemplateMissingError):
            list(w.chat_stream(HI))

    def test_counting_falls_back_to_an_estimate_where_the_reply_would_refuse(
            self, tmp_path, fakes, monkeypatch):
        monkeypatch.setenv("FAKE_CHAT_TEMPLATE", "")
        w = _worker(_model_dir(tmp_path / "m", EXL3_QUANT), "exl3")
        long_text = [{"role": "user", "content": "x" * 40}]
        assert w.count_messages_tokens(long_text) == 10
        audio = [{"role": "user", "content": [{"type": "text", "text": "y" * 8},
                                              {"type": "input_audio", "input_audio": {}}]}]
        assert w.count_messages_tokens(audio) == 2

    @pytest.mark.parametrize("env,why", [
        ({"FAKE_TORCH_HIP": "7.1"}, "is a ROCm build"),
        ({"FAKE_TORCH_CUDA": "0"}, "sees no CUDA device"),
    ])
    def test_no_cuda_device_is_a_refusal(self, tmp_path, monkeypatch, env, why):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        root = _write_fakes(tmp_path / "fakes")
        saved = {n: sys.modules.get(n) for n in _FAKE_NAMES}
        try:
            for n in _FAKE_NAMES:
                sys.modules.pop(n, None)
            monkeypatch.syspath_prepend(str(root))
            importlib.invalidate_caches()
            w = exl_worker.ExllamaWorker(model_path=str(_model_dir(tmp_path / "m", EXL3_QUANT)),
                                         fmt="exl3", cache_tokens=256)
            with pytest.raises(ModelRefusedError, match=why):
                w.load()
        finally:
            for n in _FAKE_NAMES:
                if saved[n] is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = saved[n]

    def test_an_unknown_format_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            exl_worker.ExllamaWorker(model_path=str(tmp_path), fmt="gptq", cache_tokens=256)


# --------------------------------------------------------------------------- #
#  a real spawned worker
# --------------------------------------------------------------------------- #

@pytest.fixture
def backend_env(fakes, monkeypatch):
    for name in ("_gpu_refusal", "_platform_refusal", "_runtime_refusal"):
        monkeypatch.setattr(exl_backend, name, lambda fmt: None)
    return fakes


class TestRealWorkerProcess:
    def test_load_stream_cancel_and_unload(self, tmp_path, backend_env):
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        b = exl_backend.ExllamaBackend(str(d), n_ctx=1000, fmt="exl3")
        try:
            b.load()
            assert b.loaded and b.effective_ctx_max == 1024 and b.n_ctx_max == 1024
            assert "".join(b.chat_stream(HI, max_tokens=64)) == "Hello there!"
            assert b.last_finish_reason == "stop"
            assert b.count_tokens("abcd") == 4
            assert b.supports_raw_prompt is True
            assert "".join(b.chat_stream([], raw_prompt="abc", max_tokens=64)) == "Hello there!"
            jobs = [e for e in backend_env.events() if e["event"] == "job"]
            assert jobs[-1]["n_prompt"] == len("abc")

            backend_env.set_mode("endless")
            stream = b.chat_stream(HI, max_tokens=500)
            assert [next(stream) for _ in range(3)] == ["x", "x", "x"]
            stream.close()
            assert b.loaded, "a cancelled stream must keep the worker"
            backend_env.set_mode("reply")
            assert "".join(b.chat_stream(HI, max_tokens=1)) == "Hello"
            assert b.last_finish_reason == "length"
        finally:
            b.unload()
        assert not b.loaded
        events = [e["event"] for e in backend_env.events()]
        assert "cancel" in events
        assert events[-1] == "v3_unload"

    def test_a_worker_crash_mid_stream_is_reported_and_unloads(self, tmp_path, backend_env):
        d = _model_dir(tmp_path / "m", EXL3_QUANT)
        b = exl_backend.ExllamaBackend(str(d), n_ctx=512, fmt="exl3")
        try:
            b.load()
            backend_env.set_mode("crash")
            with pytest.raises(RuntimeError):
                "".join(b.chat_stream(HI, max_tokens=64))
            assert not b.loaded
            with pytest.raises(RuntimeError, match="not loaded"):
                list(b.chat_stream(HI))
        finally:
            b.unload()

    def test_the_plugin_creates_this_backend_for_an_exllama_folder(self, tmp_path):
        d = _model_dir(tmp_path / "m", EXL2_QUANT)
        made = exl_plug.create(str(d), device=None, n_ctx=2048)
        assert isinstance(made, exl_backend.ExllamaBackend)
        assert made._fmt == "exl2" and made._n_ctx == 2048
