"""A chat request to an HF model without a chat template reports a clear typed
error and the worker stays alive; an untyped exception the worker dies on is
relayed with its own text instead of an opaque exit code."""
import json
import queue
import threading

import pytest

import localm._mp_spawn as mp_spawn
from localm.inference.backends import _hf_hub_gate, _hf_runner, _hf_worker
from localm.inference.backends.base import ChatTemplateMissingError
from localm.inference.backends._hf_runner import HFRunner


class _Templated:
    def __init__(self, chat_template):
        self.chat_template = chat_template


class TestRequireChatTemplate:
    def test_a_tokenizer_without_a_template_is_refused(self):
        with pytest.raises(ChatTemplateMissingError) as ei:
            _hf_worker._require_chat_template(_Templated(None))
        assert str(ei.value) == _hf_worker.CHAT_TEMPLATE_MISSING_MESSAGE

    def test_an_empty_template_counts_as_missing(self):
        with pytest.raises(ChatTemplateMissingError):
            _hf_worker._require_chat_template(_Templated(""))

    def test_an_object_without_the_attribute_is_refused(self):
        with pytest.raises(ChatTemplateMissingError):
            _hf_worker._require_chat_template(object())

    def test_a_named_template_dict_without_a_default_is_refused_with_its_own_message(self):
        with pytest.raises(ChatTemplateMissingError) as ei:
            _hf_worker._require_chat_template(
                _Templated({"rag": "{{ messages }}", "tool_use": "{{ tools }}"}))
        assert str(ei.value) == _hf_worker.CHAT_TEMPLATE_NO_DEFAULT_MESSAGE

    def test_a_template_dict_with_an_empty_default_is_refused(self):
        with pytest.raises(ChatTemplateMissingError):
            _hf_worker._require_chat_template(_Templated({"default": ""}))

    def test_a_template_dict_with_a_default_passes(self):
        _hf_worker._require_chat_template(
            _Templated({"default": "{{ messages }}", "rag": "{{ docs }}"}))

    def test_a_default_dict_on_the_processor_alone_passes(self):
        _hf_worker._require_chat_template(
            _Templated({"default": "{{ messages }}"}), _Templated(None))

    def test_a_template_on_the_tokenizer_passes(self):
        _hf_worker._require_chat_template(_Templated("{{ messages }}"))

    def test_a_template_on_the_processor_alone_passes(self):
        _hf_worker._require_chat_template(
            _Templated("{{ messages }}"), _Templated(None))


def _drive_dispatch(monkeypatch, chat_stream):
    """Run ``_runner_main`` on a thread with a fake worker whose chat_stream is
    *chat_stream*. Returns ``(req_q, resp_q, died, thread)``."""
    monkeypatch.setattr(mp_spawn, "install_parent_death_watchdog", lambda *a: None)
    monkeypatch.setattr(mp_spawn, "suppress_native_error_dialogs", lambda *a: None)
    monkeypatch.setattr(_hf_hub_gate, "close_hub_gate", lambda: None)

    class _FakeWorker:
        last_finish_reason = "stop"
        supports_images = False
        processor_error = None
        can_embed = False
        resolved_device = "cpu"

        def __init__(self, **kw):
            pass

        def load(self):
            pass

        def chat_stream(self, **kw):
            return chat_stream()

        def count_tokens(self, payload):
            return 42

    monkeypatch.setattr(_hf_worker, "HFWorker", _FakeWorker)
    req_q, resp_q, ctrl_q = queue.Queue(), queue.Queue(), queue.Queue()
    died: list = []

    def _run():
        try:
            _hf_runner._runner_main(req_q, resp_q, ctrl_q)
        except BaseException as e:      # noqa: BLE001 - escaping = the worker dies
            died.append(e)

    t = threading.Thread(target=_run, name="hf-dispatch-under-test", daemon=True)
    t.start()
    req_q.put(("load", {}))
    assert resp_q.get(timeout=5)[0] == "ok"
    return req_q, resp_q, died, t


class TestChildDispatch:
    def test_a_missing_template_is_tagged_and_the_worker_keeps_serving(
            self, monkeypatch):
        def chat_stream():
            raise ChatTemplateMissingError("no template here")
            yield   # pragma: no cover

        req_q, resp_q, died, t = _drive_dispatch(monkeypatch, chat_stream)
        try:
            req_q.put(("chat_stream",
                       {"messages": [{"role": "user", "content": "hi"}]}, 1))
            envelope = resp_q.get(timeout=5)
            assert envelope == ("error", "no template here",
                                "ChatTemplateMissingError")
            req_q.put(("count_tokens", "still alive?"))
            assert resp_q.get(timeout=5) == ("ok", 42)
            assert not died, f"the dispatch loop died instead of reporting: {died!r}"
        finally:
            req_q.put(None)
            t.join(timeout=5)

    def test_an_untyped_exception_is_relayed_and_the_worker_still_dies(
            self, monkeypatch):
        def chat_stream():
            raise ValueError("tokenizer exploded mid-stream")
            yield   # pragma: no cover

        req_q, resp_q, died, t = _drive_dispatch(monkeypatch, chat_stream)
        req_q.put(("chat_stream",
                   {"messages": [{"role": "user", "content": "hi"}]}, 1))
        envelope = resp_q.get(timeout=5)
        t.join(timeout=5)
        assert envelope == ("error", "ValueError: tokenizer exploded mid-stream",
                            "WorkerFault")
        assert len(died) == 1 and isinstance(died[0], ValueError), died


class _FakeProc:
    def __init__(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        pass

    def terminate(self):
        self.alive = False


def _runner_with_response(envelope) -> HFRunner:
    r = HFRunner()
    r._proc = _FakeProc()
    r._req_q, r._resp_q, r._ctrl_q = queue.Queue(), queue.Queue(), queue.Queue()
    r._resp_q.put(envelope)
    return r


class TestParentRelay:
    def test_a_missing_template_is_re_raised_as_its_own_type(self):
        r = _runner_with_response(
            ("error", "no template here", "ChatTemplateMissingError"))
        with pytest.raises(ChatTemplateMissingError) as ei:
            list(r.chat_stream(messages=[]))
        assert str(ei.value) == "no template here"
        assert r._proc is not None and r._proc.alive

    def test_a_worker_fault_names_the_real_cause_and_unloads(self):
        r = _runner_with_response(
            ("error", "ValueError: tokenizer exploded mid-stream", "WorkerFault"))
        proc = r._proc
        with pytest.raises(RuntimeError) as ei:
            list(r.chat_stream(messages=[]))
        msg = str(ei.value)
        assert "ValueError: tokenizer exploded mid-stream" in msg
        assert "No native fault trace" not in msg
        assert not proc.alive and r._proc is None


_PAIR_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}:"
    "{% for c in m['content'] %}{% if c['type']=='image' %}<image>"
    "{% else %}{{ c['text'] }}{% endif %}{% endfor %}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant:{% endif %}")
_TEXT_ONLY_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}:"
    "{% for c in m['content'] %}{% if c['type']=='text' %}{{ c['text'] }}"
    "{% endif %}{% endfor %}\n{% endfor %}assistant:")


class _Reached(Exception):
    pass


class _ModelAfterProcessing:
    """Stands in for the loaded model: reading ``device`` (the first use of the
    model after the processor has run) stops the stream."""

    @property
    def device(self):
        raise _Reached


def _image_url() -> str:
    import base64
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _vision_worker(processor_template, tokenizer_template):
    """An HFWorker holding a real SmolVLM processor whose own chat template is
    *processor_template* and whose tokenizer's is *tokenizer_template*."""
    pytest.importorskip("transformers")
    pytest.importorskip("num2words")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.models.smolvlm.image_processing_smolvlm import SmolVLMImageProcessor
    from transformers.models.smolvlm.processing_smolvlm import SmolVLMProcessor
    from transformers.models.smolvlm.video_processing_smolvlm import SmolVLMVideoProcessor

    tok = Tokenizer(models.WordLevel({"<unk>": 0, "hi": 1}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_special_tokens({"additional_special_tokens": [
        "<image>", "<end_of_utterance>", "<fake_token_around_image>", "<global-img>"]})
    processor = SmolVLMProcessor(SmolVLMImageProcessor(), fast, SmolVLMVideoProcessor(),
                                 chat_template=processor_template)
    processor.tokenizer.chat_template = tokenizer_template
    worker = object.__new__(_hf_worker.HFWorker)
    worker._processor = processor
    worker._tokenizer = processor.tokenizer
    worker._model = _ModelAfterProcessing()
    worker._supports_image = True
    worker._supports_audio = False
    worker.processor_error = None
    return worker


def _image_turn():
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _image_url()}},
        {"type": "text", "text": "hi"}]}]


class TestImageTurnWithATokenizerOnlyTemplate:
    def test_the_tokenizer_template_renders_the_image_prompt(self):
        worker = _vision_worker(None, _PAIR_TEMPLATE)
        with pytest.raises(_Reached):
            next(worker.chat_stream(_image_turn(), max_tokens=4))

    def test_a_tokenizer_template_that_drops_the_image_is_a_clean_refusal(self):
        from localm.inference.backends.base import UnsupportedInputError
        worker = _vision_worker(None, _TEXT_ONLY_TEMPLATE)
        with pytest.raises(UnsupportedInputError) as ei:
            next(worker.chat_stream(_image_turn(), max_tokens=4))
        assert "processor has no chat template of its own" in str(ei.value)

    def test_neither_template_is_a_missing_template_error(self):
        worker = _vision_worker(None, None)
        with pytest.raises(ChatTemplateMissingError):
            next(worker.chat_stream(_image_turn(), max_tokens=4))

    def test_the_processor_template_wins_over_the_tokenizer_template(self):
        worker = _vision_worker(_PAIR_TEMPLATE, _TEXT_ONLY_TEMPLATE)
        with pytest.raises(_Reached):
            next(worker.chat_stream(_image_turn(), max_tokens=4))

    def test_the_default_of_a_named_tokenizer_template_dict_is_used(self):
        worker = _vision_worker(None, {"default": _PAIR_TEMPLATE, "tool_use": "x"})
        with pytest.raises(_Reached):
            next(worker.chat_stream(_image_turn(), max_tokens=4))


def _llava_worker(tokenizer_template):
    """An HFWorker holding a real LlavaProcessor with no chat template of its own,
    whose tokenizer's template is *tokenizer_template*. LlavaProcessor accepts a
    prompt with no ``<image>`` placeholder without complaint."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import CLIPImageProcessor, LlavaProcessor, PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel({"<unk>": 0, "hi": 1}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_special_tokens({"additional_special_tokens": ["<image>"]})
    fast.chat_template = tokenizer_template
    processor = LlavaProcessor(image_processor=CLIPImageProcessor(), tokenizer=fast,
                               patch_size=14, vision_feature_select_strategy="default")
    worker = object.__new__(_hf_worker.HFWorker)
    worker._processor = processor
    worker._tokenizer = processor.tokenizer
    worker._model = _ModelAfterProcessing()
    worker._supports_image = True
    worker._supports_audio = False
    worker.processor_error = None
    return worker


class TestProcessorThatDoesNotCountPlaceholders:
    def test_a_tokenizer_template_that_drops_the_image_is_refused_before_generation(self):
        from localm.inference.backends.base import UnsupportedInputError
        worker = _llava_worker(_TEXT_ONLY_TEMPLATE)
        with pytest.raises(UnsupportedInputError) as ei:
            next(worker.chat_stream(_image_turn(), max_tokens=4))
        assert "0 <image> placeholder(s) for 1 attached item(s)" in str(ei.value)

    def test_a_tokenizer_template_that_places_the_image_proceeds(self):
        worker = _llava_worker(_PAIR_TEMPLATE)
        with pytest.raises(_Reached):
            next(worker.chat_stream(_image_turn(), max_tokens=4))


class TestOtherProcessorRenders:
    def test_the_message_count_uses_the_tokenizer_template(self):
        worker = _vision_worker(None, _PAIR_TEMPLATE)
        worker._is_multimodal = True
        messages = [{"role": "user", "content": "hi"}]
        rendered = _hf_worker._render_processor_prompt(
            worker._processor, messages, chat_template=_PAIR_TEMPLATE.replace(
                "{% for c in m['content'] %}", "{% for c in [{'type': 'text', 'text': m['content']}] %}"))
        assert worker.count_messages_tokens(messages) == len(
            worker._tokenizer.encode(rendered, add_special_tokens=False))

    def test_single_image_inputs_render_with_the_tokenizer_template(self):
        from localm.inference.media import decode_image_url
        worker = _vision_worker(None, _PAIR_TEMPLATE)
        image = decode_image_url(_image_url())
        out = worker._single_image_inputs([image], ["k"], ["k"], "cpu")
        assert "pixel_values" in out["k"]


@pytest.mark.parametrize("own, expected", [(None, "{{ 'from json' }}"), ("{{ 'own' }}", "{{ 'own' }}")])
def test_chat_template_json_is_the_template_of_last_resort_for_a_loaded_model(tmp_path, own, expected):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tests._hf_bigram_model import build

    folder = build(tmp_path / "m", ["hi"], ("<s>", "</s>"), {}, template=own, bos="<s>", eos="</s>")
    (folder / "chat_template.json").write_text(
        json.dumps({"chat_template": "{{ 'from json' }}"}), encoding="utf-8")
    worker = _hf_worker.HFWorker(str(folder), device="cpu")
    worker.load()
    try:
        assert worker._tokenizer.chat_template == expected
    finally:
        worker.unload()

