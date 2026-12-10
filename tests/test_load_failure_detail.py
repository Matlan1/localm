# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native text a failed model load reports leads with the loader's own error
line, so a surface that keeps only the start of the message still shows it."""

from localm.inference.backends.llamacpp.llama import _CapturedStderr

_NOISE = "create_tensor: loading tensor blk.{i}.ffn_down.weight"
_ERROR = ("llama_model_load: error loading model: tensor 'blk.0.ssm_beta.weight' of "
          "type nvfp4 requires a weight scale, but 'blk.0.ssm_beta.scale' is missing; "
          "re-convert the model")
_FAILED = "llama_model_load_from_file_impl: failed to load model"


def _captured(tmp_path, lines):
    path = tmp_path / "native.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _CapturedStderr(str(path))


def test_the_loader_error_leads_the_detail_however_much_precedes_it(tmp_path):
    noise = [_NOISE.format(i=i) for i in range(400)]
    detail = _captured(tmp_path, noise + [_ERROR, _FAILED]).failure_detail()
    assert detail.startswith(_ERROR)
    assert detail.splitlines()[1] == _FAILED
    assert len(detail) <= 1500


def test_the_lines_before_the_error_follow_it_whole_and_in_order(tmp_path):
    noise = [_NOISE.format(i=i) for i in range(400)]
    detail = _captured(tmp_path, noise + [_ERROR, _FAILED]).failure_detail()
    context = detail.splitlines()[2:]
    assert context == noise[400 - len(context):]
    assert context and all(line in noise for line in context)


def test_a_log_without_an_error_line_gives_its_last_whole_lines(tmp_path):
    noise = [_NOISE.format(i=i) for i in range(400)]
    detail = _captured(tmp_path, noise).failure_detail()
    lines = detail.splitlines()
    assert lines == noise[400 - len(lines):]
    assert len(detail) <= 1500


def test_nothing_captured_gives_no_detail(tmp_path):
    assert _captured(tmp_path, []).failure_detail() == ""
    assert _CapturedStderr(str(tmp_path / "missing.log")).failure_detail() == ""


def test_a_last_line_longer_than_the_budget_still_gives_its_end(tmp_path):
    detail = _captured(
        tmp_path, ["ggml: out of memory allocating " + "x" * 1600 + "END"]).failure_detail()
    assert detail.endswith("xxxEND")
    assert len(detail) <= 1500
