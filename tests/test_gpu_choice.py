# SPDX-License-Identifier: AGPL-3.0-or-later
"""The saved GPU numbers after a change of cards (``localm.gpu_choice``)."""

from types import SimpleNamespace

import pytest

from localm import config, discover, gpu_choice, settings_schema
from localm.inference import load_lease

A, B, C = "RTX 4090", "RTX 3060", "RTX 5070"


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A PC with ``.cards`` (None: they cannot be told). ``.save()`` writes settings; ``.start()``
    is a new localm that compares them: (main GPU, split, news)."""
    monkeypatch.setattr(config, "HOME_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    for name in gpu_choice._VISIBILITY:
        monkeypatch.delenv(name, raising=False)
    out = SimpleNamespace(cards={0: A, 1: B}, asked=0, runtime=["ggml-cuda.dll"])

    def cards():
        out.asked += 1
        return out.cards
    monkeypatch.setattr(discover, "_cards_by_number", cards)
    monkeypatch.setattr(gpu_choice, "_settled", None)
    monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: out.runtime)

    def start():
        gpu_choice._settled = None
        discover.settle_gpu_choice()
        cfg = config.load_config()
        return cfg["main_gpu_index"], cfg["gpu_split_indices"], gpu_choice.unseen()

    def save(**settings):
        config.update_config(lambda cfg: cfg.update(settings))
        return start()
    out.start, out.save = start, save
    return out


def test_a_choice_is_learned_without_a_word(pc):
    assert pc.save(main_gpu_index=1) == (1, None, [])
    assert config.load_config()["gpu_choice"]["names"] == {"1": B}
    assert pc.start() == (1, None, [])


def test_the_number_follows_the_card_and_it_is_said_once(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: B, 1: A}
    news = [{"number": 0, "card": B, "before": 1}]
    assert pc.start() == (0, None, news) == pc.start()
    gpu_choice.answer()
    assert pc.start() == (0, None, [])


def test_a_split_keeps_its_cards_and_their_shares(pc):
    pc.save(gpu_split_indices=[0, 1], gpu_split_ratios=[3, 1], main_gpu_index=0)
    pc.cards = {0: B, 1: A}
    main, split, news = pc.start()
    assert (main, split, len(news)) == (1, [1, 0], 2)
    assert config.load_config()["gpu_split_ratios"] == [3, 1]


def test_with_number_the_number_stays_and_its_card_is_said_once(pc):
    pc.save(main_gpu_index=1, gpu_choice_follows="number")
    pc.cards = {0: B, 1: A}
    assert pc.start() == (1, None, [{"number": 1, "card": A, "was": B}]) == pc.start()
    gpu_choice.answer()
    assert pc.start() == (1, None, [])
    assert pc.save(gpu_choice_follows="card") == (1, None, [])


def test_a_card_that_is_gone_changes_nothing_and_comes_back_quietly(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: A, 1: C}
    assert pc.start() == (1, None, [{"number": 1, "card": C, "was": B}])
    gpu_choice.answer()
    assert pc.start() == (1, None, [])
    pc.cards = {0: A, 1: C, 2: B}
    assert pc.start() == (2, None, [{"number": 2, "card": B, "before": 1}])
    pc.cards = {0: A}
    assert pc.start() == (2, None, [])
    pc.cards = {0: A, 1: C, 2: B}
    assert pc.start() == (2, None, [])


def test_the_card_that_is_back_at_its_number_ends_the_news(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: A, 1: C}
    pc.start()
    pc.cards = {0: A, 1: B}
    assert pc.start() == (1, None, [])


@pytest.mark.parametrize("before, after, chosen, news", [
    ({0: A, 1: B}, {0: C, 1: A, 2: A}, 0, [{"number": 0, "card": C, "was": A}]),
    ({0: B, 1: B}, {0: B, 1: B}, 1, []),
    ({0: A, 1: B}, {0: B}, 1, [{"number": 0, "card": B, "before": 1}])])
def test_equal_cards_and_a_single_one(pc, before, after, chosen, news):
    pc.cards = before
    pc.save(main_gpu_index=chosen)
    pc.cards = after
    main, _split, said = pc.start()
    assert said == news and main == (news[0]["number"] if news else chosen)


def test_two_chosen_cards_never_become_one_number(pc):
    pc.save(gpu_split_indices=[0, 1])
    pc.cards = {0: B}
    assert pc.start() == (None, [0, 1], [{"number": 0, "card": B, "was": A}])


def test_a_number_without_a_card_is_learned_when_it_has_one(pc):
    assert pc.save(main_gpu_index=2) == (2, None, [])
    pc.cards = {0: A, 1: B, 2: C}
    assert pc.start() == (2, None, [])
    pc.cards = {0: C, 1: B, 2: A}
    assert pc.start()[0] == 0


def test_without_a_choice_or_with_cards_hidden_nobody_is_asked(pc, monkeypatch):
    assert pc.save() == (None, None, []) and pc.asked == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    pc.save(main_gpu_index=0)
    assert pc.asked == 0 and config.load_config()["gpu_choice"] is None


def test_the_cards_are_asked_once_for_a_choice_and_a_runtime(pc):
    pc.save(main_gpu_index=1)
    discover.settle_gpu_choice()
    assert pc.asked == 1
    config.update_config(lambda cfg: cfg.update(main_gpu_index=0))
    discover.settle_gpu_choice()
    discover.settle_gpu_choice()
    assert pc.asked == 2
    pc.runtime = ["ggml-vulkan.dll"]
    discover.settle_gpu_choice()
    assert pc.asked == 3


def test_cards_that_cannot_be_told_change_nothing_and_are_asked_again(pc):
    pc.save(main_gpu_index=1)
    cards, pc.cards = {0: B, 1: A}, None
    assert pc.start() == (1, None, [])
    pc.cards = cards
    discover.settle_gpu_choice()
    assert config.load_config()["main_gpu_index"] == 0


def test_settings_that_cannot_be_written_stop_no_load(pc, monkeypatch, caplog):
    pc.save(main_gpu_index=1)
    pc.cards = {0: B, 1: A}

    def refuse(_change):
        raise PermissionError("read only")
    monkeypatch.setattr(config, "update_config", refuse)
    with caplog.at_level("WARNING", "localm"):
        assert pc.start() == (1, None, [])
    assert "read only" in caplog.text


@pytest.mark.parametrize("written", [
    "RTX", ["RTX"], {"names": ["RTX"]}, {"names": {}, "news": "x"}, {"names": {}, "news": ["x"]},
    {"names": {}, "news": [{"number": 1, "card": B}]}])
def test_something_else_in_the_settings_stops_nothing(pc, written):
    assert pc.save(main_gpu_index=1, gpu_choice=written) == (1, None, [])
    assert config.load_config()["gpu_choice"]["names"] == {"1": B} and discover.gpu_choice_lines() == []
    config.update_config(lambda cfg: cfg.update(gpu_choice=written))
    gpu_choice.answer()
    assert gpu_choice.unseen() == []


def test_whatever_goes_wrong_a_load_goes_on(pc, monkeypatch, caplog):
    def broken():
        raise TypeError("no such reading")
    pc.save(main_gpu_index=1)
    monkeypatch.setattr(discover, "_cards_by_number", broken)
    with caplog.at_level("WARNING", "localm"):
        gpu_choice._settled = None
        assert load_lease.lease_keys() == (load_lease.ALL_DEVICES,)
    assert "TypeError: no such reading" in caplog.text


def test_two_processes_at_once_come_to_the_same(pc):
    pc.save(main_gpu_index=1)
    cfg, cards = config.load_config(), {0: B, 1: A}
    gpu_choice._compare(cfg, cards)
    first = (cfg["main_gpu_index"], dict(cfg["gpu_choice"]))
    gpu_choice._compare(cfg, cards)
    assert (cfg["main_gpu_index"], cfg["gpu_choice"]) == first


def test_the_terminal_says_it_once_and_the_page_until_it_is_read(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: B, 1: A}
    gpu_choice._settled = None
    assert discover.gpu_choice_lines() == [
        f"Your graphics cards have other numbers now. LocaLM keeps using your {B}: it is GPU 0 now and was GPU 1. "
        "Main GPU and Split across GPUs choose the card."]
    assert discover.gpu_choice_lines() == [] and len(gpu_choice.unseen()) == 1
    pc.cards = {0: C, 1: A}
    gpu_choice._settled = None
    assert discover.gpu_choice_lines() == [f"Your graphics cards have other numbers now. GPU 0 is your {C} now and "
                                 f"was your {B}. Main GPU and Split across GPUs choose the card."]


def test_a_load_uses_the_number_the_card_has_now(pc):
    pc.save(gpu_split_indices=[1])
    pc.cards = {0: B, 1: A}
    gpu_choice._settled = None
    assert load_lease.lease_keys(n_gpu_layers=0) == () and pc.asked == 1
    load_lease.lease_keys()
    assert config.load_config()["gpu_split_indices"] == [0]


@pytest.mark.parametrize("native, listed, status, cards", [
    ([{"index": 0, "name": "AMD Radeon RX 9070 XT"}], [], "ok", {0: "RX 9070 XT"}),
    (None, [{"index": 0, "name": "NVIDIA GeForce RTX 3060"}], "ok", None),
    (False, [{"index": 0, "name": "NVIDIA GeForce RTX 3060"}, {"index": 1}], "ok", {0: "RTX 3060", 1: ""}),
    (False, [{"index": 0, "name": "RTX 3060", "numbering": "nvidia-smi"}], "ok", None),
    (False, [{"index": 0, "name": "RTX 3060"}], "timeout", None), (False, [], "ok", None)])
def test_the_cards_are_those_the_number_is_meant_for(monkeypatch, native, listed, status, cards):
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: native is not False)
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: native)
    monkeypatch.setattr(discover, "list_gpus", lambda **kw: (listed, status))
    assert discover._cards_by_number() == cards


def test_the_setting_takes_its_two_values():
    assert settings_schema.validate_update({"gpu_choice_follows": "number"}) == {"gpu_choice_follows": "number"}
    with pytest.raises(ValueError, match="gpu_choice_follows"):
        settings_schema.validate_update({"gpu_choice_follows": "slot"})
