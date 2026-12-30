# SPDX-License-Identifier: AGPL-3.0-or-later
"""The saved GPU numbers after a change of cards (``localm.gpu_choice``)."""

from types import SimpleNamespace

import pytest

from localm import card_code, config, discover, gpu_choice, settings_schema
from localm.inference import load_lease
from localm.inference.backends.base import ChosenCardMissingError

A, B, C = "RTX 4090", "RTX 3060", "RTX 5070"


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A PC with ``.cards`` (None: they cannot be told) and their ``.ids``. ``.save()`` writes settings; ``.start()``
    is a new localm that compares them: (main GPU, split, news)."""
    monkeypatch.setattr(config, "HOME_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    for name in gpu_choice._VISIBILITY:
        monkeypatch.delenv(name, raising=False)
    out = SimpleNamespace(cards={0: A, 1: B}, asked=0, runtime=["ggml-cuda.dll"], ids={}, slots={},
                          gpu_runtime=True, vulkan=False)

    def cards():
        out.asked += 1
        return out.cards
    monkeypatch.setattr(discover, "_cards_by_number", cards)
    monkeypatch.setattr(gpu_choice, "_settled", None)
    monkeypatch.setattr(gpu_choice, "_untold", [])
    monkeypatch.setattr(discover, "_last_card_ids", None)
    monkeypatch.setattr(card_code, "nvidia_ids", lambda: dict(out.ids))
    monkeypatch.setattr(discover, "_ids_by_number", lambda ids: {**out.slots, **ids})
    monkeypatch.setattr(discover, "native_backend_has_gpu", lambda: out.gpu_runtime)
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: out.vulkan)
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


def test_a_card_that_is_gone_is_said_until_it_is_back(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: A, 1: C}
    gone = (2, None, [{"number": 2, "card": B, "missing": 1}])      # number 1 is another card now
    assert pc.start() == gone == pc.start()
    gpu_choice.answer()
    assert pc.start() == gone
    pc.cards = {0: A, 1: C, 2: B}
    assert pc.start() == (2, None, [{"number": 2, "card": B, "before": 1}])
    pc.cards = {0: A}
    assert pc.start() == (2, None, [{"number": 2, "card": B, "missing": 2}])
    pc.cards = {0: A, 1: C, 2: B}
    assert pc.start() == (2, None, [])


def test_the_card_that_is_back_at_its_number_ends_the_news(pc):
    pc.save(main_gpu_index=1)
    pc.cards = {0: A, 1: C}
    pc.start()
    pc.cards = {0: A, 1: B}
    assert pc.start() == (1, None, [])


@pytest.mark.parametrize("before, after, chosen, news", [
    ({0: A, 1: B}, {0: C, 1: A, 2: A}, 0, [{"number": 3, "card": A, "missing": 0}]),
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
    assert pc.start() == (None, [2, 0], [{"number": 2, "card": A, "missing": 0}, {"number": 0, "card": B, "before": 1}])


def test_a_number_without_a_card_is_learned_when_it_has_one(pc):
    assert pc.save(main_gpu_index=2) == (2, None, [{"number": 2, "card": "", "missing": 2}])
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
    assert discover.gpu_choice_lines() == [
        f"Your chosen graphics card is missing: {B} (GPU 0). When it is back, LocaLM uses it again."]


def test_a_load_uses_the_number_the_card_has_now(pc):
    pc.save(gpu_split_indices=[1])
    pc.cards = {0: B, 1: A}
    gpu_choice._settled = None
    assert load_lease.lease_keys(n_gpu_layers=0) == () and pc.asked == 1
    load_lease.lease_keys()
    assert config.load_config()["gpu_split_indices"] == [0]


# --- a chosen card is not there -----------------------------------------------------------------

def test_equal_cards_are_told_apart_by_their_ids(pc):
    pc.cards, pc.ids = {0: A, 1: A, 2: A}, {0: "GPU-a", 1: "GPU-b", 2: "GPU-c"}
    pc.save(main_gpu_index=1)
    pc.cards, pc.ids = {0: A, 1: A}, {0: "GPU-b", 1: "GPU-c"}
    assert pc.start() == (0, None, [{"number": 0, "card": A, "before": 1}])
    pc.ids = {0: "GPU-a", 1: "GPU-c"}
    assert pc.start() == (2, None, [{"number": 2, "card": A, "missing": 0}])
    pc.cards, pc.ids = {0: A, 1: A, 2: A}, {0: "GPU-a", 1: "GPU-c", 2: "GPU-b"}
    assert pc.start()[0] == 2 and gpu_choice.missing() == ([], False)


@pytest.mark.parametrize("settings, said", [
    (dict(main_gpu_index=1), f"Your chosen graphics card is missing: {B} (GPU 1)."),
    (dict(gpu_split_indices=[1]), f"Your chosen graphics card is missing: {B} (GPU 1)."),
    (dict(gpu_split_indices=[1, 2]), f"Your chosen graphics cards are missing: {B} (GPU 1), {C} (GPU 2)."),
    (dict(gpu_split_indices=[1], main_gpu_index=0), f"Your chosen graphics card is missing: {B} (GPU 1).")])
def test_without_any_chosen_card_nothing_is_loaded_on_another(pc, settings, said):
    pc.cards = {0: A, 1: B, 2: C}
    pc.save(**settings)
    pc.cards, pc.runtime = {0: A}, ["another"]
    for _ in range(2):
        with pytest.raises(ChosenCardMissingError) as refused:
            load_lease.require_card()
        assert str(refused.value) == f"{said} Nothing was started on another card."
    load_lease.require_card(on_cpu=True)
    pc.gpu_runtime = False
    load_lease.require_card()
    with pytest.raises(ChosenCardMissingError):
        load_lease.require_card(llama=False)
    pc.cards, pc.runtime, pc.gpu_runtime = {0: A, 1: B, 2: C}, ["again"], True
    load_lease.require_card()


@pytest.mark.parametrize("args, layers, refused", [
    ({}, 99, True), ({}, None, True), ({}, 0, False), ({"device": "cpu"}, None, False), ({"device": "auto"}, 99, True)])
def test_only_a_model_that_needs_a_card_is_refused(pc, args, layers, refused):
    from localm.inference.engine import Engine
    pc.save(main_gpu_index=1)
    pc.cards, pc.runtime = {0: A}, ["another"]
    engine = Engine.__new__(Engine)
    engine._backend_args, engine._backend = args, SimpleNamespace(n_gpu_layers=layers)
    if refused:
        with pytest.raises(ChosenCardMissingError):
            engine.require_card()
        with pytest.raises(ChosenCardMissingError):
            engine._load_guard()
    else:
        engine.require_card()


@pytest.mark.parametrize("loaded_with, now, given, refused", [
    (0, 99, None, True), (99, 0, None, False), (0, 99, 0, False), (99, 0, 99, True)])
def test_a_model_loaded_before_is_judged_by_the_layers_of_its_next_load(pc, monkeypatch, loaded_with, now, given, refused):
    from localm.inference import engine as engine_module
    pc.save(main_gpu_index=1, n_gpu_layers=now)
    pc.cards, pc.runtime = {0: A}, ["another"]
    made = []

    def create(path, **args):
        made.append(SimpleNamespace(n_gpu_layers=now if given is None else given, set_load_cancel=lambda e: None))
        return made[-1]
    monkeypatch.setattr(engine_module, "create_backend", create)
    engine = engine_module.Engine.__new__(engine_module.Engine)
    engine._backend_args, engine._backend_fresh = {"n_gpu_layers": given}, False
    engine._backend, engine.model_path = SimpleNamespace(n_gpu_layers=loaded_with), "m.gguf"
    if refused:
        for ask in (engine.require_card, engine._load_guard, engine._load_locked):
            with pytest.raises(ChosenCardMissingError):
                ask()
        assert len(made) == 1
    else:
        engine.require_card()
    if loaded_with:
        with pytest.raises(ChosenCardMissingError):
            engine._load_guard(as_it_is=True)
    else:
        engine._backend = SimpleNamespace(n_gpu_layers=0)
        engine.require_card(as_it_is=True)


# --- cards without an id ------------------------------------------------------------------------

SLOTS = {0: "pci:03", 1: "pci:0a"}


def test_equal_cards_without_an_id_are_told_apart_by_their_slots(pc):
    pc.cards, pc.slots = {0: A, 1: A}, dict(SLOTS)
    for chosen in (1, 0):
        pc.cards, pc.slots = {0: A, 1: A}, dict(SLOTS)
        pc.save(main_gpu_index=chosen, gpu_choice=None)
        pc.cards, pc.slots = {0: A}, {0: SLOTS[1 - chosen]}
        assert pc.start()[2] == [{"number": 1, "card": A, "missing": chosen}], "the other one is not the chosen one"
    pc.cards, pc.slots = {0: A, 1: A}, dict(SLOTS)
    assert pc.start()[:2] == (0, None) and gpu_choice.missing() == ([], False)


def test_a_card_that_moved_to_another_slot_is_followed(pc):
    pc.cards, pc.slots = {0: A, 1: B}, dict(SLOTS)
    pc.save(main_gpu_index=1)
    pc.cards, pc.slots = {0: B, 1: A}, {0: "pci:02", 1: "pci:03"}
    assert pc.start() == (0, None, [{"number": 0, "card": B, "before": 1}])
    pc.cards, pc.slots = {0: C, 1: A}, {0: "pci:02", 1: "pci:03"}
    assert pc.start()[2] == [{"number": 2, "card": B, "missing": 0}], "another card in its slot"


@pytest.mark.parametrize("before, after", [
    ({0: A, 1: B}, ({0: B, 1: A}, {0: "pci:03", 1: "pci:0a"})),
    ({0: A, 1: B}, ({0: C, 1: A, 2: B}, {0: "pci:03", 1: "pci:0a", 2: "pci:0c"}))])
def test_a_card_that_took_the_slot_of_another_one_is_followed(pc, before, after):
    pc.cards, pc.slots = dict(before), dict(SLOTS)
    pc.save(main_gpu_index=0)
    pc.cards, pc.slots = after
    assert pc.start() == (1, None, [{"number": 1, "card": A, "before": 0}])
    assert discover.missing_cards_refusal() is None


@pytest.mark.parametrize("slots", [{0: "pci:03"}, {}])
def test_another_name_from_another_runtime_is_no_missing_card(pc, slots):
    pc.cards, pc.slots = {0: "RX 6900 XT"}, slots
    pc.save(main_gpu_index=0)
    pc.cards, pc.vulkan, pc.runtime = {0: "RX 6900 XT (RADV NAVI21)"}, True, ["ggml-vulkan.dll"]
    assert pc.start() == (0, None, [])
    assert discover.missing_cards_refusal() is None


@pytest.mark.parametrize("kept, cards, ids", [
    ({"slots": {0: "pci:03"}}, {0: "RTX 5090"}, {"ids": {0: "GPU-n"}}),
    ({"slots": {0: "pci:03"}}, {0: "Radeon 780M"}, {"slots": {0: "pci:c5"}}),
    ({"ids": {0: "GPU-n"}}, {0: "RX 9070 XT"}, {"slots": {0: "pci:03"}})])
def test_another_card_under_another_runtime_is_not_the_chosen_one(pc, kept, cards, ids):
    pc.cards, pc.vulkan, pc.runtime = {0: A}, True, ["ggml-vulkan.dll"]
    for name, value in kept.items():
        setattr(pc, name, value)
    pc.save(main_gpu_index=0)
    pc.cards, pc.vulkan, pc.runtime, pc.slots, pc.ids = cards, False, ["ggml-cuda.dll"], {}, {}
    for name, value in ids.items():
        setattr(pc, name, value)
    assert pc.start()[2] == [{"number": 1, "card": A, "missing": 0}]
    assert discover.missing_cards_refusal()


def test_a_new_order_under_another_runtime_is_followed_by_the_name(pc):
    pc.save(main_gpu_index=0)
    pc.cards, pc.vulkan, pc.runtime = {0: B, 1: A}, True, ["ggml-vulkan.dll"]
    assert pc.start()[0] == 1


def test_a_card_in_another_slot_under_another_runtime_is_followed(pc):
    pc.cards, pc.slots = {0: A, 1: B}, dict(SLOTS)
    pc.save(main_gpu_index=1)
    pc.cards, pc.vulkan, pc.runtime = {0: B, 1: A}, True, ["ggml-vulkan.dll"]
    assert pc.start() == (0, None, [{"number": 0, "card": B, "before": 1}])


def test_two_runtimes_that_number_the_cards_themselves_name_them_differently(pc):
    pc.cards, pc.slots, pc.vulkan, pc.runtime = {0: "Arc A770"}, {0: "pci:03"}, True, ["ggml-sycl.dll"]
    pc.save(main_gpu_index=0)
    pc.cards, pc.runtime = {0: "Arc A770 (DG2)"}, ["ggml-vulkan.dll"]
    assert pc.start() == (0, None, [])


@pytest.mark.parametrize("listed, told", [(2, None), (1, {0: A}), (None, {0: A})])
def test_a_reading_with_one_card_where_the_runtime_lists_more_tells_nothing(monkeypatch, listed, told):
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    monkeypatch.setattr(discover, "list_gpus", lambda **k: ([{"index": 0, "name": A}], discover.GPU_PROBE_OK))
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: listed and [{"index": i} for i in range(listed)])
    assert discover._cards_by_number() == told


def test_an_order_from_outside_hides_no_card(pc, monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    pc.save(main_gpu_index=1)
    pc.cards = {0: B, 1: A}
    assert pc.start()[0] == 0


def test_the_same_card_chosen_again_is_learned_again(pc):
    pc.save(main_gpu_index=1)
    gpu_choice.choose(1)
    discover.settle_gpu_choice()
    assert config.load_config()["gpu_choice"]["names"] == {"1": B}


@pytest.mark.parametrize("cards, slots, main, word, twin", [
    ({0: A, 1: B}, {}, 1, "", False), ({0: B, 1: A}, {}, 0, "", False),
    ({0: "gfx1", 1: "gfx2"}, dict(SLOTS), 1, "", False), ({0: "gfx1", 1: "gfx2"}, {0: SLOTS[1], 1: SLOTS[0]}, 0, "", False),
    ({0: "gfx1", 1: "gfx2"}, {}, 1, "cannot tell", False), ({0: B, 1: B}, {}, 1, "cannot tell", True),
    ({0: B, 1: C}, {}, 1, "cannot tell", True), ({0: B, 1: C}, {0: SLOTS[0], 1: "pci:09"}, 2, "is missing", True),
    ({0: A, 1: C}, {0: SLOTS[0]}, 1, "cannot tell", False), ({0: A, 2: C}, {}, 1, "cannot tell", False),
    ({0: A, 2: C}, {0: SLOTS[0], 2: "pci:09"}, 1, "is missing", False), ({0: "gfx1"}, {}, 1, "is missing", False)])
def test_a_card_from_the_runtimes_list_is_used_only_where_it_is_told(pc, monkeypatch, cards, slots, main, word, twin):
    monkeypatch.setattr(discover, "request_gpu_reenumeration", lambda: None)
    monkeypatch.setattr(discover, "list_gpus", lambda **kw: [])
    pc.cards, pc.slots = cards, slots
    gpu_choice.choose(1, B, SLOTS[1], {SLOTS[0]: B if twin else A, SLOTS[1]: B})
    refused = discover.missing_cards_refusal() or ""
    assert (word in refused) if word else refused == ""
    assert config.load_config()["main_gpu_index"] == main
    assert [(c["number"], c["card"]) for c in discover.unclear_cards()] == ([(1, B)] if word == "cannot tell" else [])


def test_a_card_that_cannot_be_told_ends_with_a_reading_that_tells_or_another_choice(pc, monkeypatch):
    asked = []

    def again(**kw):
        asked.append(pc.slots.update(SLOTS) if pc.cured else None)
        return []
    pc.cured = False
    monkeypatch.setattr(discover, "request_gpu_reenumeration", lambda: None)
    monkeypatch.setattr(discover, "list_gpus", again)
    pc.cards = {0: "gfx1", 1: "gfx2"}
    gpu_choice.choose(1, B, SLOTS[1])
    assert "cannot tell" in discover.missing_cards_refusal() and len(asked) == 1
    kept = config.load_config()
    gpu_choice._settled = ([1], "card", (pc.runtime, {}))
    discover.settle_gpu_choice()
    assert config.load_config() == kept and discover.unclear_cards()[0]["unclear"] is True, "after a start too"
    pc.cured = True
    assert discover.missing_cards_refusal() is None and len(asked) == 2 and discover.unclear_cards() == []
    pc.cured, pc.slots = False, {}
    gpu_choice.choose(1, B, SLOTS[1])
    assert discover.missing_cards_refusal()
    config.update_config(lambda cfg: cfg.update(gpu_choice_follows="number"))
    assert discover.missing_cards_refusal() is None, "the number counts, whatever card has it"
    config.update_config(lambda cfg: cfg.update(gpu_choice_follows="card"))
    gpu_choice.choose(1, B, SLOTS[1])
    assert discover.missing_cards_refusal()
    from click.testing import CliRunner

    from localm.cli.models import config_cmd
    assert CliRunner().invoke(config_cmd, ["main_gpu_index", "1"]).exit_code == 0
    assert discover.missing_cards_refusal() is None, "the person gave the number"
    pc.save(main_gpu_index=1)
    assert CliRunner().invoke(config_cmd, ["main_gpu_index", "1"]).exit_code == 0
    assert (config.load_config()["gpu_choice"] or {}).get("names", {}) == {}, "learned anew from the number"
    gpu_choice.choose(1, B, SLOTS[1])
    assert discover.missing_cards_refusal()
    gpu_choice.choose(0)
    assert discover.missing_cards_refusal() is None and discover.unclear_cards() == []


def test_equal_cards_without_slots_are_asked_about_once_for_each_way_they_are_read(pc, monkeypatch):
    monkeypatch.setattr(discover, "request_gpu_reenumeration", lambda: None)
    monkeypatch.setattr(discover, "list_gpus", lambda **kw: [])
    both = {i: B for i in SLOTS.values()}
    pc.cards = {0: B, 1: B}

    def asked():
        gpu_choice._settled, gpu_choice._untold = None, []
        return bool(discover.missing_cards_refusal())

    def kept():
        return {n: ident for n, (ident, _name) in config.load_config()["gpu_choice"]["listed"].items()}
    pc.save(main_gpu_index=1)
    assert not asked() and not asked() and kept() == {}
    gpu_choice.choose(1, B, SLOTS[1], both)
    assert not asked() and not asked() and kept() == {"1": SLOTS[1]}, "the number and the slot are known"
    config.update_config(lambda cfg: cfg.update(main_gpu_index=None, gpu_choice=None))
    gpu_choice.choose(1, B, SLOTS[1], both)
    assert asked() and asked(), "until the person answers"
    gpu_choice.choose(1)
    assert not asked() and not asked() and kept() == {"1": SLOTS[1]}
    gpu_choice.choose(1)
    assert not asked() and kept() == {"1": SLOTS[1]}, "the same answer again"
    pc.slots = {0: SLOTS[1], 1: SLOTS[0]}
    assert not asked() and config.load_config()["main_gpu_index"] == 1 and kept() == {}, "the last word counts"
    pc.slots = {}
    config.update_config(lambda cfg: cfg.update(main_gpu_index=None, gpu_choice=None))
    gpu_choice.choose(1, B, SLOTS[1], both)
    assert asked()
    gpu_choice.choose(0)
    assert config.load_config()["gpu_choice"] is None, "another card was chosen"
    assert not asked() and kept() == {}


def test_a_number_given_again_keeps_the_uuid_and_a_number_that_stays_drops_the_old_card(pc):
    pc.ids = {0: "GPU-a", 1: "GPU-b"}
    pc.save(main_gpu_index=1)
    config.update_config(gpu_choice.given)
    assert config.load_config()["gpu_choice"]["listed"] == {"1": ["GPU-b", B]}
    assert pc.start() == (1, None, []) and config.load_config()["gpu_choice"]["ids"] == {"1": "GPU-b"}
    pc.ids, pc.slots = {}, dict(SLOTS)
    config.update_config(lambda cfg: cfg.update(gpu_choice=None))
    pc.start()
    config.update_config(gpu_choice.given)
    assert config.load_config()["gpu_choice"] is None, "a slot of the cards' own numbers is learned anew"
    pc.slots = {}
    pc.save(main_gpu_index=1, gpu_choice_follows="number", gpu_choice=None)
    gpu_choice.choose(1, B, SLOTS[1])
    assert pc.start()[0] == 1 and config.load_config()["gpu_choice"]["listed"] == {"1": [SLOTS[1], B]}
    pc.cards = {0: B, 1: A}
    assert pc.start()[0] == 1 and config.load_config()["gpu_choice"]["listed"] == {}


def test_a_reading_that_fails_does_not_end_what_could_not_be_told(pc, monkeypatch):
    pc.cards = {0: B, 1: B}
    gpu_choice.choose(1, B, SLOTS[1], {i: B for i in SLOTS.values()})
    monkeypatch.setattr(discover, "request_gpu_reenumeration", lambda: None)
    monkeypatch.setattr(discover, "list_gpus", lambda **kw: setattr(pc, "cards", None))
    assert "cannot tell" in discover.missing_cards_refusal() and discover.unclear_cards()


def test_the_news_ends_with_the_choice(pc):
    pc.save(gpu_split_indices=[0, 1])
    pc.cards = {0: A}
    assert len(pc.start()[2]) == 1
    config.update_config(lambda cfg: cfg.update(gpu_split_indices=None))
    assert gpu_choice.unseen() == [] and discover.gpu_choice_lines() == []


def test_the_page_and_the_terminal_offer_a_way_out_with_cards_hidden_from_outside(pc, monkeypatch):
    from localm.cli import missing_cards
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    pc.save(main_gpu_index=3)
    assert discover.missing_cards() == [{"number": 3, "card": "", "missing": 3}]
    assert missing_cards.commands().startswith("LocaLM uses another card only if you choose it. Use another card: localm config main_gpu_index <number>")


def test_the_other_chosen_cards_go_on_without_the_missing_one(pc):
    pc.cards = {0: A, 1: B, 2: C}
    pc.save(gpu_split_indices=[1, 2], main_gpu_index=0)
    pc.cards = {0: A, 1: B}
    gpu_choice._settled = None
    assert discover.missing_cards_refusal() is None
    assert gpu_choice.unseen() == [{"number": 2, "card": C, "missing": 2}] and gpu_choice.others() == [1]
    assert discover.gpu_choice_lines() == [
        f"Your chosen graphics card is missing: {C} (GPU 2). When it is back, LocaLM uses it again."]
    gpu_choice.answer()
    assert gpu_choice.unseen() == []


def test_a_number_from_outside_without_a_card_is_refused_too(pc, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    pc.save(main_gpu_index=3)
    assert discover.missing_cards_refusal() == (
        "Your chosen graphics card is missing: GPU 3. Nothing was started on another card.")
    pc.save(main_gpu_index=1)
    assert discover.missing_cards_refusal() is None
    pc.cards = None
    pc.save(main_gpu_index=3)
    assert discover.missing_cards_refusal() is None


@pytest.mark.parametrize("settings, number, main, split", [
    (dict(main_gpu_index=1), 0, 0, None), (dict(main_gpu_index=1), None, None, None),
    (dict(gpu_split_indices=[1], gpu_split_ratios=[1]), 0, None, [0]),
    (dict(gpu_split_indices=[1], main_gpu_index=1), None, None, None)])
def test_another_card_or_every_card_in_place_of_the_missing_ones(pc, settings, number, main, split):
    pc.save(**settings)
    pc.cards = {0: A}
    pc.start()
    gpu_choice.choose(number)
    assert pc.start() == (main, split, []) and config.load_config()["gpu_split_ratios"] is None
    assert discover.missing_cards_refusal() is None


@pytest.mark.parametrize("settings, key", [
    (dict(main_gpu_index=1), "main_gpu_index"), (dict(gpu_split_indices=[1], main_gpu_index=0), "gpu_split_indices")])
def test_the_terminal_names_the_commands_that_choose_another_card(pc, settings, key):
    from localm.cli import missing_cards
    pc.save(**settings)
    assert missing_cards.lines() == [] and missing_cards.commands() == ""
    pc.cards, pc.runtime = {0: A}, ["another"]
    both = 'localm config gpu_split_indices "" and localm config main_gpu_index ""'
    said = (f"LocaLM uses another card only if you choose it. Use another card: localm config {key} <number> "
            "(localm gpus lists them). "
            f"Use all cards: {both if len(settings) == 2 else f'localm config {key} {chr(34) * 2}'}")
    assert missing_cards.lines() == [
        f"Your chosen graphics card is missing: {B} (GPU 1). When it is back, LocaLM uses it again.", said]
    assert missing_cards.lines() == [] and missing_cards.commands() == said
    assert settings_schema.validate_update({key: ""}) == {key: None}


@pytest.mark.parametrize("path, said", [("/v1/chat/completions", "error"), ("/api/models/load", "detail")])
def test_a_refused_load_is_answered_with_its_sentence(path, said):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.errors import register_exception_handlers
    app = FastAPI()
    register_exception_handlers(app)

    @app.post(path)
    def load():
        raise ChosenCardMissingError("Your chosen graphics card is missing: GPU 3.")
    answer = TestClient(app, raise_server_exceptions=False).post(path)
    assert answer.status_code == 409 and "is missing: GPU 3." in str(answer.json()[said])


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat"])
def test_every_chat_route_says_which_card_is_missing(pc, tmp_path, monkeypatch, path):
    from fastapi.testclient import TestClient

    from localm.inference import http_server as hs
    pc.save(main_gpu_index=1)
    pc.cards, pc.runtime = {0: A}, ["another"]
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    config.save_registry({"m": {"path": str(model), "source": "local", "model_type": "chat"}})
    monkeypatch.setattr(hs, "_enforce_request", lambda request, scope: None)

    engine = SimpleNamespace(require_card=load_lease.require_card, loaded=False, display_name="m")
    monkeypatch.setattr(hs, "_engine_factory", lambda name: engine)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "input": "hi", "max_tokens": 4, "stream": False}
    if path == "/v1/responses":
        body = {"model": "m", "input": "hi"}
    answer = TestClient(hs.create_app(None), raise_server_exceptions=False).post(path, json=body)
    assert (answer.status_code, f"is missing: {B} (GPU 1)." in answer.text) == (409, True), answer.text


def test_a_built_in_media_engine_starts_nothing_without_a_chosen_card(monkeypatch):
    from localm.plugins import media_config
    asked = []

    def engine(needs_comfy):
        return SimpleNamespace(NEEDS_COMFY_SERVER=needs_comfy,
                               ensure_available=lambda s, **kw: (asked.append(needs_comfy), (True, "ok"))[1])
    monkeypatch.setattr(media_config, "load_backend", lambda package, name: engine(False))
    monkeypatch.setattr(discover, "missing_cards_refusal", lambda: "Your chosen graphics card is missing: GPU 3.")
    facade = media_config.make_backend_facade("package", engine(True), "image")
    assert facade.ensure_available({"backend": "native"}) == (False, "Your chosen graphics card is missing: GPU 3.")
    assert asked == []
    assert facade.ensure_available({"backend": "comfy"}) == (True, "ok") and asked == [True]


@pytest.mark.parametrize("kind, settings, runs", [
    ("music", {"native_runtime": "cpu"}, True), ("music", {"native_runtime": "vulkan"}, False),
    ("music", {"native": {"dit": "v1.safetensors"}, "cpu_reason": "no GPU"}, True),
    ("image", {"native": {"runtime": "cpu"}}, True), ("image", {"native": {"runtime": "vulkan"}}, False),
    ("video", {"native": {"runtime": "cpu"}}, True), ("video", {}, False)])
def test_a_media_job_on_the_processor_runs_without_the_chosen_card(monkeypatch, kind, settings, runs):
    import importlib

    from localm.media.acestep_v1 import choice, runner
    from localm.media.koboldcpp import runtime as kobold
    from localm.media.sdcpp import runtime as sdcpp
    from localm.plugins import media_config
    engine = importlib.import_module(f"localm.plugins.builtin.{kind}.backends.native")
    monkeypatch.setattr(engine, "ensure_available", lambda s, **kw: (True, "ok"))
    monkeypatch.setattr(sdcpp, "resolve", lambda choice="auto": None)
    monkeypatch.setattr(kobold, "available_backends", lambda: ["vulkan", "cpu"])
    monkeypatch.setattr(choice, "is_v1", lambda dit: dit.startswith("v1"))
    monkeypatch.setattr(runner, "torch_build_has_gpu", lambda: True)
    monkeypatch.setattr(discover, "missing_cards_refusal", lambda: "Your chosen graphics card is missing: GPU 3.")
    facade = media_config.make_backend_facade(f"localm.plugins.builtin.{kind}", SimpleNamespace(), kind)
    assert facade.ensure_available({"backend": "native", **settings})[0] is runs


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
