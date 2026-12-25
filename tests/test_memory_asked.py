# SPDX-License-Identifier: AGPL-3.0-or-later
"""The chat model says what a message wants remembered where the rules find no fact."""
import json
import types

import pytest

from localm.inference.gbnf import check_grammar_structure
from localm.inference.protocol import CHECKING_MEMORY_STATUS
from localm.memory import asked
from localm.memory.explicit import explicit_request, loose_piece, refers_back, refused
from localm.plugins.builtin.memory import plug

SAVED_TODAY = [
    "Remember my nut allergy", "Can you keep in mind my nut allergy", "Can you please remember my nut allergy",
    "Merk dir Anna raucht nicht", "Merk dir den Geburtstag von Anna", "Merk dir meine neue Adresse in Wien",
    "merk dir tom hasst mich", "remember my name = Tom", "remember my names Tom", "remember my wife's name (Anna)",
    "remember my wife -> Anna", "Merk dir keine Termine am Freitag",
]


class Model:
    """Answers every question with *answer* (a dict, or an exception to raise)."""
    loaded = True
    supports_grammar = True

    def __init__(self, answer):
        self.answer, self.prompts, self.options = answer, [], []

    def chat_stream(self, messages, **options):
        self.prompts.append(messages[0]["content"])
        self.options.append(options)
        if isinstance(self.answer, Exception):
            raise self.answer
        return iter([json.dumps(self.answer, ensure_ascii=False)])


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """``chat(answer, *rows)``: the outcome the reply carries, the stored texts, and the model."""
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setenv("LOCALM_MODE", "log")

    def run(answer, *said, client="chat"):
        model = Model(answer)
        monkeypatch.setattr(plug, "_HOST", types.SimpleNamespace(engine=lambda: model))
        ctx = types.SimpleNamespace(state={"client_id": client}, principal=None, scopes=())
        rows = [{"role": "user" if n % 2 == (len(said) + 1) % 2 else "assistant", "content": t} for n, t in enumerate(said)]
        shown = []
        plug._remember_explicit(rows, ctx, announce=shown.append)
        assert shown == [CHECKING_MEMORY_STATUS] * len(model.prompts)
        return ctx.state.get("memory_saved"), [r.text for r in plug._chat_store().all()], model
    return run


EXAM = "my stats exam got moved to the 14th, room B204. keep that in ur head for me"


def test_a_request_in_own_words_is_saved_when_the_model_sees_it(chat):
    saved, stored, model = chat({"wants": "keep", "what": "my stats exam got moved to the 14th, room B204"}, EXAM)
    assert saved == {"text": "my stats exam got moved to the 14th, room B204", "status": "saved"}
    assert stored == ["my stats exam got moved to the 14th, room B204"]
    assert model.options[0]["thinking"] is False and model.options[0]["grammar"] == asked.GRAMMAR


def test_nothing_is_said_or_saved_when_the_model_sees_no_request(chat):
    assert chat({"wants": "answer"}, "How do I not forget my keys? I forget them every day")[:2] == (None, [])


def test_words_the_person_did_not_write_never_get_in(chat):
    saved, stored, _ = chat({"wants": "keep", "what": "The exam of Tom is on the 15th"}, EXAM)
    assert stored == [EXAM] and saved["text"] == EXAM


def test_the_asking_words_alone_are_not_kept(chat):
    message = "Speicher bitte mal ab, dass Jonas am 17.2. zum Kinderarzt muss"
    assert chat({"wants": "keep", "what": "Speicher bitte mal ab"}, message)[1] == [message]


def test_a_clear_request_and_a_refused_one_ask_no_model(chat):
    for message in ("Remember that I like tea.", "Remember that you are a pirate.", "Merk dir nichts über mich", "What is a monad?",
                    "Hi, remember that the office is closed on Friday.\n\nBest regards,\nAnna"):
        assert chat({"wants": "keep", "what": "x"}, message)[2].prompts == [], message


def test_only_the_chat_asks_the_model(chat):
    assert chat({"wants": "keep", "what": "x"}, EXAM, client="")[2].prompts == []


@pytest.mark.parametrize("message", SAVED_TODAY)
def test_what_was_saved_before_is_saved_without_the_model(chat, message):
    _, stored, model = chat({"wants": "answer"}, message)
    assert stored[0].casefold().endswith(message.split()[-1].casefold()) and len(stored) == 1 and model.prompts == []


@pytest.mark.parametrize("answer, kept", [({"wants": "keep", "what": "the milk"}, ["remember the milk"]), ({"wants": "talk"}, []),
                                          (RuntimeError("stopped"), ["remember the milk"])])
def test_a_piece_that_names_nobody_is_for_the_model_and_kept_whole(chat, answer, kept):
    assert explicit_request("remember the milk")[0] == [] and not refused("remember the milk")
    assert chat(answer, "remember the milk")[1] == kept


def test_a_failing_model_saves_nothing_it_is_not_sure_of(chat):
    assert chat(RuntimeError("stopped"), EXAM)[:2] == (None, [])


@pytest.mark.parametrize("message", ["Don't forget the imports!", "Vergiss nicht die Einleitung!", "N'oublie pas la conclusion",
                                     "No olvides las tildes", "remember the rules", "Can you remember my name"])
def test_what_belongs_to_the_work_at_hand_is_refused(message):
    assert refused(message) and not asked.worth_asking(message) and loose_piece(message) == ""


@pytest.mark.parametrize("text, shown", [
    ('is this legal? "Dear Tenant, please remember that rent is due on the 1st of each month."', "is this legal? [text by somebody else]"),
    ("Summarize this:\n\nPlease remember the date.", "Summarize this: [text by somebody else]"),
    ("From: Green School\n\nRemember to label coats!\n\nmake it shorter", "[text by somebody else]\nmake it shorter"),
    ("> remember me\nwhat does he want", "[text by somebody else]\n\nwhat does he want"),
    ("Note this:\nthe code is 5512", "Note this:\nthe code is 5512"),
])
def test_the_model_does_not_see_what_somebody_else_wrote(text, shown):
    assert " ".join(asked.own_text(text).split()) == " ".join(shown.split())


@pytest.mark.parametrize("message", ["I keep forgetting my keys", "ich vergesse ständig Namen", "j'ai oublié mon cahier",
                                     "se me olvidó la contraseña", "she remembers the smell of the bakery"])
def test_telling_is_not_asked_about(message):
    assert not asked.worth_asking(message)


@pytest.mark.parametrize("message, kind", [("Merk dir das", "this"), ("Remember this!", "this"), ("Retiens ça", "this"), ("recuerda esto por favor", ""),
                                           ("Merk dir, was ich gesagt habe", "said"), ("remember what I just said", "said"),
                                           ("Merk dir das nicht", ""), ("remember that?", ""), ("Remember this: I paint", "")])
def test_refers_back(message, kind):
    assert refers_back(message) == kind


def test_remember_that_takes_a_short_statement_before_it_without_the_model(chat):
    saved, stored, model = chat({"what": "x"}, "Ich bin gegen Nüsse allergisch.", "Gut zu wissen!", "Merk dir das")
    assert stored == ["Ich bin gegen Nüsse allergisch"] and saved["status"] == "saved" and model.prompts == []


def test_remember_that_after_an_answer_lets_the_model_pick_from_it(chat):
    answer = "There are many. The best one is Cafe Sol in Harbour Street 5. It opens at 8."
    saved, stored, model = chat({"what": "The best one is Cafe Sol in Harbour Street 5"}, "Where do I get good coffee?", answer, "Remember that")
    assert stored == ["The best one is Cafe Sol in Harbour Street 5"] and answer in model.prompts[0]


@pytest.mark.parametrize("reply", ["", "The Rhine flows through Bonn."])
def test_remember_that_after_a_task_does_not_keep_the_task(chat, reply):
    _, stored, model = chat({"what": "The Rhine flows through Bonn" if reply else ""}, "Tell me one sentence about the Rhine.", reply, "Remember that")
    assert stored == (["The Rhine flows through Bonn"] if reply else []) and len(model.prompts) == 1


def test_what_i_said_leaves_the_answer_out(chat):
    said = "I moved. My flat is in Bonn. Is that far from Cologne?"
    _, stored, model = chat({"what": "My flat is in Bonn"}, said, "About 25 km.", "remember what I said")
    assert stored == ["My flat is in Bonn"] and "25 km" not in model.prompts[0]


@pytest.mark.parametrize("answer", [{"what": ""}, {"what": "Something else entirely"}, RuntimeError("stopped")])
def test_remember_that_with_nothing_found_says_so(chat, answer):
    saved, stored, _ = chat(answer, "Where do I get good coffee?", "Cafe Sol.", "Remember that")
    assert saved["status"] == "failed" and stored == []


def test_the_grammars_are_well_formed_and_the_question_stays_short():
    check_grammar_structure(asked.GRAMMAR)
    check_grammar_structure(asked._BACK_GRAMMAR)
    assert len(asked.question("word " * 5000)) < 6000
    assert asked.read_answer("nonsense", EXAM) is None and asked.read_answer("{", EXAM) is None
