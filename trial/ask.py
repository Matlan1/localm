"""How often a model sees that a message asks to have something remembered. Counts only for a sealed set."""
import json
import sys
from pathlib import Path

from localm.memory import asked as A
from localm.memory.explicit import explicit_request


def main():
    model, name, show = sys.argv[1], sys.argv[2], len(sys.argv) < 5
    data = json.loads(Path(name).read_text(encoding="utf-8"))
    if sys.argv[3] == "clear":
        q = A.QUESTION
        for old, new in (
                ('words ("keep in mind", "note down", "don\'t forget", "from now on", "for the future").',
                 'words ("keep in mind", "note this", "save that", "write it down for me", "don\'t forget", "from now on", "for the future"), '
                 'also as a polite question.'),
                ('"work": a text, a translation, a summary, a recipe or a program.',
                 '"work": the assistant has to write something new: a text, a translation, a summary, a recipe or a program.'),
                ('Message: remember my shoe size, 43\nAnswer: {"wants": "keep", "what": "my shoe size, 43"}',
                 'Message: Tu pourrais noter que le plombier passe mardi à 10 h ? Je serai au bureau.\n'
                 'Answer: {"wants": "keep", "what": "le plombier passe mardi à 10 h"}')):
            assert q.count(old) == 1, old
            q = q.replace(old, new)
        A.QUESTION = q
    from localm.inference.engine import Engine
    engine = Engine(model, n_ctx=8192, n_gpu_layers=0)
    engine.load()
    read = written = asked_model = 0

    def complete(prompt):
        nonlocal read, written, asked_model
        out = "".join(engine.chat_stream([{"role": "user", "content": prompt}], max_tokens=300, temperature=0.0,
                                         thinking=False, grammar=A.GRAMMAR))
        asked_model += 1
        read += engine.count_tokens(prompt)
        written += engine.count_tokens(out)
        return out

    def outcome(text):
        facts = explicit_request(text)[0]
        if facts:
            return "rules", facts[0], ""
        if not A.worth_asking(text):
            return "none", None, ""
        raw = complete(A.question(text))
        kept = A.read_answer(raw, text)
        return "model", (A.loose_piece(text) or kept) if kept else None, raw

    def words(t):
        return {w.lower() for w in A._WORD_RE.findall(t) if len(w) > 2 or w.isdigit()}

    found = wrong = whole = 0
    ask = [m for m in data["messages"] if m["asks"]]
    rest = [m for m in data["messages"] if not m["asks"]]
    for m in ask:
        how, got, raw = outcome(m["message"])
        meant = words(m["meant"])
        covers = got is not None and len(meant & words(got)) >= 0.6 * len(meant)
        found += got is not None
        whole += covers
        if show and (got is None or not covers):
            print("MISSED" if got is None else "PART", m["language"], how, repr(m["message"][:130]), "->", repr(got), raw[:160])
        elif show:
            print("ok", how, repr(got[:120]))
    for m in rest:
        how, got, raw = outcome(m["message"])
        wrong += got is not None
        if show and got is not None:
            print("WRONG", m["language"], how, repr(m["message"][:130]), "->", repr(got[:120]))
    print(f"RESULT {Path(model).name} {sys.argv[3]} {Path(name).name}: asked {len(ask)}, saved {found}, with what was meant {whole} | "
          f"not asked {len(rest)}, saved wrongly {wrong}")
    never = data.get("never", [])
    if never:
        bad = [(t, r) for t in never for r in [outcome(t)[1]] if r is not None]
        print(f"RESULT {Path(model).name} never list: {len(never)}, saved wrongly {len(bad)}")
        for t, r in bad:
            print("NEVER", repr(t[:90]), "->", repr(r[:80]))
    for t in data.get("worse", []):
        how, got, raw = outcome(t)
        print("TODAY SAVED", "ok" if got else "LOST", how, repr(t), "->", repr(got))
    print(f"QUESTION asked {asked_model} times, tokens read {read // max(asked_model, 1)} and written {written // max(asked_model, 1)} on average")


if __name__ == "__main__":
    main()
