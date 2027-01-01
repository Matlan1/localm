"""python ask_forms.py MODEL.gguf OUT.jsonl forms|10|25|50: other ways of giving the model the old and the newer words,
or the question over a block of that many stored facts."""
import json
import re
import sys

import ask
import ask_checks as c
from localm.inference.engine import Engine
from localm.textnorm import strip_think

FILLER = json.load(open(c.HERE / "filler.json", encoding="utf-8"))
RULE = "Where a later remark of the person disagrees with an older note, the later remark is right.\n"


def forms(turn, gold):
    others = [f for n, f in enumerate(turn["facts"], 1) if n not in gold["outdated"]]
    stale = [turn["facts"][n - 1] for n in gold["outdated"]]
    wrote = f"The person wrote on 3 March: \"{turn['message']}\""
    quoted = others + [f"{old}\n  Later, on 3 March, the person wrote: \"{turn['message']}\"" for old in stale]
    return {
        "newfirst": ("", [wrote + "".join(f"\n  Earlier, noted on 5 January and perhaps no longer true: {old}" for old in stale)]
                     + others),
        "dated": ("", [f"[noted on 5 January] {f}" for f in stale + others] + [f"[3 March, newer] {wrote}"]),
        "rule": (RULE, quoted),
        "words": ("", others + [wrote]),
    }


def block(turn, number, size):
    """*size* facts: those of the turn at fixed places among others of the same language; their places, from 1."""
    facts = FILLER[turn["lang"]][:size - len(turn["facts"])]
    places = []
    for n, fact in enumerate(turn["facts"]):
        place = (number * 31 + n * 37) % (len(facts) + 1)
        facts.insert(place, fact)
        places = [p + 1 if p >= place else p for p in places] + [place]
    return facts, [p + 1 for p in places]


if __name__ == "__main__":
    part = sys.argv[3]
    eng = Engine(sys.argv[1], n_gpu_layers=0, n_ctx=4096)
    eng.load()
    out = open(sys.argv[2], "w", encoding="utf-8")

    def reply(prompt, tokens):
        return strip_think("".join(eng.chat_stream([{"role": "user", "content": prompt}], max_tokens=tokens,
                                                   temperature=0.0, thinking=False))).strip()

    def put(**row):
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()

    for number, turn in enumerate(c.TURNS):
        gold = c.GOLD[turn["id"]]
        if part == "forms":
            if not gold.get("question"):
                continue
            for form, (before, lines) in forms(turn, gold).items():
                prompt = before + c.ANSWER.format(facts=c.bulleted(lines), question=gold["question"])
                put(task="answer", id=turn["id"], form=form, raw=reply(prompt, 80))
        else:
            facts, places = block(turn, number, int(part))
            raw = reply(ask.shown(ask.LIST(dict(held=facts, msg=turn["message"])), "list"), 96)
            named = sorted({int(n) for n in re.findall(r"\d+", raw) if 0 < int(n) <= len(facts)})
            confirmed = [n for n in named[:12] if '"no"' in reply(ask.shown(ask.EACH["eachyes"](facts[n - 1], turn["message"]), "eachyes"), 48)]
            put(task="block", size=int(part), id=turn["id"], places=places, named=named, confirmed=confirmed, raw=raw)
    print("ALL DONE", flush=True)
