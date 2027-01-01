"""python picker.py [OUT.json]: is the fact a message makes untrue among the facts picked for it?"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="home"))
os.environ["LOCALM_HOME"] = str(HOME)
(HOME / "config.json").write_text(json.dumps({"mode": "full", "update_url": "", "bugreport_upload_url": "", "net_mode": "allow",
                                           **({"embedding_model": sys.argv[2]} if len(sys.argv) > 2 else {})}))

from localm.inference.embedder import get_embedder
from localm.memory import MemoryRecord, MemoryStore
from localm.memory.alike import MOST, by_words, of_a_kind
from localm.memory.passages import parts

HERE = Path(__file__).parent
TURNS = json.load(open(HERE / "turns.json", encoding="utf-8"))
ANSWERS = {a["id"]: a for a in json.load(open(HERE / "answers.json", encoding="utf-8"))["turns"]}
FILLER = json.load(open(HERE / "filler.json", encoding="utf-8"))
OTHERS = 150
SIZES = (8, 16, 24, 32)


def interleaved(*orders):
    out = {}
    for rank in range(max((len(o) for o in orders), default=0)):
        for order in orders:
            if rank < len(order):
                out.setdefault(order[rank], None)
    return list(out)


def rankings(store, records, message, embed):
    texts = [r.text for r in records]
    words, kind = by_words(message, texts), of_a_kind(message, texts)
    whole = store.semantic_near(message, records, embed) if embed else []
    sentences = [message[a:b] for a, b in parts(message, 1)]
    each = [[i for i, _c in store.semantic_near(s, records, embed)] for s in sentences] if embed else []
    near = [i for i, _c in whole]
    strong = [i for i, c in whole if c >= 0.6]
    score: dict[int, float] = {}
    if embed:
        for said in [message, *sentences]:
            for i, cosine in store.semantic_near(said, records, embed):
                score[i] = max(score.get(i, 0.0), cosine)
    return {"nearest": sorted(score, key=lambda i: -score[i]),
            "as now": list(dict.fromkeys([*words[:4], *strong[:3], *kind, *words[4:], *strong[3:]])),
            "interleaved": interleaved(words, near, *each, kind),
            "words and kind": interleaved(words, kind)}


def main():
    try:
        emb = get_embedder()
        embed = emb.embed if emb is not None else None
    except Exception as e:
        print("no search model:", e, flush=True)
        embed = None
    print("search model:", "yes" if embed else "NONE", "facts compared at most", MOST, flush=True)
    found, total, missed = {}, {}, []
    for number, turn in enumerate(TURNS):
        outdated = ANSWERS[turn["id"]]["outdated"]
        if not outdated:
            continue
        lang = turn["lang"]
        others = FILLER[lang][:OTHERS]
        facts = others[:]
        places = []
        for n, fact in enumerate(turn["facts"]):
            place = (number * 31 + n * 37) % (len(facts) + 1)
            facts.insert(place, fact)
            places = [p + 1 if p >= place else p for p in places] + [place]
        records = [MemoryRecord(text=f, kind="semantic", source="synth") for f in facts]
        for with_model in ((True, False) if embed else (False,)):
            store = MemoryStore(f"{turn['id']}-{with_model}", "chat", "", root=HOME / "m")
            store.replace(records, embed_fn=embed if with_model else None)
            held = store.all()
            index = {r.id: i for i, r in enumerate(records)}
            ordered = rankings(store, held, turn["message"], embed if with_model else None)
            for way, order in ordered.items():
                shown = [index[held[i].id] for i in order]
                for size in SIZES:
                    for n in outdated:
                        key = (with_model, way, size, lang)
                        total[key] = total.get(key, 0) + 1
                        hit = places[n - 1] in shown[:size]
                        found[key] = found.get(key, 0) + hit
                        if not hit and size == 24 and way == "interleaved":
                            missed.append([turn["id"], with_model, turn["facts"][n - 1], turn["message"]])
        print("case", turn["id"], flush=True)
    rows = [dict(model=k[0], way=k[1], size=k[2], lang=k[3], found=found[k], total=total[k]) for k in total]
    for with_model in (True, False):
        for way in ("nearest", "as now", "interleaved", "words and kind"):
            for size in SIZES:
                here = [r for r in rows if (r["model"], r["way"], r["size"]) == (with_model, way, size)]
                if here:
                    langs = "  ".join(f"{r['lang']} {r['found']}/{r['total']}" for r in sorted(here, key=lambda r: r["lang"]))
                    print(f"{'with' if with_model else 'without'} search model, {way}, {size} shown: "
                          f"{sum(r['found'] for r in here)}/{sum(r['total'] for r in here)}  ({langs})", flush=True)
    json.dump(dict(rows=rows, missed=missed), open(sys.argv[1] if len(sys.argv) > 1 else "picker.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
