"""python ask_rewrite.py MODEL.gguf OUT.jsonl GPU_LAYERS: the rewritten sentence again, asked with worked examples."""
import json
import sys

import ask_checks as c
from localm.inference.engine import Engine
from localm.textnorm import strip_think

SHOWN = ("Examples, about somebody else:\n\n"
         "Fact: User lives in Rome\nMessage: We have sold the flat, Paris is home now.\n\nThe fact as it is now: User lives in Paris.\n\n"
         "Fact: User has a daughter of 3 who loves trains\nMessage: she turned 4 today!! any cake ideas?\n\nThe fact as it is now: User has a daughter of 4 who loves trains.\n\n"
         "Fact: User keeps two rabbits\nMessage: the second rabbit died on Sunday, the hutch looks so empty\n\nThe fact as it is now: nothing\n\n"
         "Fact: User cannot swim\nMessage: did my first whole length today!\n\nThe fact as it is now: User can swim a length.\n\n"
         "Now the one to answer:\n\n")

if __name__ == "__main__":
    eng = Engine(sys.argv[1], n_gpu_layers=int(sys.argv[3]), n_ctx=4096)
    eng.load()
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for turn in c.TURNS:
            for number in c.GOLD[turn["id"]]["outdated"]:
                prompt = c.REWRITE + SHOWN + f"Fact: {turn['facts'][number - 1]}\nMessage: {turn['message']}\n\nThe fact as it is now:"
                raw = strip_think("".join(eng.chat_stream([{"role": "user", "content": prompt}], max_tokens=96,
                                                           temperature=0.0, thinking=False))).strip()
                out.write(json.dumps(dict(task="rewrite", id=turn["id"], sub=number, raw=raw), ensure_ascii=False) + "\n")
                out.flush()
    print("ALL DONE", flush=True)
