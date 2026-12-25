"""A server with a model loaded and "localm update --yes". The installed version is this build (first put
onto 0.3.7b3), the update goes to the same build under a higher number. For a machine that is thrown away:
python scripts/trial_yes.py --work DIR"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_update as ru  # noqa: E402
import trial_chain as tc  # noqa: E402
import trial_update as tu  # noqa: E402


def ask(t) -> str:
    request = urllib.request.Request(
        f"http://127.0.0.1:{ru.PORT}/v1/chat/completions", headers={"Content-Type": "application/json"},
        data=json.dumps({"model": t.model.stem, "max_tokens": 12,
                         "messages": [{"role": "user", "content": "Say hello."}]}).encode())
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)["choices"][0]["message"]["content"].strip()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    ru.PORT, ru.UPDATES = free_port(), free_port()
    t = None
    try:
        t = tc.Chain(args.work.resolve(), args.work.resolve() / "pictures", "0.3.7b3")
        t.install.env.pop("LOCALM_API_KEY")
        tu.tell("== this build onto 0.3.7b3")
        t.offer_new()
        t.install.update()
        t.now(tu.NEW)
        tu.NEW = "0.3.9"
        tu.tell("== a server with a model loaded")
        log = open(t.work / "serve.log", "a", encoding="utf-8")
        subprocess.Popen([str(t.install.localm), "serve", t.model.stem, "--port", str(ru.PORT)],
                         cwd=t.install.root, env=t.install.env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        tu.until("the server answers", t.whoami, 600)
        tu.tell(f"   the model says: {ask(t)!r}")
        for p in tu.processes("localm") + tu.processes("multiprocessing"):
            tu.tell(f"   running: pid {p.pid} parent {p.ppid()} {' '.join(p.cmdline())[-90:]}")
        tu.tell("== localm update --yes")
        t.offer_new()
        t.result.unlink(missing_ok=True)
        said = t.install.run(t.install.localm, "update", "--yes", ok=False, limit=3600)
        tu.tell(said[-3000:])
        t.verdict()
        if t.install.version != tu.NEW:
            raise ru.Wrong(f"not installed: still LocaLM {t.install.version}")
        tu.until("the server answers as the new version", lambda: t.whoami() == tu.NEW, 600)
        tu.tell(f"   the model says: {ask(t)!r}")
        t.install.run(t.install.localm, "stop", ok=False, limit=180)
    except (ru.Wrong, subprocess.SubprocessError, OSError) as e:
        print(f"::error::{str(e).splitlines()[0][:300]}")
        tu.tell(f"NOT DONE\n{e}")
        if t:
            t.install.run(t.install.localm, "stop", ok=False, limit=180)
        return 1
    tu.tell("== done: installed with the model loaded, and it answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
