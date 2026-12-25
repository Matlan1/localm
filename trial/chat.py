"""A real server and a real model: what the chat's replies say was remembered, and what is stored."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request as U
from urllib.parse import unquote

KEY = "throwaway-key-for-this-trial-only"
BASE = "http://127.0.0.1:18777"


def call(method, path, body=None, chat=False):
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY, **({"X-Client-Id": "chat"} if chat else {})}
    r = U.urlopen(U.Request(BASE + path, method=method, headers=headers,
                            data=None if body is None else json.dumps(body).encode()), timeout=600)
    return r.headers, r.read().decode()


def main():
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.update(mode="log", keep_diagnostics=True, memory_auto_consolidate=False, update_url="", bugreport_upload_url="")
    save_config(cfg)
    subprocess.run([sys.executable, "-m", "localm", "plugin", "install", "memory"], check=True)
    log = open("server.log", "w", encoding="utf-8")
    server = subprocess.Popen([sys.executable, "-m", "localm", "serve", sys.argv[1], "--port", "18777", "-c", "8192", "-g", "0"],
                              stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "LOCALM_API_KEY": KEY, "LOCALM_DEBUG": "1"})
    try:
        for _ in range(180):
            try:
                U.urlopen(BASE + "/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        rows = []

        def say(text, stream=False, chat=True):
            rows.append({"role": "user", "content": text})
            headers, raw = call("POST", "/v1/chat/completions",
                                {"model": "localm", "messages": rows, "max_tokens": 60, "stream": stream, "thinking": False}, chat)
            if stream:
                states = re.findall(r'"status_code":\s*"(\w+)"', raw) or re.findall(r"checking_memory|recalling_memory", raw)
                said = "".join(json.loads(x)["choices"][0]["delta"].get("content") or "" for x in re.findall(r"^data: (\{.*\})$", raw, re.M)
                               if json.loads(x).get("choices"))
                usage = re.findall(r'"usage":\s*(\{.*?\}\}?)', raw)[-1:]
            else:
                out = json.loads(raw)
                states, said, usage = [], out["choices"][0]["message"]["content"], out.get("usage")
            rows.append({"role": "assistant", "content": said})
            memory = headers.get("X-Localm-Memory") or "".join(re.findall(r'"localm_memory":\s*(\{.*?\})\}', raw)[:1])
            print("SAID", repr(text[:100]), "\n  memory:", unquote(memory or "-")[:300], "\n  states:", states, "usage:", usage, "\n  reply:", repr(said[:90]))

        say("Hello! I am planning a week in Bonn. " + "I like quiet places, old books and long walks by the river. " * 40)
        say("my stats exam got moved to the 14th of january, room B204. keep that in ur head for me")
        say("And which month is that?")
        say("Speicher bitte mal ab, dass Jonas am 17.2. zum Kinderarzt muss", stream=True)
        say("Tell me one sentence about the river Rhine.")
        say("Remember that")
        say("I am allergic to nuts.")
        say("Merk dir das", stream=True)
        say("I keep forgetting my keys. any tricks?")
        say("Remember my nut allergy")
        say("my locker is 77, keep that in mind for later", chat=False)
        print("STORED", *[i["text"] for i in json.loads(call("GET", "/api/memory")[1])["items"]], sep="\n  ")
    finally:
        server.terminate()
        server.wait(60)
        log.close()
    text = open("server.log", encoding="utf-8").read()
    for line in text.splitlines():
        if re.search(r"Traceback|ERROR|WARNING|could not say|reus|cached|n_past|prefix", line):
            print("LOG", line[:220])


if __name__ == "__main__":
    main()
