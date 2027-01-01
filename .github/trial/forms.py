"""forms.py make DIR: a difficult password, the proxy's account and the variable; forms.py find DIR PATH...: every form of it in files and in the record of program starts."""
import base64, os, sys, urllib.parse
W = "Qz7#kV?nB/wT@hJ%gL mX\u00fc\"rD'sF"; U = "annemone"; d = sys.argv[2]
if sys.argv[1] == "make":
    enc = f"{U}:{urllib.parse.quote(W, safe='')}@"; raw = f"{U}:{W}@"
    open(d + "/account", "w", encoding="utf-8").write(f"{U}:{W}")
    for n, a in (("encoded", enc), ("nopython", enc), ("asitis", raw), ("wrong", f"{U}:{urllib.parse.quote(W + 'x', safe='')}@")): open(f"{d}/var-{n}", "w", encoding="utf-8").write(f"http://{a}127.0.0.1:3129")
    sys.exit()
F = {"plain": [W, W + "x"], "percent": [urllib.parse.quote(W, safe=s) for s in ("", "/", "#?/@ %")], "base64": [base64.b64encode(x.encode(e)).decode().rstrip("=")[:-1] for e in ("utf-8", "latin-1") for x in (W, f"{U}:{W}", W + "x", f"{U}:{W}x")], "piece": ["Qz7#", "Qz7%23", "kV?n", "kV%3F", "nB/wT", "B%2FwT", "T@hJ", "T%40h", "gL mX", "gL%20mX", "rD'sF"]}
P = [(n, x.encode(e)) for n, l in F.items() for x in l for e in ("utf-8", "latin-1", "utf-16-le")]; files = looked = 0
SINCE = float(os.environ.get("SINCE", 0))
for top in sys.argv[3:]:
    for r, _, fs in ([(os.path.dirname(top), [], [os.path.basename(top)])] if os.path.isfile(top) else os.walk(top)):
        for f in fs:
            p = os.path.join(r, f)
            try:
                i = os.stat(p)
                if max(i.st_mtime, i.st_ctime) < SINCE: continue
                b = open(p, "rb").read()
            except OSError: continue
            looked += 1; hit = sorted({n for n, x in P if x in b})
            if hit: files += 1; print("  FOUND", hit, p)
print(f"  {looked} files read, {files} with the password")
