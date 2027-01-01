"""starts.py FILE SECRET-REVERSED BASE64: of every recorded program start, how many hold the secret in their ARGUMENTS."""
import json, re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read().replace("\x00", ""); secret, b64 = sys.argv[2][::-1], sys.argv[3]
starts = []
for l in text.splitlines():
    if l.startswith("{"):
        try: starts.append(" ".join(json.loads(l)["event"]["exec"]["args"]))
        except Exception: pass
    elif "execve(" in l:
        m = re.search(r'execve\("[^"]*", (\[.*?\]), (?:\[|0x)', l); starts.append(m.group(1) if m else l)
    elif l.strip(): starts.append(l.strip())
hits = {}
for s in starts:
    if secret in s or b64 in s: k = s[:170].replace(secret, "<SECRET>").replace(b64, "<BASE64>"); hits[k] = hits.get(k, 0) + 1
names = {}
for s in starts:
    for n in ("curl", "uv", "powershell", "python", "git", "localm"):
        if re.search(rf"(^|[\\/\" \[]){n}(\.exe)?(\b|\")", s): names[n] = names.get(n, 0) + 1
print(f"{len(starts)} starts recorded, among them {names}"); [print(f"  {n} x {k}") for k, n in hits.items()] or print("  none")
if len(sys.argv) > 4: open(sys.argv[4], "w", encoding="utf-8", errors="replace").write("\n".join(starts))
