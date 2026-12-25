"""An old release updates itself to the published 0.3.6 from the real update server, then from there to
this build. For a machine that is thrown away: python scripts/trial_chain.py VERSION --work DIR"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_update as ru  # noqa: E402
import trial_update as tu  # noqa: E402

VIA = "0.3.6"
PUBLISHED = "https://github.com/Matlan1/localm/releases/download"


class Chain(tu.Trial):
    def release(self, version: str) -> Path:
        """The published zip of *version*, downloaded as anybody can."""
        if version not in self.releases:
            target = self.work / "releases" / f"localm-{version}.zip"
            ru.fetch(target.name, lambda: urllib.request.urlretrieve(f"{PUBLISHED}/v{version}/{target.name}", target))
            self.releases[version] = target
        return self.releases[version]

    def config(self, **keys) -> None:
        """Set *keys* in config.json; a key given as None is taken out, so the release's default applies."""
        path = self.install.home / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        for key, value in keys.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        path.write_text(json.dumps(config), encoding="utf-8")

    def verdict(self) -> None:
        if self.result.is_file():
            tu.tell(f"   the update says: {self.result.read_text(encoding='utf-8')[:3000]}")

    def now(self, version: str) -> None:
        if self.install.version != version:
            raise ru.Wrong(f"this is LocaLM {self.install.version}, not {version}")
        tu.tell(f"   LocaLM {version} is installed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    t, step = None, f"{args.start}: setup"
    try:
        t = Chain(args.work.resolve(), args.work.resolve() / "pictures", args.start)
        t.install.env.pop("LOCALM_API_KEY")
        t.install.answers(t.model)
        step = f"{args.start} to {VIA}"
        tu.tell(f"== {step}, from the real update server")
        t.config(update_url=None, bugreport_upload_url=None)
        t.result.unlink(missing_ok=True)
        tu.tell(t.install.run(t.install.localm, "update", "--yes", ok=False, limit=3600)[-5000:])
        tu.tell(f"   after the update command: {t.install.version}")
        tu.tell(f"== the first start of {VIA}, a model answers")
        t.install.answers(t.model)
        t.verdict()
        t.now(VIA)
        step = f"{VIA} (from {args.start}) to this build"
        tu.tell(f"== {step}")
        t.config(update_url=f"https://localhost:{ru.UPDATES}", bugreport_upload_url="")
        t.offer_new()
        t.install.update()
        t.verdict()
        t.now(tu.NEW)
        t.install.answers(t.model)
    except (ru.Wrong, subprocess.SubprocessError, OSError) as e:
        print(f"::error::{step}: {str(e).splitlines()[0][:300]}")
        tu.tell(f"NOT DONE: {step}\n{e}")
        if t:
            t.verdict()
            t.logs()
        return 1
    tu.tell(f"== done: {args.start} -> {VIA} -> {tu.NEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
