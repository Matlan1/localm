# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two processes that learn margins into the same data folder at once keep
every entry: vram_margins.remember reads, compares and writes under a
cross-process lock on the file."""

import json
import subprocess
import sys
import time
from pathlib import Path

PER_PROCESS = 15

_CHILD = r"""
import sys, time
from pathlib import Path
from unittest.mock import patch
home, tag, start = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
from localm.inference import vram_margins
models = []
for i in range(int(sys.argv[4])):
    p = home / f"{tag}-{i}.gguf"
    p.write_bytes(b"x")
    models.append(str(p))
while time.time() < start:
    time.sleep(0.001)
with patch.object(vram_margins, "margins_path", lambda: home / vram_margins.FILE_NAME):
    for m in models:
        assert vram_margins.remember(m, "GPU", 1024 ** 2)
"""


def test_two_processes_learning_at_once_keep_every_entry(tmp_path):
    start = time.time() + 3.0
    procs = [subprocess.Popen([sys.executable, "-c", _CHILD, str(tmp_path), tag, str(start),
                               str(PER_PROCESS)])
             for tag in ("a", "b")]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    data = json.loads((Path(tmp_path) / "vram_margins.json").read_text(encoding="utf-8"))
    assert len(data) == 2 * PER_PROCESS
