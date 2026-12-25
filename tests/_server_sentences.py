# SPDX-License-Identifier: AGPL-3.0-or-later
"""The sentences of the server as it writes them: every text in localm/*.py with real values in its
gaps. A gap that holds a variable set to a text in the same file gets that text, one version for each."""
import ast
import functools
import itertools
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: The colours of a line, which the page gets without them.
COLOURS = re.compile(r"\[/?(?:bold|dim|red|yellow|green|cyan)\b[^\]\n]*\]")
#: What stands in a gap without an entry below: a name with a blank and an umlaut.
OTHER = "my B\u00fccher 1.0"
_PULL = "localm pull a/b:c.gguf --type vae --sha256 " + "ab12" * 16
_MODELS = ("localm rm my B\u00fccher and localm rm b", "localm rm b")
#: What stands in a gap, by the expression the server puts there.
VALUES = {
    "Path(path).name": ("M\u00fcller 1.gguf",), "escape(dest.name)": ("mmproj M\u00fcller.gguf",), "model_name": ("phi-3",), "path.name": ("bge.gguf",),
    "len(still_gone)": ("12",), "limit": ("50",), "len(recs)": ("3",), "len(parts)": ("2",), "len(group)": ("3",), "int(elapsed)": ("45",),
    "' and '.join(('localm rm ' + escape(n) for n, _ in taken))": _MODELS, "removals": _MODELS, "repo_id": ("owner/repo",),
    "tool": ("edit_file",), "parts[0]": ("restored D:\\my b\u00fccher\\a.py (12 lines)", "deleted D:\\my b\u00fccher\\a.py (file was new)"),
    "'; '.join(parts)": ("restored a (1 lines); restored b (2 lines)",), "'; '.join(failures)": ("FAILED to restore c: locked",),
    "mode": ("ask", "off"), "size": ("3.1",), "job.id": ("job_1",), "kept_stop_hint(job.id)": ("{kept_stop_hint}",), "command": ("localm bug-report",),
    "pulls": (_PULL, f"{_PULL}; {_PULL}", f"{_PULL}; {_PULL}; {_PULL}"),
    "escape(want[:16])": ("be531024be531024",), "escape(expected[:16])": ("0123456789abcdef",), "escape(actual[:16])": ("0123456789abcdef",),
    "escape(resolved.sha256[:16])": ("0123456789abcdef",), "escape(on_disk[:16])": ("0123456789abcdef",), "escape(why)": ("",),
    "escape(expected)": ("be531024" * 8, "--sha256 (be531024be531024\u2026)"), "tool.version": ("3.12.4",), "VERSION_TIMEOUT": ("30",),
    "len(raw)": ("41000",), "len(kept)": ("32000",), "omitted": ("9000",), "step": ("Pull again with --redownload to replace it.",),
    "_gap_sentence(plat, backend)": (" stable-diffusion.cpp publishes no SYCL (Intel) build; the Vulkan build (--backend vulkan) runs on that GPU.",),
    "problem": (OTHER, "memory_file in the project config is not used: the project is not trusted (/hooks to review and trust it)"),
    "why": ("D:\\my b\u00fccher: the indexed folder is not available (deleted, unmounted, or unreadable)",),
}
_AT_MOST = 12


def _versions(node, names, depth):
    """The texts *node* can be, None when it is no text."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else None
    if isinstance(node, ast.IfExp):
        sides = [_versions(side, names, depth) for side in (node.body, node.orelse)]
        return None if None in sides else sides[0] + sides[1]
    if isinstance(node, ast.JoinedStr):
        return _joined([[part.value] if isinstance(part, ast.Constant) else _gap(part.value, names, depth, part.conversion)
                        for part in node.values])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        sides = [_versions(side, names, depth) for side in (node.left, node.right)]
        if sides == [None, None]:
            return None
        return _joined([_gap(side, names, depth) if texts is None else texts
                        for texts, side in zip(sides, (node.left, node.right), strict=True)])
    return None


def _joined(pieces):
    return ["".join(choice) for choice in itertools.islice(itertools.product(*pieces), _AT_MOST)]


def _gap(node, names, depth, conversion=-1):
    found = VALUES.get(ast.unparse(node))
    if found is None and depth < 3:
        if isinstance(node, ast.Name):
            found = [text for value in names.get(node.id, ()) for text in _versions(value, names, depth + 1) or ()][:_AT_MOST]
        else:
            found = _versions(node, names, depth + 1)
    return [f"'{text}'" if conversion == ord("r") else text for text in found or [OTHER]]


@functools.cache
def server_sentences():
    """Every text of the server without its colours."""
    from localm.config import net_off_lead
    from localm.plugins.coder.tools.shell import kept_stop_hint
    said = set()
    for path in sorted((ROOT / "localm").rglob("*.py")):
        tree, names = ast.parse(path.read_text(encoding="utf-8")), {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.setdefault(target.id, []).append(node.value)
        for node in ast.walk(tree):
            said.update(text for text in _versions(node, names, 0) or () if len(text) > 20)
    said = {COLOURS.sub("", text).replace("{kept_stop_hint}", kept_stop_hint("job_1")).strip() for text in said}
    # Two leads that stand before a reason of another module.
    said.add(f"the download was refused: {net_off_lead()}")
    return frozenset(said | {f"Native music generation is not available: {text}" for text in said if text.startswith("the default ACE-Step")})
