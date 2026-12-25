# SPDX-License-Identifier: AGPL-3.0-or-later
"""An entry of static/app/remedies.js that stands for a whole sentence of the server covers that
sentence from its beginning to its end, as the server writes it with real values: names with blanks
and umlauts, several models in one bracket. Otherwise a piece of English or a command stays."""
import ast
from pathlib import Path

import pytest

from tests.test_server_texts_have_a_remedy import _COLOURS, REMEDIES, ROOT, pattern

#: What stands in the gap of a sentence, by the expression the server puts there.
VALUES = {
    "Path(path).name": "m-1.gguf", "escape(dest.name)": "mmproj-1.gguf", "model_name": "phi-3", "path.name": "bge.gguf",
    "len(still_gone)": "12", "' and '.join(('localm rm ' + escape(n) for n, _ in taken))": "localm rm my B\u00fccher and localm rm b",
    "removals": "localm rm my B\u00fccher and localm rm b", "repo_id": "owner/repo", "limit": "50", "len(recs)": "3", "tool": "edit_file",
    "parts[0]": "restored D:\\my b\u00fccher\\a.py (12 lines)", "len(parts)": "2", "len(group)": "3",
    "'; '.join(parts)": "restored a (1 lines); restored b (2 lines)", "'; '.join(failures)": "FAILED to restore c: locked",
    "int(elapsed)": "45", "mode": "ask", "size": "3.1", "size:.1f": "3.1", "built": " with bge", "speech": "x",
    "f' ({newly} flagged by this run)' if newly else ''": " (2 flagged by this run)", "job_id": "job_1", "p.spec": "owner/repo:a.gguf",
    "pulls": "localm pull a/b:c.gguf --type vae --sha256 " + "ab12" * 16 + "; localm pull d/e:f.gguf --type vae --sha256 " + "ab12" * 16,
    "why": "D:\\my b\u00fccher: the indexed folder is not available (deleted, unmounted, or unreadable)", "mark": "it",
    "use": "'localm speak'", "them": "them", "where": "`localm install-packages phi-3`, or with Install packages on the Models page.",
}
OTHER = "my B\u00fccher 1.0"
#: Entries that end a sentence of the server, or are a command another text puts in.
ENDS = {"remedy.removeOther", "remedy.serverStopped", "remedy.stopJob", "remedy.ownBuild", "remedy.sendReport",
        "remedy.projectorOfOther", "remedy.downloadBrowser"}
#: The entries that stand for a whole sentence.
WHOLE = {f"remedy.{name}" for name in (
    "keyLetters emptyKeyFile downloadBrowser noReportSaved sendReport interruptedList manageHere noGrammar grammarOff isReranker "
    "keylessNetwork musicModels musicVariant otherEngine speechModel convertFirst addPackages projectorKept projectorOfOther "
    "projectorWhich removeOther noProjector nothingToSync goneDocs searchAnew nothingAdded coderNoServer videoModel serverKey "
    "serverStopped stopJob trustProject noCollections turnsUsed packagesHere ownBuild nothingSynced comfyNoVersion").split()}
WHOLE |= {f"said.{name}" for name in (
    "undone undoneFiles undoneNot resumed comfyWaits comfyLaunch comfyFolder whisperMissing lessonsKept").split()}


def written(node):
    """The text of *node* with the values above in its gaps, None for what is no text."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else filled(part) for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        sides = [written(side) for side in (node.left, node.right)]
        if sides == [None, None]:
            return None
        return "".join(VALUES.get(ast.unparse(side), OTHER) if text is None else text
                       for text, side in zip(sides, (node.left, node.right), strict=True))
    return None


def filled(part):
    value = VALUES.get(ast.unparse(part.value), OTHER)
    return f"'{value}'" if part.conversion == ord("r") else value


@pytest.fixture(scope="module")
def sentences():
    """Every text of the server, one line each, without its colours."""
    found = set()
    for path in (ROOT / "localm").rglob("*.py"):
        for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
            text = written(node)
            if text and len(text) > 20:
                found.add(_COLOURS.sub("", text).strip())
    return found


@pytest.mark.parametrize("key", sorted(WHOLE))
def test_an_entry_covers_the_whole_sentence_of_the_server(sentences, key):
    entries = [e for e in REMEDIES["list"] + REMEDIES["starts"] if e["to"] == key]
    assert entries, "no such entry"
    for says in (says for entry in entries for says in entry["says"]):
        found = [m for m in map(pattern(says).search, sentences) if m]
        assert found, f"the server writes nothing like this: {says}"
        assert any(m.end() == len(m.string) and (m.start() == 0 or key in ENDS) for m in found), (
            f"a piece stays: {says}\n" + "\n".join(f"[{m.string[:m.start()]}]...[{m.string[m.end():]}]" for m in found[:3]))
