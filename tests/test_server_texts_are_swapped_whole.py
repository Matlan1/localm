# SPDX-License-Identifier: AGPL-3.0-or-later
"""An entry of static/app/remedies.js that stands for a whole sentence of the server covers that
sentence from its beginning to its end, as the server writes it with real values: names with blanks
and umlauts, several models in one bracket. Otherwise a piece of English or a command stays."""
import pytest

from tests._server_sentences import server_sentences
from tests.test_server_texts_have_a_remedy import REMEDIES, pattern

#: Entries that end a sentence of the server, or are a command another text puts in.
ENDS = {"remedy.removeOther", "remedy.serverStopped", "remedy.stopJob", "remedy.ownBuild", "remedy.sendReport",
        "remedy.projectorOfOther", "remedy.downloadBrowser", "said.orSha", "said.nameTaken",
        "said.comfyYourself"}
#: The entries that stand for a whole sentence.
WHOLE = {f"remedy.{name}" for name in (
    "keyLetters emptyKeyFile downloadBrowser noReportSaved sendReport interruptedList manageHere noGrammar grammarOff isReranker "
    "keylessNetwork musicModels musicVariant otherEngine speechModel convertFirst addPackages projectorKept projectorOfOther "
    "projectorWhich removeOther noProjector nothingToSync goneDocs searchAnew nothingAdded coderNoServer videoModel serverKey "
    "serverStopped stopJob trustProject noCollections turnsUsed packagesHere ownBuild nothingSynced comfyNoVersion").split()}
WHOLE |= {f"said.{name}" for name in (
    "undone undoneFiles undoneNot resumed comfyWaits comfyLaunch comfyFolder comfyYourself whisperMissing lessonsKept noInstaller "
    "needsFile musicSlow comfyDeps nameTaken orSha shaOther shaMany shaWrong alreadyThere starterChanged janInPlace builtInOnly "
    "notTrusted notTrustedTool projectProgram notesLink projectAsks projectWhole projectNumber projectNearest projectNoTool projectNoList "
    "projectUnreadable customLong gitPrograms languageUnknown versionOther noAddOn").split()}


@pytest.mark.parametrize("key", sorted(WHOLE))
def test_an_entry_covers_the_whole_sentence_of_the_server(key):
    entries = [e for e in REMEDIES["list"] + REMEDIES["starts"] if e["to"] == key]
    assert entries, "no such entry"
    for says in (says for entry in entries for says in entry["says"]):
        found = [m for m in map(pattern(says).search, server_sentences()) if m]
        assert found, f"the server writes nothing like this: {says}"
        assert any(m.string[m.end():] in ("", ":") and (m.start() == 0 or key in ENDS) for m in found), (
            f"a piece stays: {says}\n" + "\n".join(f"[{m.string[:m.start()]}]...[{m.string[m.end():]}]" for m in found[:3]))
