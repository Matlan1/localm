"""A report is sections under fixed headings: composed into one file, split again for sending."""

import pytest

from localm.bugreport import layout
from localm.bugreport.layout import FREEZE, LOG, REMOVED_BY_REPORTER, Section


def _sections(log="12:00 INFO started\n12:01 ERROR boom", freeze="stall 1\n  File \"a.py\", line 3",
              doing="I loaded a model"):
    return [
        Section("# localm bug report: it broke", ""),
        Section("## What I was doing", doing),
        Section("## What happened", "it broke"),
        Section("## App state", "- Model: tiny (loaded)"),
        Section("## Environment", "- localm: 0.3.6\n- OS: Windows"),
        Section("## Recent log (tail)", log, LOG, fenced=True),
        Section("## Server stall (the server stopped answering)", freeze, FREEZE, fenced=True),
    ]


def test_composing_and_splitting_gives_every_section_back():
    sections = _sections()
    text = layout.compose(sections)
    assert layout.split(text, layout.record(sections, text)) == sections


@pytest.mark.parametrize("pasted", ["## Environment", "  ## What happened  ",
                                    "# localm bug report: it broke"])
def test_a_heading_line_typed_or_logged_stays_text(pasted):
    sections = _sections(doing=f"before\n{pasted}\nafter", log=f"x\n{pasted}\ny")
    text = layout.compose(sections)
    back = layout.split(text, layout.record(sections, text))
    assert [s.heading for s in back] == [s.heading for s in sections]
    assert back[1].text == f"before\n> {pasted.strip()}\nafter"
    assert back[5].text == f"x\n> {pasted.strip()}\ny"


@pytest.mark.parametrize("heading, first", [
    ("## App state", "- Model: " + REMOVED_BY_REPORTER),
    ("## Environment", "- localm: " + REMOVED_BY_REPORTER),
])
def test_an_emptied_section_says_so_and_keeps_the_line_the_server_looks_for(heading, first):
    sections = [s if s.heading != heading else Section(s.heading, "  \n") for s in _sections()]
    text = layout.compose(sections)
    assert f"{heading}\n{first}" in text


def test_an_emptied_log_says_so_and_nothing_returns():
    sections = _sections(log="", freeze="")
    text = layout.compose(sections)
    back = layout.split(text, layout.record(sections, text))
    assert back[5].text == back[6].text == REMOVED_BY_REPORTER
    assert "boom" not in text


@pytest.mark.parametrize("slip", ["##What happened", "## what hapened", "What happened",
                                  "## Enviroment", "## App stat"])
def test_a_damaged_heading_in_an_edited_file_is_repaired_and_not_doubled(slip):
    sections = _sections()
    text = layout.compose(sections)
    record = layout.record(sections, text)
    good = next(s.heading for s in sections
                if layout.letters(s.heading)[:5] == layout.letters(slip)[:5])
    edited = text.replace(good + "\n", slip + "\n")
    back = layout.split(layout.repair(edited, record), record)
    assert [s.heading for s in back] == [s.heading for s in sections]
    assert back == sections


@pytest.mark.parametrize("sentence", ["What happened then was that the model stopped",
                                      "Server stalled twice today"])
def test_an_ordinary_sentence_is_not_taken_for_a_heading(sentence):
    sections = _sections(doing=sentence)
    text = layout.compose(sections)
    record = layout.record(sections, text)
    edited = text.replace("## What happened\n", "")
    back = layout.split(layout.repair(edited, record), record)
    assert sentence in back[1].text
    assert back[2].text.startswith(REMOVED_BY_REPORTER)


def test_text_typed_into_a_heading_line_repairs_it_and_stays():
    sections = _sections()
    text = layout.compose(sections)
    record = layout.record(sections, text)
    edited = text.replace("## What happened\n", "## What happenedd it crashed\n")
    back = layout.split(layout.repair(edited, record), record)
    assert back[2].text == "## What happenedd it crashed\nit broke"


def test_every_heading_deleted_is_added_again_in_order_and_no_line_is_lost():
    sections = _sections()
    text = layout.compose(sections)
    record = layout.record(sections, text)
    edited = "\n".join(ln for ln in text.split("\n") if not ln.startswith("#"))
    repaired = layout.repair(edited, record)
    title = "# localm bug report: " + REMOVED_BY_REPORTER
    assert [ln for ln in repaired.split("\n") if ln.startswith("#")] == [
        title, *(s.heading for s in sections[1:])]
    for line in ("I loaded a model", "- OS: Windows", "12:01 ERROR boom"):
        assert line in repaired


def test_a_text_localm_did_not_build_gets_no_headings():
    sections = _sections()
    record = layout.record(sections, layout.compose(sections))
    assert layout.repair("buy cheap pills\n", record) == "buy cheap pills\n"


def test_the_issue_holds_the_issue_sections_and_the_files_the_rest():
    body, files = layout.upload_parts(_sections())
    assert "## What happened\nit broke" in body and "boom" not in body and "stall 1" not in body
    assert dict(files) == {
        "freeze-lists.txt": b'stall 1\n  File "a.py", line 3',
        "log.txt": b"12:00 INFO started\n12:01 ERROR boom",
    }


@pytest.mark.parametrize("extra", [-1, 0, 1, 70_000])
def test_a_long_issue_continues_in_a_file_and_no_character_is_lost(extra):
    base = _sections(log="", freeze="")[:5]
    empty = len(layout.upload_parts(base)[0])
    doing = "x" * (layout.ISSUE_CHARS - empty + len("I loaded a model") + extra - 2) + "\U0001F600"
    body, files = layout.upload_parts(_sections(doing=doing, log="", freeze="")[:5])
    assert layout.utf16_len(body) <= layout.ISSUE_CHARS
    rest = dict(files).get("report-continued.txt", b"").decode("utf-8")
    assert bool(rest) is (extra > 0)
    head = body.split("## What I was doing\n")[1].split("\n\n## What happened")[0]
    tail = rest.split("## What I was doing\n")[1].rstrip("\n") if rest else ""
    assert "## What happened\nit broke" in body
    assert head.replace(layout.CONTINUED_NOTE.rstrip("\n"), "").rstrip("\n") + tail == doing
    for marker in ("## What I was doing", "## What happened", "## App state\n- Model: ",
                   "## Environment\n- localm: "):
        assert marker in body


def test_a_part_over_the_file_limit_is_numbered_files_cut_at_line_ends():
    line = "y" * 999
    log = "\n".join([line] * 9000)
    files = layout.upload_parts(_sections(log=log, freeze=""))[1]
    logs = [(name, data) for name, data in files if name.startswith("log")]
    assert [name for name, _ in logs] == ["log-1.txt", "log-2.txt", "log-3.txt"]
    assert all(len(data) <= layout.FILE_BYTES for _, data in logs)
    assert b"".join(data for _, data in logs).decode("utf-8") == log


def test_one_line_over_the_file_limit_is_cut_without_losing_a_character():
    log = "\u00e9" * (layout.FILE_BYTES + 10)
    files = layout.upload_parts(_sections(log=log, freeze=""))[1]
    assert all(len(data) <= layout.FILE_BYTES for _, data in files)
    assert b"".join(data for _, data in files).decode("utf-8") == log


@pytest.mark.parametrize("typed, title", [
    ("# localm bug report: something else", "something else"),
    ("# localm bug report: it", "it"),
    ("# my own title", "my own title"),
    ("localm bug report: no hash", "no hash"),
    ("", REMOVED_BY_REPORTER),
])
def test_an_edited_or_deleted_title_never_comes_back(typed, title):
    sections = _sections()
    text = layout.compose(sections)
    record = layout.record(sections, text)
    edited = text.replace("# localm bug report: it broke\n", typed + "\n" if typed else "")
    back = layout.split(layout.repair(edited, record), record)
    assert back[0].heading == "# localm bug report: " + title
    assert [s.heading for s in back[1:]] == [s.heading for s in sections[1:]]
    body, _files = layout.upload_parts(back)
    assert "report: it broke" not in body


def test_a_note_that_nothing_could_be_collected_is_not_called_removed():
    text = layout.compose([Section("## Environment", "(could not collect environment)")])
    assert text == "## Environment\n- localm: (could not collect environment)\n"


def test_a_cut_through_a_code_block_leaves_no_fence_open_in_the_issue():
    trace = "\n".join(f"  File \"a.py\", line {i} in load" for i in range(3000))
    sections = [Section("# localm bug report: it broke", ""),
                Section("## Native fault trace", f"```\n{trace}\n```\n(the run went on after this fault)"),
                Section("## Process exit", "- Exit code: 1")]
    body, files = layout.upload_parts(sections)
    assert body.split("\n").count("```") % 2 == 0
    assert dict(files)["report-continued.txt"].decode("utf-8").split("\n").count("```") % 2 == 0
    assert layout.utf16_len(body) <= layout.ISSUE_CHARS
