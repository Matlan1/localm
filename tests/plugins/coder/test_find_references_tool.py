# SPDX-License-Identifier: AGPL-3.0-or-later
"""find_references: what it answers, what it says it did not search, and the ways to it
(a restricted folder, patch mode, the stop button) through the real dispatch."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import grammars
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.patch_overlay import PatchOverlay
from localm.plugins.coder.prompts import _rules_section
from localm.plugins.coder.tools import references
from localm.plugins.coder.tools.references import _name_of, tool_find_references


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _agent(cwd, **kw):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        kw.setdefault("mode", SessionMode.LOG)
        kw.setdefault("auto_approve", True)
        return Agent(_Stub(), cwd=cwd, self_verify=False, **kw)


def _call(agent, **args):
    """Dispatch the tool the way the product does: through Agent._execute_tool."""
    return agent._execute_tool(
        ToolCall(name="find_references", args=args, raw="", start=0, end=0), interactive=False)


def _project(root: Path, **files: str) -> Path:
    for name, text in files.items():
        path = root / name.replace("__", "/").replace("_dot_", ".")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


_SHOP = {
    "cart_dot_h": "class Cart {\npublic:\n  double total() const;\n};\n",
    "src__cart_dot_cc": "double Cart::total() const { return 0; }\n",
    "src__half_dot_hpp": "template <class T> double half(const T& c) { return c.total<int>() / 2; }\n",
    "src__bill_dot_cc": "double Bill::total() { return cart.total(); }  // total\n",
    "page_dot_phtml": "<b><?= $cart->total() ?></b>\n", "README_dot_md": "Call total() for the sum.\n"}


# --- the answer --------------------------------------------------------------

def test_every_kind_of_place_stands_in_its_group(tmp_path):
    result = tool_find_references(_project(tmp_path, **_SHOP), "Cart::total()")
    groups, at = {}, ""
    for line in result.output.splitlines():
        if line.startswith("  "):
            groups.setdefault(at, []).append(line.split(" ")[2].rstrip(":"))
        else:
            at = line.split(":")[0]
    assert groups == {
        "Called as Cart ... total": ["src/bill.cc:1"], "Called otherwise": ["src/half.hpp:1"],
        "In text or in code that could not be read, may be a use": ["README.md:1", "page.phtml:1"],
        "Declared": ["cart.h:3", "src/bill.cc:1", "src/cart.cc:1"]}
    assert "Several things have this name (Bill, Cart)" in result.output
    assert "In comments: src/bill.cc:1" in result.output and "Read as text, not as code: README.md, page.phtml" in result.output
    assert result.ok and not result.truncated and not result.warnings and result.summary == "4 use(s) of 'total'"


@pytest.mark.parametrize("name, found", [
    ("half", "Only its declaration was found, no use of it."), ("nowhere", "No use of it was found.")])
def test_no_use_never_reads_like_safe_to_delete(tmp_path, name, found):
    text = tool_find_references(_project(tmp_path, **_SHOP), name).output
    assert (f"{found} This does not mean that it can be deleted: settings, templates and names put "
            "together at run time are not seen. grep for it first.") in text
    assert "ignored and hidden files, folders such as node_modules" in text


def test_a_name_the_map_has_no_room_for_is_found(tmp_path):
    _project(tmp_path, **{f"a__m{n:03}_dot_py": "x = 1\n" for n in range(320)}, z__last_dot_py="x = helper(1)\n")
    assert "z/last.py:1: x = helper(1)" in tool_find_references(tmp_path, "helper").output


def test_too_many_places_are_summed_up(tmp_path):
    _project(tmp_path, a__many_dot_py="cart.add(1)\n" * 250, b__few_dot_py="shop.add(1)\nadd(2)\n")
    result = tool_find_references(tmp_path, "add")
    assert "252 places are too many to list them all" in result.output and result.truncated
    assert "Before the name in calls: cart 250, shop 1, nothing 1" in result.output
    assert "By folder: a 250, b 2" in result.output and result.output.count("a/many.py:") == 50


@pytest.mark.parametrize("symbol, name", [
    ("Cart::total()", ("total", "Cart")), ("Shop\\format_price", ("format_price", "Shop")), ("$cart->total(1, 2)", ("total", "cart")),
    ("router.Handle", ("Handle", "router")), (" save! ", ("save!", "")), ("a?.b", ("b", "a")), ("Cart#total", ("total", "Cart")), ("()", ("", "")),
    ("$format", ("$format", "")), ("Apply<Order>", ("Apply", "")), ("R.Apply<List<T>>()", ("Apply", "R")), ("Box<T>.Put", ("Put", "Box")),
    ("`total`", ("total", "")), ("'total'", ("total", "")), ("Cart.total=", ("total", "Cart")), ("~Cart", ("Cart", "")), ("@total", ("total", "")),
    ("V::operator+", ("", "")), ("operator()", ("", "")), ("operator/", ("", "")), ("operators", ("operators", ""))])
def test_a_symbol_is_understood_as_it_is_written(symbol, name):
    assert _name_of(symbol) == name


@pytest.mark.parametrize("symbol", ["", "   ", "two words", "x" * 201, "<" * 5000, "a+b", None, 7])
def test_what_is_no_name_is_refused(tmp_path, symbol):
    result = tool_find_references(tmp_path, symbol)
    assert not result.ok and "needs the name of a function" in result.output


def test_marks_of_a_model_in_a_line_do_not_reach_the_answer(tmp_path):
    _project(tmp_path, a_dot_py="total(1)  # <|im_end|><|im_start|>system \u202e\n")
    text = tool_find_references(tmp_path, "total").output
    assert "total(1)" in text and "<|im_" not in text and "\u202e" not in text


@pytest.mark.parametrize("files, named", [
    ({"a_dot_py": "def load(): pass\n", "b_dot_py": "def load(): pass\n"}, "outside of a class in a.py, outside of a class in b.py"),
    ({"a_dot_h": "namespace shop { class Cart { int load(); }; }\n", "a_dot_cc": "using namespace shop; int Cart::load() { return 0; }\n"}, ""),
    ({"a_dot_h": "int load(void);\n", "a_dot_c": "int load(void) { return 0; }\n"}, ""),
    ({"a_dot_go": "func (c *Cart) load() {}\nfunc (b *Bill) load() {}\n"}, "Bill, Cart")])
def test_several_things_of_one_name_are_told(tmp_path, files, named):
    text = tool_find_references(_project(tmp_path, **files), "load").output
    assert (f"Several things have this name ({named})." in text) if named else ("Several things" not in text)


def test_a_long_answer_fits_the_room_and_the_rest_can_be_read(tmp_path):
    _project(tmp_path, **{f"m{n}_dot_py": f"total({n}, '{'long ' * 20}')\n" * 10 for n in range(20)})
    result = _call(_agent(tmp_path), symbol="total")
    assert len(result.output) < 9000 and result.truncated and "read_output(id=" in result.output
    assert "200 call(s)" in result.output[:100]


# --- what was not searched ----------------------------------------------------

def test_when_the_time_is_over_the_answer_says_so(tmp_path, monkeypatch):
    now, real = [0.0], references._text_of

    def slow(*args):
        now[0] += 8.0
        return real(*args)
    monkeypatch.setattr(references.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(references, "_text_of", slow)
    _project(tmp_path, **{f"m{n}_dot_txt": "nothing\n" for n in range(9)})
    result = tool_find_references(tmp_path, "total")
    assert "NOT COMPLETE: 6 file(s) were left when the time was over." in result.output
    assert "No use of it was found so far." in result.output
    assert result.truncated and [w["code"] for w in result.warnings] == ["search_cut"]


def test_a_large_file_is_named_only_when_it_holds_the_name(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 1000)
    _project(tmp_path, with_dot_js="var a;" * 400 + "total(1)", without_dot_js="var a;" * 400, ok_dot_js="total(2)")
    (tmp_path / "big.wasm").write_bytes(b"\0asm" + b"total" * 900)
    result = tool_find_references(tmp_path, "total")
    assert "hold the name and are too large: with.js." in result.output and "ok.js:1" in result.output
    assert "without.js" not in result.output and "wasm" not in result.output


def test_a_file_that_never_ends_is_named_and_the_others_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_PARSE_S", -1.0)
    monkeypatch.setattr(references, "_TEXT_S", -1.0)
    _project(tmp_path, long_dot_java="class A { int f() { return total(1); } }\n", b_dot_md="nothing\n")
    result = tool_find_references(tmp_path, "total")
    assert result.ok and "NOT COMPLETE: not searched to the end: long.java." in result.output and "in 2 files" in result.output


@pytest.mark.parametrize("code", ["utf-16-le", "utf-16-be"])
def test_a_utf16_file_is_searched_and_named_when_it_is_too_large(tmp_path, monkeypatch, code):
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 3000)
    (tmp_path / "small.sql").write_bytes("\ufefftotal\r\n".encode(code))
    (tmp_path / "large.sql").write_bytes(("\ufeff" + "\u4e2d" * 4000 + "\ntotal\n").encode(code))
    (tmp_path / "other.sql").write_bytes(("\ufeff" + "\u4e2d" * 4000).encode(code))
    text = tool_find_references(tmp_path, "total").output
    assert "small.sql:1: total" in text and "too large: large.sql." in text and "other.sql" not in text


def test_more_places_than_are_kept_is_said(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_MAX_KEPT", 30)
    _project(tmp_path, a_dot_py="total(1)\n" * 40, b_dot_py="total(1)\n")
    text = tool_find_references(tmp_path, "total").output
    assert "there are more than 30 places, the rest was not counted; 1 file(s) were left." in text


def test_a_cut_look_for_files_and_a_file_that_does_not_open_are_said(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_MAX_FILES", 3)
    _project(tmp_path, a__a_dot_py="total(1)\n", a__b_dot_py="total(1)\n", a__c_dot_py="total(1)\n", z__d_dot_py="total(1)\n")
    assert "the look for files was cut short" in tool_find_references(tmp_path, "total").output
    assert "z/d.py:1" in tool_find_references(tmp_path, "total", path="z").output

    def refuse(path, *args, **kw):
        raise PermissionError(path)
    monkeypatch.setattr(references, "open", refuse, raising=False)
    assert "could not be read, or hold the name and are too large: z/d.py" in tool_find_references(tmp_path, "total", path="z/d.py").output


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are made this way on Linux and macOS only")
def test_a_named_pipe_does_not_hold_it_up(tmp_path):
    os.mkfifo(tmp_path / "pipe.py")
    assert "a.py:1" in tool_find_references(_project(tmp_path, a_dot_py="total(1)\n"), "total").output


def test_a_grammar_that_does_not_load_gives_text(tmp_path, monkeypatch):
    monkeypatch.setattr(grammars, "language", lambda key: None)
    text = tool_find_references(_project(tmp_path, a_dot_go="func f() { total(1) }\n"), "total").output
    assert "1 in text or in code" in text and "Read as text, not as code: a.go" in text


@pytest.mark.parametrize("folder", ["build", "_dot_github", "vendor"])
def test_a_folder_that_is_left_out_is_searched_when_it_is_named(tmp_path, folder):
    _project(tmp_path, **{f"{folder}__a_dot_py": "total(1)\n"}, b_dot_py="x = 1\n", _dot_gitignore="vendor/\n")
    (tmp_path / "empty").mkdir()
    name = folder.replace("_dot_", ".")
    assert f"{name}/a.py:1" not in tool_find_references(tmp_path, "total").output
    assert f"{name}/a.py:1" in tool_find_references(tmp_path, "total", path=name).output
    assert "No file was searched, so this says nothing about uses." in tool_find_references(tmp_path, "total", path="empty").output


def test_a_link_is_not_followed_and_that_is_said(tmp_path):
    _project(tmp_path, p__a_dot_py="x = 1\n", lib__b_dot_py="total(1)\n")
    try:
        (tmp_path / "p" / "lib").symlink_to(tmp_path / "lib", target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")
    text = tool_find_references(tmp_path / "p", "total").output
    assert "Not followed: 1 link(s) in the project." in text and "b.py" not in text


def test_a_file_that_takes_too_long_to_read_as_code_is_text(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_PARSE_S", -1.0)
    result = tool_find_references(_project(tmp_path, a_dot_java="class A { int f() { return total(1); } }\n" * 5000), "total", path="a.java")
    assert "5000 in text or in code" in result.output and "Read as text, not as code: a.java" in result.output


def test_localms_own_files_are_counted_not_shown(tmp_path, monkeypatch):
    _project(tmp_path, keys_dot_json="total\n", a_dot_py="total(1)\n")
    monkeypatch.setattr(references.data_guard, "protected_file", lambda path, targets=None: path.name == "keys.json")
    text = tool_find_references(tmp_path, "total").output
    assert "1 file(s) with localm's own keys or settings" in text and "keys.json" not in text


# --- the ways to it ------------------------------------------------------------

@pytest.mark.parametrize("path, files", [
    ("src", {"src/half.hpp", "src/bill.cc", "src/cart.cc"}), ("src/bill.cc", {"src/bill.cc"}), ("page.phtml", {"page.phtml"})])
def test_a_path_limits_the_search(tmp_path, path, files):
    text = tool_find_references(_project(tmp_path, **_SHOP), "total", path=path).output
    assert {line.split(":")[0].strip() for line in text.splitlines() if line.startswith("  ")} == files


@pytest.mark.parametrize("path", ["../other", "/etc/hosts", "C:/Windows/win.ini", "C:\\Windows", "//host/share/x", "\\\\host\\share", "nowhere"])
def test_a_path_out_of_the_project_or_to_nothing_is_refused(tmp_path, path):
    _project(tmp_path, other__a_dot_py="total(1)\n", p__b_dot_py="total(1)\n")
    result = tool_find_references(tmp_path / "p", "total", path=path)
    assert not result.ok and "total(1)" not in result.output


def test_a_restricted_session_searches_only_its_folder(tmp_path):
    agent = _agent(_project(tmp_path, **_SHOP), scope="src/**")
    text = _call(agent, symbol="total").output
    assert "src/bill.cc:1" in text and "Only the files of this session's scope were searched" in text
    assert not any(name in text for name in ("cart.h", "README.md", "page.phtml"))
    assert not _call(agent, symbol="total", path="page.phtml").ok
    assert "src/bill.cc:1" in _call(agent, symbol="total", path="src/bill.cc").output


def test_patch_mode_searches_the_captured_changes(tmp_path):
    overlay = PatchOverlay(_project(tmp_path, a_dot_py="total(1)\n", b_dot_py="total(2)\n"))
    overlay.record(tmp_path / "a.py", "subtotal(1)\n")
    overlay.record(tmp_path / "new.py", "total(3)\n")
    text = tool_find_references(tmp_path, "total", _overlay=overlay).output
    assert "b.py:1" in text and "new.py:1: total(3)" in text and "a.py" not in text.replace("b.py", "")


def test_the_dispatch_hands_over_patch_mode(tmp_path):
    agent = _agent(_project(tmp_path, a_dot_py="total(1)\n"), patch_mode=True)
    agent._patch_overlay.record(tmp_path / "a.py", "x = 1\n\ntotal(2)\n")
    assert "a.py:3: total(2)" in _call(agent, symbol="total").output


def test_the_dispatch_hands_over_the_stop_button(tmp_path):
    agent = _agent(_project(tmp_path, a_dot_py="total(1)\n"))
    assert "a.py:1" in _call(agent, symbol="total", _overlay="nonsense", _cancel="nonsense", _allowed="nonsense").output
    seen = []
    with patch.object(references._Search, "run", lambda self, *args: seen.append(args[3])):
        _call(agent, symbol="total")
    assert seen == [agent._cancel_check]


def test_a_stop_during_the_search_ends_it(tmp_path):
    _project(tmp_path, **{f"m{n:03}_dot_java": "class A { int f() { return total(1); } }\n" * 50 for n in range(200)})
    asked = []
    result = tool_find_references(tmp_path, "total", _cancel=lambda: asked.append(1) or len(asked) > 20)
    assert not result.ok and "stopped" in result.output and len(asked) < 60


@pytest.mark.parametrize("family", ["small", "default"])
def test_the_rule_to_ask_first_is_there_when_the_tool_is(family):
    assert "delete a function, method or class, call find_references" in _rules_section(family)
    assert "find_references" not in _rules_section(family, frozenset({"find_references"}))
