# SPDX-License-Identifier: AGPL-3.0-or-later
"""The names a chat template looks up (model_manager.template_names) and what a scan says of them."""
from __future__ import annotations

import contextlib
import re
import sys
import time
from pathlib import Path

import jinja2
import pytest

from localm.model_manager import model_scan, template_lint, template_names
from localm.model_manager.template_lint import Finding, ScanReport, lint_all_into

STEPS = template_lint.LINT_TOTAL_STEPS
NAME = "('__cla'~'ss__')"


def _line(source: str):
    return template_names.internal_lookup(source.replace("NAME", NAME), template_names.Budget(STEPS))


def _scan(*sources: str) -> ScanReport:
    report = ScanReport(path="m")
    lint_all_into(report, [(f"t{i}", s) for i, s in enumerate(sources)])
    return report


def _codes(report: ScanReport) -> list:
    return [f.code for f in report.findings]


@pytest.mark.parametrize("source", [
    "{{ ''['__cla' ~ 'ss__'] }}",
    r"{{ ''['\x5f\x5fclass\x5f\x5f'] }}",
    "{{ (''|map('string')).gi_frame.f_builtins }}",
    "{% set s = self %}{{ s._TemplateReference__context }}",
])
def test_the_ways_of_writing_a_name_are_reported_by_a_scan(tmp_path, source):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text(f"Hello\n{source}\n", encoding="utf-8")
    report = model_scan.scan_model_path(tmp_path)
    (found,) = [f for f in report.findings if f.code == "template-python-gadget"]
    assert found.severity == "high" and found.message.startswith("chat_template.jinja: the chat template reaches into")
    assert "Hello" not in found.evidence and found.evidence


@pytest.mark.parametrize("source", [
    # operators, slices and formats
    "{{ x['__' + 'class' + '__'] }}", "{{ x['_'*2 ~ 'class' ~ '_'*2] }}", "{{ x['__ssalc__'[::-1]] }}", "{{ x[('a'~NAME)[1:]] }}",
    "{{ x['%s%s' % ('__cla', 'ss__')] }}", "{{ x['__%s__'|format('class')] }}", "{{ x['{}{}'.format('__cla', 'ss__')] }}",
    "{% set u='{0:{1}}'.format(95,'c') %}{{ x[u*2 ~ 'class' ~ u*2] }}", "{{ ('{0.__cla'~'ss__}').format(x) }}",
    # filters and methods
    "{{ x|attr(NAME) }}", "{{ x[('__CLA' ~ 'SS__')|lower] }}", "{{ x['__clazz__'|replace('zz','ss')] }}", "{{ x[['__cla','ss__']|join] }}",
    "{{ x[['gi','_','fr','ame']|join] }}", "{{ x['_'.join(['','','class','',''])] }}", "{{ x['class'.center(9,'_')] }}",
    r"{{ x['\\137\\137class\\137\\137'.encode().decode('unicode_escape')] }}", "{{ x|map(attribute=NAME)|list }}", "{{ x|groupby(NAME) }}",
    "{% filter attr(NAME)|string|upper %}x{% endfilter %}",
    # variables, loops and what a loop prints
    "{% set k=NAME %}{{ x[k] }}", "{% set k %}__cla{{ 'ss__' }}{% endset %}{{ x[k] }}", "{% with k=NAME %}{{ x[k] }}{% endwith %}",
    "{% for k in ['a', NAME] %}{{ x[k] }}{% endfor %}", "{% for k in [NAME, 'a'] %}{{ x[loop.previtem] }}{% endfor %}",
    "{% set k %}{% for c in ['__','class','__'] -%}{{ c }}{%- endfor %}{% endset %}{{ x[k] }}",
    "{% set ns=namespace(k='') %}{% for c in ['__','cla','ss__'] %}{% set ns.k = ns.k~c %}{% endfor %}{{ x[ns.k] }}",
    "{% set d={'k': NAME} %}{{ x[d.k] }}", "{% set l=[] %}{% set _=l.append(NAME) %}{{ x[l[0]] }}",
    # macros, call blocks and blocks
    "{% macro m(k) %}{{ x[k] }}{% endmacro %}{{ m(NAME) }}", "{% macro m() %}{{ NAME }}{% endmacro %}{{ x[m()] }}",
    "{% macro m() %}{{ x[varargs[0]] }}{% endmacro %}{{ m(NAME) }}", "{% macro m(k) %}{{ x[k] }}{% endmacro %}{% set f=m %}{{ f(NAME) }}",
    "{% macro m() %}{{ caller(NAME) }}{% endmacro %}{% call(k) m() %}{{ x[k] }}{% endcall %}", "{% block b %}{{ NAME }}{% endblock %}{{ x[self.b()] }}",
    # names of frames and of Jinja
    "{{ x.tb_frame.f_back.f_globals }}", "{% block b %}{% endblock %}{{ self.b._context.environment }}", "{{ ns._Namespace__attrs }}",
])
def test_a_name_is_followed_through_the_template(source):
    assert _line(source) == 1


@pytest.mark.parametrize("source", [
    "{{ m['tool_func'] }}{{ m['pdf_code'] }}{{ m['test_environment'] }}{{ m['tool_context'] }}",
    "{{ t|map(attribute='tool_func')|list }}", "{{ message['_vendor__id'] }}{{ message._server__tool }}",
    "{% for c in ['en','lt','ne','or'] %}{{ ids['__'~c~'__'] }}{% endfor %}", "{{ ids['__' ~ source_lang ~ '__'] }}",
    "{{ m[['init','x']|join('__')] }}", "{{ 'read f_code: {} and .f_code'.format(c) }}", "{{ tool|attr(key) }}",
    "{% set name = message.name|default('tool')|replace('-','_') %}{{ tools_by_name[name] }}",
    "{% set ns=namespace(key='') %}{% for p in ['name','init','class'] %}{% set ns.key = ns.key ~ '_' ~ p %}{% endfor %}{{ schema[ns.key] }}",
    "{{ message['_context'] }}{% for s in ['tools','context','environment'] %}{{ message['_' ~ s] }}{% endfor %}",
    "{{ tools|selectattr('name','equalto','_context')|list }}",
    "{% set messages = [{'role': 'system', 'content': 'Read f_code and tb_next of a frame.'}] + messages %}{% for m in messages %}{{ bos[m['role']] }}{% endfor %}",
    "{% set k %}{% for c in ['a','_','b'] %}{{ c }}{% endfor %}{% endset %}{{ m[k] }}",
    "{% for m in messages %}{% if m.role == 'system' %}{% continue %}{% endif %}{% generation %}{{ m.content }}{% endgeneration %}{% break %}{% endfor %}",
])
def test_ordinary_lines_are_not_reported(source):
    assert _line(source) is None
    report = _scan(source)
    assert "template-python-gadget" not in _codes(report) and report.incomplete == [] and report.linted == {"t0"}


def test_the_counters_of_a_loop_are_not_the_texts_it_goes_over():
    assert _line("{% for w in ['__init__', 'a'] %}{{ kinds[loop.index0] }}{% if loop.first %}{% endif %}{% endfor %}") is None
    assert _line("{% for w in ['__init__', 'a'] %}{{ kinds[loop.nextitem] }}{% endfor %}") == 1


def test_a_missing_package_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "jinja2", None)
    report = _scan("{{ x['__cla' ~ 'ss__'] }}")
    assert report.incomplete == ["t0 could not be checked (jinja2)"] and report.linted == set()


def test_the_line_of_the_lookup_is_shown_and_said_once():
    report = _scan("one\r\ntwo\n{{ x['__cla' ~ 'ss__'] }}\n{{ x.__class__ }}")
    assert _codes(report) == ["template-python-gadget"]
    report = _scan("one\r\ntwo\n{{ x['__cla' ~ 'ss__'] }}")
    assert report.findings[0].evidence == "{{ x['__cla' ~ 'ss__'] }}"


@pytest.mark.parametrize("source,why", [
    ("{% if x %}", "TemplateSyntaxError"), ("{{ x" + "|replace('a','b')" * 6000 + " }}", "RecursionError"),
    ("{{ 1" + "0" * 5000 + " }}", "ValueError"),
])
def test_a_template_that_cannot_be_read_is_an_open_check(source, why):
    report = _scan(source)
    assert report.incomplete == [f"t0 could not be checked ({why})"]
    assert report.linted == set() and "template-python-gadget" not in _codes(report)


def test_the_templates_of_a_model_share_one_budget(monkeypatch):
    given: list = []

    def lookup(source, budget):
        given.append(budget.left)
        budget.take(40)

    monkeypatch.setattr(template_lint, "LINT_TOTAL_STEPS", 100)
    monkeypatch.setattr(template_names, "internal_lookup", lookup)
    report = _scan("a", "b", "c", "d")
    assert given == [100, 60, 20, -1]
    partly = "was only partly checked: the chat templates of this model are larger than the lint reads per model"
    assert report.incomplete == [f"t2 {partly}", f"t3 {partly}"] and report.linted == {"t0", "t1"}


def test_a_template_that_cannot_be_read_uses_the_budget_too():
    budget = template_names.Budget(STEPS)
    with pytest.raises(RecursionError):
        template_names.internal_lookup("{% set a='_' %}" + "{{ a~a }}" * 1000 + "{{ x" + "|trim" * 1500 + " }}", budget)
    assert STEPS - budget.left > 1000


def test_a_call_costs_steps_for_every_macro_it_can_mean():
    budget = template_names.Budget(STEPS)
    template_names.internal_lookup("{% macro m() %}{% endmacro %}" * 200 + "{{ m() }}" * 100, budget)
    assert STEPS - budget.left > 200 * 100 * 20


def test_the_reading_stops_at_its_steps():
    source = "{% macro a(x) %}" + "{{ a(x~'_') }}" * 3000 + "{% endmacro %}{{ a('') }}"
    with pytest.raises(template_names.TooMuch):
        template_names.internal_lookup(source, template_names.Budget(1000))


@pytest.mark.parametrize("source", [
    "{% if a %}" * 60 + "".join(f"{{% set a{i}=a{i + 1} %}}" for i in range(300)) + "{% endif %}" * 60,
    "{% set a='_' %}" + "{% set a=a~a %}" * 5000,
    "{% set k %}" + "{% for a in ['_','__','x'] %}" * 12 + "{{ a }}" + "{% endfor %}" * 12 + "{% endset %}",
    "{% for i in range(500) %}" * 6 + "{{ i }}" + "{% endfor %}" * 6,
    "{{ '{:.99{99}99f} {:.99{99}99f}'.format(1.5, 1.5) }}", "{{ '{:9999999999}'.format('a') }}", "{{ '%*d'|format(999999999, 1) }}",
    "{{ 'a'.ljust(10**9) }}{{ x['a' * 10**9] }}",
    "{% macro m() %}{% endmacro %}" * 4000 + "{{m()}}" * 20000, "{% macro m() %}{% endmacro %}" * 5000 + "{{[" + "m," * 58000 + "1]}}",
])
def test_a_template_made_to_cost_time_ends_soon(source):
    start = time.perf_counter()
    with contextlib.suppress(template_names.TooMuch):
        template_names.internal_lookup(source, template_names.Budget(STEPS))
    assert time.perf_counter() - start < 20


def test_nothing_of_a_template_is_compiled_or_rendered(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the template was compiled")

    for name in ("compile", "from_string", "get_template", "_compile", "_generate"):
        monkeypatch.setattr(jinja2.Environment, name, refuse)
    monkeypatch.setattr(jinja2.Template, "render", refuse)
    assert _codes(_scan("{{ cycler(1).next() }}{{ x['__cla' ~ 'ss__'] }}")) == ["template-python-gadget"]
    report = _scan("{{ 'a'|upper }}")
    assert report.incomplete == [] and report.linted == {"t0"}
    text = Path(template_names.__file__).read_text(encoding="utf-8")
    assert not re.search(r"(?<![\w.])(?:eval|exec|compile)\(|\.(?:render|from_string|generate)\(", text)


@pytest.mark.parametrize("found,state", [([], "stale"), ([Finding("trailing-data", "high", "data follow")], "fresh")])
def test_a_result_of_the_scanner_before_holds_only_with_a_finding(tmp_path, found, state):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    report = ScanReport(path=str(folder), findings=found, checked=["file layout"])
    record = {**model_scan.result_record(report, model_scan.file_stamp(folder)), "scanner": template_lint.SCANNER_VERSION - 1}
    assert model_scan.integrity_state({model_scan.INTEGRITY_KEY: record}, folder)[0] == state
