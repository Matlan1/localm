# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ruby."""

from .spec import IDENT, Language, left_out

# Files of Ruby that set something up, by their names.
_NAMES = ("Rakefile", "Gemfile", "Guardfile", "Capfile", "Vagrantfile", "Podfile", "Fastfile", "Brewfile", "Berksfile",
          "Thorfile", "Dangerfile", "Puppetfile")
RUBY = Language(
    name="ruby", tests_in="spec/ (*_spec.rb) or test/ (*_test.rb)", shown="Ruby", endings=(".rb", ".rake", ".gemspec"), aliases=("rb",),
    names=dict.fromkeys(_NAMES, ".rake"), started_by={"ruby": ".rb", "jruby": ".rb"},
    not_in=left_out((".rake", ".gemspec"), "text", "reminded", "counted", "covered") | left_out((".rb", ".rake", ".gemspec"), "cut_off"),
    grammar="ruby",
    project_files=("Gemfile", "gems.rb"), project_endings=(".gemspec",), helping_files=(".ruby-version", "Rakefile"),
    part_with=dict.fromkeys(("Gemfile", "gems.rb", ".gemspec", "Rakefile"), ("test", "spec")),
    version_program=(("-v",), r"^ruby (\d+\.\d+\.\d+)"), program_is="runtime",
    outline=(("class", rf"^(\s*)(?:class|module)\s+({IDENT}(?:::{IDENT})*)"),
             ("function", rf"^(\s*)def\s+(?:self\.)?({IDENT}[?!=]?)")),
    test_tools=("rspec", "minitest"),
    test_family="ruby", test_files=r"(?:_(?:spec|test)|(?:^|/)test_(?!helper\b)[^/]*)\.rb$",
    asserts=r"^\s*(?:assert|refute|flunk)(?:_\w+)?\b|\bexpect\s*[({]|\bis_expected\b|\.(?:should|must|wont)(?:_\w+)?\b",
    switches_off=r"^\s*(?:skip|pending|omit)\b|^\s*x(?:it|describe|context|specify|example)\b|\b(?:skip|pending):\s*(?!false|nil)|^=begin\b|^\s*if\s+false\b",
    without={"lexer": "not known yet"},
)

LANGUAGES = (RUBY,)
