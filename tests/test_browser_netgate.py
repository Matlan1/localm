# SPDX-License-Identifier: AGPL-3.0-or-later
"""The automated browser's per-request network gate.

Every request the browser makes (the navigation AND every subresource the page
pulls on its own) is decided by ``localm.browser.netgate.decide``. netpolicy
makes the network decision; the gate adds scheme triage and an optional
browser-specific narrowing.

The load-bearing property, and most of this file: the browser-specific rules can
only ever REFUSE MORE. No combination of them reaches a destination the global
policy already denied.
"""

import socket
from pathlib import Path

import pytest

from localm.browser import netgate


@pytest.fixture
def cfg_home(tmp_path, monkeypatch):
    """A throwaway config the tests can write net_* keys into."""
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    _cfg.ensure_dirs()
    return home


def _set(**values):
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.update(values)
    save_config(cfg)


def _browser_rules(*, deny=(), allow=(), on=True):
    _set(browser_custom_domain_rules=on, browser_deny=list(deny), browser_allow=list(allow))


class TestSchemeTriage:
    @pytest.mark.parametrize("url", [
        "about:blank", "data:text/html,<b>x</b>", "blob:http://x/y",
    ])
    def test_inert_schemes_pass_without_consulting_the_policy(self, url, cfg_home):
        _set(net_mode="off")           # even the hardest floor
        assert netgate.decide(url) is None

    @pytest.mark.parametrize("url", [
        "file:///etc/passwd", "file://C:/Windows/win.ini", "ftp://example.com/x",
        "chrome://settings", "view-source:http://example.com",
    ])
    def test_every_other_scheme_is_refused(self, url, cfg_home):
        _set(net_mode="allow")
        reason = netgate.decide(url)
        assert reason and "not allowed" in reason, reason

    def test_file_scheme_is_refused_even_with_a_browser_allow_rule(self, cfg_home):
        _set(net_mode="allow")
        _browser_rules(allow=["*"])
        assert netgate.decide("file:///etc/passwd") is not None


class TestGlobalPolicyGoverns:
    def test_allowed_when_the_policy_allows(self, cfg_home):
        _set(net_mode="allow", net_allow_private=True)
        assert netgate.decide("http://127.0.0.1:9/page") is None

    def test_net_mode_off_refuses(self, cfg_home):
        _set(net_mode="off")
        reason = netgate.decide("https://example.com/")
        assert reason and "net_mode=off" in reason

    def test_deny_list_refuses(self, cfg_home):
        _set(net_mode="allow", net_deny=["example.com"])
        reason = netgate.decide("https://example.com/")
        assert reason and "deny list" in reason

    def test_allow_list_refuses_a_host_not_on_it(self, cfg_home):
        _set(net_mode="allow", net_allow=["example.com"])
        assert netgate.decide("https://other.example.org/") is not None
        assert netgate.decide("https://example.com/x") is None

    def test_private_address_refused_by_the_ssrf_guard(self, cfg_home):
        _set(net_mode="allow", net_allow_private=False)
        reason = netgate.decide("http://127.0.0.1:8080/admin")
        assert reason and "non-public" in reason

    def test_metadata_address_refused(self, cfg_home):
        _set(net_mode="allow", net_allow_private=False)
        assert netgate.decide("http://169.254.169.254/latest/meta-data/") is not None


class TestBrowserRulesOnlyNarrow:
    """The invariant the whole opt-in exists under: browser rules refuse more,
    never less."""

    def test_a_denied_host_is_refused_although_the_policy_allows_it(self, cfg_home):
        _set(net_mode="allow")
        assert netgate.decide("https://example.com/") is None
        _browser_rules(deny=["example.com"])
        assert "browser deny list" in (netgate.decide("https://example.com/") or "")

    def test_the_lists_count_only_while_they_are_switched_on(self, cfg_home):
        _set(net_mode="allow")
        _browser_rules(deny=["example.com"], allow=["other.example"], on=False)
        assert netgate.decide("https://example.com/") is None

    def test_an_allow_list_refuses_everything_not_on_it(self, cfg_home):
        _set(net_mode="allow")
        _browser_rules(allow=["b.example"])
        assert "browser allow list" in (netgate.decide("https://a.example/") or "")
        assert netgate.decide("https://b.example/") is None

    @pytest.mark.parametrize("url, reason, settings", [
        ("https://example.com/", "net_mode=off", {"net_mode": "off"}),
        ("https://example.com/", "deny list", {"net_deny": ["example.com"]}),
        ("http://127.0.0.1:8080/", "non-public", {"net_allow_private": False}),
        ("https://evil.example/", "allow list", {"net_allow": ["good.example"]}),
    ])
    def test_the_allow_list_opens_nothing_the_policy_refuses(self, cfg_home, url, reason,
                                                             settings):
        _set(**{"net_mode": "allow", **settings})
        _browser_rules(allow=["example.com", "127.0.0.1", "evil.example"])
        said = netgate.decide(url) or ""
        assert reason in said and "browser" not in said


class TestFailSafe:
    def test_a_policy_error_refuses_rather_than_passes(self, cfg_home, monkeypatch):
        def boom(url, **kw):
            raise RuntimeError("config exploded")
        monkeypatch.setattr(netgate.netpolicy, "_check_policy", boom)
        reason = netgate.decide("https://example.com/")
        assert reason and "could not be evaluated" in reason

    def test_a_parser_differential_url_is_refused(self, cfg_home):
        _set(net_mode="allow")
        assert netgate.decide(r"http://127.0.0.1\@example.com/") is not None


class TestAsyncWrapper:
    def test_decide_async_matches_decide(self, cfg_home):
        import asyncio
        _set(net_mode="allow", net_deny=["example.com"])

        async def run():
            return (await netgate.decide_async("https://example.com/"),
                    await netgate.decide_async("https://other.example/"))
        denied, allowed = asyncio.run(run())
        assert denied is not None and "deny list" in denied
        assert allowed is None


class _SessionShape:
    """Method shapes the timeout walk must find, or must skip."""

    def _call(self, make_coro, timeout=1.0):
        return make_coro()

    def public_delegating(self):
        return self._helper()

    def _helper(self):
        return self._call(lambda: None)

    def public_nested(self):
        def inner():
            return self._call(lambda: None)
        return inner()

    def unrelated(self):
        return None


class TestTimeoutsNest:
    """The marshalling timeout must OUTLAST every browser timeout it wraps.

    Inverted, the caller abandons the call while the browser is still working,
    so the page's own timeout never gets to produce a real error and the worker
    keeps running past the report. Asserted as the RELATION, not as literals, so
    retuning one end cannot silently break it.

    The methods are found by walking BrowserSession's source for every method,
    public or private, that calls self._call, so a new one is checked without
    being listed.
    """

    #: Methods that call self._call without a timeout_ms of their own, mapped
    #: to the reason they need no inner bound.
    EXEMPT: dict = {}

    def _marshalling_methods(self, klass=None):
        import ast
        import inspect
        import textwrap
        from localm.browser.session import BrowserSession
        tree = ast.parse(textwrap.dedent(inspect.getsource(klass or BrowserSession)))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        found = {}
        for node in cls.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name == "_call":
                continue
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "_call"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "self"):
                    found[node.name] = node
                    break
        return found

    def test_the_walk_finds_the_driving_methods(self):
        found = set(self._marshalling_methods())
        expected = {"navigate", "click", "fill", "click_coords", "scroll",
                    "type_text", "press_key"}
        assert expected <= found, "the walk missed %s" % sorted(expected - found)

    def test_the_walk_finds_a_private_helper_that_marshals(self):
        found = set(self._marshalling_methods(_SessionShape))
        assert found == {"_helper", "public_nested"}, found

    def test_every_marshalled_method_bounds_its_work_inside_the_call_timeout(self):
        import ast
        import inspect
        from localm.browser.session import BrowserSession, DEFAULT_CALL_TIMEOUT
        problems = []
        for name, node in sorted(self._marshalling_methods().items()):
            if name in self.EXEMPT:
                continue
            params = inspect.signature(getattr(BrowserSession, name)).parameters
            if "timeout_ms" not in params:
                problems.append("%s calls self._call with no timeout_ms and no "
                                "exemption" % name)
                continue
            ms = params["timeout_ms"].default
            if not (isinstance(ms, (int, float)) and not isinstance(ms, bool)
                    and 0 < ms / 1000.0 < DEFAULT_CALL_TIMEOUT):
                problems.append("%s: a timeout_ms of %r is not inside the %ss "
                                "call timeout" % (name, ms, DEFAULT_CALL_TIMEOUT))
            if not any(isinstance(n, ast.Name) and n.id == "timeout_ms"
                       for n in ast.walk(node)):
                problems.append("%s declares timeout_ms and never uses it" % name)
        assert problems == [], problems

    def test_every_exemption_names_a_method_that_exists(self):
        found = set(self._marshalling_methods())
        stale = sorted(set(self.EXEMPT) - found)
        assert stale == [], "exemptions for methods that no longer call _call: %s" % stale


class TestWebSocketsUseTheSameHostPolicy:
    """A WebSocket reaches a host exactly like a request does, so it is decided
    by the same policy rather than refused for its scheme. netpolicy only
    understands http(s), so ws(s) is mapped onto it."""

    def test_an_allowed_host_passes(self, cfg_home):
        _set(net_mode="allow")
        assert netgate.decide("ws://example.com/socket") is None
        assert netgate.decide("wss://example.com/socket") is None

    def test_a_denied_host_is_refused(self, cfg_home):
        _set(net_mode="allow", net_deny=["example.com"])
        for url in ("ws://example.com/s", "wss://example.com/s"):
            reason = netgate.decide(url)
            assert reason and "deny list" in reason, url

    def test_net_mode_off_refuses_a_websocket(self, cfg_home):
        _set(net_mode="off")
        reason = netgate.decide("ws://example.com/s")
        assert reason and "net_mode=off" in reason

    def test_a_private_address_websocket_is_refused(self, cfg_home):
        _set(net_mode="allow", net_allow_private=False)
        reason = netgate.decide("ws://127.0.0.1:9/s")
        assert reason and "non-public" in reason

    def test_the_allow_list_applies_to_websockets(self, cfg_home):
        _set(net_mode="allow", net_allow=["good.example"])
        assert netgate.decide("ws://good.example/s") is None
        assert netgate.decide("ws://evil.example/s") is not None

    def test_the_mapping_preserves_host_and_port(self, cfg_home):
        assert netgate._policy_url("ws://h:81/p?q=1", "ws") == "http://h:81/p?q=1"
        assert netgate._policy_url("wss://h/p", "wss") == "https://h/p"
        assert netgate._policy_url("http://h/p", "http") == "http://h/p"


# --------------------------------------------------------------------------- #
#  A connection: one look-up decides the host and gives its addresses.        #
# --------------------------------------------------------------------------- #

_PUBLIC, _OTHER_PUBLIC = "93.184.215.14", "2606:2800:21f:cb07::1"


@pytest.fixture
def names(monkeypatch):
    """Hosts of the test, as a list of answers per name; the last one stays."""
    table: dict = {}
    real = socket.getaddrinfo

    def answer(host, port, *args, **kw):
        text = host.decode() if isinstance(host, bytes) else host
        if text not in table:
            if text and text.endswith(".test"):
                raise socket.gaierror(socket.EAI_NONAME, "unknown")
            return real(host, port, *args, **kw)
        found = table[text].pop(0) if len(table[text]) > 1 else table[text][0]
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 (a, 0)) for a in found]
    monkeypatch.setattr(socket, "getaddrinfo", answer)
    return table


def test_an_allowed_host_gets_its_checked_addresses_from_one_look_up(cfg_home, names):
    _set(net_mode="allow")
    names["site.test"] = [[_PUBLIC, _OTHER_PUBLIC], ["127.0.0.1"]]
    assert netgate.addresses("site.test") == ([_PUBLIC, _OTHER_PUBLIC], None)
    found, reason = netgate.addresses("site.test")
    assert found == [] and "non-public address 127.0.0.1" in reason


@pytest.mark.parametrize("private, found, reason", [
    (False, [], "non-public address 192.168.1.1"), (True, [_PUBLIC, "192.168.1.1"], None)])
def test_a_name_with_one_address_inside_the_network_is_refused_as_a_whole(
        cfg_home, names, private, found, reason):
    _set(net_mode="allow", net_allow_private=private)
    names["mixed.test"] = [[_PUBLIC, "192.168.1.1", "169.254.169.254"]]
    got, why = netgate.addresses("mixed.test")
    assert got == found and (why is None if reason is None else reason in why)


def test_a_name_that_leads_only_to_the_metadata_address_is_always_refused(cfg_home, names):
    _set(net_mode="allow", net_allow_private=True)
    names["meta.test"] = [["169.254.169.254"]]
    assert netgate.addresses("meta.test")[1]


def test_a_host_nobody_knows_has_no_address_and_no_reason(cfg_home, names):
    _set(net_mode="allow")
    assert netgate.addresses("nowhere.test") == ([], None)


def test_what_needs_no_look_up_is_decided_without_one(cfg_home, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: pytest.fail("looked up"))
    _set(net_mode="allow", net_deny=["no.test"])
    assert netgate.addresses("site.test", look_up=False) is None
    assert netgate.addresses(_OTHER_PUBLIC, look_up=False) == ([_OTHER_PUBLIC], None)
    assert "deny list" in netgate.addresses("no.test", look_up=False)[1]
    assert "non-public" in netgate.addresses("127.0.0.1", look_up=False)[1]


def test_an_open_connection_is_decided_by_the_settings_as_they_are_now(cfg_home, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: pytest.fail("looked up"))
    _set(net_mode="allow", net_allow_private=True)
    assert netgate.still_allowed("site.test", "192.168.1.1") is None
    _set(net_allow_private=False)
    assert "non-public address 192.168.1.1" in netgate.still_allowed("site.test", "192.168.1.1")
    assert netgate.still_allowed("site.test", _PUBLIC) is None
    _browser_rules(deny=["site.test"])
    assert "browser deny list" in netgate.still_allowed("site.test", _PUBLIC)


def test_settings_that_cannot_be_read_refuse_every_connection(cfg_home):
    _set(net_mode="allow")
    (cfg_home / "config.json").write_text("{", encoding="utf-8")
    assert "could not be read" in netgate.addresses(_PUBLIC)[1]
    assert "could not be read" in netgate.still_allowed("site.test", _PUBLIC)


def test_a_save_of_the_same_size_at_the_same_moment_counts_as_a_change(cfg_home):
    import os
    _set(net_mode="allow", net_deny=["one.test"])
    path = cfg_home / "config.json"
    first, stat = netgate.settings_now(), path.stat()
    _set(net_deny=["two.test"])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    now = path.stat()
    assert (now.st_mtime_ns, now.st_size) == (stat.st_mtime_ns, stat.st_size)
    assert netgate.settings_now() != first


def test_every_saved_setting_and_the_mode_variable_count_as_a_change(cfg_home, monkeypatch):
    _set(net_mode="allow")
    seen = [netgate.settings_now()]
    _set(net_deny=["a-longer-entry.test"])
    seen.append(netgate.settings_now())
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    seen.append(netgate.settings_now())
    assert len(set(seen)) == 3 and netgate.settings_now() == seen[-1]


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("host", ["%31%32%37.0.0.1", "127.0.0.1%2e", "0x7f.0x.0x.1", "0x",
                                  "%31%36%39.254.169.254", "l%6fcalhost", "site.0x", "127.0.0.08"])
def test_an_address_only_the_browser_would_recognise_is_refused(cfg_home, monkeypatch, host,
                                                                private):
    def unknown(*args, **kw):
        raise socket.gaierror(socket.EAI_NONAME, "unknown")
    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    _set(net_mode="allow", net_allow_private=private)
    assert "unusual way to write an address" in netgate.decide(f"http://{host}:81/")


@pytest.mark.parametrize("number", ["127.0.0.1", "127.1", "0177.0.0.1", "0x7f000001", "2130706433"])
@pytest.mark.parametrize("end", ["\u3002", "\uff0e", "\uff61", ".\u00ad", ".\u200b", "\u3002\u200b"])
def test_a_number_address_with_a_special_last_dot_is_refused(cfg_home, number, end):
    _set(net_mode="allow")
    for url in (f"http://{number}{end}/", f"http://{number}{end}:81/"):
        assert "non-public address 127.0.0.1" in netgate.decide(url)


@pytest.mark.parametrize("host", ["93.184.215.14", "1572394766", "[2606:2800:21f:cb07::1]",
                                  "[::ffff:93.184.215.14]", "site1.test", "a.1a.test"])
def test_ordinary_addresses_and_names_stay_allowed(cfg_home, names, host):
    _set(net_mode="allow")
    names["site1.test"] = names["a.1a.test"] = [[_PUBLIC]]
    assert netgate.decide(f"http://{host}/") is None


@pytest.mark.parametrize("entry", ["192.168.1.1", "[::ffff:192.168.1.1]", "3232235777"])
@pytest.mark.parametrize("host", ["192.168.1.1", "3232235777", "0xc0a80101", "192.168.257",
                                  "[::ffff:192.168.1.1]", "[::ffff:c0a8:101]"])
def test_a_denied_address_is_denied_in_every_spelling(cfg_home, host, entry):
    _set(net_mode="allow", net_allow_private=True, net_deny=[entry])
    assert "deny list" in netgate.decide(f"http://{host}/")
    assert netgate.decide("http://192.168.1.2/") is None
    _set(net_deny=[])
    assert netgate.decide(f"http://{host}/") is None
    _browser_rules(deny=[entry])
    assert "browser deny list" in netgate.decide(f"http://{host}/")
