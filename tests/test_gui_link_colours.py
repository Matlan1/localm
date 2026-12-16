# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every link localm serves has a readable colour, never the browser's default."""

import asyncio
import re
from pathlib import Path

from localm import portmux

_PLUGINS = Path(__file__).resolve().parents[1] / "localm" / "plugins"
_GUI = _PLUGINS / "gui" / "static"
_STYLESHEETS = [_GUI / "style.css", *sorted(_PLUGINS.glob("builtin/*/static/*.css"))]

_SURFACES = ("--bg", "--bg-raised", "--bg-input", "--code-bg")
_LINK_COLOURS = ("--link", "--link-hover", "--text")
_BUTTON_CLASSES = {"btn-secondary"}
_MINIMUM = 4.5


def _rules(path: Path) -> list[tuple[str, dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    out = []
    for selector, body in re.findall(r"([^{};]+)\{([^{}]*)\}", css):
        declarations = {}
        for part in body.split(";"):
            name, sep, value = part.partition(":")
            if sep:
                declarations[name.strip()] = value.strip()
        out.append((selector.strip(), declarations))
    return out


def _themes() -> dict[str, dict[str, str]]:
    rules = _rules(_GUI / "style.css")
    root = {}
    for selector, declarations in rules:
        if selector == ":root":
            root.update(declarations)
    themes = {"dark": root}
    for selector, declarations in rules:
        named = re.fullmatch(r'\[data-theme="([^"]+)"\]', selector)
        if named:
            themes[named.group(1)] = {**root, **declarations}
    return themes


def _rgba(value: str) -> tuple[float, float, float, float]:
    value = value.strip()
    if value.startswith("#"):
        digits = value[1:]
        if len(digits) == 3:
            digits = "".join(c * 2 for c in digits)
        return (*(int(digits[i:i + 2], 16) for i in (0, 2, 4)), 1.0)
    parts = [float(p) for p in re.fullmatch(r"rgba?\(([^)]+)\)", value).group(1).split(",")]
    return (parts[0], parts[1], parts[2], parts[3] if len(parts) == 4 else 1.0)


def _over(top, bottom):
    alpha = top[3]
    return (*(top[i] * alpha + bottom[i] * (1 - alpha) for i in range(3)), 1.0)


def _luminance(colour) -> float:
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * channel(colour[0]) + 0.7152 * channel(colour[1]) + 0.0722 * channel(colour[2])


def _contrast(a, b) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _link_classes() -> set[str]:
    classes = set()
    for path in [*_GUI.rglob("*.js"), *_PLUGINS.glob("builtin/*/static/*.js"), _GUI / "index.html"]:
        if "vendor" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        for found in re.findall(r"""\bel\(\s*["']a["'],\s*["']([^"']+)["']""", source):
            classes.update(found.split())
        for found in re.findall(r"""<a\b[^>]*?\bclass="([^"]+)\"""", source):
            classes.update(found.split())
    return classes


def _styles_a_link(selector: str, classes: set[str]) -> bool:
    subject = re.split(r"[\s>+~]+", selector.strip())[-1]
    if re.match(r"a(?![\w-])", subject):
        return True
    return any(name in classes for name in re.findall(r"\.([\w-]+)", subject))


def test_base_rule_colours_every_link():
    rules = dict(_rules(_GUI / "style.css"))
    assert rules[":where(a:any-link)"]["color"] == "var(--link)"
    hover = ":where(a:any-link:hover, a:any-link:focus-visible)"
    assert rules[hover]["color"] == "var(--link-hover)"
    assert "outline" in rules[":where(a:any-link:focus-visible)"]


def test_link_colours_are_readable_on_every_surface_of_every_theme():
    themes = _themes()
    assert {"dark", "light"} <= set(themes)
    low = []
    for theme, variables in themes.items():
        for name in _LINK_COLOURS:
            link = _rgba(variables[name])
            for surface in _SURFACES:
                base = _rgba(variables[surface])
                tinted = _over(_rgba(variables["--accent-soft"]), base)
                for label, background in ((surface, base), (f"--accent-soft over {surface}", tinted)):
                    ratio = _contrast(link, background)
                    if ratio < _MINIMUM:
                        low.append(f"{theme}: {name} on {label} is {ratio:.2f} to 1")
    assert not low, "\n".join(low)


def test_no_rule_gives_a_link_another_colour():
    classes = _link_classes()
    assert {"settings-field-link", "companion-addr-url", "tool-link"} <= classes
    classes -= _BUTTON_CLASSES
    allowed = {f"var({name})" for name in _LINK_COLOURS}
    wrong = []
    for sheet in _STYLESHEETS:
        for selectors, declarations in _rules(sheet):
            if "color" not in declarations or selectors.startswith(":where("):
                continue
            for selector in selectors.split(","):
                if _styles_a_link(selector, classes) and declarations["color"] not in allowed:
                    wrong.append(f"{sheet.name}: {selector.strip()} is {declarations['color']}")
    assert not wrong, "\n".join(wrong)


class _Writer:
    def __init__(self):
        self.data = bytearray()

    def write(self, chunk):
        self.data += chunk

    async def drain(self):
        pass

    def close(self):
        pass

    async def wait_closed(self):
        pass


def test_https_redirect_page_link_is_readable():
    async def reply():
        reader = asyncio.StreamReader()
        reader.feed_data(b"ET / HTTP/1.1\r\nHost: localhost:8443\r\n\r\n")
        writer = _Writer()
        await portmux._redirect_to_https(b"G", reader, writer, 8443)
        return writer.data.decode("utf-8")

    page = asyncio.run(reply())
    background = _rgba(re.search(r"<body style=\"[^\"]*background:(#[0-9a-fA-F]+)", page).group(1))
    links = re.findall(r"<a\b[^>]*>", page)
    assert links
    for link in links:
        colour = re.search(r"color:(#[0-9a-fA-F]+)", link)
        assert colour, f"{link} has no colour"
        assert _contrast(_rgba(colour.group(1)), background) >= _MINIMUM
