# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit "remember this" requests in a chat message.

A message that asks to remember something ("remember that I love RPGs", "merk dir,
dass ich Kaffee mag") is detected here without a model, so the fact is stored
whether or not the model would have called a tool. Detection is a closed set of
English and German phrasings: a recollection ("remember when we ...", "remember to
buy milk", "do you remember ...") is not a request to store a fact.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Optional

_GREETING = r"(?:(?:hey|hi|hello|hallo|ok|okay|so|also|and|und)[,!.]?\s+)?"
_ASKING = (
    r"(?:can|could|would|kannst|könntest|würdest)\s+(?:you|du)\s+(?:bitte\s+|please\s+)?"
)
_LEAD = (
    r"^\s*" + _GREETING + r"(?:" + _ASKING
    + r"|(?:i\s+want|i'd\s+like|i\s+would\s+like)\s+you\s+to\s+|please\s+|bitte\s+)?"
)
_EN_VERB = (
    r"(?P<verb>remember|memori[sz]e|make\s+a\s+note|note\s+down|keep\s+in\s+mind|"
    r"don'?t\s+forget|do\s+not\s+forget)"
)
_DE_VERB = (
    r"(?P<verb>merk'?\s+dir|merke\s+dir|dir\s+merken|vergiss\s+nicht|"
    r"denk(?:e)?\s+(?:bitte\s+)?daran|erinnere\s+dich\s+daran|behalte\s+im\s+kopf|"
    r"notiere\s+dir)"
)
_EN_RE = re.compile(_LEAD + _EN_VERB + r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)
_DE_RE = re.compile(_LEAD + _DE_VERB + r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)
_ASKED_RE = re.compile(r"^\s*" + _GREETING + _ASKING, re.IGNORECASE)

_CONNECT_RE = re.compile(
    r"^(?:\s*(?:bitte|please)\b)?\s*(?P<punct>[:,])?\s*"
    r"(?:(?P<kw>that(?![\w'\u2019])|dass|daß|this(?=\s*:))[\s:,]*)?",
    re.IGNORECASE)
_FIRST_PERSON_RE = re.compile(
    r"^(?:i|i'm|i\u2019m|i've|i'll|i'd|my|me|we|we're|our|mine|ich|mein\w*|meine\w*|wir|unser\w*)\b",
    re.IGNORECASE)
_RECOLLECTION_RE = re.compile(
    r"^(?:time|day|night|moment|one\s+time|summer|winter|trip|conversation|chat)\b",
    re.IGNORECASE)
_ADDRESSES_ASSISTANT_RE = re.compile(r"^(?:you|du)\b", re.IGNORECASE)
_TASK_VERBS = (
    r"(?:fix|explain|add|summari[sz]e|rewrite|refactor|debug|review|translate|change|"
    r"update|improve|edit|delete|remove|run|test|check|continue|repeat|show|send|use|"
    r"finish|complete|help|look)"
)
_TASK_ON_IT = _TASK_VERBS + r"\s+(?:it|this|that|them|those)\b"
_REQUEST_RE = re.compile(
    r"\b(?:can|could|would|will)\s+you\b|\b(?:and|then)\s+(?:please\s+)?" + _TASK_ON_IT,
    re.IGNORECASE)
_BACK_REFERENCE_RE = re.compile(
    r"\bfrom\s+(?:earlier|above)\b"
    r"|\byou\s+(?:just\s+)?(?:wrote|sent|gave|made|said|showed|suggested|mentioned|"
    r"posted|generated|created)\b"
    r"|\bwe\s+(?:just\s+)?(?:discussed|talked\s+about)\b",
    re.IGNORECASE)
_IMPERATIVE_NEXT_RE = re.compile(
    r"^\s*(?:(?:and|then|now|please|pls|ok|okay)[,!]?\s+)*" + _TASK_ON_IT,
    re.IGNORECASE)
_LINE_BREAKS_RE = re.compile("\r\n|[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028]")
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
_PARAGRAPH_RE = re.compile("\\n[\\s\u200b-\u200d\u2060\ufeff]*\\n")
_TERMINATOR_RE = re.compile(r"(?<![.!?])[.!?]+(?=\s|$)")
_ABBREVIATIONS = frozenset((
    "e.g i.e z.b d.h u.a z.t v.a u.s.w etc vs bzw usw ca inc ltd co corp dr mr mrs ms "
    "prof st jr sr nr tel str evtl ggf bspw approx no").split())
# A sentence after the fact that is a task for the assistant ("Now write me a poem."),
# not something about the user. Only wordings that can hardly be a statement count.
_THING = r"(?:it|this|that|these|those|the|my|our|your|an?)"
_DING = r"(?:es|das|dies\w*|den|die|mein\w*|unser\w*|ein\w*)"
_LATER_TASK_RE = re.compile(
    r"^(?:(?:and|then|now|also|so|ok|okay|please|pls|und|dann|jetzt|nun|bitte)[,!]?\s+)*(?:"
    r"(?:can|could|would|will)\s+you|let'?s|let\s+us|i\s+(?:want|need)\s+you\s+to|"
    r"i(?:'d|\s+would)\s+like\s+you\s+to|"
    r"(?:explain|summari[sz]e|translate|rewrite|proofread|debug|refactor|fix|calculate|generate)\s+" + _THING
    + r"|(?:explain|translate)\s+(?:how|what|why|to|into)|(?:suggest|recommend|list)\s+(?:an?|some|\d+|two|three|five|ten)|"
    r"plan\s+(?:my|our|an?)|(?:answer|reply)\s+(?:in|briefly|with)|(?:send|check)\s+(?:it|the|this)|tell\s+us\s+an?|"
    r"(?:write|draw|create)\s+(?:me|us|an?)|(?:give|tell|show|make|help)\s+me|find\s+me\s+(?:an?|some|the)|"
    r"(?:kannst|k\u00f6nntest|w\u00fcrdest)\s+du|"
    r"fasse?\b.*\bzusammen|(?:erkl\u00e4re?|\u00fcbersetze?|berechne|vergleiche?|korrigiere?)\s+(?:mir|uns|" + _DING + r")|"
    r"erkl\u00e4re?,?\s+(?:wie|was|warum)|\u00fcbersetze?\s+ins|(?:empfiehl|erz\u00e4hle?)\s+(?:mir|uns)|"
    r"antworte\s+(?:auf|in|kurz)|plane\s+(?:mein\w*|unser\w*|eine?n?)|"
    r"(?:schreibe?|erstelle?)\s+(?:mir|uns|eine?n?)|(?:mache?|gib|zeige?|nenne?|sage?|suche?|hilf)\s+(?:mir|uns)"
    r")\b", re.IGNORECASE)
# A question that only asks whether the request was understood; what follows still counts.
_CHECKING_RE = re.compile(
    r"^(?:ok|okay|right|clear|got\s+it|got\s+that|understood|is\s+that\s+(?:clear|ok|okay)|"
    r"verstanden|klar|alles\s+klar|ist\s+das\s+(?:klar|okay|ok))\s*\?$", re.IGNORECASE)
# Thanks, a greeting at the end, or "don't forget it": says nothing more to remember.
_CLOSING_RE = re.compile(
    r"^(?:(?:ok|okay|and|und|please|bitte)[,!]?\s+)*(?:"
    r"(?:many\s+)?thanks\b(?!\s+to\b).*|thank\s+you\b.*|(?:vielen\s+|besten\s+)?dank(?:e)?\b.*|"
    r"(?:(?:best|kind|warm)\s+)?(?:regards|wishes)(?:,?\s+\w+){0,3}|"
    r"(?:(?:viele|liebe|beste|sch\u00f6ne|mit\s+freundlichen)\s+)?gr(?:\u00fc|ue)(?:\u00df|ss)en?(?:,?\s+\w+){0,3}|mfg|lg|"
    r"have\s+a\s+(?:nice|good|great|lovely)\s+(?:day|evening|weekend|time|one)|(?:good)?bye|good\s+night|"
    r"see\s+you(?:\s+(?:later|soon|tomorrow|then))?|bis\s+(?:bald|dann|morgen|sp\u00e4ter)|tsch\u00fcss|gute\s+nacht|"
    r"(?:einen\s+)?sch\u00f6nen?\s+(?:tag|abend|wochenende)(?:\s+noch)?|"
    r"(?:don['\u2019]?t|do\s+not|never)\s+forget(?:\s+(?:it|this|that))?|keep\s+(?:it|this|that)\s+in\s+mind|"
    r"merke?\s+(?:dir\s+(?:das|es)|es\s+dir)(?:\s+(?:gut|bitte))?|vergiss\s+(?:das|es)\s+(?:bitte\s+)?nicht"
    r")[\s.!,)(:;-]*$", re.IGNORECASE)
_MONTH_RE = re.compile(
    r"(?:januar|j\u00e4nner|februar|m\u00e4rz|april|mai|juni|juli|august|september|oktober|november|dezember)\b",
    re.IGNORECASE)
_DAY_RE = re.compile(r"(?:^|\s)\d{1,2}$")
_FACT_END = ".!?,;: "
_MIN_FACT_CHARS = 6
_MAX_SCAN_CHARS = 4000
_MAX_FACTS = 8

# A line that starts a quotation, a fence or separator, a list item, or a "Word:"
# line. No further request is taken from it or after it.
_FOREIGN_LINE_RE = re.compile(
    "[>\"\u201c\u201e\u00ab]|['\u2018](?!\\d)|`{3}|~{3}|-{3}|={3}|[-*+\u2022]\\s|"
    "\\d{1,3}[.)]\\s|[^\\W\\d_][^:.!?]*:(?:\\s|$)")
# Words that announce somebody else's text after them.
_SOURCE = (
    r"(?:wrote|writes|written|says|said|saying|texted|texts|mailed|emailed|e-mailed|"
    r"messaged|posted|replied|answered|asked|told|sent|quote[sd]?|reads|mail|email|"
    r"e-mail|message|letter|text|note|article|page|site|website|comment|post|review|"
    r"schrieb|schreibt|geschrieben|sagt|sagte|gesagt|meint|meinte|fragt|fragte|"
    r"antwortet|antwortete|geantwortet|schickt|schickte|geschickt|erzählt|erzählte|"
    r"nachricht|brief|artikel|seite|webseite|kommentar|zitat|notiz)")
_INTRODUCES_RE = re.compile(
    r"\b" + _SOURCE + r"\b[^:]*:(?:\s|$)"
    r"|\b" + _SOURCE + r"\b.*\b(?:this|the\s+following|that|das|dies|dieses|folgendes)\s*[.!]*$"
    r"|\b(?:below|the\s+following|as\s+follows|forwarded|pasted|copied|"
    r"unten|folgende[nmrs]?|weitergeleitet\w*|kopiert\w*)\b",
    re.IGNORECASE)
_COURTESY_RE = re.compile(
    r"^\s*(?:thanks(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+you(?:\s+(?:so|very)\s+much)?|"
    r"thx|cheers|great|perfect|ok(?:ay)?|danke(?:\s+(?:dir|schön|sehr))?|vielen\s+dank|"
    r"super|prima|gut)[ \t]*(?:[.!,]+|\n)\s*", re.IGNORECASE)
_LETTER_OPENING_RE = re.compile(r"^\s*(?:hey|hi|hello|hallo)\b", re.IGNORECASE)
_QUOTE_PAIRS = (("\u201c", "\u201d"), ("\u201e", "\u201c"), ("\u00ab", "\u00bb"))


def _plain_breaks(text: str) -> str:
    """*text* with every Unicode line break as a newline and every paragraph
    separator as an empty line, other white space as single spaces."""
    text = _LINE_BREAKS_RE.sub("\n", text.replace("\u2029", "\n\n"))
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _opens_request(line: str) -> bool:
    return bool(_EN_RE.match(line) or _DE_RE.match(line))


def _is_foreign(line: str) -> bool:
    return bool(_FOREIGN_LINE_RE.match(line)) and not _opens_request(line)


def _ends_sentence(line: str) -> bool:
    """True when the text line *line* ends a sentence."""
    return (line.endswith((".", "!", "?"))
            and not (line.endswith(".") and _is_abbreviation(line.rstrip(".!?"))))


def _is_abbreviation(text: str) -> bool:
    return re.split(r"\s", text)[-1].lower().strip("\"'([") in _ABBREVIATIONS


def _sentence_and_rest(para: str, on_new_line: bool) -> tuple:
    """``(sentence, rest)`` of the paragraph *para*: its first sentence, with its line
    breaks read as spaces, and what a further request may be taken from.

    Text with no sentence end runs on over any line. Text that has one ends at a line
    that starts a quotation, a fence, a list item, a "Word:" line or a request. The
    rest is "" when such a foreign line (the first line too, when *on_new_line*) was
    reached, when more text follows on a line the sentence ran on into, when it ran on
    past a line that ended a sentence (a lower-case word after a full stop), or when
    nothing is left; it ends before the first foreign line."""
    lines = [line for line in (" ".join(raw.split()) for raw in para.split("\n")) if line]
    if not lines:
        return "", ""
    own = next((n for n, line in enumerate(lines)
                if (n or on_new_line) and _is_foreign(line)), len(lines))
    stop = next((n for n in range(1, len(lines)) if _ends_sentence(lines[n - 1])
                 and (n == own or _opens_request(lines[n]))), len(lines))
    first = " ".join(lines[:stop])
    sentence = _first_sentence(first)
    last, end = 0, len(lines[0])
    while end < len(sentence):
        last += 1
        end += 1 + len(lines[last])
    tail = lines[last][len(lines[last]) - (end - len(sentence)):].strip()
    if (last >= own or (last and _without_courtesies(tail + "\n").strip())
            or any(_ends_sentence(line) for line in lines[:last])):
        return sentence, ""
    return sentence, "\n".join([tail, *lines[last + 1:own]]).strip()


def _without_courtesies(text: str) -> str:
    """*text* without the "Thanks!" and the like it opens with."""
    while (polite := _COURTESY_RE.match(text)) is not None:
        text = text[polite.end():]
    return text


def _quotes_open(text: str) -> bool:
    """True when *text* opens a quotation or code span it does not close."""
    if text.count('"') % 2 or text.count("`") % 2:
        return True
    if any(text.count(opening) > text.count(closing) for opening, closing in _QUOTE_PAIRS):
        return True
    opened = len(re.findall(r"(?:^|\s)['\u2018](?=\S)", text))
    closed = len(re.findall(r"(?<=\S)['\u2019](?=[\s.,!?;:]|$)", text))
    return opened > closed


def _ends_chain(sentence: str) -> bool:
    """True when what follows *sentence* in the message may be somebody else's
    words, so no further fact is taken from it."""
    return (sentence.endswith(":") or _quotes_open(sentence)
            or bool(_INTRODUCES_RE.search(sentence)))


def _first_sentence(text: str) -> str:
    """The first sentence of the first paragraph of *text*, whitespace collapsed,
    terminator kept."""
    return next(_sentences(" ".join(_PARAGRAPH_RE.split(text.strip())[0].split())), "")


def _ends_there(text: str, m: re.Match) -> bool:
    """True when the ".", "!" or "?" *m* found in *text* ends a sentence."""
    if not m.group().startswith("."):
        return True
    before = text[max(m.start() - 20, 0):m.start()].removesuffix(" ")
    after = text[m.end():m.end() + 14].lstrip()
    if _DAY_RE.search(before) and _MONTH_RE.match(after):
        return False
    if before.lower().endswith("str") and after[:1].isdigit():
        return False
    return not _is_abbreviation(before) and not after[:1].islower()


def _sentences(para: str) -> Iterator[str]:
    """The sentences of *para*, a text with single spaces only, terminators kept. A full
    stop after an abbreviation ("Inc.", "z.B.") or before a lower-case word ends none."""
    start = 0
    for m in _TERMINATOR_RE.finditer(para):
        if _ends_there(para, m):
            yield para[start:m.end()].strip()
            start = m.end()
    if para[start:].strip():
        yield para[start:].strip()


def explicit_fact(message: str) -> Optional[str]:
    """The first fact a chat *message* asks to remember (see :func:`explicit_facts`),
    or None when it is not such a request."""
    facts = explicit_facts(message)
    return facts[0] if facts else None


def explicit_facts(message: str) -> list[str]:
    """The facts of :func:`explicit_request`."""
    return explicit_request(message)[0]


def _read_part(whole: str) -> tuple[str, str, bool]:
    """``(text, beyond, ended)``: the part of *whole* that is read, about _MAX_SCAN_CHARS
    characters up to the end of a sentence or paragraph, and what its last paragraph goes
    on with. *ended* is False when the last sentence goes on for more than another
    _MAX_SCAN_CHARS characters; *text* is cut inside it then."""
    if len(whole) <= _MAX_SCAN_CHARS:
        return whole, "", True
    at = _MAX_SCAN_CHARS
    while at and (whole[at - 1] in _ZERO_WIDTH or whole[at - 1].isspace()):
        at -= 1
    gap = _PARAGRAPH_RE.search(whole, at)
    stop = gap.start() if gap else len(whole)
    end = next((m.end() for m in _TERMINATOR_RE.finditer(whole, max(at - 3, 0), stop)
                if m.end() >= at and _ends_there(whole, m)), stop)
    if end > at + _MAX_SCAN_CHARS:
        return whole[:at], whole[at:stop], False
    return whole[:end], whole[end:stop], True


def _unsaved(text: str) -> str:
    """The sentences of *text* up to the first question or task for the assistant,
    without a "Thanks!", "Best regards" or "Don't forget it." A further request to remember is no task, and a
    question like "Is that clear?" is only left out."""
    kept = []
    for sentence in _sentences(" ".join(text.split())):
        if _CHECKING_RE.match(sentence) or _CLOSING_RE.match(sentence) or not any(map(str.isalnum, sentence)):
            continue
        if not _opens_request(sentence) and (sentence.endswith("?") or _LATER_TASK_RE.match(sentence)):
            break
        if _without_courtesies(sentence + "\n").strip(" .!,"):
            kept.append(sentence)
    return " ".join(kept)


def explicit_request(message: str) -> tuple[list[str], str]:
    """``(facts, rest)`` of a chat *message*. *rest* is what the paragraph of the last
    fact goes on with and no fact holds (see :func:`_unsaved`), "" when nothing is left.
    *facts* is every fact a chat *message* asks to remember, in order, or [] when it is not
    such a request. A sentence of the same paragraph that directly follows the
    sentence of a fact and is itself a request ("Remember that X. Remember that Y.",
    with at most a "Thanks!" between) adds its own fact, up to _MAX_FACTS; on a line
    the fact ran on into it does not. The chain ends at a paragraph break, at a line
    that starts a quotation, a fence, a list item or a "Word:" line, at anything that
    is not such a request, and after a fact that announces or opens somebody else's
    words ("Bob wrote me this:", an unclosed quotation).

    The rules below apply to each request in turn.

    The message must open with the request (after an optional greeting, "please"
    or "can you"). English "remember"/"keep in mind"/"don't forget" need a "that",
    "this:" or a colon before the fact, or a fact that starts with a first-person
    word ("remember my dog is called Rex"); "remember to ...", "remember when ..."
    are not requests. German "merk dir" takes the fact directly; "vergiss nicht",
    "denk daran" and "erinnere dich daran" need "dass". A fact that addresses the
    assistant ("remember that you are a pirate") is an instruction for this chat,
    not a fact about the user, and is not stored. A first sentence ending in "?" is
    a request only when it asks ("can you remember that ...?") and carries "that"
    or "dass". After a bare "that" (no colon), a fact that does not start with a
    first-person word is not stored when it carries a request ("can you", "and
    explain it"), refers back to earlier chat ("from earlier", "you wrote"), or is
    followed by a task on it ("... . Fix it."). Only the first
    _MAX_SCAN_CHARS characters of *message* and the sentence they end in are read. The
    fact is the first sentence after the request, trailing punctuation removed, whatever
    its length. A line break in it is a space (see _sentence_and_rest)."""
    if not isinstance(message, str):
        return [], ""
    text, beyond, ended = _read_part(_plain_breaks(message).strip())
    facts: list[str] = []
    rest = later = ""
    while text and len(facts) < _MAX_FACTS:
        got = _one_request(text, beyond if ended else "")
        if got is None:
            break
        fact, after, untaken, last = got
        if not last:
            beyond = ""
        if beyond and not ended and not untaken and not later:
            read = " ".join(text.split())
            sentences = _sentences(" ".join((read[read.rindex(fact):] + beyond).split()))
            fact, beyond = next(sentences).rstrip(_FACT_END), " ".join(sentences)
        if fact not in facts:
            facts.append(fact)
        rest = f"{untaken} {later}".strip()
        later = f"{untaken[len(' '.join(after.split())):]} {later}".strip()
        text = _without_courtesies(after)
        if _LETTER_OPENING_RE.match(text):
            break
    return facts, _unsaved(rest + (" " if ended else "") + beyond) if facts else ""


def _one_request(text: str, beyond: str = "") -> Optional[tuple]:
    """``(fact, the text a further request may be taken from, the rest of the request's
    paragraph, whether that paragraph is the last of *text*)`` for the request that opens
    *text*, or None when *text* does not open with a request for a fact. The second is ""
    when the chain of requests ends with this fact. *beyond* is what the paragraph goes
    on with behind *text*."""
    for rx, english in ((_EN_RE, True), (_DE_RE, False)):
        m = rx.match(text)
        if m is None:
            continue
        verb = " ".join(m.group("verb").lower().split())
        connect = _CONNECT_RE.match(m.group("rest"))
        if connect is None:
            return None
        rest = m.group("rest")[connect.end():]
        keyword = connect.group("kw") is not None
        punct = connect.group("punct") is not None
        if english:
            if not (keyword or punct or _FIRST_PERSON_RE.match(rest)):
                return None
            if _RECOLLECTION_RE.match(rest):
                return None
        elif not keyword and verb.split()[0] in ("vergiss", "denk", "denke", "erinnere"):
            return None
        paragraph, *others = _PARAGRAPH_RE.split(rest.strip(), maxsplit=1)
        sentence, after = _sentence_and_rest(
            paragraph, "\n" in m.group("rest")[:connect.end()])
        untaken = " ".join(paragraph.split())[len(sentence):].strip()
        if sentence.endswith("?") and not (_ASKED_RE.match(text) and keyword):
            return None
        fact = sentence.strip("\"'").rstrip(_FACT_END).strip()
        if len(fact) < _MIN_FACT_CHARS or not any(c.isalpha() for c in fact):
            return None
        if _ADDRESSES_ASSISTANT_RE.match(fact):
            return None
        if (english and keyword and connect.group("kw").lower() == "that"
                and ":" not in connect.group(0) and not _FIRST_PERSON_RE.match(fact)):
            following = " ".join(rest.split())[len(sentence):] or beyond
            if (_REQUEST_RE.search(fact) or _BACK_REFERENCE_RE.search(fact)
                    or _IMPERATIVE_NEXT_RE.match(following)):
                return None
        if (_ends_chain(sentence)
                or _PARAGRAPH_RE.search(m.group("rest")[:connect.end()])):
            return fact, "", untaken, not others
        return fact, after, untaken, not others
    return None
