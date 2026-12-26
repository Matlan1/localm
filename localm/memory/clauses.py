# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a chat turn says about the person who wrote it, read clause by clause.

``self_statement_stems`` collects the content words of the clauses in which the
user states something about themselves ("I live in Oslo", "my dog is called Rex",
"ich bin Vegetarier"). A clause whose only first-person word is the object of a
request to the assistant ("tell me ...", "I want to know ...", "sag mir ..."), or
the subject of a question ("what should I cook"), states nothing. A request that
names something of the user's ("a poem about my cat Tom") states that thing only.
English, German, French and Spanish; a rule of words, so an unusual phrasing can land on
either side. ``split_foreign`` takes out what the user quotes or pastes.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator

from localm.textlang import SMALL_WORDS, without_accents

from .store import _OTHER_PERSON, _OTHER_PERSON_DE, _POSSESSIVE_DE, _content_tokens

STEM_CHARS = 4

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_I = frozenset("i i'm i've i'd i'll ich we we're we've we'd we'll wir".split()) | {"i want"}
# "If I were a nurse": says what the user is not.
_IF = re.compile(r"\bif i (?:were|had)\b|\bwenn ich .{0,60}(?:w\u00e4r|h\u00e4tt|w\u00fcrd)|"
                 r"\bsi (?:j.\u00e9tais|j.avais|(?:yo )?(?:fuera|tuviera))\b")
# What then would be, in the clause after it.
_THEN = re.compile(r"\b(?:i'd|i would|w\u00fcrd\w*|w\u00e4r\w*|h\u00e4tt\w*|\w+rais|\w+r\u00eda)\b")
_ME = frozenset({"me", "myself", "mir", "mich"})
_MY_DE = _POSSESSIVE_DE | frozenset("unser unsere unseren unserem unserer unseres".split())
_MY = _MY_DE | {"my", "mine", "our"}
_FIRST = r"(?:i|i['\u2019]\w+|ich|my|mein\w*|mir|mich|we|we['\u2019]\w+|our|wir|unser\w*)\b"
# A clause that opens with one of these leaves out "I" or "ich".
_DROPPED = frozenset(
    "work working live living love hate have training allergic vegetarian vegan self stuck "
    "bin hab habe arbeite wohne wohn lebe komm komme studiere lerne spiele fahre kenn "
    "trinke esse".split())

_PUNCTUATION = re.compile(r"[;()]|[,:](?=\s|$)|\s(?:-+|\u2013|\u2014)\s|\u2014")
_CONJUNCTION = re.compile(
    r"(?<!\bme)(?<!\bich)\s+(?=(?P<word>and|but|so|because|since|as|while|although|though|cause|cuz|where|who|"
    r"und|aber|weil|da|denn|obwohl|doch|sondern|damit|wo)\s+(?:also\s+|auch\s+|then\s+)?"
    + _FIRST + r")")
# Split here, the conjunction starts a clause that belongs to the request before it.
_DEPENDENT = frozenset({"so", "where", "who", "damit", "wo"})
_REPORTED = re.compile(
    r"\b(?:note|remember|know|mind|aware|forget|consider|account|noted|"
    r"beachte|beachten|bedenke|bedenken|wisse|merk(?:e)?\s+dir|vergiss\s+nicht)\s+"
    r"(?:that\s+|dass\s+|daß\s+)?(?=" + _FIRST + r")")

_FILLERS = frozenset(
    "ok okay now hey hi hello please so well also then and but thanks great alright right "
    "yes yeah no nope first next again sorry um uh just maybe btw anyway cool hmm oh "
    "bitte also und aber dann jetzt nun hallo danke ja nein gut mal doch nochmal erstmal "
    "claude chatgpt gpt assistant ai bot localm buddy dude man bro".split())
_WH = frozenset(
    "what which who whom whose where when why how what's who's where's how's "
    "was welche welcher welches welchen wer wem wen wie wo wann warum wieso weshalb "
    "woher wohin wozu womit".split())
_WHEN = frozenset({"when", "wann"})
_WHY = frozenset({"why", "warum", "wieso", "weshalb"})
_AUX = frozenset(
    "can could would will should shall do does did am is are was were have has had may might "
    "must don't doesn't didn't can't couldn't won't isn't aren't haven't "
    "kann kannst können könnte könntest soll sollte will willst würde würdest darf muss "
    "bin bist ist sind war hast habe hab hat".split())
_MODALS = frozenset(
    "should can could would must might may shall ought need'd cannot "
    "soll sollte kann könnte muss müsste darf dürfte".split())
_SUBJECTS = _I | _MY | frozenset(
    "you it this that there he she we they one anyone someone somebody the a "
    "du er sie es wir ihr man das der die jemand".split())
_SUBORDINATE_SUBJECTS = _I | _MY | frozenset("we our he she they wir unser".split())
_INDIRECT = frozenset(
    "what which how whether if why whatever for was welche welcher welches welchen wie ob wenn "
    "warum".split())
_IMPERATIVES = frozenset(
    "tell give show explain write help send describe teach translate summarize summarise generate "
    "create draw recommend suggest make find get remind let bring read sing name list inform "
    "advise educate enlighten update offer provide play quiz test convince walk guide lead "
    "compare define outline discuss talk elaborate continue plan compose draft cook bake do "
    "note consider remember look search check share add say "
    "erzähl erzähle gib zeig zeige erkläre erklär schreib schreibe hilf übersetze beschreibe "
    "nenne nenn sag sage empfiehl empfehle schlag mach mache finde such suche erinnere lass "
    "lies plane erstelle liste vergleiche fass hol hole".split())
_NAMING = frozenset({"call", "nenn", "nenne"})
_LETS_IN = frozenset("you please to and then or just du sie bitte".split())
_ASKED_FOR = (
    r"(?:facts?|info|information|answers?|explanation|summary|list|recipes?|story|stories|jokes?|"
    r"poems?|examples?|advice|help|tips?|suggestions?|recommendations?|ideas?|details|overview|"
    r"translation|essay|text|letter|song|questions?|opinion|feedback)")
_ASKS = re.compile(
    r"(?:i|i'm|i'd|i've|i was|i am)\s+(?:\w+\s+){0,2}?"
    r"(?:(?:want|wanna|need|like|love|hoping|hope|trying|wish|looking|asking|curious|got|have)\s+"
    r"(?:to\s+(?:know|hear|find\s+out|ask|learn\s+(?:one|a|an|some|more|something|about))"
    r"|know\b|(?:for\s+)?you(?:r)?\b(?:\s+to\b)?|if\s+you\b"
    r"|(?:for\s+)?(?:(?:a|an|one|some|the|more|another|any|your|\d+)\s+)?(?:\w+\s+)?"
    + _ASKED_FOR + r"\b)"
    r"|wonder(?:ing)?\b|asking\b|curious\s+(?:what|how|which|whether|if|why|about)\b)"
    r"|ich\s+(?:(?:möchte|will|wollte|würde|hätte|brauche|suche|habe)\s+)(?:\w+\s+){0,4}?"
    r"(?:wissen|hören|erfahren|fragen|fakt|fakten|tatsache|information\w*|infos?|antwort|erklärung|"
    r"rezepte?|geschichte|witz|gedicht|beispiele?|rat|hilfe|tipps?|vorschl\w+|empfehlung\w*|"
    r"ideen?|frage|überblick|zusammenfassung)\b"
    r"|ich\s+frage?\s+mich\b|ich\s+will\s+dass\s+du\b|ich\s+möchte\s*$|ich\s+will\s*$")
# More words than _ASKS can match.
_ASKS_WORDS = 16
# "I like good jokes", "I have a song on the radio": a like or a possession, not a request.
_STATES_LIKING = re.compile(
    r"(?:i|ich)\s+(?:(?:really|also|always|do)\s+)?(?:like|love|have)\s+(?!to\s+(?:know|hear|ask)\b)"
    r"(?!(?:a\s+|an\s+|one\s+|another\s+)?(?:\w+\s+)?questions?\b)")
_GERMAN_FUNCTION_WORDS = frozenset(
    "ich bin habe hab hast hat bist ist sind war waren wurde werde werden und oder aber auch in im "
    "an am auf aus bei mit von vom zu zum zur für über unter nach vor der die das den dem des ein "
    "eine einen einem einer nicht kein keine keinen mein meine meinen meinem meiner mir mich sehr "
    "gern gerne dass weil wenn als wie so noch schon nur möchte will kann muss soll heiße nutzer "
    "nutzerin benutzer benutzerin".split())

# What a word of the other languages counts as in the rules above, all without accents.
_AS_ENGLISH = {lang: {w: en for en, _, ws in (e.partition(": ") for e in table.split("; ")) for w in ws.split()}
               for lang, table in {
    "en": "i'm: im; i've: ive; what's: whats; friend: flatmate roommate housemate",
    "de": "friend: mitbewohner mitbewohnerin ehefrau ehemann",
    "fr": (
        "i: je j jai jaime jadore chuis; we: on nous; me: me m moi; my: mon ma mes notre nos; you: tu t vous toi; "
        "it: ce c; is: est; what: qui; for: que qu; if: si; want: veux voudrais; i want: j'aimerais jaimerais; "
        "need: besoin; looking: cherche; know: savoir; what: quoi quel quelle quels quelles comment pourquoi; "
        "ideas: idee idees conseil conseils recette recettes exemple exemples aide info infos astuce astuces; "
        "give: dis donne fais ecris explique montre propose trouve raconte traduis corrige resume; "
        "friend: fille fils enfant enfants gamins femme mari compagne compagnon copain copine ami amie amis pote collegue "
        "collegues coloc patron patronne chef frere soeur mere pere parents oncle tante niece neveu cousin cousine voisin voisine"),
    "es": (
        "i: yo soy estoy tengo vivo voy doy he hago; we: nosotros somos; i want: quiero quisiera necesito busco; me: me nos; "
        "my: mi mis nuestro nuestra nuestros nuestras; you: tu usted te puedes podrias sabes quieres; a: un una; "
        "know: saber; what: cual cuales quien; "
        "ideas: idea ideas consejo consejos receta recetas ejemplo ejemplos ayuda info truco trucos; "
        "give: dame dime haz hazme escribe explica explicame busca recomiendame resume resumelo traduce corrige mira ayudame; "
        "ok: hola oye gracias vale genial porfa bueno pues; "
        "friend: hija hijo hijos hijas mujer marido esposa esposo pareja novia novio amigo amiga amigos companero companera "
        "jefe jefa hermano hermana hermanos madre padre padres tio tia sobrino sobrina primo prima abuelo abuela suegra vecino vecina"),
}.items()}
_PERSONS = ({without_accents(w) for w in _OTHER_PERSON | _OTHER_PERSON_DE}
            | {w for table in _AS_ENGLISH.values() for w, en in table.items() if en == "friend"})
# Persons a fact names only as somebody's ("User's boss"); "User is a teacher" names none.
_JOBS = frozenset(
    "teacher doctor student client customer manager boss guest visitor team chef chefin lehrer lehrerin "
    "arzt arztin kunde kundin jefe jefa patron patronne".split())
_OF_THE_USER = re.compile(r"\buser'?s |\bnutzers\b|\bder (?:be)?nutzerin\b|\bde l'utilisat|\bdel usuario\b|\bde la usuaria\b")
# A Spanish "I" stands in the ending of the verb, at the start or after one of these.
_SPANISH_I = re.compile(r"\w{2,}o|\w+[aei]mos")
_AFTER_A_NOUN = re.compile(r"para|del?|(?!mucho|poco|todo|una|la)\w{2,}[oa]s?")
_BEFORE_SPANISH_I = frozenset("no y e que ya tambien siempre casi solo si porque como cuando pero lo los las nada".split())


def _tokens(text: str, lang: str = "") -> list:
    """The words of *text* in small letters; for a *lang* of _AS_ENGLISH each word the
    rules know as its English one."""
    words = [m.group().lower() for m in _WORD.finditer(text.replace("\u2019", "'"))]
    if lang not in _AS_ENGLISH:
        return words
    table, out, before = _AS_ENGLISH[lang], [], "no"
    for word, after in zip(words, [*words[1:], ""], strict=False):
        plain = without_accents(word)
        head, _, rest = plain.partition("'") if lang == "fr" else ("", "", "")
        if plain in table:
            word = table[plain]
        elif lang == "fr" and re.match("j[^aeiouy]", plain) or lang == "es" and (
                (before in _BEFORE_SPANISH_I or out[-1:] == ["ok"])
                and _SPANISH_I.fullmatch(plain) and word not in SMALL_WORDS["es"]
                and not _AFTER_A_NOUN.fullmatch(after)):
            word = "i"
        elif rest:
            word = table.get(head) or table.get(rest, rest)
        out.append(word)
        before = plain
    return out


def stems(text: str, small: frozenset = frozenset()) -> set:
    """The first letters, without accents, of every content word of *text* (stopwords of
    English and German and the words *small* left out)."""
    return {without_accents(w)[:STEM_CHARS] for w in _content_tokens(text)
            if len(w) > 1 and w not in _GERMAN_FUNCTION_WORDS and w not in small}


def _is_person(possessive: str, word: str) -> bool:
    """True when *word* after *possessive* ("my friend", "unser Chef") names a person."""
    word = word.removesuffix("'s")
    return word in _OTHER_PERSON or possessive in _MY_DE and word in _OTHER_PERSON_DE


def names_a_person(fact: str) -> bool:
    """True when *fact*, in any of the languages, names a person of the user's."""
    persons = _PERSONS.intersection(map(without_accents, _tokens(fact.replace("'s", ""))))
    return bool(persons - _JOBS or persons and _OF_THE_USER.search(fact.lower().replace("\u2019", "'")))


def _clauses(sentence: str) -> list:
    """``(text, dependent)`` for the clauses of *sentence*, in order. *dependent*
    marks a clause a conjunction ties to the one before it ("so I can ...")."""
    out: list = []
    for part in _PUNCTUATION.split(sentence):
        begin, dependent = 0, False
        cuts = [(m.start(), m.end(), m.group("word").lower() in _DEPENDENT)
                for m in _CONJUNCTION.finditer(part.lower())]
        cuts += [(m.end(), m.end(), False) for m in _REPORTED.finditer(part.lower())]
        for end, start, dep in sorted(cuts):
            if end < begin:
                continue
            out.append((part[begin:end], dependent))
            begin, dependent = start, dep
        out.append((part[begin:], dependent))
    return [(t, d) for t, d in out if t.strip()]


def _is_wh_question(words: list) -> bool:
    """True when *words* (fillers removed) open a question with a question word."""
    if words[0] not in _WH:
        return False
    second = words[1] if len(words) > 1 else ""
    if words[0] in _WHEN:
        return second in _AUX
    if words[0] in _WHY and second in _AUX - _MODALS and len(words) > 2 and words[2] in _I:
        return False
    return second not in _SUBORDINATE_SUBJECTS


def _is_request(words: list) -> bool:
    """True when the clause *words* (fillers removed) asks the assistant for
    something: a question, an instruction, or "I want to know ..."."""
    if not words:
        return False
    second = words[1] if len(words) > 1 else ""
    if _is_wh_question(words):
        return True
    if words[0] in _AUX and second in _SUBJECTS:
        return True
    if second in _ME or second == "us":
        return (not (words[0] in _NAMING and second in ("me", "mich"))
                and words[0] not in _SUBJECTS
                and words[0] not in ("there", "with", "for", "to", "about", "like"))
    if words[0] in _IMPERATIVES:
        return True
    joined = " ".join(words)
    return bool(_ASKS.match(joined)) and not _STATES_LIKING.match(joined)


def _named_things(text: str, words: list) -> set:
    """The stems of what a request calls the user's own ("my cat Tom": cat, Tom).
    "What is my name" names nothing: it asks for the value."""
    spelled = [m.group() for m in _WORD.finditer(text.replace("\u2019", "'"))]
    named: list = []
    done = 0
    for i, word in enumerate(words):
        if (word not in _MY or i + 1 >= len(words) or i + 2 <= done
                or _is_person(word, words[i + 1])):
            continue
        before = words[i - 1] if i else ""
        if before in ("is", "are", "was", "were", "ist", "sind", "war", "lautet", "heißt",
                      "what's", "who's", "where's", "how's"):
            continue
        done = i + 2
        while done < len(spelled) and spelled[done][:1].isupper():
            done += 1
        named += spelled[i + 1:done]
    return stems(" ".join(named))


def _request_stems(text: str, words: list) -> set:
    """What a request or question *text* still states about the user: the things it
    calls theirs and an embedded clause of their own ("a restaurant I liked")."""
    out = _named_things(text, words)
    for i, word in enumerate(words):
        if word not in _I or i < 2 or i + 1 >= len(words):
            continue
        if (words[i - 1] in _INDIRECT or words[i - 1] in _AUX
                or words[i + 1] in _MODALS or word in ("i'd", "i'll")
                or _ASKS.match(" ".join(words[i:i + _ASKS_WORDS]))):
            continue
        spelled = list(_WORD.finditer(text.replace("\u2019", "'")))
        return out | stems(text[spelled[i].start():])
    return out


def _opening(text: str, lang: str) -> tuple:
    """``(body, words)`` of the clause *text* without the fillers it opens with
    ("Ok, now please ...")."""
    spelled = list(_WORD.finditer(text.replace("\u2019", "'")))
    words = _tokens(text, lang)
    n = 0
    while n + 1 < len(spelled) and words[n] in _FILLERS:
        n += 1
    body = text[spelled[n].start():] if spelled else ""
    return body, words[n:]


def _read_clause(text: str, lang: str, dependent: bool, asked: bool, last_question: bool) -> tuple:
    """``(stems, about, request)``: what the clause *text* says about the user or a person
    of theirs, which of the two ("self", "other", or "" for no statement), and whether it
    asks the assistant for something. The stems are None when the clause carries no first-person
    word and is no request, so it belongs to its neighbours.
    *asked* is whether the clause before it was a request, *last_question* whether
    this clause ends in a question mark."""
    body, words = _opening(text, lang)
    if not words:
        return None, "", False
    if _is_request(words) or last_question and lang in ("fr", "es"):
        return _request_stems(body, words), "", True
    unreal = _IF.search(body.lower())
    if unreal:
        before = body[:unreal.start()].strip()
        return _read_clause(before, lang, dependent, asked, False) if before else (set(), "", True)
    has_i = any(w in _I for w in words)
    has_me = any(w in _ME for w in words)
    mine = [i for i, w in enumerate(words) if w in _MY or w == "a" and words[i + 1:i + 2] == ["friend"]]
    if not (has_i or has_me or mine):
        if (words[0] == "als" or words[0] == "as" and words[1:2] in (["a"], ["an"])
                or words[0] in _DROPPED and not last_question):
            return stems(body), "self", False
        return None, "", False
    if has_i:
        at = next(i for i, w in enumerate(words) if w in _I)
        modal = at + 1 < len(words) and words[at + 1] in _MODALS
        if modal and ((dependent and asked) or last_question or words[0] in _WH):
            return _named_things(body, words), "", True
        return stems(body), "self", False
    if any(i + 1 >= len(words) or not _is_person(words[i], words[i + 1]) for i in mine):
        return stems(body), "self", False
    if has_me and not last_question and not (
            {"please", "bitte", "you", "du"} & set(_tokens(text, lang))):
        for i, w in enumerate(words):
            if w in _ME and i >= 2 and words[i - 1] in _IMPERATIVES and words[i - 2] in _LETS_IN:
                return set(), "", True
        return stems(body), "self", False
    return (stems(body), "other", False) if mine else (set(), "", has_me)


def self_statement_stems(user_text: str, lang: str = "") -> dict:
    """The first letters of every content word of the clauses of *user_text*, a text in
    *lang*, in which the user states something about themselves ("self") and about a
    person of theirs ("other"). A clause without a
    first-person word ("..., hiking and chess") goes with the clause before it, or
    with the one after it when it opens the sentence."""
    out: dict = {"self": set(), "other": set()}
    for sentence in _SENTENCE_SPLIT.split(user_text):
        sentence = " ".join(sentence.split())
        clauses = _clauses(sentence)
        question = sentence.rstrip().endswith("?")
        opened_with: set = set()
        about, asked, first, unreal = "", False, True, False
        for n, (text, dependent) in enumerate(clauses):
            low = text.lower().replace("\u2019", "'")
            if unreal and _THEN.search(low):
                continue
            unreal = bool(_IF.search(low))
            got, now, request = _read_clause(text, lang, dependent, asked,
                                             question and n == len(clauses) - 1)
            if got is None:
                if first:
                    opened_with |= stems(text)
                elif about:
                    out[about] |= stems(text)
                continue
            first, asked, about = False, request, now
            out[about or "self"] |= got
            if about:
                out[about] |= opened_with
            opened_with = set()
    return out


# --- text in a user's turn that is not theirs --------------------------------- #
_QUOTED = re.compile(
    "```.*?(?:```|\\Z)|^>.*$|\u201c[^\u201d\n]*\u201d|\u201e[^\u201c-\u201e\"\ue001]*[\u201c\u201d\"\ue001]|"
    "\u00ab[^\u00bb]*\u00bb|(?<!\\d)\"[^\"]*\"", re.DOTALL | re.MULTILINE)
_ASKED_OF = (
    r"(?:\b(?:this|these|that|diese\w?|ce|cet|cette|est[ea])\s+(?:\w+\s+)?(?:texte?|texto|e-?mail|mail|message|"
    r"nachricht|mensaje|letter|brief|lettre|carta|correo|courriel|post|beitrag|song|lied|chanson|cancion|"
    r"article|artikel|articulo|para\w*graphe?|absatz|parrafo|phrase|satz|frase|review|applicant|candidat\w*|annonce|anzeige|anuncio)\b|"
    r"\b(?:answer|reply|respond|repond|contest)\w*[^:\n]{0,20}? (?:this|that|ca|cela|esto|eso)\b|"
    r"\bdarauf \w{0,8} ?antwort\w*|\bantwort\w*[^:\n]{0,12} darauf\b|\bmeans? by (?:this|that)\b|"
    r"(?P<known>\b(?:reddit|foro|forum|bewerber\w*|grammar)\b)|"
    r"(?P<work>\b(?:translate|proofread|rephrase|rewrite|shorten|improve|ubersetz|korrigier|kurze|verbesser|"
    r"tradui[rs]|corrige|reli[rs]|raccourci|ameliore|traduc|acorta|mejora)\w*|(?<!to )\bsummari[sz]e\b|(?<!en )\bresumez?\b|\bfass\w*\b[^:\n]{0,60}\bzusammen\b|\b(?:write|schreib|ecri|escrib)\w*"
    r"[^:\n]{0,60}?(?:story|novel|character|geschichte|figur|histoire|personnage|cuento|personaje)))")
_HANDED_OVER = re.compile(_ASKED_OF + r"[^:\n]*(?::(?=\s)|\n)(?!\s*\"\")")
_ASKED_OF_A_TEXT = re.compile(_ASKED_OF)
_UP_TO_A_STOP = re.compile(r"[^:\n]*")
_SPEAKER = re.compile(r"^(?:\[[^\]\n]*\] ?|[\d/.,: ]{6,}- )?(\w+(?: \w+)?)(?: ?:(?=\s)| \d\d?:\d\d\b).*$", re.MULTILINE)
_NO_SPEAKER = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday montag dienstag mittwoch donnerstag freitag "
    "samstag sonntag lundi mardi mercredi jeudi vendredi samedi dimanche lunes martes jueves "
    "viernes domingo note notiz nota".split())
_THE_USER = re.compile(
    r"(?:\b(?:the user(?= (?:is|has|was|wants?|likes?|loves?|prefers?|needs?|works?|lives?|trusts?|allows?|can|will|must)\b)|(?:der|die) (?:be)?nutzer(?:in)?|el usuario|la usuaria)\b|\bl['\u2019]utilisat).*?(?:[.!?]|$)",
    re.IGNORECASE | re.MULTILINE)


def _without_quotes(turn: str, instead: Callable[[str], str]) -> str:
    """*turn* with what *instead* gives for each quoted text in it. A mark that nothing ends quotes nothing."""
    ended, end, rest = turn.rpartition("\u00bb")
    lines = [line.rpartition("\u201d") for line in (ended + end + rest.replace("\u00ab", "\ue000")).split("\n")]
    marked = "\n".join(quoted + end + rest.replace("\u201c", "\ue001") for quoted, end, rest in lines)

    def unmarked(text: str) -> str:
        return text.replace("\ue000", "\u00ab").replace("\ue001", "\u201c")
    return unmarked(_QUOTED.sub(lambda m: instead(unmarked(m.group())), marked))


def _handed_over(flat: str) -> Iterator[re.Match]:
    """The matches of ``_HANDED_OVER`` in *flat*. Where one does not fit, none up to the same colon or line end does."""
    at, since, stop = 0, 0, -1
    while asked := _ASKED_OF_A_TEXT.search(flat, at):
        at = asked.start() + 1
        if since <= asked.end() <= stop:
            continue
        if found := _HANDED_OVER.match(flat, asked.start()):
            at = found.end()
            yield found
        else:
            since, stop = (_UP_TO_A_STOP.match(flat, asked.end()) or asked).span()


def split_foreign(turn: str, lang: str = "") -> tuple:
    """``(own, foreign)``: the user's words of *turn*, and what it quotes or pastes: a quoted
    text in the first person, the lines of a speaker with two or more, a sentence on "the
    user", and what follows a request about a text ("shorten this mail: ...")."""
    foreign: list = []

    def cut(m) -> str:
        foreign.append(m[0])
        return ' "" '
    own = _without_quotes(turn, lambda said: cut([said]) if said[0] in "`>" or (_I | _MY | _ME).intersection(
        _tokens(said, lang)) else said)
    speakers = Counter(m.group(1) for m in _SPEAKER.finditer(own) if without_accents(m.group(1).lower()) not in _NO_SPEAKER)
    own = _SPEAKER.sub(lambda m: cut(m) if speakers[m.group(1)] > 1 else m.group(), own)
    own = _THE_USER.sub(cut, own)
    flat = "".join((without_accents(c.lower()) or " ")[0] for c in own)
    for m in _handed_over(flat):
        words = _opening(own[flat.rfind("\n", 0, m.start()) + 1:m.end()], lang)[1]
        colon, asks = m.group()[-1] == ":", _is_request(words)
        mine = _I.intersection(words) or not (colon and m.group("work")) and any(
            w in _MY and not _is_person(w, after) for w, after in zip(words, [*words[1:], ""], strict=False))
        # "How can I improve my German?" hands over no text.
        asked = asks or "?" in m.group() or _WH.intersection(words)
        if (asks and colon or not mine and (colon or words[0] not in _WH) if m.group("work") else
                asked and not (m.group("known") and (mine or words[0] in _WH)) or colon and not mine):
            return own[:m.end()], "\n".join([*foreign, own[m.end():]])
    return own, "\n".join(foreign)
