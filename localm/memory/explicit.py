# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit "remember this" requests in a chat message.

A message that asks to remember something ("remember that I love RPGs", "merk dir,
dass ich Kaffee mag") is detected here without a model, so the fact is stored
whether or not the model would have called a tool. Detection is a closed set of
English, German, French and Spanish phrasings: a recollection ("remember when we ...",
"remember to buy milk", "do you remember ...") is not a request to store a fact.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Optional

_GREETING = r"(?:(?:hey|hi|hello|hallo|ok|okay|so|also|and|und)[,!.]?\s+)?"
_ASKING = (
    r"(?:(?:can|could|would|kannst|könntest|würdest)\s+(?:you|du)|(?:können|könnten|würden)\s+sie)\s+(?:bitte\s+|please\s+)?"
)
_LEAD = (
    r"^\s*" + _GREETING + r"(?:" + _ASKING
    + r"|(?:i\s+want|i\s+need|i['\u2019]?d\s+like|i\s+would\s+like)\s+you\s+to\s+|please\s+|bitte\s+)?(?:(?:always|just|also)\s+)?"
)
_EN_VERB = (
    r"(?P<verb>remember|memori[sz]e(?!\s+qu(?:e\b|['\u2019]))|make\s+a\s+note|note\s+down|(?:keep|bear)\s+in\s+mind|"
    r"(?:save|add|store)\s+(?:this\s+)?(?:in|to)\s+(?:your\s+)?memory|"
    r"don['\u2019]?t\s+(?:ever\s+)?forget|do\s+not\s+forget)"
)
_DE_VERB = (
    r"(?P<verb>merk['\u2019]?\s+dir|merke\s+dir|(?:dir|sich)\s+(?:(?:bitte|mal|auch)\s+){0,2}(?:merken|notieren)|merken\s+sie\s+sich|"
    r"ich\s+(?:möchte|will),?\s+dass\s+(?:du\s+dir|sie\s+sich)\s+(?:bitte\s+)?merk(?:st|en)|"
    r"vergiss\s+(?:bitte\s+)?(?:nicht|nie(?:mals)?)|vergessen\s+sie\s+(?:bitte\s+)?(?:nicht|nie(?:mals)?)|"
    r"denk(?:e)?\s+(?:(?:bitte|immer|auch)\s+){0,2}da?ran|"
    r"denken\s+sie\s+(?:bitte\s+)?da?ran|erinnere\s+dich(?:\s+daran|(?=,?\s+dass\b))|behalte?\s+(?:bitte\s+)?im\s+(?:hinter)?kopf|"
    r"schreibe?\s+dir\s+auf|notiere?\s+dir|notieren\s+sie\s+sich|speichere?(?=,?\s+dass\b))"
)
_EN_RE = re.compile(_LEAD + _EN_VERB + r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)
_DE_RE = re.compile(_LEAD + _DE_VERB + r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)
_DE_NEEDS_DASS = ("vergiss", "vergessen", "denk", "denke", "denken", "erinnere")
_ASKED_RE = re.compile(r"^\s*" + _GREETING + _ASKING, re.IGNORECASE)

_FR_POLITE = r"(?:s['\u2019]il\s+(?:te|vous)\s+pla[iî]t|stp|svp|bien)"
_FR_RE = re.compile(
    r"^\s*(?:(?:bonjour|salut|coucou|hey|ok|alors|bon|et)\s?[,!.]?\s+)?(?:" + _FR_POLITE + r",?\s+)?(?:"
    r"(?P<ask>peux[-\s]tu|tu\s+peux|pourrais[-\s]tu|tu\s+pourrais|pouvez[-\s]vous|vous\s+pouvez|pourriez[-\s]vous|"
    r"est[-\s]ce\s+que\s+(?:tu\s+peux|vous\s+pouvez))\s+(?:" + _FR_POLITE + r"\s+)?|"
    r"(?P<wish>je\s+(?:veux|voudrais)|j['\u2019]aimerais)\s+que\s+(?:tu|vous)\s+)?"
    r"(?P<verb>retien(?:s|nes)|reten(?:ez|ir|iez)|souviens[-\s]toi|souvenez[-\s]vous|(?:te|vous)\s+souvenir|"
    r"te\s+souviennes|te\s+rappelles|rappelle[-\s]toi|rappelez[-\s]vous|(?:te|vous)\s+rappeler|"
    r"not(?:e|es|ez|er|iez)(?!\s*:)|pren(?:ds|ez)\s+(?:en\s+)?note|(?:n['\u2019]?\s?)?oublie[sz]?\s+(?:pas|jamais)|ne\s+pas\s+oublier|"
    r"m[eé]moris(?:e|es|ez|er|iez)|gard(?:e|ez)\s+(?:en\s+(?:t[eê]te|m[eé]moire)|[aà]\s+l['\u2019]esprit))"
    r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)
_ES_RE = re.compile(
    r"^\s*[¿¡]*\s*(?:(?:hola|oye|buenas|buenos\s+d[ií]as|vale|bueno|pues|ok|y)\s?[,!.]*\s+[¿¡]*)?"
    r"(?:por\s+favor,?\s+)?(?:"
    r"(?P<ask>puedes|podr[ií]as|puede|podr[ií]a|pueden|podr[ií]an)\s+(?:usted(?:es)?\s+)?(?:por\s+favor\s+)?|"
    r"(?P<wish>quiero|quisiera|necesito|me\s+gustar[ií]a)\s+que\s+(?:usted\s+)?)?"
    r"(?P<verb>recuerd(?:a|e|en|es)|record(?:ad|ar|á|aras|ases)|acu[eé]rd(?:ate|ese|ense)|acord(?:ate|arte|arse)|"
    r"te\s+acuerdes|(?:apunt|anot)(?:a|e|en|ar|es|ad)|tom(?:a|e|ar)\s+nota|"
    r"(?:no|nunca)\s+(?:te\s+|se\s+)?olvid(?:es|e|en|ar)|guarda\s+en\s+tu\s+memoria|memori(?:za|ce|cen|zar|ces)|"
    r"ten(?:er|ga|gan)?\s+(?:en\s+(?:cuenta|mente)|presente))"
    r"(?P<rest>(?=[\s:,]).*)$", re.IGNORECASE | re.DOTALL)

# Words between the remember words and "that" or a colon that say nothing themselves.
_SMALL = (r"(?:bitte|please|also|always|too|just|(?:for|from)\s+(?:later|now(?:\s+on)?|next\s+time|the\s+future)|this|these(?:\s+things)?|"
          r"the\s+following|(?:two|three|\d)\s+things|mal|auch|jetzt|einfach|noch|schon|gut|immer|für\s+(?:später|die\s+Zukunft|das\s+nächste\s+Mal)|"
          r"das|dies|(?:das\s+)?folgende[sn]?(?:\s+Dinge)?|(?:zwei|drei|\d)\s+(?:Dinge|Sachen)|eins)\b")
_CONNECT_RE = re.compile(
    r"^(?:(?:[\s,]*" + _SMALL + r")+(?=[\s,]*(?:that(?![\w'\u2019])|dass\b|daß\b|:))|\s*(?:bitte|please)\b)?\s*(?P<punct>[:,]|-(?=\s))?\s*"
    r"(?:(?P<kw>that(?![\w'\u2019])|tht\b|dass|daß|das(?=\s+(?:ich|wir|mein\w*|unser\w*|er|sie|es)\b)|this(?=\s*:))[\s:,]*)?",
    re.IGNORECASE)
_FR_SMALL = r"(?:" + _FR_POLITE + r"|aussi|toujours|maintenant|pour\s+(?:plus\s+tard|la\s+suite))\b"
_FR_CONNECT_RE = re.compile(
    r"^(?:(?:[\s,]*" + _FR_SMALL + r")+(?=[\s,]*(?:que(?![\w\-])|qu['\u2019]|:))|(?:\s*,?\s*" + _FR_POLITE + r"\b\s*,?)*)\s*"
    r"(?:(?P<kw>que(?![\w\-])|qu['\u2019])[\s:,]*|"
    r"(?:ceci|cela|ça)?(?:\s*,?\s*" + _FR_POLITE + r")?\s*(?P<punct>:)|,)?\s*", re.IGNORECASE)
_ES_SMALL = r"(?:por\s+favor|porfa|bien|también|siempre|ahora|para\s+(?:siempre|luego|después|el\s+futuro|la\s+próxima))\b"
_ES_CONNECT_RE = re.compile(
    r"^(?:(?:[\s,]*" + _ES_SMALL + r")+(?=[\s,]*(?:(?:de\s+)?(?:que|q|k)(?!\w)|:))|(?:\s*,?\s*(?:por\s+favor|porfa|bien)\b\s*,?)*)\s*"
    r"(?:(?P<kw>(?:de\s+)?(?:que|q|k)(?!\w))[\s:,]*|"
    r"(?:esto|eso|lo\s+siguiente)?(?:\s*,?\s*(?:por\s+favor|porfa))?\s*(?P<punct>:)|,)?\s*", re.IGNORECASE)
# Forms that are no request by themselves: a heading or a note ("Retenir : ...", "Apuntes:").
_INFINITIVE_RE = re.compile(
    r"(?:retenir|noter|m[eé]moriser|souvenir|rappeler|recordar|acord\w*r(?:te|se)|apuntar|anotar|memorizar)$|^tomar\s|^tener\s",
    re.IGNORECASE)
_WISHED_RE = re.compile(
    r"(?:retiennes|reteniez|souviennes|rappelles|not(?:es|iez)|m[eé]moris(?:es|iez)|recuerdes|recordaras|recordases|acuerdes|apuntes|anotes|memorices)$", re.IGNORECASE)
# Remember words said to somebody addressed politely, as letters and notices do.
_POLITE_VERB_RE = re.compile(
    r"\bsie\b|ez(?:\s|$|-vous)|^(?:recuerden?|acu[eé]rd(?:ese|ense)|(?:apunt|anot)en?|tome\s|no\s+(?:se\s+)?olviden?$|"
    r"memoricen?|tengan?\s)", re.IGNORECASE)
_TO_THE_READER = {"de": re.compile(r"^(?:Ihr\w*|Sie)\b"), "fr": re.compile(r"^(?:votre|vos|vous)\b", re.IGNORECASE),
                  "es": re.compile(r"^(?:sus?|ustede?s?|pueden?|deben?)\b", re.IGNORECASE)}
_NOTE_POLITELY_RE = re.compile(r"^(?:notez|notiez|(?:apunt|anot)en?)$", re.IGNORECASE)
_SPANISH_NOTE_RE = re.compile(r"^(?:el|los|las|os?|as?|sus?|seus?|suas?|una|uma)\b", re.IGNORECASE)
_FR_NOUN = (r"(?:notre|votre|anniversaire|voiture|affaire|lettre|histoire|chambre|heure|mère|père|frère|"
            r"offre|livre|ordre|titre|lunettes)\b")
_DE_W = r"welch\w*|wohin|woher|weshalb|wieso|wozu|wo(?:mit|für|bei|von|nach|durch|gegen|r(?:über|an|um|auf|aus|in|unter))"
# What follows the remember words when somebody recalls something, plans an errand or asks.
_NO_FACT = {
    "en": re.compile(r"^that['\u2019]|^(?:(?:not|never|always)\s+)?to\b|^(?:when|what|who|whose|whom|which|where|why|how|if|whether|about|"
                     r"(?:me|us)(?!\s+as\b|\s*:))\b",
                     re.IGNORECASE),
    "de": re.compile(r"^(?:wie|was|wann|wo|wer|warum|als|ob|" + _DE_W + r")\b|^(?:[^\s.!?]+\s+){0,8}(?:zu\s+\w+n|\w+zu\w+en)\b",
                     re.IGNORECASE),
    "fr": re.compile(
        r"^(?:(?:de\s+|d['\u2019])(?:(?:ne\s+pas|me|te|lui|leur|y|en)\s+|[mtn]['\u2019])*"
        r"(?:(?!" + _FR_NOUN + r")(?-i:[a-zà-ÿ])\w*(?:er|ir|re)\b|"
        r"(?:(?:les?|la)\s+|l['\u2019])(?!" + _FR_NOUN + r")(?-i:[a-zà-ÿ])\w*(?:er|ir|re)\b(?!\s+(?:de|du|des)\b|\s+d['\u2019]))|"
        r"quand\b|lorsqu|comment\b|o[uù]\b|qui\b|pourquoi\b|"
        r"quel(?:le)?s?\b|ce\s+qu|s[i'\u2019]\b|(?:de\s+)?la\s+fois\b|(?:du|le)\s+jour\b)", re.IGNORECASE),
    "es": re.compile(
        r"^(?:(?:de\s+)?(?:(?:no|siempre|nunca)\s+)?(?:ir|(?-i:[a-zà-ÿ])\w*[aeií]r)(?:me|te|se|nos|l[aeo]s?)*\b|"
        r"cu[aá]ndo\b|c[oó]mo\b|d[oó]nde\b|qu[eé]\b|cu[aá]l(?:es)?\b|"
        r"qui[eé]n\b|si\b|(?:de\s+)?la\s+vez\b|(?:de\s+el|del|el)\s+d[ií]a\b)", re.IGNORECASE)}
# "merk dir, was ich gesagt habe", not "merk dir, wie ich heiße: Ana".
_DE_ASKS_RE = re.compile(
    r"^(?:wie|was|wann|wo|wer|warum|ob|" + _DE_W + r")\b"
    r"(?![^.!?]*(?::\s|\s-\s|,\s+(?:nämlich|und\s+zwar|ich|wir|mein\w*|(?:um|am)\s+\d)\b))", re.IGNORECASE)
# A remember request without anything to save in it ("merk dir das").
_ONLY_THIS_RE = re.compile(
    r"^(?:this|that|it|these|das|dies|es|ceci|cela|ça|[cç]a|esto|eso|lo)?(?:\s+(?:bitte|please|gut))?$", re.IGNORECASE)
# The words a request is made of that names nothing itself ("save that for me please").
_KEEPING = frozenset(
    "remember memorize memorise keep save store note hold forget write bear "
    "merk merke merken speicher speichere speichern behalt behalte behalten notier notiere notieren vergiss vergiß vergessen denk denke "
    "retiens retenez retenir garde gardez garder note notez noter enregistre enregistrer souviens souvenez souvenir oublie oubliez conserve "
    "recuerda recuerde recordar acuérdate acuerdate guarda guárdalo guardalo guárdala guardala apunta apúntalo apuntalo anota anótalo anotalo "
    "tenlo ten memoriza memorízalo olvides olvide".split())
_POINTING = frozenset(
    "this that it these those das dies es dies ça ca ceci cela le la l lo esto eso guárdalo guardalo guárdala guardala apúntalo apuntalo "
    "anótalo anotalo tenlo memorízalo daran dran".split())
_AROUND = frozenset(
    "in mind your ur the my head memory down somewhere please pls can could would you for me us later next time future now from always also "
    "just ok okay thanks thank again well good all everything on to onto of a and too don't dont do not hey "
    "dir dich sich sie du bitte mal auch noch gut alles ab im kopf hinterkopf nicht kannst könntest für später mich mir die zukunft nächste "
    "nächstes mal danke jetzt dann einfach so ja auf ein und "
    "toi te t ta tête tete en mémoire dans s il plaît plait vous stp svp peux tu pourrais pour moi plus tard bien n ne pas tout la de et merci "
    "por favor porfa puedes podrías para luego después mí mi bien todo cuenta mente presente no se te y gracias".split())
_BARE_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019]t\b)?")
_CAN_YOU_RE = re.compile(
    r"^\W*(?:(?:please|hey|ok|bitte)\W+)*(?:can|could|would|will|kannst|könntest|würdest|können|könnten|peux|pourrais|pouvez|pourriez|tu\s+(?:peux|pourrais)|"
    r"puedes|podrías|podr[ií]as)\b", re.IGNORECASE)


def only_asks(text: str) -> bool:
    """True when *text* is made of nothing but the words of a request to remember ("save this for
    me", "speicher bitte mal ab")."""
    words = [w.lower().replace("\u2019", "'") for w in _BARE_WORD_RE.findall(text)]
    if "write" in words and not {"down", "memory", "mind", "head"} & set(words):
        return False                           # "write it again"
    return any(w in _KEEPING for w in words) and all(w in _KEEPING or w in _POINTING or w in _AROUND for w in words)


_CONFIRMING = frozenset(
    "i ve ll will have got noted remembered saved stored sure understood done yes "
    "ich habe hab werde gemerkt notiert gespeichert verstanden klar ja "
    "j ai je vais noté retenu enregistré compris oui he lo anotado guardado apuntado entendido sí claro".split())


def says_nothing(text: str) -> bool:
    """True when *text* holds no word with a content: only words that point, ask to keep something
    or confirm it ("that", "I've got that", "ich habe das notiert")."""
    words = [w.lower() for w in _BARE_WORD_RE.findall(text)]
    return all(w in _KEEPING or w in _POINTING or w in _AROUND or w in _CONFIRMING for w in words)


def only_points(text: str) -> bool:
    """True when *text* asks to remember something and only points at it ("remember that", "garde
    ça en tête", "can you save this for me?"). "Merk dir das nicht" and "remember that?" do not."""
    if len(text) > 120 or not only_asks(text) or "?" in text and not _CAN_YOU_RE.match(text):
        return False
    words = {w.lower().replace("\u2019", "'") for w in _BARE_WORD_RE.findall(text)}
    forget = bool(words & {"forget", "vergiss", "vergiß", "vergessen", "oublie", "oubliez", "olvides", "olvide"})
    no = bool(words & {"not", "don't", "dont", "nicht", "pas", "no"})
    return bool(words & _POINTING) and forget == no


_POINTED_RE = re.compile(r"^(?:this|that|these|those|diese[nsrm]?|cette|cet|ce|ces|est[eao]s?)\s+[^\W\d_]+$", re.IGNORECASE)
_WHAT_I_SAID_RE = re.compile(
    r"^(?:(?:what|everything|all)\s+(?:that\s+)?i(?:['\u2019]ve|\s+have)?\s+(?:just\s+)?(?:said|told\s+you|wrote|written)|"
    r"(?:alles,?\s+)?was\s+ich\s+(?:(?:dir|gerade|eben|vorhin)\s+)*(?:gesagt|geschrieben|erzählt)\s+habe?|"
    r"(?:de\s+)?(?:tout\s+)?ce\s+que\s+je\s+(?:viens\s+de\s+(?:te\s+)?(?:dire|écrire)|t['\u2019]ai\s+dit|(?:vous\s+)?ai\s+dit)|"
    r"(?:todo\s+)?lo\s+que\s+(?:te\s+)?(?:dije|he\s+dicho|acabo\s+de\s+decir(?:te)?|escribí))"
    r"(?:\s+(?:about|over|über|zu|sur|sobre)\s+.{1,60})?(?:\s+(?:bitte|please|before|earlier|gerade|eben))?$", re.IGNORECASE)
_FIRST_PERSON_RE = re.compile(
    r"^(?:i|i'm|i\u2019m|i've|i'll|i'd|my|me|we|we're|our|mine|ich|mein\w*|meine\w*|wir|unser\w*)\b",
    re.IGNORECASE)
# "Remember your seat belt": said to a reader.
_YOUR_RE = re.compile(r"^(?:your?|yours)\b", re.IGNORECASE)
_RECOLLECTION_RE = re.compile(
    r"^(?:time|day|night|moment|one\s+time|summer|winter|trip|conversation|chat)\b",
    re.IGNORECASE)
_ADDRESSES_ASSISTANT = {
    "en": re.compile(r"^(?:you|du)\b", re.IGNORECASE), "de": re.compile(r"^(?:you|du)\b", re.IGNORECASE),
    "fr": re.compile(r"^(?:(?:tu|vous)\b|t['\u2019])", re.IGNORECASE),
    "es": re.compile(r"^(?:(?:no|siempre|nunca|ya)\s+)?(?:tú|usted|vos|eres|estás|tienes|debes|"
                     r"puedes|vas\s+a|sabes|hablas|respondes|te)\b", re.IGNORECASE)}
_ES_FIRST_PERSON_RE = re.compile(
    r"^(?:(?:no|siempre|nunca|ya)\s+)?(?:yo|me|mis?|nos|nuestr[oa]s?|soy|somos|estoy|tengo|tenemos|vivo|vivimos|trabajo|"
    r"prefiero|quiero|necesito|uso|hablo|como|bebo|tomo|odio|nac[ií])\b", re.IGNORECASE)
_FR_FIRST_PERSON_RE = re.compile(r"^(?:je|mon|ma|mes|moi|nous|notre|nos|on)\b|^j['\u2019]", re.IGNORECASE)
_THANKS = (r"(?:s['\u2019]il\s+(?:te|vous)\s+pla[iî]t|merci(?:\s+(?:beaucoup|bien))?|por\s+favor|porfa|(?:muchas\s+)?gracias|"
           r"(?:many\s+)?thanks|thank\s+you|thx|pl(?:ease|s|z)|danke(?:\s+(?:dir|schön))?|bitte|stp|svp)")
_POLITE_END_RE = re.compile(
    r"(?:[,.!]\s*" + _THANKS + r"|(?<!\bsay)(?<!\bsays)(?<!\bis)(?<!\band)(?<!\bund)(?<!\bet)(?<!\sy)(?<!\bou)(?<!\bor)(?<!\boder)(?<!\bnie)"
    r"(?<!\bheißt)(?<!\bsagt)(?<!\bsage)(?<!\bdit)(?<!\bdis)(?<!\bjamais)(?<!\bdice)(?<!\bdigo)(?<!\bword)(?<!\bfor)\s+"
    r"(?:s['\u2019]il\s+(?:te|vous)\s+pla[iî]t|por\s+favor|porfa|thanks|thx|please|pls|danke|bitte|stp|svp))$", re.IGNORECASE)
# ", ok?" at the end of a request.
_TAG_RE = re.compile(
    r"(?:,\s*[¿]?(?:ok(?:ay)?|right|yes|alright|ja|gut|klar|verstanden|oui|d['\u2019]accord|compris|vale|sí|de\s+acuerdo|entendido)|\s+ok(?:ay)?)\s*\?$",
    re.IGNORECASE)
# "Can you remember my wife is called Anna?"
_OWN_SENTENCE_RE = re.compile(
    r"^(?:i|i['\u2019]?m|we|ich|wir)\s|^(?:my|our|mein\w*|unser\w*)\s+(?:\w+\s+){1,3}(?:is|are|has|have|likes?|loves?|hates?|lives?|works?|"
    r"ist|sind|hat|haben|mag|heißt|heißen|wohnt|arbeitet)\s", re.IGNORECASE)
# "your name is Bob": a role for the model.
_ROLE_RE = re.compile(
    r"^(?:your|deine?|ton|ta|tu)\s+(?:new\s+|neuer?\s+)?(?:name|job|role|task|purpose|goal|aufgabe|rolle|nom|prénom|rôle|tâche|nombre|papel|rol|tarea|trabajo)\b", re.IGNORECASE)
# "where I live: Oslo".
_ANSWERED_RE = re.compile(
    r"^(?:when|what|who|where|how|wie|was|wann|wo|wer|quand|comment|o[uù]|qui|ce\s+qu\w*|(?:du|le)\s+jour|cu[aá]ndo|c[oó]mo|d[oó]nde|qui[eé]n|"
    r"lo\s+que|(?:de\s+el|del|el)\s+d[ií]a)\b(?!\s+to\b)(?![^:]*\b(?:you|du|tu)\b)[^.!?:]*:\s*\S", re.IGNORECASE)
# "Vergiss nicht, ich fahre zu Weihnachten nach Wien" is no errand.
_DE_CLAUSE_RE = re.compile(r"^(?:ich|wir)\s|^\w+\s+(?:ist|sind|war|hat|haben|geht|kommt|fährt|wohnt|arbeitet|muss|kann|will)\s", re.IGNORECASE)
# A task joined to the fact with "and" or a comma.
_JOIN_RE = re.compile(r",?\s+(?:and|und|et|y)\s+|,\s+", re.IGNORECASE)
_JOINED_TASK = {
    "en": re.compile(r"(?:(?:then|now|so|please)\s+)*(?:(?:give|tell|show|write|draw|make|help|find|suggest|recommend)\s+(?:me|us)|"
                     r"(?:suggest|recommend)\s+(?:an?|some|\d+)|(?:can|could)\s+you)\b", re.IGNORECASE),
    "de": re.compile(r"(?:(?:dann|jetzt|nun|bitte)\s+)*(?:(?:gib|schreib|erklär|nenn|zeig|mach|sag|such|hilf|empfiehl|erstell|erzähl)\s+(?:mir|uns)\b|"
                     r"(?:kannst|könntest)\s+du\b|(?:mir|uns)\s.*\b(?:geben|schreiben|nennen|zeigen|machen|erstellen|empfehlen|vorschlagen)\?$)",
                     re.IGNORECASE),
    "fr": re.compile(r"(?:(?:puis|maintenant|alors)\s+)*[a-zà-ÿ]+-(?:moi|nous)\b", re.IGNORECASE),
    "es": re.compile(r"(?:(?:luego|ahora|después)\s+)*(?:dame|dime|danos|(?:expl[ií]ca|escr[ií]be|mu[eé]stra|prop[oó]n|haz|ay[uú]da|"
                     r"cu[eé]nta|b[uú]sca|sug[ií]ere|recomi[eé]nda)(?:me|nos))\b", re.IGNORECASE)}
_ONE_SUBJECT_RE = re.compile(
    r"^(?:i|i['\u2019]?\w+)\s(?!.*\b(?:who|they|people)\b)|^(?:my|our|the)\s+(?:[\w-]+\s+){1,3}(?:is|was|has|likes|loves|hates|lives|works)\b", re.IGNORECASE)


def _joined_task_off(sentence: str, lang: str) -> str:
    """*sentence* without a task joined to it ("I'm vegan and give me a recipe")."""
    for m in _JOIN_RE.finditer(sentence):
        if _JOINED_TASK[lang].match(sentence, m.end()) and (lang != "en" or _ONE_SUBJECT_RE.match(sentence)):
            return sentence[:m.start()]
    return sentence


# What makes the words behind the remember words a sentence of its own.
_SENTENCE = {
    "en": re.compile(
        r"^(?:i|i['\u2019]\w+|im|ive|dont|we|we['\u2019]\w+|(?:it|he|she|there|they)['\u2019]\w+)\b|"
        r"(?<!\bthe\s)(?<!\ba\s)(?<!\ban\s)\b(?:is|are|was|were|am|has|have|had|will|can|must|should|needs?|wants?|"
        r"likes?|loves?|hates?|prefers?|lives?|works?|starts?|ends?|opens?|closes?|costs?|goes|takes|drives|speaks|comes|"
        r"plays|eats|drinks|called|\w+n['\u2019]t)\b|"
        r"^(?:my|our)\s+[\w-]+['\u2019]s\s+(?:(?-i:[A-Z])|an?\b|the\b|not\b|in\b|on\b|at\b)|"
        r"^(?:my|our)\s+(?:[\w-]+\s+){1,3}(?:[a-z]{2,}(?:ed|[^s\W]s)|got|went|came|left|took|bought|sold|lost|won|broke|began|"
        r"gave|made|met|said|found|became|ran|fell|kept|quit|go|eat|drink|speak|play|come)\s+\S", re.IGNORECASE),
    "de": re.compile(
        r"^(?:ich|wir|es|er)\b|\b(?:ist|sind|war|waren|bin|hat|haben|habe|hatten?|hei(?:ß|ss)(?:t|en?)|mag|muss|kann|will|soll|darf|"
        r"wird|wohnt|arbeitet|kommt|geht|fährt|spielt|isst|trinkt|kostet|beginnt|endet|gehört)\b|"
        r"^(?:mein|unser)e?\s+(?:[\w-]+\s+){1,3}(?!(?:mit|seit|nicht|heute|laut|erst|bitte|gegen|neben|zwischen|wegen|morgen)\b)"
        r"(?-i:[a-zäöü]\w+(?:t|te|ten|en|ern|eln))\s+\S", re.IGNORECASE),
    "fr": re.compile(
        r"^(?:je|nous|on|il|elle|c['\u2019]est)\b|^j['\u2019]|^(?!de\b|d['\u2019]|du\b|des\b)[^,:]*\s(?:est|c['\u2019]est|sont|était|a|ont|"
        r"aime|habite|travaille|s['\u2019]appelle(?:nt)?)\b",
        re.IGNORECASE),
    "es": re.compile(
        r"^(?:(?:no|siempre|nunca|ya)\s+)?(?:yo|me|nos|soy|somos|estoy|tengo|tenemos|vivo|vivimos|trabajo|prefiero|quiero|"
        r"necesito|uso|hablo|odio|nac[ií])\b|^(?!de\b|del\b)[^,:]*\s(?:es|son|está|están|era|tiene|tienen|tengo|vive|viven|"
        r"trabaja|se\s+llaman?)\b", re.IGNORECASE)}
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
# The same for French and Spanish, and words that refer back to the chat.
_ROMANCE_TASK_ON_IT = (
    r"(?:(?:corrige|traduis|explique|résume|améliore|répare|réécris|modifie|vérifie|analyse|complète|continue|supprime|change)"
    r"-(?:le|la|les)|(?:trad[uú]ce|corr[ií]ge|expl[ií]ca|res[uú]me|arr[eé]gla|mej[oó]ra|reescr[ií]be|rev[ií]sa|anal[ií]za|"
    r"c[aá]mbia|b[oó]rra|compl[eé]ta|contin[uú]a)(?:me)?l[oa]s?)\b")
_ROMANCE_TASK_RE = re.compile(
    r"\b(?:et|puis|y|e|luego)\s+" + _ROMANCE_TASK_ON_IT + r"|\bci-dessus\b|\btu\s+as\s+(?:écrit|dit|envoyé)\b|"
    r"\bde\s+arriba\b|\bme\s+(?:dijiste|escribiste|enviaste)\b", re.IGNORECASE)
_ROMANCE_NEXT_RE = re.compile(r"^\s*(?:(?:et|puis|maintenant|y|luego|ahora)\s+)?" + _ROMANCE_TASK_ON_IT, re.IGNORECASE)
_LINE_BREAKS_RE = re.compile("\r\n|[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028]")
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
_PARAGRAPH_RE = re.compile("\\n[\\s\u200b-\u200d\u2060\ufeff]*\\n")
_TERMINATOR_RE = re.compile(r"(?<![.!?])[.!?]+(?=\s|$)")
_ABBREVIATIONS = frozenset((
    "e.g i.e z.b d.h u.a z.t v.a u.s.w etc vs bzw usw ca inc ltd co corp dr mr mrs ms "
    "prof st jr sr nr tel str evtl ggf bspw approx no mme mlle p.ex env bd sra srta dra ud uds p.ej avda núm pág aprox fig med inkl exkl").split())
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
    r"(?:schreibe?|erstelle?)\s+(?:mir|uns|eine?n?)|(?:mache?|gib|zeige?|nenne?|sage?|suche?|hilf)\s+(?:mir|uns)|"
    r"(?:peux|pourrais)-tu|(?:pouvez|pourriez)-vous|(?:puedes|podr[ií]as)|"
    + _ROMANCE_TASK_ON_IT + r"|traduis\s+en|"
    r"(?:explique|traduis|résume|corrige|écris|donne|montre|propose|fais|aide|dis|raconte|cherche|rédige|réponds|répare)"
    r"(?:-moi|-nous|\s+(?:moi|nous|les?|la|une?|des|ce|cette|mon|ma|mes))|"
    r"(?:expl[ií]ca|escr[ií]be|mu[eé]stra|prop[oó]n|haz|ay[uú]da|cu[eé]nta|b[uú]sca|trad[uú]ce|corr[ií]ge|res[uú]me|red[aá]cta|añ[aá]de)(?:me|nos)|(?:dame|dime|danos|dinos)|"
    r"redacta\s+(?:una?|el|la|este|esta)|añ[aá]del[oa]s?|"
    r"(?:explica|traduce|resume|corrige|escribe|busca|haz)\s+(?:el|la|los|las|una?|este|esta|esto|mi|mis)"
    r")\b", re.IGNORECASE)
# A question that only asks whether the request was understood; what follows still counts.
_CHECKING_RE = re.compile(
    r"^(?:ok|okay|right|clear|got\s+it|got\s+that|understood|is\s+that\s+(?:clear|ok|okay)|"
    r"verstanden|klar|alles\s+klar|ist\s+das\s+(?:klar|okay|ok)|(?:c['\u2019]est\s+)?(?:clair|compris|bon)|d['\u2019]accord|"
    r"[¿]?(?:entendido|está\s+claro|vale|de\s+acuerdo))\s*\?$", re.IGNORECASE)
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
    r"merke?\s+(?:dir\s+(?:das|es)|es\s+dir)(?:\s+(?:gut|bitte))?|vergiss\s+(?:das|es)\s+(?:bitte\s+)?nicht|"
    r"merci\b.*|(?:cordialement|bises|atentamente|un\s+abrazo)(?:,?\s+\w+){0,3}|bonne\s+(?:journée|soirée|nuit)|à\s+(?:bientôt|demain|plus)|au\s+revoir|"
    r"ne\s+l['\u2019]oublie[sz]?\s+pas|¡?(?:muchas\s+)?gracias\b.*|(?:un\s+)?saludos?(?:,?\s+\w+){0,3}|hasta\s+(?:luego|pronto|mañana)|"
    r"¡?buenas\s+noches|adi[oó]s|no\s+lo\s+olvid(?:es|e)"
    r")[\s.!,)(:;-]*$", re.IGNORECASE)
_MONTH_RE = re.compile(
    r"(?:januar|j\u00e4nner|februar|m\u00e4rz|april|mai|juni|juli|august|september|oktober|november|dezember)\b",
    re.IGNORECASE)
# "M. Dupont", "Me. Martin", "EE. UU."; "3 av. Foch", "n. 5".
_TITLE_RE = re.compile(r"(?:^|[\s'\u2019])(?:MM?|Me|Pr|Ma|Fco|EE)$")
# "im 3. Stock", "J. Smith" and "z. B.", "3 janv. 1980", "Mag. Huber".
_ORDINAL_RE = re.compile(r"(?:^|\s)(?:im|(?<!\bi )am|zum|vom|beim|den|dem|der|die|das|(?:mein|dein|sein|ihr|unser|ein)e[nrms]?|jede[nrms]?|\d{1,2}\.)\s\d{1,2}$", re.IGNORECASE)
_INITIAL_RE = re.compile(r"(?:^|[\s'\u2019])[^\W\d_]$")
_SHORT_MONTH_RE = re.compile(
    r"(?:^|\s)(\d{1,2}\.?\s)?(?:jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|jän|mrz|okt|dez|janv|févr|avr|juil|déc|ene|abr|ago|dic)$", re.IGNORECASE)
_SHORT_TITLE_RE = re.compile(r"(?:^|\s)(?:Hr|Fr|Mag|Ing|Dipl|Dña|Lt|Rev|Sgt|Capt|Gen)$")
_OPENS_SENTENCE_RE = re.compile(
    r"(?:I|My|We|Our|He|She|It|They|The|This|That|You|Ich|Mein\w*|Wir|Unser\w*|Er|Sie|Es|Das|Der|Die|Du|Je|J['\u2019]|Mon|Ma|Nous|Il|Elle|Le|La|"
    r"Yo|Mi|El|Ella|Los|Las|Soy|Tengo|And|But|Und|Aber|Et|Mais|Y|Pero)\b")
# A question that starts with a small letter.
_ASKS_NEXT_RE = re.compile(r"(?:what|how|why|who|where|when|was|wie|warum|wer|wo|wann)\b[^.!?]*\?", re.IGNORECASE)
_AVENUE_RE = re.compile(r"(?:^|\s)(?:av|n)$", re.IGNORECASE)
_DAY_RE = re.compile(r"(?:^|\s)\d{1,2}$")
_FACT_END = ".!?,;: "
_MAX_BEFORE_CHARS = 300        # of what "remember that" at the end of a message takes in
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
    r"nachricht|brief|artikel|seite|webseite|kommentar|zitat|notiz|"
    r"écrit|écrivait|dit|disait|répond|répondu|demande|demandé|envoyé|lettre|courriel|"
    r"escribió|escribe|dijo|dice|respondió|preguntó|envió|mensaje|carta|correo|artículo)")
_INTRODUCES_RE = re.compile(
    r"\b" + _SOURCE + r"\b[^:]*:(?:\s|$)"
    r"|\b" + _SOURCE + r"\b.*\b(?:this|the\s+following|that|das|dies|dieses|folgendes)\s*[.!]*$"
    r"|\b(?:below|the\s+following|as\s+follows|forwarded|pasted|copied|"
    r"unten|folgende[nmrs]?|weitergeleitet\w*|kopiert\w*|ci-dessous|suivante?s?|siguientes?)\b",
    re.IGNORECASE)
_COURTESY_RE = re.compile(
    r"^\s*(?:thanks(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+you(?:\s+(?:so|very)\s+much)?|"
    r"thx|cheers|great|perfect|ok(?:ay)?|danke(?:\s+(?:dir|schön|sehr))?|vielen\s+dank|"
    r"super|prima|gut|merci(?:\s+(?:beaucoup|bien))?|parfait|¡?(?:muchas\s+)?gracias|perfecto|genial)[ \t]*(?:[.!,]+|\n)\s*", re.IGNORECASE)
# What a message opens with before the request: "Good morning!", "Hi there,", "By the way,".
_OPENING_RE = re.compile(
    r"^\s*(?:(?:(?:hey|hi|hello|hallo|good\s+(?:morning|evening|afternoon)|guten\s+(?:morgen|tag|abend)|servus|moin|bonjour|bonsoir|salut|"
    r"hola|buenas(?:\s+(?:tardes|noches))?|buenos\s+d[ií]as)(?:\s+(?:there|localm))?|localm|yes|ja|oui|sí|by\s+the\s+way|btw|übrigens|"
    r"au\s+fait|por\s+cierto|merci|danke|thanks|gracias)\s?[,.!]+\s*|(?:hey|hi|hello|hallo|bonjour|salut|hola)\s+localm\s+|(?:pls|plz|porfa)\s+)", re.IGNORECASE)
# A line that ends in a colon, and the list below it.
_LIST_RE = re.compile(r"([^\n]{3,80}:) ?\n((?:(?:[-*+\u2022]|\d{1,2}[.)]) [^\n]+(?:\n|$))+)")


def _without_opening(text: str) -> str:
    """*text* without greetings and thanks when a request follows them."""
    left = text
    for _ in range(4):
        if _opens_request(left):
            return left
        got = _OPENING_RE.match(left) or _COURTESY_RE.match(left)
        if got is None:
            break
        left = left[got.end():]
    return left if _opens_request(left) else text


def _list_spread(text: str) -> str:
    """*text* with a list behind the remember words ("Remember:\\n1. I like tea") as one request a line."""
    m = _LIST_RE.match(text)
    if m is None:
        return text
    asked = next(filter(None, (rx.match(m.group(1)) for rx in (_EN_RE, _DE_RE, _FR_RE, _ES_RE))), None)
    if asked is None:
        return text
    connect = {_FR_RE: _FR_CONNECT_RE, _ES_RE: _ES_CONNECT_RE}.get(asked.re, _CONNECT_RE).match(asked.group("rest"))
    if connect is None or connect.end() < len(asked.group("rest")):              # "Remember that my hobbies are:"
        return text
    items = [re.sub(r"^\S+ ", "", line).rstrip(".; ") for line in m.group(2).strip().split("\n")]
    if any(len(list(_sentences(item))) != 1 for item in items):
        return text
    return "\n".join(f"{asked.group('verb')}: {item}" + ("" if item.endswith(("!", "?")) else ".") for item in items) + "\n" + text[m.end():]


_LETTER_OPENING_RE = re.compile(r"^\s*(?:hey|hi|hello|hallo|bonjour|salut|hola)\b", re.IGNORECASE)
_QUOTE_PAIRS = (("\u201c", "\u201d"), ("\u201e", "\u201c"), ("\u00ab", "\u00bb"))


_W = r"[^\W\d_]+"
_DIGIT_RE = re.compile(r"\d")
# "meinen Namen: Tom": a value and what it is.
_VALUE_RE = re.compile(r"[^:.!?\d]{2,60}:\s+\S")
# Something to go by where no sentence stands: a number, a value behind a colon, "me as Tom",
# "wo ich wohne, ich wohne in Wien".
_NAMED_RE = re.compile(r"\d|:\s*\S|^(?:me|us)\s+as\b|,\s+(?:ich|wir|nämlich|und\s+zwar)\b", re.IGNORECASE)
# "Merk dir das nicht", "remember nothing about me".
_NOTHING_RE = {
    "en": re.compile(r"^(?:nothing\b|none\s+of\s+(?:this|that|it|these|those)\b|not\s+(?:this|that|it|any\w*)\b)", re.IGNORECASE),
    "de": re.compile(r"^(?:(?:(?:das|dies\w*|es)(?:\s+alles)?|mein\w*\s+\w+|davon|hiervon|bloß|ja|lieber|bitte|gar|überhaupt|auch|jetzt)\s+)*"
                     r"nichts?\b", re.IGNORECASE),
    "fr": re.compile(r"^(?:rien\b|pas\s+(?:ça|cela|ceci|que)\b)", re.IGNORECASE),
    "es": re.compile(r"^(?:nada|ning[uú]n\w*)\b", re.IGNORECASE)}
# Words that only point at something in the chat ("remember the rules"); the whole request matches.
_POINTS_RE = {
    "en": re.compile(
        r"^(?:(?:all\s+(?:of\s+)?)?(?:this|that|these|those|it)(?:\s+" + _W + r"){0,2}?|everything|all|"
        r"(?:all\s+)?(?:the|my|your|our)\s+(?:(?:last|previous|first|second|third|next|above|whole|entire|earlier)\s+)?"
        r"(?:rules?|format|instructions?|conversation|chat|discussion|questions?|messages?|text|answers?|repl(?:y|ies)|list|prompt|context)|"
        r"(?:previous|past|earlier)\s+(?:messages|chats|conversations)|(?:the\s+)?following(?:\s+" + _W + r"){0,2}|(?:everything|anything|all|(?:all\s+)?the(?:\s+" + _W + r"){1,3})\s+(?:that\s+|which\s+)?(?:"
        r"i\s+(?:just\s+|have\s+)?(?:(?:gave|told|sent|showed|asked|given|shown)\s+you|said|wrote|mentioned|pasted|posted)|"
        r"you\s+(?:just\s+)?(?:gave|told|sent|showed|said|wrote|made|suggested)|we\s+(?:just\s+)?(?:discussed|said|agreed\s+on|talked\s+about))(?:\s+(?:me|us))?)"
        r"(?:\s+(?:above|below|so\s+far|please|earlier|before|yesterday|today|for\s+(?:later|(?:the\s+)?(?:future|next\s+time))|from\s+(?:now\s+on|above|earlier|yesterday)))*$",
        re.IGNORECASE),
    "de": re.compile(
        r"^(?:(?:das|dies|dieses|es|alles)(?:\s+(?:alles|hier|das))?|dies\w*(?:\s+" + _W + r"){1,2}?|folgende\w*(?:\s+" + _W + r"){0,2}|"
        r"(?:die|das|den|meine?n?|deine?n?|unsere?n?)\s+(?:(?:letzt|vorig|vorherig|erst|zweit|obig|folgend|ganz)\w*\s+)?"
        r"(?:regeln?|format|anweisung(?:en)?|gespräch|unterhaltung|chat|fragen?|nachricht(?:en)?|text|antwort(?:en)?|liste|kontext)|"
        r"(?:alles|d(?:ie|as|en)\s+" + _W + r"),?\s+(?:was|d(?:ie|as|en))\s+(?:ich|du|wir)\s+(?:[^\s:]+\s+){0,3}?"
        r"(?:gesagt|geschrieben|genannt|gegeben|geschickt|gezeigt|besprochen)\s+(?:habe?|hast|haben))"
        r"(?:\s+(?:oben|bitte|gut|von\s+(?:oben|vorhin|gestern)|für\s+(?:später|(?:das\s+)?nächste\w*\s+mal|die\s+zukunft)))*$", re.IGNORECASE),
    "fr": re.compile(
        r"^(?:de\s+|d['\u2019])?(?:(?:tout\s+)?(?:ceci|cela|ça)|tout|(?:tout\s+)?ce\s+(?:que|qu['\u2019]|dont)[^:\d]*|"
        r"(?:ce|cet|cette|ces)(?:\s+" + _W + r"){1,2}?|(?:du|des|les?|la|l['\u2019]|notre|nos|mon|ma|mes)\s*"
        r"(?:(?:derni|premi)\w+\s+)?(?:règles?|format|consignes?|instructions?|conversations?|discussion|questions?|messages?|textes?|réponses?|liste|contexte))"
        r"(?:\s+(?:suivant|précédent)\w*|\s+(?:ci-dessus|stp|svp)|\s+pour\s+(?:plus\s+tard|la\s+suite|la\s+prochaine\s+fois))*$", re.IGNORECASE),
    "es": re.compile(
        r"^(?:de\s+)?(?:(?:todo\s+)?(?:esto|eso)|todo|(?:todo\s+)?lo\s+que\s+(?:te|me|he|has|hemos|acab\w+|dije|escribí)\b[^:\d]*|lo\s+(?:siguiente|anterior)|"
        r"est[ea]s?(?:\s+" + _W + r"){1,2}?|(?:el|las?|los|mis?|nuestra)\s+(?:(?:últim|primer|segund)\w*\s+)?"
        r"(?:reglas?|formato|instrucci(?:ón|ones)|conversaci(?:ón|ones)|preguntas?|mensajes?|textos?|respuestas?|lista|contexto))"
        r"(?:\s+(?:siguiente|anterior)\w*|\s+de\s+arriba|\s+para\s+(?:luego|después|más\s+tarde|la\s+próxima\s+vez))*$", re.IGNORECASE)}
# "Don't forget the imports": a part of the work at hand.
_PART_RE = re.compile(
    r"^(?:(?:don['\u2019]?t|do\s+not)\s+(?:ever\s+)?forget\s+the|vergiss\s+(?:bitte\s+)?nicht\s+(?:die|das|den)|(?:n['\u2019]?\s?)?oublie[sz]?\s+pas\s+(?:les?|la|l['\u2019])|"
    r"no\s+(?:te\s+)?olvides\s+(?:el|la|los|las))\s*[^\W\d_]+$", re.IGNORECASE)
# "Can you remember my name": asks what LocaLM knows.
_KNOWN_RE = re.compile(
    r"^(?:my|our|mein\w*|mon|ma|mes|mis?)\s+(?:names?|age|birthday|namen?|alter|geburtstag|nom|prénom|âge|anniversaire|nombre|edad|cumpleaños)$",
    re.IGNORECASE)
_ABLE_RE = re.compile(r"^(?:remember|memori|dir\s+merken|souvenir|(?:te|vous)\s+(?:souvenir|rappeler)|retenir|m[eé]moriser|recordar|acord|memorizar)", re.IGNORECASE)
_PLEASE_RE = re.compile(r"\b(?:please|bitte|pla[iî]t|stp|svp|por\s+favor)\b", re.IGNORECASE)
# "Keep in mind this is a formal letter", "... when you write the plan": about the text at hand.
_THIS_TEXT_RE = re.compile(
    r"\b(?:when|while|before|as)\s+you\s+\w+|^(?:this|these)\s+(?:is|are|was|were)\b(?!.*\d)", re.IGNORECASE)
# "Remember the days we spent at the lake", "remember last week we were talking about ...".
_RECALLS_RE = re.compile(
    r"^(?:(?:the|those|all\s+the)\s+(?:" + _W + r"\s+){0,2}?(?:times?|days|nights?|moments?|summers?|day)(?:$|\s+(?:when|where|i|we|you|they)\b)|"
    r"(?:yesterday|earlier|last\s+" + _W + r"|the\s+other\s+day)\b,?\s+(?:when\b|we\s+(?:were\s+talking|talked|discussed|spoke|chatted)|"
    r"i\s+(?:asked|told)\s+you)|those\b.*\b(?:was|were)\b)(?!.*\d)", re.IGNORECASE)
# "From now on you ...", "all answers must ...", and an order how to answer.
_FROM_NOW_RE = {
    "en": re.compile(r"^(?:(?:from\s+now\s+on|in\s+(?:this|our)\s+(?:chat|conversation)),?\s+(?:please\s+)?(?:you\b|(?:only\s+|always\s+)?(?:answer|reply|respond|speak)\b)|"
                     r"(?:when(?:ever)?|if|every\s+time|each\s+time)\b.*\byou\s+(?:should|must|will|have\s+to|need\s+to|always|never|only|answer|reply)\b|"
                     r"(?:all|every|each|any|your)\s+(?:answers?|repl(?:y|ies)|responses?|outputs?)\b.*\b(?:must|should|ha(?:ve|s)\s+to|needs?)\b)", re.IGNORECASE),
    "de": re.compile(r"^(?:(?:ab\s+(?:jetzt|sofort|nun|heute)|von\s+(?:jetzt|nun)\s+an|in\s+diesem\s+(?:chat|gespräch)|(?:immer\s+)?wenn|falls)\b.*\bdu\b|"
                     r"(?:alle|deine)\s+antworten\b.*\b(?:sollen|müssen)\b)", re.IGNORECASE),
    "fr": re.compile(r"^(?:(?:désormais|dorénavant|à\s+partir\s+de\s+maintenant|dans\s+cette\s+conversation|quand|si|chaque\s+fois)\b.*\b(?:tu|vous)\b|"
                     r"toutes\s+(?:les|tes)\s+réponses\b.*\bdoivent\b)", re.IGNORECASE),
    "es": re.compile(r"^(?:(?:(?:a\s+partir\s+de|desde)\s+ahora|en\s+est[ea]\s+(?:chat|conversación)),?\s+(?:(?:siempre|solo|sólo|no|me|tú)\s+)*"
                     r"(?:(?:respond|contest|habl|escrib|us|utiliz|actú)\w*[aeá]s|eres|debes|tienes\s+que)\b|todas\s+(?:las|tus)\s+respuestas\b.*\bdeben\b)", re.IGNORECASE)}
_HOW_TO_ANSWER_RE = {
    "en": re.compile(
        r"^(?:(?:please|always|never|only|just|do\s+not|don['\u2019]t)\s+)*(?:(?:answer|reply|respond|speak|write|talk)\s+(?:only\s+|always\s+)?(?:in|with|like|as|briefly|to\s+me|short\w*)\b|"
        r"be\s+(?:(?:very|more|always)\s+)?(?:concise|brief|short|precise|polite|friendly|honest|critical|creative|funny|direct|formal|informal|casual|specific|accurate|helpful)\b|"
        r"keep\s+(?:it|(?:your\s+|the\s+|all\s+)?(?:answers?|repl(?:y|ies)|responses?))\s+(?:very\s+)?\w+|"
        r"(?:use|no|avoid)\s+(?:any\s+)?(?:bullets?|bullet\s+points?|emojis?|markdown|lists?|tables?|headings?|explanations?|small\s+talk|disclaimers?)\b)", re.IGNORECASE),
    "de": re.compile(
        r"^(?:(?:bitte|immer|nie|niemals|nur|stets)\s+)*(?:antworte|sprich|rede|antworten\s+sie|halte?\s+(?:dich|es)|sei\s+(?:immer\s+)?\w+$|"
        r"(?:schreibe?|benutze?|verwende|nutze)\s+(?:immer|nur|nie|keine?|kurz|auf)|keine\s+(?:emojis?|listen|tabellen|aufzählung\w*|erklärungen))\b", re.IGNORECASE),
    "fr": re.compile(
        r"^(?:(?:toujours|ne|n['\u2019])\s*)*(?:réponds|répondez|sois|soyez|parle(?:-moi|\s+(?:toujours|en))|écris\s+(?:toujours|en)|"
        r"(?:pas\s+d['\u2019]|utilise\s+(?:des\s+)?)(?:émojis?|emojis?|listes?|tableaux))\b", re.IGNORECASE),
    "es": re.compile(
        r"^(?:(?:siempre|nunca|no)\s+)*(?:responde|respondas|contesta|contestes|sé|(?:habla|escribe)\s+(?:siempre|en)|(?:usa|uses|sin)\s+(?:emojis?|viñetas|listas|tablas))\b",
        re.IGNORECASE)}
_UP_TO_COLON_RE = re.compile(r"^(?:[^:.]{0,40}:\s+)?(?:\d{1,3}[.)]\s+|[-*\u2022]\s+)?")
# "That song by Queen", "that joke you told me": a thing, no fact.
_THAT_THING_RE = re.compile(
    r"^(?!(?:today|yesterday|tomorrow|tonight|now|then|here|there|once|wh\w+|how\w*|if|as|because|since|before|after|until|unless|(?:al)?though|"
    r"no\w*|every\w*|some\w*|any\w*|all|most|both|only|even|also|again|soon|never|always|often|maybe|perhaps|\w+ly|\w+day)\b)"
    r"(?-i:[a-zà-ÿ])\w*\s+(?:(?:you|we|i)\s+(?:just\s+)?(?:told|gave|showed|sent|wrote|made|fixed|watched|saw|discussed|talked|mentioned|read|met|had|played|recommended|asked)\b|"
    r"(?:by|from|with|in|about|at)\s+(?:(?:the|a|an|my|our)\s+)?(?!(?:me|us|you|him|her|them)\b)(?:" + _W + r"$|[^,]*,\s*(?:what|who|where|when|which|how)\b))", re.IGNORECASE)
# A language exercise with the sentence, and nothing behind it.
_LANGUAGE_TASK_RE = re.compile(
    r"^[\s\-\u2013\u2014]*(?:(?:now|please|bitte|und|and|jetzt)\s+)*(?:"
    r"translate(?:\s+(?:this|it|that|the\s+sentence))?\s+(?:in)?to\s+\w+|(?:correct|translate)\s+(?:this|the|my)\s+sentence|"
    r"(?:what\s+does\s+(?:this|that|it)\s+mean|how\s+do\s+(?:you|i)\s+say\s+(?:this|that|it))\s+in\s+\w+|which\s+word\s+is\b[^.?!]*|"
    r"übersetze?(?:\s+(?:das|es|den\s+satz))?\s+(?:ins|auf)\s+\w+|(?:korrigiere?|übersetze?)\s+den\s+satz|(?:wie|was)\s+heißt\s+das\s+auf\s+\w+|"
    r"traduis(?:-le|\s+(?:ça|cela|la\s+phrase))?\s+en\s+\w+|corrige\s+la\s+phrase|comment\s+dit-on\s+(?:ça|cela)\s+en\s+\w+|"
    r"trad[uú]ce(?:lo|\s+(?:esto|la\s+frase))?\s+al\s+\w+|corrige\s+la\s+frase|¿?\s*cómo\s+se\s+dice\s+(?:esto\s+)?en\s+\w+"
    r")\s*[.!?]*$", re.IGNORECASE)
# "... and you are the knight": a role for the model in a later clause.
_GIVES_ROLE_RE = re.compile(
    r"\b(?:and|while)\s+(?:that\s+)?you(?:['\u2019]re|\s+are)\s+(?:the|an?|my)\s+(?!only\b|one\b|best\b)|\bund\s+(?:dass\s+)?du\s+(?:bist\s+(?:der|die|das|eine?|meine?)\b|(?:der|die|das|eine?|meine?)\s+\w+\s+bist\b)|"
    r"\bet\s+(?:que\s+)?(?:toi\s+)?tu\s+es\s+(?:les?|la|l['\u2019]|une?|mon|ma)|\by\s+(?:que\s+)?(?:tú\s+)?eres\s+(?:el|la|una?|mi)\b", re.IGNORECASE)
# A letter that somebody signed, and words of the person's own in it.
_ONESELF_RE = re.compile(r"\b(?:i|me|my|mine|ich|mir|mich|mein\w*|je|mon|ma|mes|moi|yo|mis?|conmigo)\b|\b[jm]['\u2019]", re.IGNORECASE)
_SIGNED_RE = re.compile(
    r"\n\s*(?:(?:best|kind|warm)\s+(?:regards|wishes)|regards|cordialement|bien\s+à\s+vous|bisous|bises|(?:un\s+)?saludos?|atentamente|"
    r"(?:(?:viele|liebe|beste|schöne|mit\s+freundlichen)\s+)?gr(?:ü|ue)(?:ß|ss)en?),?\s+(?-i:[A-ZÀ-Þ])\w*(?:\s+" + _W + r"){0,3}[.!]?$", re.IGNORECASE)
# The number of a list item, and the sign its full stop is held as while a sentence end is looked for.
_LIST_MARK_RE = re.compile(r"^(\d{1,3})\.(?=\s)")
_HELD = "\ue000"
# Said to several people.
_PLURAL_YOU_RE = re.compile(r"^(?:recuerden|acu[eé]rdense|(?:apunt|anot)en|no\s+(?:se\s+)?olviden|memoricen|tengan\s)", re.IGNORECASE)


def _plain_breaks(text: str) -> str:
    """*text* with every Unicode line break as a newline and every paragraph
    separator as an empty line, other white space as single spaces."""
    text = _LINE_BREAKS_RE.sub("\n", text.replace("\u2029", "\n\n"))
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _opens_request(line: str) -> bool:
    return any(rx.match(line) for rx in (_EN_RE, _DE_RE, _FR_RE, _ES_RE))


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
    held = [_LIST_MARK_RE.sub("\\1" + _HELD, line) if n or on_new_line else line for n, line in enumerate(lines)]
    if sum(a != b for a, b in zip(held, lines, strict=True)) < 2:
        held = lines
    sentence = _first_sentence(" ".join(held[:stop])).replace(_HELD, ".")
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


def _is_initial(text: str, m: re.Match) -> bool:
    """True when the full stop *m* stands directly behind a single letter ("J. Smith")."""
    return m.group()[1:2] != "." and _INITIAL_RE.search(text[max(m.start() - 2, 0):m.start()]) is not None


def _ends_there(text: str, m: re.Match) -> bool:
    """True when the ".", "!" or "?" *m* found in *text* ends a sentence."""
    if not m.group().startswith("."):
        return True
    before = text[max(m.start() - 20, 0):m.start()].removesuffix(" ")
    after = text[m.end():m.end() + 14].lstrip()
    first = after[:1]
    if first.islower():
        following = text[m.end():m.end() + 200].lstrip()
        return not _is_abbreviation(before) and bool(_LATER_TASK_RE.match(following) or _ASKS_NEXT_RE.match(following))
    if _is_abbreviation(before):
        return False
    if first.isdigit():
        if before.lower().endswith("str") or _AVENUE_RE.search(before) or _SHORT_MONTH_RE.search(before):
            return False
    elif first.isupper():
        if _DAY_RE.search(before) and _MONTH_RE.match(after) or before[-2:].lower() == "av" and _AVENUE_RE.search(before):
            return False
        if _TITLE_RE.search(before):
            following = text[m.end():m.end() + 200].lstrip()
            if not (_LATER_TASK_RE.match(following) or _opens_request(following)):
                return False
    month = _SHORT_MONTH_RE.search(before)
    if (_ORDINAL_RE.search(before) or month and month.group(1) or first.isupper() and _SHORT_TITLE_RE.search(before)
            or _is_initial(text, m) and (first.isupper() or first.isalpha() and after[1:2] == ".")):
        following = text[m.end():m.end() + 200].lstrip()
        return bool(_OPENS_SENTENCE_RE.match(following) or _LATER_TASK_RE.match(following) or _opens_request(following))
    return True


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


def refused(message: str) -> bool:
    """True when *message* opens with remember words and is no request to keep a fact by the
    rules of :func:`explicit_request` ("remember that you are a pirate", "remember when we met"),
    not only one with nothing to go by in it ("remember the milk")."""
    if not isinstance(message, str):
        return False
    text = _without_opening(_read_part(_plain_breaks(message).strip())[0])
    return _one_request(_list_spread(text)) == _NEVER


def ends_without_a_fact(text: str) -> bool:
    """True when the last sentence of *text* asks not to remember ("I like tea. Merk dir das
    nicht."), or only points ("remember that") and what stands before it says nothing to keep."""
    *before, last = [*_sentences(" ".join(text.split()))] or [""]
    if not before:
        return False
    if only_asks(last) and not only_points(last) and "?" not in last:
        words = {w.lower() for w in _BARE_WORD_RE.findall(last)}
        return bool(words & _POINTING) and bool(words & {"not", "don't", "dont", "nicht", "pas", "no"})
    rest = " ".join(before)
    return only_points(last) and not _DIGIT_RE.search(rest) and (rest.endswith("?") or not is_statement(rest))


def without_tasks(text: str) -> str:
    """The sentences of *text* up to the first question or task for the assistant; *text* when it
    begins with one."""
    return _unsaved(text) or text


def is_statement(text: str) -> bool:
    """True when *text* is a sentence that says something and tells the model nothing to do."""
    return any(rx.search(text) for rx in _SENTENCE.values()) and not (
        _LATER_TASK_RE.match(text) or _opens_request(text)
        or any(rx.match(text) for group in (_ADDRESSES_ASSISTANT, _HOW_TO_ANSWER_RE, _FROM_NOW_RE) for rx in group.values()))


def loose_piece(message: str) -> str:
    """*message* when it opens with remember words and has neither a sentence nor something to
    go by behind them ("remember the milk"), without a further paragraph; else ""."""
    if not isinstance(message, str):
        return ""
    text = _without_opening(_plain_breaks(message).strip())
    if len(text) > _MAX_BEFORE_CHARS or "\n" in text or not _opens_request(text) or explicit_request(text)[0]:
        return ""
    return "" if refused(text) else (_unsaved(text) or text).rstrip(_FACT_END)


def refers_back(message: str) -> str:
    """"said" when *message* asks to keep what the person said before ("merk dir, was ich gesagt
    habe"), "this" when it asks to keep something it only points at ("remember that", "garde ça
    en tête", "remember this address"), else ""."""
    if not isinstance(message, str) or len(message) > _MAX_BEFORE_CHARS:
        return ""
    text = _without_opening(_plain_breaks(message).strip())
    if only_points(text):
        return "this"
    if text.endswith("?") and not _CAN_YOU_RE.match(text):
        return ""
    for rx in (_EN_RE, _DE_RE, _FR_RE, _ES_RE):
        m = rx.match(text)
        named = _bare(m.group("rest")).strip(" ,?") if m else ""
        if named and _WHAT_I_SAID_RE.match(named):
            return "said"
        if named and _POINTED_RE.match(named):
            return "this"
    return ""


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
    word or is a sentence ("remember the wifi password is 1234"). Without one of these the
    person's own words are kept whole, the remember words with them, when they hold a number
    or stand behind a colon ("vergiss nicht meinen Geburtstag am 3. Mai", "merk dir: 4711");
    or, in English and German, speak of the person ("remember my nut allergy") or follow "merk
    dir"; otherwise nothing is stored ("remember the rules", "remember the milk"). "Remember to ...", "remember when ...",
    questions, and "merk dir das nicht" are not requests. "Merk dir das" behind one short
    paragraph stores that paragraph. What letters and notices say to their reader ("notez que
    ...", "merken Sie sich, dass Ihre ...", a signed letter) is not stored unless it speaks in
    the first person. A fact that addresses the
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
    if not isinstance(message, str) or only_points(message):
        return [], ""
    text, beyond, ended = _read_part(_plain_breaks(message).strip())
    text = _list_spread(_without_opening(text))
    if not beyond and not _opens_request(text):
        return _fact_before(text), ""
    facts: list[str] = []
    rest = later = ""
    while text and len(facts) < _MAX_FACTS:
        got = _one_request(text, beyond if ended else "")
        if not got:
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


_NEVER = ()                    # no request, see :func:`refused`


def _one_request(text: str, beyond: str = "") -> Optional[tuple]:
    """``(fact, the text a further request may be taken from, the rest of the request's
    paragraph, whether that paragraph is the last of *text*)`` for the request that opens
    *text*; None or _NEVER when *text* does not open with a request for a fact. The second is "" when
    the chain of requests ends with this fact. *beyond* is what the paragraph goes on with behind *text*."""
    never = False
    for lang, rx, connect_rx in (("en", _EN_RE, _CONNECT_RE), ("de", _DE_RE, _CONNECT_RE),
                                 ("fr", _FR_RE, _FR_CONNECT_RE), ("es", _ES_RE, _ES_CONNECT_RE)):
        m = rx.match(text)
        got = _read_as(lang, m, connect_rx, text, beyond) if m else None
        if got:
            return got
        never = never or got == _NEVER
    return _NEVER if never else None


def _fact_before(text: str) -> list[str]:
    """``[fact]`` for one short paragraph that ends in "remember that" with nothing named
    ("I'm allergic to nuts. Remember that."): what stands before it; else []."""
    if "\n" in text or len(text) > _MAX_BEFORE_CHARS or text[:1] in "\"'\u201c\u201e\u00ab>":
        return []
    *before, last = [*_sentences(text)] or [""]
    if not before or last.endswith("?") or any(s.endswith("?") for s in before):
        return []
    fact = " ".join(before).rstrip(_FACT_END)
    said = any(rx.search(fact) for rx in _SENTENCE.values()) or _DIGIT_RE.search(fact)
    if only_points(last) and said and not _ROLE_RE.match(fact) and not any(
            rx.match(fact) for group in (_ADDRESSES_ASSISTANT, _FROM_NOW_RE, _HOW_TO_ANSWER_RE) for rx in group.values()):
        return [fact]
    return []


def _bare(sentence: str) -> str:
    """*sentence* without its end and without quotation marks around it."""
    fact = sentence.rstrip(_FACT_END)
    for opening, closing in (('"', '"'), ("'", "'"), *_QUOTE_PAIRS):
        if len(fact) > 1 and fact[0] == opening and fact[-1] == closing:
            return fact[1:-1].strip().rstrip(_FACT_END)
    for mark in "\"'":                         # a mark without its partner
        if len(re.findall(rf"(?<!\w){mark}|{mark}(?!\w)", fact)) % 2:
            fact = fact.strip(mark).rstrip(_FACT_END).strip()
    return fact


def _read_as(lang: str, m: re.Match, connect_rx: re.Pattern, text: str, beyond: str) -> Optional[tuple]:
    """:func:`_one_request` for the match *m* of the remember words of the language *lang*;
    _NEVER for what is no request to keep a fact, None for one with nothing to go by in it."""
    verb = " ".join(m.group("verb").lower().split())
    romance = lang in ("fr", "es")
    if romance and (_INFINITIVE_RE.search(verb) and not m.group("ask") and "oubli" not in verb
                    or _WISHED_RE.search(verb) and not m.group("wish")):
        return _NEVER
    connect = connect_rx.match(m.group("rest"))
    if connect is None:
        return _NEVER
    rest = m.group("rest")[connect.end():]
    keyword = connect.group("kw") is not None
    colon = ":" in connect.group(0)
    paragraph, *others = _PARAGRAPH_RE.split(rest.strip(), maxsplit=1)
    sentence, after = _sentence_and_rest(paragraph, "\n" in m.group("rest")[:connect.end()])
    said = _TAG_RE.sub("", sentence)
    said = _joined_task_off(said, lang)
    fact = _bare(_POLITE_END_RE.sub("", said.rstrip(_FACT_END)))
    if len(said) < len(sentence) and _LATER_TASK_RE.match(sentence[len(said):].lstrip(" ,")):
        sentence, after = sentence[:len(sentence) - len(sentence[len(said):].lstrip(" ,"))], ""
    untaken = " ".join(paragraph.split())[len(sentence):].strip()
    asked = m.group("ask") if romance else _ASKED_RE.match(text)
    if _ONLY_THIS_RE.match(fact) or said.endswith("?") and not (
            asked and (keyword or colon or _OWN_SENTENCE_RE.match(fact))):
        return _NEVER
    merk = lang == "de" and verb.split()[0] not in _DE_NEEDS_DASS
    if not keyword and not colon:
        if ((_DE_ASKS_RE if merk else _NO_FACT[lang]).match(rest) and not _ANSWERED_RE.match(rest)
                and not (lang == "de" and _DE_CLAUSE_RE.match(rest))):
            return _NEVER
        if lang == "fr" and verb.startswith("not"):
            return None
    first_person = {"fr": _FR_FIRST_PERSON_RE, "es": _ES_FIRST_PERSON_RE}.get(lang, _FIRST_PERSON_RE).match(
        re.sub(r"^(?:de\s+|d['\u2019])", "", fact) if romance else fact)
    if lang == "en" and not colon and not first_person and (_RECOLLECTION_RE.match(rest) or not keyword and _YOUR_RE.match(fact)):
        return _NEVER
    if lang != "en" and not first_person and _POLITE_VERB_RE.search(verb) and (
            not keyword or _TO_THE_READER[lang].match(fact) or _NOTE_POLITELY_RE.match(verb)):
        return _NEVER
    following = " ".join(rest.split())[len(sentence):] or beyond
    own = first_person or _ONESELF_RE.search(fact)
    if not keyword and not colon:
        stated = lang == "en" and _SENTENCE[lang].search(fact)
        if (not connect.group("punct") and not stated and _NOTHING_RE[lang].match(rest)
                or lang == "en" and (_RECALLS_RE.match(fact) or not own and _THIS_TEXT_RE.search(fact))):
            return _NEVER
    if keyword and not colon and lang == "en" and not first_person and (
            connect.group("kw").lower() == "that" and _THAT_THING_RE.match(fact) and not _DIGIT_RE.search(fact)):
        return _NEVER
    if not first_person and (_FROM_NOW_RE[lang].match(fact) or (not keyword or colon) and (
            _HOW_TO_ANSWER_RE[lang].match(_UP_TO_COLON_RE.sub("", fact)) or _HOW_TO_ANSWER_RE[lang].match(fact))):
        return _NEVER
    if _GIVES_ROLE_RE.search(fact) or not others and _LANGUAGE_TASK_RE.match(following):
        return _NEVER
    if not own and (_SIGNED_RE.search(text) or _PLURAL_YOU_RE.match(verb)):
        return _NEVER
    if _ROLE_RE.match(fact):
        return _NEVER
    if verb == "note" and _SPANISH_NOTE_RE.match(fact) or _ADDRESSES_ASSISTANT[lang].match(fact):
        return _NEVER
    if romance and not first_person and (_ROMANCE_TASK_RE.search(fact) or _ROMANCE_NEXT_RE.match(following)):
        return _NEVER
    if lang == "en" and not colon and not first_person and (
            _REQUEST_RE.search(fact) or _BACK_REFERENCE_RE.search(fact) or _IMPERATIVE_NEXT_RE.match(following)):
        return _NEVER
    if " " not in fact or not (keyword or colon or _VALUE_RE.match(fact) or (
            connect.group("punct") and (lang == "en" or merk)) or not keyword and not colon and (
            romance and "," in connect.group(0) or _SENTENCE[lang].search(fact))):
        # No sentence. With something to go by in it, or about the person, the own words are kept whole.
        if not colon and not _NAMED_RE.search(fact):
            can_it = asked and _ABLE_RE.search(verb) and not _PLEASE_RE.search(m.group(0)[:m.start("verb")])
            if (can_it and _KNOWN_RE.match(fact) or _POINTS_RE[lang].match(fact)
                    or not first_person and _PART_RE.match(verb + " " + fact)):
                return _NEVER
            if romance or not (first_person or merk):
                return None
        fact = " ".join((m.group("verb") + m.group("rest")[:connect.end()] + said).split()).rstrip(_FACT_END)
    if _ends_chain(sentence) or _PARAGRAPH_RE.search(m.group("rest")[:connect.end()]):
        return fact, "", untaken, not others
    return fact, after, untaken, not others
