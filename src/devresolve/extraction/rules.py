"""Rules that read a release note. They take only what fixed phrases say, and leave a field empty otherwise.

Every name between back quotes becomes one character first, so that a phrase such as "the parameter P of S, S and S"
is a short pattern. Positions lead back to the note, and every quote is cut out of the note itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
import re
from typing import NamedTuple

from devresolve.contracts import ReleaseEntry

from .schema import EXTRACTION_VERSION, Extraction, Record, check

MODULES = frozenset("""
    base calibration cluster compose covariance cross_decomposition datasets decomposition discriminant_analysis dummy
    ensemble exceptions experimental feature_extraction feature_selection frozen gaussian_process impute inspection
    isotonic kernel_approximation kernel_ridge linear_model manifold metrics mixture model_selection multiclass
    multioutput naive_bayes neighbors neural_network pipeline preprocessing random_projection semi_supervised svm tree
    utils
""".split())
TICKED = re.compile(r"``([^`]+)``|`([^`]+)`")
PATH = re.compile(r"(?:[A-Za-z][A-Za-z0-9_]*\.)+[A-Za-z][A-Za-z0-9_]*")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?<!_)")
SETTING = re.compile(r"([A-Za-z][A-Za-z0-9_]*(?<!_)) ?= ?(\S.*)")

# One character for each kind of quoted text: a public object, a plain name, name=value, and anything else.
FIRST = {"object": 0xE000, "name": 0xE800, "setting": 0xF000, "other": 0xF400}
O, N, A, V = "[\ue000-\ue7ff]", "[\ue800-\uefff]", "[\uf000-\uf3ff]", "[\uf400-\uf8ff]"
AND = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+)"
OBJECTS, NAMES = rf"{O}(?:{AND}{O})*", rf"{N}(?:{AND}{N})*"
MARK = r"(?:(?:keyword|constructor|init|optional|unused|new|metadata|positional)\s+)*(?:parameters?|arguments?|options?|keywords?|kwargs?)"
OF = r"(?:of|in|to|for|from|on)"
PLACE = rf"(?:\s+{OF}|\s+(?:method\s+)?(?:of|in)\s+the\s+(?:class|function|method)|\s+{OF}\s+the\s+following\s+\w+:?)"
NOT_NAMES = r"\s+(?:attributes?|propert(?:y|ies)|methods?|functions?|class(?:es)?|metrics?|solvers?|scorers?|keys?|values?)\b"
MARKED = re.compile(rf"\b{MARK}\s*,?\s+(?P<after>{NAMES})(?!{NOT_NAMES})|(?P<before>{NAMES})\s+{MARK}\b", re.I)
DEFAULT_OF = re.compile(rf"\bdefault(?:\s+values?)?\s+(?:(?:of|for)\s+)?(?:(?:the|its|their)\s+)?(?:{MARK}\s+)?(?P<name>{N})(?!{NOT_NAMES})", re.I)
# Objects that the note recommends or compares with are not the ones that change.
OTHERS = re.compile(rf"\b(?:in\s+favou?r\s+of|instead\s+of|instead,?\s+use|please\s+use|use|used|using|similar(?:ly)?\s+to|"
                    rf"renamed\s+to|such\s+as|like|see|via|replaced\s+by|consistent\s+with|by)\s+(?:the\s+)?(?:\w+\s+){{0,2}}"
                    rf"(?P<objects>{OBJECTS})", re.I)

PASSIVE = r"(?:is|are|was|were|has\s+been|have\s+been)\s+(?:now\s+|also\s+)*"
TRIGGERS = {
    "renamed": re.compile(rf"^renam(?:es?|ed)\b|\b{PASSIVE}renamed\b", re.I),
    "removed": re.compile(rf"^(?:remov(?:es?|ed)|drop(?:s|ped)?)\b|\b{PASSIVE}(?:removed|dropped)\b", re.I),
    "deprecated": re.compile(rf"^deprecat(?:es?|ed)\b|\b{PASSIVE}deprecated\b", re.I),
    "added": re.compile(rf"^(?:add(?:s|ed)?|introduc(?:es?|ed)|expos(?:es?|ed))\b|\b{PASSIVE}(?:added|introduced)\b"
                        rf"|\bnew\s+(?:{MARK}(?=\s+{N})|(?={NAMES}\s+{MARK}))", re.I),
    "fixed": re.compile(rf"^fix(?:es|ed)?\b|\b{PASSIVE}fixed\b", re.I),
}
LITERAL = rf"(?:{N}|{V}|{A}|\bTrue\b|\bFalse\b|\bNone\b|'[^'\s]+'|\"[^\"\s]+\"|-?\d[\d_]*(?:\.\d+)?(?:e-?\d+)?\b)"
CHANGE = (
    re.compile(rf"\bfrom\s+(?P<old>{LITERAL})(?:\s+\([^)]*\))?\s+to\s+(?:the\s+new\s+)?(?P<new>{LITERAL})", re.I),
    re.compile(rf"\b(?:is\s+now|will\s+be|will\s+become|changed?\s+to|now|(?:will|now)\s+defaults?\s+to)\s+(?P<new>{LITERAL})"
               rf"(?:,?\s+(?:instead\s+of|and\s+not|rather\s+than)\s+(?P<old>{LITERAL}))?", re.I),
)
VERSION = r"(?:version\s+|v)?(?P<version>\d+\.\d+(?:\.\d+)?)(?!\.?\d)"
DIRECT = re.compile(rf"\s*,?\s*(?:in|since|from|as\s+of|starting\s+(?:in|from|with))\s+{VERSION}", re.I)
LATER = re.compile(rf"\bwill\s+(?:be\s+(?:removed|renamed)|error|raise)\b[^.;]*?\bin\s+{VERSION}", re.I)
FAULT = re.compile(rf"^fix(?:es|ed)?\s+(?:an?|the|several|some)?\s*(?:\w+\s+){{0,3}}(?:bugs?|issues?|errors?|regressions?|problems?)\s+"
                   rf"(?:in|of|with)\s+(?:the\s+)?{OBJECTS}\s*,?\s+(?:where|that|which)\s+(?P<text>.+?)\.?$", re.I | re.S)
PREVIOUS_DEFAULT = re.compile(rf"^The\s+(?:previous|old|original)\s+default(?:\s+value)?\s+(?:was|{V}\s+has)\s+(?P<text>{LITERAL})", re.I)
# The sentence is about a parameter, but no word says that it is new, gone or renamed. The class stays empty.
ABOUT = (re.compile(rf"^(?:The\s+|A\s+)?(?:{MARKED.pattern}){PLACE}\s+(?:the\s+)?{OBJECTS}(?=\s)", re.I),
         re.compile(rf"^(?:The\s+)?{OBJECTS}\s+(?:can\s+)?now\s+(?:also\s+|can\s+)?(?:accepts?|supports?|has|have|exposes?|allows?|takes?)\b"
                    rf"[^{O[1:-1]}{V[1:-1]}]*?(?:{MARKED.pattern.replace('<after>', '<after2>').replace('<before>', '<before2>')})", re.I))
PREVIOUSLY = re.compile(r"^(?:Previously|Before),?\s+(?P<text>.+?)\.?$", re.S)
SENTENCE = re.compile("(?<=[.!?])\\s+(?=[A-Z\ue000-\uf8ff\"'])|\n")
# Between a parameter and its verb: here a value or a use of the parameter is the subject, not the parameter.
UNSURE = re.compile(rf"{V}|{A}|[\"';]|\b(?:name|values?|when|with|which|that|if|is|are|was|were)\b", re.I)
MAX_TEXT = 600


class Token(NamedTuple):
    kind: str
    text: str
    start: int
    end: int


class Note:
    """The text with one character for each quoted name, and the way back to the original positions."""

    def __init__(self, text: str):
        self.text = text
        self.tokens: dict[str, Token] = {}
        parts, self.places = [], []
        last = 0
        for number, found in enumerate(TICKED.finditer(text)):
            body = (found[1] or found[2]).strip()
            kind = kind_of(body)
            mark = chr(FIRST[kind] + number)
            self.tokens[mark] = Token(kind, body, *found.span())
            parts += [text[last:found.start()], mark]
            self.places += [*range(last, found.start()), found.start()]
            last = found.end()
        parts.append(text[last:])
        self.places += range(last, len(text) + 1)
        self.short = "".join(parts)

    def quote(self, start: int, end: int) -> str:
        """The words of the note for a part of the short text."""
        last = self.short[end - 1]
        stop = self.tokens[last].end if last in self.tokens else self.places[end - 1] + 1
        return self.text[self.places[start]:stop]

    def sentences(self) -> Iterator[tuple[int, str]]:
        start = 0
        for found in SENTENCE.finditer(self.short):
            yield start, self.short[start:found.start()]
            start = found.end()
        yield start, self.short[start:]


def kind_of(body: str) -> str:
    if PATH.fullmatch(body):
        first, *rest = body.removeprefix("sklearn.").split(".")
        if first in MODULES and rest or body.startswith("sklearn.") and first not in MODULES and not rest:
            return "object"
    if NAME.fullmatch(body) and body not in ("True", "False", "None"):
        return "name"
    return "setting" if SETTING.fullmatch(body) else "other"


class Part(NamedTuple):
    """A value and the place of the words that prove it, in the short text of the whole note."""

    value: str
    start: int
    end: int


def objects(note: Note, offset: int, text: str) -> list[Part]:
    """The objects of the only list of objects that the sentence says something about."""
    skipped = [found.span("objects") for found in OTHERS.finditer(text)]
    lists = [found for found in re.finditer(OBJECTS, text) if not any(a <= found.start() < b for a, b in skipped)]
    if len(lists) > 1:
        # "P parameter of S", "In S, ..." and "S now ..." say which list is meant. Otherwise it stays open.
        lists = [found for found in lists if re.search(rf"(?:{MARK}|{N}){PLACE}\s+$", text[:found.start()], re.I)
                 or re.fullmatch(r"(?:In|For)\s+", text[:found.start()])
                 or not text[:found.start()].strip() and re.match(r"\s+(?:can\s+)?now\s", text[found.end():])]
    if len(lists) != 1:
        return []
    found = lists[0]
    return [Part("sklearn." + note.tokens[mark].text.removeprefix("sklearn."), offset + place, offset + place + 1)
            for place, mark in enumerate(text[:found.end()]) if place >= found.start() and mark in note.tokens]


def marked_names(note: Note) -> set[str]:
    """Names that the note calls a parameter somewhere. Without that word a name could be a method or a value."""
    return {note.tokens[mark].text for found in (*MARKED.finditer(note.short), *DEFAULT_OF.finditer(note.short))
            for group in found.groups() if group for mark in re.findall(N, group)}


def parameters(note: Note, offset: int, text: str, trigger: re.Match[str], known: set[str]) -> list[Part] | None:
    """The parameters that the trigger is about. None: the sentence is about another kind of name."""
    after = re.match(rf"\s+(?:the\s+|a\s+|an\s+)?(?:\w+\s+)?(?:{MARK}\s+)?(?P<names>{NAMES})(?P<other>{NOT_NAMES})?",
                     text[trigger.end():], re.I)
    if after and trigger.start() == 0:
        if after["other"]:
            return None
        start = trigger.end() + after.start("names")
        found = after["names"]
    else:
        # The subject of a passive verb: the last marked list in front of it, or the list right after "new parameter".
        lists = [item for item in MARKED.finditer(text)]
        before = [item for item in lists if item.start() <= trigger.end()]
        if not before:
            plain = re.search(rf"(?P<names>{NAMES})\s+$", text[:trigger.start()])
            if not plain:
                return None if re.search(rf"{N}{NOT_NAMES}|{V}", text[:trigger.start()]) else []
            start, found = plain.start("names"), plain["names"]
        else:
            item = before[-1] if "new" not in trigger[0].lower() else min(before, key=lambda one: abs(one.start() - trigger.start()))
            if UNSURE.search(text[item.end():trigger.start()]):
                return None
            group = "after" if item["after"] else "before"
            start, found = item.start(group), item[group]
    names = [Part(note.tokens[mark].text, offset + start + place, offset + start + place + 1)
             for place, mark in enumerate(found) if mark in note.tokens]
    return names if all(item.value in known for item in names) else None


def value_of(note: Note, mark: str) -> str:
    """The text of a literal, without the back quotes and without "name=" in front of it."""
    if mark not in note.tokens:
        return mark
    token = note.tokens[mark]
    setting = SETTING.fullmatch(token.text)
    return setting[2] if token.kind == "setting" and setting else token.text


def default_change(note: Note, offset: int, text: str) -> dict | None:
    """"The default of P in S changed from A to B" and its usual variants."""
    if not re.search(r"\bdefaults?\b", text, re.I):
        return None
    for pattern in CHANGE:
        found = pattern.search(text)
        if not found or not re.search(r"\bdefault", text[:found.end()], re.I):
            continue
        named = DEFAULT_OF.search(text)
        settings = [mark for mark in (found["old"] or "", found["new"]) if note.tokens.get(mark, Token("", "", 0, 0)).kind == "setting"]
        if named:
            place = named.start("name")
            parameter = Part(note.tokens[named["name"]].text, offset + place, offset + place + 1)
        elif settings:
            place = text.index(settings[0])
            parameter = Part(SETTING.fullmatch(note.tokens[settings[0]].text)[1], offset + place, offset + place + 1)
        elif len(marked := list(MARKED.finditer(text[:found.start()]))) == 1 and len(marked[0]["after"] or marked[0]["before"]) == 1:
            place = marked[0].start("after" if marked[0]["after"] else "before")
            parameter = Part(note.tokens[text[place]].text, offset + place, offset + place + 1)
        else:
            return None
        start = re.search(r"\bdefaults?\b", text, re.I).start()
        fields = {"change_class": Part("default_changed", offset + min(start, found.start()), offset + found.end())}
        for field, group in (("old_behaviour", "old"), ("new_behaviour", "new")):
            if found[group]:
                fields[field] = Part(value_of(note, found[group]), offset + found.start(), offset + found.end())
        if version := DIRECT.match(text, found.end()):
            fields["version"] = Part(version["version"], offset + version.start(), offset + version.end())
        return {"parameters": [parameter], **fields}
    return None


def about_parameter(note: Note, offset: int, text: str) -> dict | None:
    """The names only, for "The parameter P of S now ..." and "S now accepts a parameter P"."""
    for pattern in ABOUT:
        if found := pattern.search(text):
            group = next(name for name, value in found.groupdict().items() if value)
            return {"parameters": [Part(note.tokens[mark].text, offset + place, offset + place + 1)
                                   for place, mark in enumerate(text[:found.end(group)]) if place >= found.start(group)
                                   and mark in note.tokens]}
    return None


def statement(note: Note, offset: int, text: str, known: set[str]) -> dict | None:
    """What one sentence says: the class, the parameters and the fields that follow directly."""
    if found := default_change(note, offset, text):
        return found
    triggers = [(found.start(), name, found) for name, pattern in TRIGGERS.items() if (found := pattern.search(text))]
    if not triggers:
        return about_parameter(note, offset, text)
    _, name, trigger = min(triggers, key=lambda item: item[0])
    fields = {"change_class": Part(name, offset + trigger.start(), offset + trigger.end())}
    if name == "fixed":
        if fault := FAULT.match(text):
            fields["old_behaviour"] = Part("", offset + fault.start("text"), offset + fault.end("text"))
        return {"parameters": [], **fields}
    names = parameters(note, offset, text, trigger, known)
    if names is None:
        return None
    if not names and not direct_object(text, trigger):
        return None
    if version := DIRECT.match(text, trigger.end()):
        fields["version"] = Part(version["version"], offset + version.start(), offset + version.end())
    if name == "renamed":
        new = re.search(rf"\bto\s+(?P<new>{NAMES}|{OBJECTS})", text)
        marks = re.findall(f"{N}|{O}", new["new"]) if new else []
        if len(marks) == 1:
            fields["new_behaviour"] = Part(note.tokens[marks[0]].text, offset + new.start(), offset + new.end())
    elif later := LATER.search(text):
        fields["new_behaviour"] = Part("", offset + later.start(), offset + later.end())
    return {"parameters": names, **fields}


def direct_object(text: str, trigger: re.Match[str]) -> bool:
    """The verb belongs to the object itself: "Added S", "The function S is deprecated"."""
    kind = r"(?:(?:the|a|an|new|public|class|function|estimator|method|metric|meta-estimator|splitter|display|transformer|exception)\s+)*"
    if trigger.start() == 0:
        return re.match(rf"\s+{kind}{O}", text[trigger.end():], re.I) is not None
    return re.fullmatch(rf"(?:both\s+)?{kind}{OBJECTS}(?:\s+(?:class(?:es)?|functions?|methods?|metrics?))?,?\s+",
                        text[:trigger.start()], re.I) is not None


def field(note: Note, part: Part | None) -> dict | None:
    if part is None:
        return None
    quote = note.quote(part.start, part.end)
    value = part.value or quote
    return {"value": value, "quote": quote} if len(value) <= MAX_TEXT else None


def extract(entry: ReleaseEntry) -> Extraction:
    """All records of a note, in the order of its sentences. The first statement about a pair counts."""
    text = entry.text_without_tag
    records: dict[tuple[str | None, str | None], dict] = {}
    if not re.search("[\ue000-\uf8ff]", text):
        note = Note(text)
        known = marked_names(note)
        # An object that is the only one of the note is also meant where a later sentence does not repeat it.
        named = {note.tokens[mark].text: place for place, mark in reversed(list(enumerate(note.short))) if re.match(O, mark)}
        only = [Part("sklearn." + name.removeprefix("sklearn."), place, place + 1) for name, place in named.items()]
        earlier: dict | None = None
        for offset, sentence in note.sentences():
            if earlier is not None and (found := PREVIOUSLY.match(sentence)) and earlier["old_behaviour"] is None:
                earlier["old_behaviour"] = field(note, Part("", offset + found.start("text"), offset + found.end("text")))
                continue
            if earlier is not None and earlier["old_behaviour"] is None and (found := PREVIOUS_DEFAULT.match(sentence)):
                if earlier["change_class"] and earlier["change_class"]["value"] == "default_changed":
                    value = Part(value_of(note, found["text"]), offset + found.start(), offset + found.end())
                    earlier["old_behaviour"] = field(note, value)
                continue
            found = statement(note, offset, sentence, known)
            if found is None:
                continue
            names = found.pop("parameters")
            about = objects(note, offset, sentence) or (only if len(only) == 1 else [])
            if not names and not about:
                continue
            shared = {key: field(note, part) for key, part in found.items()}
            for symbol in about or [None]:
                for name in names or [None]:
                    key = symbol and symbol.value, name and name.value
                    if key not in records:
                        records[key] = {"symbol": field(note, symbol), "parameter": field(note, name), "old_behaviour": None,
                                        "new_behaviour": None, "version": None, "change_class": None, **shared}
                        earlier = records[key] if len(about) * len(names or [None]) == 1 else None
    content = Extraction(extraction_version=EXTRACTION_VERSION, entry_id=entry.id,
                         records=tuple(Record.model_validate(item) for item in list(records.values())[:60]))
    # The rules cut their quotes out of the note, and still pass the same check as every other source.
    return check(content, entry).extraction


def rules_hash() -> str:
    """The rules and the check that they pass. A frozen score names this hash."""
    hashes = sha256()
    for name in ("rules.py", "schema.py"):
        hashes.update((Path(__file__).with_name(name)).read_bytes().replace(b"\r\n", b"\n"))
    return hashes.hexdigest()
