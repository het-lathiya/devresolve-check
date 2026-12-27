"""Turn one release note file into single entries.

Only list items are entries. Running text, for example the highlights, is counted and not guessed at.
Names of contributors are removed, because they say nothing about a change and are personal data.
Numbers of pull requests move to a separate list, which only serves to find the source again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

TAGS = {"majorfeature": "major-feature", "feature": "feature", "efficiency": "efficiency",
        "enhancement": "enhancement", "fix": "fix", "api": "api", "apichange": "api"}
TAG = re.compile(r"\|(Major ?Feature|Feature|Efficiency|Enhancement|Fix|API(?: Change)?)\|", re.I)
RULE = re.compile(r"^([=\-.~^*\"'])\1{2,}$")
RELEASE = re.compile(r"^Version (\d+\.\d+\.\d+)(?:\.post\d+)?$")
MODULE = re.compile(r"^(?::mod:)?`(sklearn(?:\.[a-z_]+)*)`$")
ITEM = re.compile(r"^(\s*)[-*] +(?=\S)")
# The same kind of section has different names over the years.
SECTIONS = {"changed-models": "changed-models", "fixed-models": "changed-models", "multiple-modules": "many-modules",
            "changes-impacting-all-modules": "many-modules", "changes-impacting-many-modules": "many-modules",
            "changelog": "general", "support-for-array-api": "array-api", "metadata-routing": "metadata-routing",
            "miscellaneous": "miscellaneous", "changes-to-estimator-checks": "estimator-checks"}
SKIPPED = frozenset({"code-and-documentation-contributors"})
REFERENCE = re.compile(r":(?:pr|issue|pull):`\s*#?(\d+)`", re.I)
# A name with a link target of its own is a person. Links to projects carry their address in the text.
# The last two forms are typing errors of the source: a name with an account but no role, and a name after "by".
PERSON = (r"(?::user:`[^`]+`|`[^`<>]+?`_(?![\w_])"
          r"|`[^`<>]+<https?://(?:github\.com/[\w-]+/?|huntr\.dev/users/[^>`]+)>`__?"
          r"|(?<![:`\w])`[^`<>]+ <[\w-]+>`(?![\w_])|(?<=by )(?-i:`[A-Z][^\W\d_]+(?: [A-Z][^\W\d_]+)+`)(?![\w_]))")
NUMBER = r":(?:pr|issue|pull):`\s*#?\d+`"
JOIN = (r"(?:contributed by|initially implemented by|with (?:the )?help (?:of|from)|with contributions? from|thanks to"
        r"|and|by|with|from|in|see(?: also)?|for|to|as well as|et al\.?|initial work|original work|[,.;:&()/])")
CREDIT = re.compile(rf"(?:(?<=\s)|^)(?:{JOIN}\s*)*(?:{NUMBER}|{PERSON})"
                    rf"(?:\s*(?:{JOIN}(?=[\s,.;:()]|$)|{NUMBER}|{PERSON}|[,.;:&()/]))*", re.I)
ROLE = re.compile(r":(?:[a-z]+:)?[a-z]+:`~?([^`]+)`", re.I)
LINK = re.compile(r"`([^`<>]+?)\s*<[^>`]+>`__?")


@dataclass(frozen=True)
class Item:
    release: str
    module: str
    tag: str | None
    text: str
    text_without_tag: str
    line: int
    pull_requests: tuple[int, ...]


@dataclass
class Parsed:
    items: list[Item] = field(default_factory=list)
    # What was seen and is not an entry: reason and line, never the text.
    unparsed: list[tuple[str, int]] = field(default_factory=list)


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def place(title: str) -> str:
    """The module of a heading, or section: and a fixed name for a heading that is not a module."""
    module = MODULE.match(title)
    return module[1] if module else f"section:{SECTIONS.get(slug(title), slug(title))}"


def visible(text: str) -> str:
    """Replace the markup of a reference by what a reader sees."""
    def label(found: re.Match[str]) -> str:
        return "`" + re.sub(r"\s*<[^>]*>$", "", found[1]) + "`"
    return LINK.sub(r"\1", ROLE.sub(label, text))


def without_credit(text: str) -> str:
    """Remove names, and numbers that only point to the discussion. A number inside a sentence is kept as #1."""
    def replace(found: re.Match[str]) -> str:
        part = found[0]
        before, after = text[:found.start()].rstrip(), text[found.end():].lstrip()
        named = re.search(PERSON, part) is not None
        ended = not before or before[-1] in ".;:!?|"
        inside = not ended and bool(after) and not part.rstrip().endswith((".", ";"))
        if inside:
            return " " if named else REFERENCE.sub(r"#\1", part)
        return " " if ended else ". "
    return CREDIT.sub(replace, text)


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"([.,;])(?:\s*[.,;])+(?=\s|$)", r"\1", text)
    text = re.sub(r"\s+([,.;:)])(?=\s|$)", r"\1", text).strip()
    # A list of names was the end of the sentence.
    return re.sub(r"[,;]$", ".", text)


def paragraphs(lines: list[str]) -> list[str]:
    """Join wrapped lines. A nested item starts a new line, and the lines of an example stay as they are."""
    result: list[str] = []
    example = None
    fresh = True
    for line in lines:
        indent = len(line) - len(line.lstrip())
        if not line.strip():
            fresh = True
            continue
        if example is not None and indent > example:
            result.append("    " + line.strip())
            fresh = True
            continue
        example = None
        if fresh or ITEM.match(line):
            result.append(line.strip())
        else:
            result[-1] += " " + line.strip()
        fresh = False
        if line.rstrip().endswith("::"):
            example = indent
    return result


def clean(lines: list[str]) -> str:
    result = []
    for part in paragraphs(lines):
        if part.startswith("    "):
            result.append(part)
            continue
        text = tidy(visible(without_credit(part)))
        if re.search(r"\w", text):
            result.append(text)
    return "\n".join(result)


def without_tags(text: str) -> str:
    # A tag inside an example is removed too, but the example keeps its spaces.
    lines = [TAG.sub("", line).rstrip() if line.startswith("    ")
             else tidy(re.sub(rf"{TAG.pattern}(?:\s*,(?=\s*\|))?", " ", line, flags=re.I)) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def make_item(release: str, module: str, number: int, lines: list[str]) -> Item | None:
    text = clean(lines)
    tags = {TAGS[found.lower().replace(" ", "")] for found in TAG.findall(text)}
    plain = without_tags(text) if tags else text
    if not re.search(r"\w", plain):
        return None
    numbers = tuple(sorted({int(value) for value in REFERENCE.findall("\n".join(lines))}))
    # An item can carry several tags. Choosing one of them would be a guess.
    tag = None if not tags else tags.pop() if len(tags) == 1 else "several"
    return Item(release, module, tag, text, plain, number, numbers)


def split_tagged(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Nested items with tags of their own are entries. The sentence that introduces them stays with each one."""
    starts = [index for index, line in enumerate(lines)
              if index and (found := ITEM.match(line)) and TAG.match(line[found.end():])]
    if not starts:
        return [(0, lines)]
    intro = lines[:starts[0]]
    return [(start, [*intro, "", ITEM.sub(lambda found: found[1], lines[start], count=1), *lines[start + 1:end]])
            for start, end in zip(starts, [*starts[1:], len(lines)])]


def block_end(lines: list[str], index: int) -> int:
    """The first line after an item or comment: not empty and not indented."""
    while index < len(lines) and (not lines[index].strip() or lines[index].startswith(" ")):
        index += 1
    return index


def parse(content: str) -> Parsed:
    lines = content.replace("\r\n", "\n").split("\n")
    result = Parsed()
    release = module = None
    skipped = False
    index = 0
    while index < len(lines):
        line, start = lines[index], index
        following = lines[index + 1] if index + 1 < len(lines) else ""
        found = ITEM.match(line)
        if line.strip() and not RULE.match(line) and RULE.match(following):
            title = line.strip()
            version = RELEASE.match(title)
            if version:
                release, module, skipped = version[1], None, False
            elif release:
                module, skipped = place(title), slug(title) in SKIPPED
            index += 2
        elif line.startswith(".. rubric::"):
            skipped = skipped or slug(line.split("::", 1)[1]) in SKIPPED
            index += 1
        elif line.startswith(".."):
            # A comment, or a directive with its indented content.
            index = block_end(lines, index + 1)
            if "::" in line and release and not skipped and any(text.strip() for text in lines[start + 1:index]):
                result.unparsed.append(("note box", start + 1))
        elif found and not found[1]:
            index = block_end(lines, index + 1)
            if skipped:
                continue
            if release is None:
                result.unparsed.append(("item before the first release", start + 1))
                continue
            for offset, part in split_tagged([" " * found.end() + line[found.end():], *lines[start + 1:index]]):
                item = make_item(release, module or "section:general", start + offset + 1, part)
                if item:
                    result.items.append(item)
                else:
                    result.unparsed.append(("item without text", start + offset + 1))
        elif line.strip() and not RULE.match(line):
            while index < len(lines) and lines[index].strip() and not (index > start and ITEM.match(lines[index])):
                index += 1
            # The date of a release stands alone in bold.
            if release and not skipped and not re.fullmatch(r"\*\*[\w ,]+\*\*", line.strip()):
                result.unparsed.append(("running text", start + 1))
        else:
            index += 1
    return result
