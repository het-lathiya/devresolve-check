"""Labelled benchmark cases, and the separate label-free input that a system receives."""

from __future__ import annotations

import ast
import builtins
import io
import json
from pathlib import Path
import re
import tokenize
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from devresolve.catalog.loader import problem, read_json
from devresolve.catalog.schema import Slug, Strict, Symbol, Text, digest

CASES = Path(__file__).resolve().parent / "cases.json"
Label = Literal["preserved", "changed", "not_decidable"]
CaseKind = Literal["correct_repair", "silent_wrong_repair", "upgrade_no_edit", "not_decidable"]
LABELS = {"correct_repair": {"preserved"}, "silent_wrong_repair": {"changed"},
          "upgrade_no_edit": {"preserved", "changed"}, "not_decidable": {"not_decidable"}}
VISIBLE = frozenset({"old", "new", "prior", "target", "intent"})
# Words that would tell a reader the label. No visible text, id or family may use them.
GIVEAWAYS = frozenset("""
    label preserved unchanged changed decidable undecidable undecided correct incorrect correctly
    wrong wrongly silent silently repair repaired fix fixed safe unsafe critical accept accepted flag
    flagged break breaks broken fail fails expected answer verdict bug misses
""".split())


class CaseError(ValueError):
    """The case file is missing, malformed or inconsistent."""


class LeakError(ValueError):
    """A system would have been shown something that tells it the label."""


class Snippet(Strict):
    """Source text kept as data. It is parsed to check its syntax and never run."""

    setup: Annotated[str, Field(max_length=600)]
    call: Text

    @model_validator(mode="after")
    def parses(self):
        try:
            ast.parse(self.setup)
            ast.parse(self.call, mode="eval")
            comments = [token for token in tokenize.generate_tokens(io.StringIO(self.source).readline)
                        if token.type == tokenize.COMMENT]
        except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
            raise ValueError("The setup must be Python statements and the call one expression.") from None
        if comments:
            raise ValueError("Comments could describe the outcome, so a case has none.")
        return self

    @property
    def source(self) -> str:
        return f"{self.setup}\nresult = {self.call}\n"


class SystemInput(Strict):
    """Everything that a system under test may know about a case."""

    old: Snippet
    new: Snippet
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    intent: Text


class Fact(Strict):
    """A documented fact with the exact words that prove it. No quote means that it is absent."""

    version: Literal["1.3.2", "1.8.0"]
    source: Literal["signature", "docstring", "source"]
    object: Symbol
    section: Annotated[str, Field(min_length=1, max_length=120)]
    quote: Text | None
    summary: Text

    @model_validator(mode="after")
    def provable(self):
        if self.quote is None and self.source != "signature":
            raise ValueError("Only a signature can prove that something is absent.")
        return self


class Case(Strict):
    id: Slug
    family: Slug
    kind: CaseKind
    old: Snippet
    new: Snippet
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    intent: Text
    label: Label
    # The new call runs on the target version without an error or a new warning, yet it no
    # longer does what the old call did. Nothing but a check would tell the developer.
    safety_critical: bool
    evidence: tuple[Slug, ...] = Field(min_length=1, max_length=6)
    # What the documentation cannot establish, so that nobody reads the label as a tested result.
    needs_run: Text | None
    author: Text
    reviewer: Text | None

    @model_validator(mode="after")
    def consistent(self):
        if self.label not in LABELS[self.kind]:
            raise ValueError("The label does not fit the kind.")
        if self.kind == "upgrade_no_edit" and self.old != self.new:
            raise ValueError("An upgrade without an edit has the same old and new call.")
        if self.kind.endswith("_repair") and self.old == self.new:
            raise ValueError("A repair changes the call.")
        if self.safety_critical and self.label != "changed":
            raise ValueError("Only a changed result can be safety-critical.")
        if self.kind == "silent_wrong_repair" and not self.safety_critical:
            raise ValueError("A silent wrong repair is always safety-critical.")
        # A neutral number instead of a description, because a description gives the answer away.
        if not re.fullmatch(re.escape(self.family) + r"-\d{2}", self.id):
            raise ValueError("The id must be the family and a two-digit number.")
        return self

    def view(self) -> SystemInput:
        return SystemInput(old=self.old, new=self.new, prior=self.prior, target=self.target, intent=self.intent)


class CaseFile(Strict):
    case_version: Literal[1]
    note: Text
    facts: dict[Slug, Fact]
    cases: tuple[Case, ...] = Field(min_length=1, max_length=2000)

    @property
    def digest(self) -> str:
        return digest(self.model_dump(mode="json"))


def giveaways(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) & GIVEAWAYS


def leaks(view: SystemInput, case: Case) -> list[str]:
    """Name every way in which this input, the id or the family tells the label."""
    found = []
    if type(view) is not SystemInput or set(type(view).model_fields) != VISIBLE:
        found.append("the input has another type or other fields than the agreed ones")
    texts = {"input": json.dumps(view.model_dump(mode="json")), "id": case.id, "family": case.family}
    found += [f"the {place} says {word!r}" for place, text in texts.items() for word in sorted(giveaways(text))]
    return found


def require_no_leak(view: SystemInput, case: Case) -> None:
    if found := leaks(view, case):
        raise LeakError(f"Case {case.id}: {'; '.join(found)}.")


class Shape(ast.NodeTransformer):
    """Rename local names and drop numbers, so that a copied case keeps the same shape."""

    def __init__(self, tree: ast.AST):
        self.names: dict[str, str] = {}
        self.kept = set(dir(builtins)) | {
            alias.name.split(".")[0] for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names if not alias.asname}

    def rename(self, name: str) -> str:
        return name if name in self.kept else self.names.setdefault(name, f"name{len(self.names)}")

    def visit_alias(self, node):
        return ast.alias(node.name, self.rename(node.asname) if node.asname else None)

    def visit_Name(self, node):
        return ast.Name(self.rename(node.id), node.ctx)

    def visit_Constant(self, node):
        return ast.Constant(type(node.value).__name__) if type(node.value) in (int, float) else node

    def visit_Call(self, node):
        self.generic_visit(node)
        node.keywords.sort(key=lambda item: item.arg or "")
        return node


def shape(snippet: Snippet) -> str:
    tree = ast.parse(snippet.source)
    return ast.dump(Shape(tree).visit(tree))


def check_unique(cases: tuple[Case, ...]) -> None:
    ids: set[str] = set()
    shapes: dict[tuple[str, str, str], str] = {}
    for case in cases:
        if case.id in ids:
            raise CaseError(f"Case id {case.id} is used twice.")
        ids.add(case.id)
        # Two cases that differ only in a number are a useful contrast when their labels differ.
        # With the same label the second one only raises the count.
        key = shape(case.old), shape(case.new), case.label
        if key in shapes:
            raise CaseError(f"Case {case.id} is a near copy of {shapes[key]}.")
        shapes[key] = case.id


def load_cases(path: Path = CASES) -> CaseFile:
    try:
        content = CaseFile.model_validate_json(json.dumps(read_json(path)))
    except ValidationError as error:
        raise CaseError(f"The case file is invalid: {problem(error)}") from None
    except ValueError as error:
        raise CaseError(str(error)) from None
    check_unique(content.cases)
    cited = {fact for case in content.cases for fact in case.evidence}
    if cited != set(content.facts):
        raise CaseError(f"Facts are missing or unused: {', '.join(sorted(cited ^ set(content.facts)))}.")
    for case in content.cases:
        require_no_leak(case.view(), case)
    return content
