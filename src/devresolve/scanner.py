"""Bounded static Python call inspection. Scanned code is never imported."""

from __future__ import annotations

import ast
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import io
import json
import math
import operator
import os
from pathlib import Path
import re
import stat
import tokenize
import warnings

from devresolve.sources import SYMBOL_MODULES

from .catalog.schema import TARGET


SYMBOLS = {f"sklearn.{module}.{name}": name for name, module in (
    ("mean_squared_error", "metrics"), ("root_mean_squared_error", "metrics"),
    ("OneHotEncoder", "preprocessing"), ("AgglomerativeClustering", "cluster")
)}
assert all(SYMBOL_MODULES[name.casefold()] == qualified.split(".")[1] for qualified, name in SYMBOLS.items())
NAMES = set(SYMBOLS.values())
MODULES = {"sklearn", *(name.rsplit(".", 1)[0] for name in SYMBOLS)}
EXCLUDED = {".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "vendor",
            "vendors", "site-packages", "__pycache__", "build", "dist", "generated",
            ".tox", ".pytest_cache", ".mypy_cache"}
KEYWORDS = {"squared", "sparse", "sparse_output", "affinity", "metric", "linkage", "n_clusters"}
SAFE_STRINGS = {"euclidean", "manhattan", "cosine", "precomputed", "average", "ward", "complete", "single"}
METRICS = {name for name in SYMBOLS if name.endswith("squared_error")}
METRIC_INPUTS = ("y_true", "y_pred")
SENSITIVE = re.compile(r"(?i)(?:gh[pousr]_|github_pat_|sk-[\w-]+|api[_-]?key|password|credential|secret|token|[\w.+-]+@[\w.-]+\.[a-z]{2,})")
Literal = bool | int | float | str | None
NEWLINE = re.compile(r"\r\n|\r|\n")
# Python joins the parts of an imported name one by one, so its time grows with the square of their number.
# A file with a longer name is refused before it is parsed. Real names have fewer than ten parts.
MAX_IMPORT_PARTS = 5000
MAX_PATH_LENGTH = 400
DOTTED = re.compile(r"(?<!\w)(?:\w++(?:\s|\\)*+\.(?:\s|\\)*+){%d}" % MAX_IMPORT_PARTS)


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def safe_name(value: str) -> str:
    if (len(value) > 240 or any(not char.isprintable() or char in "/\\:" for char in value)
            or SENSITIVE.search(value)):
        return "redacted-" + digest(value)[:12]
    return value


def relative_name(path: Path, naming=safe_name) -> str:
    return "/".join(naming(part) for part in path.parts)


@dataclass(frozen=True)
class ScanLimits:
    max_files: int = 500
    max_file_bytes: int = 262_144
    max_total_bytes: int = 16_777_216
    max_depth: int = 20
    max_nodes: int = 20_000
    max_entries: int = 5000
    max_calls: int = 5000
    max_diagnostics: int = 100

    def __post_init__(self):
        ceilings = (5000, 1_048_576, 67_108_864, 50, 100_000, 50_000, 20_000, 500)
        if any(type(value) is not int or not 0 < value <= ceiling
               for value, ceiling in zip(asdict(self).values(), ceilings, strict=True)):
            raise ValueError("Scan limits must be positive and within the documented safety ceilings.")


@dataclass(frozen=True)
class CallFact:
    id: str
    path: str
    line: int
    column: int
    scope: str
    context: str
    symbol: str | None
    module: str | None
    resolution: str
    reason: str
    arguments: dict[str, Literal]
    unknown_arguments: list[str]
    dynamic_kwargs: bool
    positional_count: int
    starred_args: bool
    unsupported_keywords: int
    fingerprint: str


@dataclass
class Coverage:
    entries_considered: int = 0
    files_considered: int = 0
    files_inspected: int = 0
    files_skipped: int = 0
    parse_failures: int = 0
    directories_skipped: int = 0
    bytes_inspected: int = 0
    calls_recognized: int = 0
    calls_unresolved: int = 0
    other_calls: int = 0
    unsupported_patterns: int = 0
    diagnostics_omitted: int = 0


@dataclass
class ScanResult:
    status: str
    snapshot_digest: str
    coverage: Coverage
    limits: ScanLimits
    calls: list[CallFact] = field(default_factory=list)
    diagnostics: list[dict] = field(default_factory=list)


class ScanLimitError(ValueError):
    pass


def character_column(line: str, offset: int, starts: dict[str, list[int]]) -> int:
    """The parser counts UTF-8 bytes from 0. People and editors count characters from 1.

    Starts keeps, for every line that needs it, the byte at which each character begins. One line can hold
    thousands of calls, and must not be read again for each of them.
    """
    if line.isascii():
        return offset + 1
    if line not in starts:
        starts[line] = [index for index, byte in enumerate(line.encode("utf-8", "replace")) if byte & 0xC0 != 0x80]
    return bisect_left(starts[line], offset) + 1


def refuse_long_imports(text: str):
    """Raise when an import statement names a path with too many parts. Text and comments do not count."""
    if not DOTTED.search(text):
        return
    parts = 0
    importing = False
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.NAME and token.string in ("import", "from"):
                parts, importing = 0, True
            elif token.type in (tokenize.NEWLINE, tokenize.NL) or token.string == ";":
                importing = False
            elif importing and token.string == ".":
                parts += 1
                if parts >= MAX_IMPORT_PARTS:
                    raise ScanLimitError("name_limit")
            elif token.type != tokenize.NAME:
                parts = 0
    except (tokenize.TokenError, SyntaxError):
        return  # the parser reports it


def chain(node: ast.AST) -> tuple[ast.AST, list[ast.Attribute]]:
    """What a.b.c starts with, and its attributes in reading order. A loop, because a chain can be very long."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node)
        node = node.value
    return node, attributes[::-1]


def root_name(node: ast.AST) -> str | None:
    node = chain(node)[0]
    return node.id if isinstance(node, ast.Name) else None


class Bindings(ast.NodeVisitor):
    """Names possibly assigned in one lexical scope, excluding nested bodies."""

    def __init__(self):
        self.names: set[str] = set()
        self.non_imports: set[str] = set()
        self.import_counts: Counter[str] = Counter()
        self.wildcard = False

    @property
    def unstable(self) -> set[str]:
        return self.non_imports | {name for name, count in self.import_counts.items() if count > 1}

    def mark(self, name: str):
        self.names.add(name)
        self.non_imports.add(name)

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.mark(node.id)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)) and (name := root_name(node)):
            self.mark(name)
        self.visit(chain(node)[0])

    def visit_Import(self, node):
        names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        self.names.update(names)
        self.import_counts.update(names)

    def visit_ImportFrom(self, node):
        names = [alias.asname or alias.name for alias in node.names if alias.name != "*"]
        self.names.update(names)
        self.import_counts.update(names)
        self.wildcard |= any(alias.name == "*" for alias in node.names)

    def visit_FunctionDef(self, node):
        self.mark(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node):
        pass

    def visit_ExceptHandler(self, node):
        if node.name:
            self.mark(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.mark(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self.mark(node.name)

    def visit_MatchMapping(self, node):
        if node.rest:
            self.mark(node.rest)
        self.generic_visit(node)

    def visit_Global(self, node):
        for name in node.names:
            self.mark(name)

    visit_Nonlocal = visit_Global


def bindings(nodes: list[ast.AST]) -> Bindings:
    visitor = Bindings()
    for node in nodes:
        visitor.visit(node)
    return visitor


def literal(node: ast.AST) -> tuple[bool, Literal]:
    value = node.value if isinstance(node, ast.Constant) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
            value = (-1 if isinstance(node.op, ast.USub) else 1) * node.operand.value
        else:
            return False, None
    elif not isinstance(node, ast.Constant):
        return False, None
    if value is None or type(value) is bool:
        return True, value
    if type(value) is int and abs(value) <= 10**9:
        return True, value
    if type(value) is float and math.isfinite(value) and abs(value) <= 10**9:
        return True, value
    if isinstance(value, str) and value in SAFE_STRINGS:
        return True, value
    return False, None


class CallVisitor(ast.NodeVisitor):
    def __init__(self, path: str, tree: ast.Module, max_calls: int, data_keywords: bool = False,
                 lines: list[str] | None = None):
        self.path = path
        self.lines = lines or []
        self.starts: dict[str, list[int]] = {}
        self.max_calls = max_calls
        self.data_keywords = data_keywords
        self.env: dict[str, str | None] = {}
        self.aliases: set[str] = set()
        self.scope = ["<module>"]
        module_bindings = bindings(tree.body)
        self.future_rebindings = module_bindings.unstable
        self.future_wildcard = module_bindings.wildcard
        self.class_outer: dict[str, str | None] | None = None
        self.parents: list[ast.AST] = []
        self.conditional = 0
        self.calls: list[CallFact] = []
        self.fingerprints: Counter[str] = Counter()
        self.other_calls = 0
        self.unsupported = 0

    def visit(self, node):
        self.parents.append(node)
        try:
            return super().visit(node)
        finally:
            self.parents.pop()

    def bind(self, name: str, value: str | None):
        if value in MODULES or value in SYMBOLS:
            self.aliases.add(name)
            self.env[name] = value if not self.conditional else None
        else:
            self.env[name] = None

    def visit_Import(self, node):
        for alias in node.names:
            self.bind(alias.asname or alias.name.split(".")[0],
                      alias.name if alias.asname else alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.unsupported += 1
                for name in list(self.env):
                    self.bind(name, None)
                continue
            # No supported path is that long, and a file can repeat a long module for thousands of names.
            known = not node.level and node.module and len(node.module) <= MAX_PATH_LENGTH
            self.bind(alias.asname or alias.name, f"{node.module}.{alias.name}" if known else None)

    def visit_Attribute(self, node):
        self.visit(chain(node)[0])

    def resolve(self, node: ast.AST) -> str | None:
        root, attributes = chain(node)
        base = self.env.get(root.id) if isinstance(root, ast.Name) else None
        return ".".join([base, *(item.attr for item in attributes)]) if base else None

    def context(self) -> str:
        for node in reversed(self.parents[:-1]):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                return "assignment:" + safe_name(target.id) if isinstance(target, ast.Name) else "assignment"
            if isinstance(node, ast.Return):
                return "return"
            if isinstance(node, ast.stmt):
                return type(node).__name__.lower()
        return "expression"

    @staticmethod
    def metric_inputs(symbol: str | None, node: ast.Call) -> set[str]:
        """Data keywords that fill the inputs left open by the positional ones, or nothing on a conflict."""
        if symbol not in METRICS or len(node.args) > len(METRIC_INPUTS):
            return set()
        names = [keyword.arg for keyword in node.keywords if keyword.arg in {*METRIC_INPUTS, "sample_weight"}]
        inputs = {name for name in names if name != "sample_weight"}
        if len(set(names)) != len(names) or inputs != set(METRIC_INPUTS[len(node.args):]):
            return set()
        return set(names)

    def visit_Call(self, node):
        symbol = self.resolve(node.func)
        root = root_name(node.func)
        bare_unknown = (isinstance(node.func, ast.Name) and root in NAMES and root not in self.env)
        uncertain = root in self.aliases or bare_unknown or root == "sklearn"
        if symbol not in SYMBOLS and not uncertain:
            self.other_calls += 1
            self.generic_visit(node)
            return
        if len(self.calls) >= self.max_calls:
            raise ScanLimitError("call_limit")
        resolved = symbol in SYMBOLS
        known: dict[str, Literal] = {}
        unknown: set[str] = set()
        dynamic = False
        unsupported = 0
        starred = any(isinstance(arg, ast.Starred) for arg in node.args)
        positional = len(node.args)
        data = self.metric_inputs(symbol, node) if self.data_keywords and not starred else set()
        positional += len(data & set(METRIC_INPUTS))
        for keyword in node.keywords:
            if keyword.arg is None:
                dynamic = True
            elif keyword.arg in data:
                continue
            elif keyword.arg not in KEYWORDS:
                unsupported += 1
            else:
                valid, value = literal(keyword.value)
                if valid and keyword.arg not in known and keyword.arg not in unknown:
                    known[keyword.arg] = value
                else:
                    known.pop(keyword.arg, None)
                    unknown.add(keyword.arg)
        self.unsupported += unsupported + int(dynamic) + int(starred) + len(unknown) + int(not resolved)
        scope = ".".join(self.scope)
        context = self.context()
        fingerprint = digest({"symbol": symbol if resolved else None, "arguments": known, "unknown": sorted(unknown),
                              "dynamic": dynamic, "positional": positional, "starred": starred,
                              "unsupported_keywords": unsupported})
        identity = digest([self.path, scope, context, fingerprint])
        text = self.lines[node.lineno - 1] if node.lineno <= len(self.lines) else ""
        self.fingerprints[identity] += 1
        self.calls.append(CallFact(
            digest([identity, self.fingerprints[identity]])[:24], self.path, node.lineno,
            character_column(text, node.col_offset, self.starts),
            scope, context, symbol if resolved else None, symbol.rsplit(".", 1)[0] if resolved else None,
            "resolved" if resolved else "unresolved",
            "explicit_supported_import" if resolved else "uncertain_or_shadowed_import",
            known, sorted(unknown), dynamic, positional, starred, unsupported, fingerprint))
        self.generic_visit(node)

    def _assign(self, targets):
        for target in targets:
            for name in bindings([target]).names:
                self.bind(name, None)

    def visit_Assign(self, node):
        self.visit(node.value)
        self._assign(node.targets)

    def visit_AnnAssign(self, node):
        if node.value:
            self.visit(node.value)
            self._assign([node.target])

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self._assign([node.target])

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        self._assign([node.target])

    def visit_Delete(self, node):
        self._assign(node.targets)

    def _scope(self, name, body, local_names, *, class_scope=False):
        previous, aliases = self.env, self.aliases.copy()
        previous_future, previous_class = self.future_rebindings, self.class_outer
        previous_wildcard = self.future_wildcard
        outer = self.class_outer if self.class_outer is not None else previous
        self.env = outer.copy()
        local = bindings(body)
        possibly_shadowed = set(outer) if previous_wildcard else set()
        for key in self.future_rebindings | set(local_names) | local.names | possibly_shadowed:
            self.env[key] = None
        self.future_rebindings = previous_future | local.unstable
        self.future_wildcard = previous_wildcard or local.wildcard
        self.class_outer = outer if class_scope else None
        self.scope.append(safe_name(name))
        try:
            for child in body:
                self.visit(child)
        finally:
            self.scope.pop()
            self.env, self.aliases = previous, aliases
            self.future_rebindings, self.class_outer = previous_future, previous_class
            self.future_wildcard = previous_wildcard

    def visit_FunctionDef(self, node):
        for child in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
            if child is not None:
                self.visit(child)
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        args += [arg for arg in (node.args.vararg, node.args.kwarg) if arg]
        self._scope(node.name, node.body, [arg.arg for arg in args])
        self.bind(node.name, None)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for child in [*node.bases, *node.decorator_list, *(key.value for key in node.keywords)]:
            self.visit(child)
        # Class attributes are not lexical bindings in methods. Conservatively
        # flag class-local names when inspecting any nested call.
        self._scope(node.name, node.body, [], class_scope=True)
        self.bind(node.name, None)

    def visit_Lambda(self, node):
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        args += [arg for arg in (node.args.vararg, node.args.kwarg) if arg]
        self._scope("<lambda>", [node.body], [arg.arg for arg in args])

    def _control(self, node):
        possibly_bound = bindings([node]).names
        for name in possibly_bound:
            self.bind(name, None)
        self.conditional += 1
        try:
            self.generic_visit(node)
        finally:
            self.conditional -= 1
            for name in possibly_bound:
                self.bind(name, None)

    visit_If = _control
    visit_For = _control
    visit_AsyncFor = _control
    visit_While = _control
    visit_Try = _control
    visit_TryStar = _control
    visit_Match = _control
    visit_With = _control
    visit_AsyncWith = _control

    def _comprehension(self, node):
        previous = self.env.copy()
        try:
            self._control(node)
        finally:
            self.env = previous

    visit_ListComp = _comprehension
    visit_SetComp = _comprehension
    visit_DictComp = _comprehension
    visit_GeneratorExp = _comprehension


def unsafe(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def safe_read(path: Path, root: Path, allowance: int) -> bytes:
    if unsafe(path) or not path.resolve(strict=True).is_relative_to(root):
        raise ScanLimitError("unsafe_path")
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ScanLimitError("nonregular_file")
    if before.st_size > allowance:
        raise ScanLimitError("byte_limit")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if ((before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)
                or not stat.S_ISREG(opened.st_mode) or unsafe(path)
                or not path.resolve(strict=True).is_relative_to(root)):
            raise ScanLimitError("changed_path")
        data = stream.read(allowance + 1)
    if len(data) > allowance:
        raise ScanLimitError("byte_limit")
    return data


def parse_source(data: bytes, limits: ScanLimits) -> tuple[str, ast.Module]:
    if b"\0" in data:
        raise ValueError
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    text = data.decode(encoding)
    refuse_long_imports(text)
    tree = ast.parse(text, filename="<source>")
    for count, _ in enumerate(ast.walk(tree), 1):
        if count > limits.max_nodes:
            raise ScanLimitError("ast_limit")
    return text, tree


def ignored(path: Path, relative: str, depth: int) -> bool:
    return path.name.casefold() in EXCLUDED or path.name.startswith(".")


def walk_files(root: Path, limits: ScanLimits, coverage: Coverage, wanted, diagnose, inspect,
               excluded=ignored, naming=safe_name):
    """Visit the wanted files in a stable order, within the limits and never through a link."""

    def walk(directory: Path, depth: int):
        relative = relative_name(directory.relative_to(root), naming) or "."
        if depth > limits.max_depth:
            coverage.directories_skipped += 1
            diagnose(relative, "depth_limit")
            return
        try:
            if unsafe(directory) or not directory.resolve(strict=True).is_relative_to(root):
                raise ScanLimitError("unsafe_directory")
            entries = []
            with os.scandir(directory) as iterator:
                for entry in iterator:
                    if coverage.entries_considered >= limits.max_entries:
                        diagnose(relative, "entry_limit")
                        return
                    coverage.entries_considered += 1
                    entries.append(entry.name)
        except (OSError, RuntimeError, ScanLimitError):
            diagnose(relative, "unreadable_or_unsafe_directory")
            return
        for name in sorted(entries, key=lambda value: (value.casefold(), value)):
            path = directory / name
            rel = relative_name(path.relative_to(root), naming)
            try:
                if wanted(path) and coverage.files_considered >= limits.max_files:
                    diagnose(rel, "file_limit")
                    return
                if unsafe(path):
                    if wanted(path):
                        coverage.files_considered += 1
                        coverage.files_skipped += 1
                    else:
                        coverage.directories_skipped += 1
                    diagnose(rel, "unsafe_link")
                elif path.is_dir():
                    if excluded(path, rel, depth + 1):
                        coverage.directories_skipped += 1
                    else:
                        walk(path, depth + 1)
                elif wanted(path):
                    inspect(path, rel)
            except (OSError, RuntimeError):
                diagnose(rel, "unreadable_entry")

    walk(root, 0)


def scan(root: Path, limits: ScanLimits = ScanLimits(), *, data_keywords: bool = False) -> ScanResult:
    """Collect facts about calls of the reviewed APIs.

    With data_keywords, y_true= and y_pred= count as the positional inputs of an error metric and
    sample_weight= is accepted. The default keeps the facts and ids of earlier reports.
    """
    coverage = Coverage()
    diagnostics: list[dict] = []
    calls: list[CallFact] = []
    identities: list[tuple[str, str]] = []
    incomplete = False

    def diagnose(path: str, code: str):
        nonlocal incomplete
        incomplete = True
        if len(diagnostics) < limits.max_diagnostics:
            diagnostics.append({"path": path, "code": code})
        else:
            coverage.diagnostics_omitted += 1

    try:
        if unsafe(root) or not root.is_dir():
            raise OSError
        root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        diagnose(".", "invalid_root")
        return ScanResult("failed", digest([]), coverage, limits, calls, diagnostics)

    def inspect(path: Path, relative: str):
        coverage.files_considered += 1
        try:
            allowance = min(limits.max_file_bytes, limits.max_total_bytes - coverage.bytes_inspected)
            if allowance <= 0:
                raise ScanLimitError("aggregate_byte_limit")
            data = safe_read(path, root, allowance)
            coverage.bytes_inspected += len(data)
            identities.append((relative, sha256(data).hexdigest()))
        except (OSError, RuntimeError, ScanLimitError) as exc:
            coverage.files_skipped += 1
            diagnose(relative, str(exc) if isinstance(exc, ScanLimitError) else "unreadable_file")
            return
        try:
            text, tree = parse_source(data, limits)
            visitor = CallVisitor(relative, tree, limits.max_calls - len(calls), data_keywords, NEWLINE.split(text))
            visitor.visit(tree)
        except (SyntaxError, UnicodeError, LookupError, ValueError, RecursionError, MemoryError) as exc:
            coverage.parse_failures += 1
            diagnose(relative, str(exc) if isinstance(exc, ScanLimitError) else "parse_failure")
            return
        coverage.files_inspected += 1
        calls.extend(visitor.calls)
        coverage.other_calls += visitor.other_calls
        coverage.unsupported_patterns += visitor.unsupported

    walk_files(root, limits, coverage, lambda path: path.suffix == ".py", diagnose, inspect)
    calls.sort(key=lambda call: (call.path, call.line, call.column, call.id))
    coverage.calls_recognized = sum(call.resolution == "resolved" for call in calls)
    coverage.calls_unresolved = len(calls) - coverage.calls_recognized
    status = "failed" if incomplete and not coverage.files_inspected else "partial" if incomplete else "complete"
    return ScanResult(status, digest(sorted(identities)), coverage, limits, calls, diagnostics)


# The part below serves the catalog checker. It looks for any symbol of a vocabulary, follows
# partial objects and scorers, reads notebooks, and records what it cannot decide.

HELPERS = {"sklearn", "functools", "importlib"}
NOTEBOOK = ".ipynb"
SUFFIXES = {".py", ".pyw", NOTEBOOK}
# Folders that never hold project code. The other names in EXCLUDED may, so their code is mentioned.
FOREIGN = {"__pycache__", "node_modules", "site-packages", ".git", ".hg", ".svn", ".jj", ".venv", ".tox", ".nox", ".direnv",
           ".pixi", ".conda", ".eggs", ".cache", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache", ".ruff_cache",
           ".hypothesis"}
# Kernels that run Python under another name. Names with "python" in them need no entry.
PYTHON_KERNELS = {"pyspark", "sage", "sagemath"}
# What looks like a real key or address. A file may well be called tokenizer.py or password_utils.py.
SECRET_NAME = re.compile(r"(?i)(?<![a-z0-9])(?:gh[pousr]_[a-z0-9]{10,}|github_pat_[a-z0-9_]{10,}"
                         r"|sk-(?!learn)(?=[\w-]*\d)[\w-]{12,})|[\w.+-]+@[\w.-]+\.[a-z]{2,}")
PARTIAL = "functools.partial"
IMPORT_MODULE = "importlib.import_module"
MAKE_SCORER = {"sklearn.metrics.make_scorer", "sklearn.metrics._scorer.make_scorer"}
# Settings of make_scorer itself in either version. It passes every other keyword to the metric.
SCORER_KEYWORDS = {"score_func", "greater_is_better", "needs_proba", "needs_threshold", "response_method"}
# Attributes that give the object, or a way to call it, under another form.
DISGUISES = {"__dict__", "__init__", "__new__", "__call__", "__wrapped__", "__func__"}
# Built-ins that inspect an object without calling it later.
INSPECTORS = {"isinstance", "issubclass", "type", "print", "repr", "str", "id", "help", "hasattr", "callable"}
CONTAINERS = (ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
              ast.Lambda)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
JUMPS = (ast.Raise, ast.Return, ast.Continue, ast.Break)
UNSET = object()
# A name is followed through this many possible paths, and a path up to this size. Real code stays far below.
MAX_PATHS = 32
MAX_PARTS = 12
PYTHON_CELLS = {"time", "timeit", "capture", "prun", "memit", "python", "python3"}
TIMED_LINE = re.compile(r"([ \t]*)%(?:time|timeit|prun|memit)[ \t]+(?:-[A-Za-z]+(?: ?\d+)? +)*(?=[^\s-])")
ASSIGNED_MAGIC = re.compile(r"([\w., \t\[\]]+=)[ \t]*[!%]")


@dataclass(frozen=True)
class Watched:
    """A parameter of interest: its place without a name (None: keyword only) and the literals that matter."""

    position: int | None = None
    values: tuple[Literal, ...] = ()


class Vocabulary:
    """Symbols to look for, with their parameters. Aliases map other public paths to a symbol.

    Only relevant symbols can produce a result. The others are recognized to count their calls.
    A removed name already fails where it is imported or read. A deprecated name still works.
    Present holds the paths that the target version certainly has.
    """

    def __init__(self, symbols: dict[str, dict[str, Watched]], aliases: dict[str, str] | None = None,
                 relevant: set[str] | None = None, removed: set[str] = frozenset(),
                 deprecated: set[str] = frozenset(), present: frozenset[str] = frozenset()):
        self.symbols = symbols
        self.present = present
        self.removed = removed
        self.deprecated = deprecated
        self.paths = {**(aliases or {}), **{symbol: symbol for symbol in symbols}}
        self.modules: set[str] = set()
        self.names: dict[str, set[str]] = {}
        self.members: dict[str, set[str]] = {}
        self.endings: dict[str, list[tuple[str, str, str]]] = {}
        for path, symbol in self.paths.items():
            parts = path.split(".")
            # A method belongs to its class, so the module ends before the first capitalized part.
            cut = next((index for index, part in enumerate(parts) if part[0].isupper()), len(parts) - 1)
            self.endings.setdefault(parts[-1], []).append((symbol, ".".join(parts[:cut]), ".".join(parts[cut:])))
            if relevant is None or symbol in relevant:
                self.modules.update(".".join(parts[:end]) for end in range(1, cut + 1))
                owner = ".".join(parts[:cut + 1])
                self.names.setdefault(parts[cut], set()).add(owner)
                self.members.setdefault(owner, set()).add(symbol)

    def resolve(self, path: str) -> tuple[set[str], bool]:
        """Symbols that a dotted path may name, and whether that is certain.

        A private module such as sklearn.cluster._kmeans holds the object that sklearn.cluster exports.
        Another path with the same last name is only a possibility. For a removed name, a different public
        module is no possibility at all: sklearn.utils.parallel.delayed replaces sklearn.utils.fixes.delayed.
        """
        if path in self.paths:
            return {self.paths[path]}, True
        if not path.startswith("sklearn."):
            return set(), True
        found = [item for item in self.endings.get(path.rsplit(".", 1)[1], ()) if path.endswith("." + item[2])]
        private = {symbol for symbol, package, _ in found if path.startswith(package + "._")}
        if len(private) == 1:
            return private, True
        possible = {symbol for symbol, _, tail in found
                    if "." not in tail and (symbol not in self.removed or "._" in path)}
        return possible, not possible

    def removed_in(self, path: str) -> tuple[str, bool] | None:
        """The removed symbol that a path names or passes through, and whether that is certain."""
        parts = path.split(".")
        for end in range(2, len(parts) + 1):
            if (symbol := self.paths.get(".".join(parts[:end]))) in self.removed:
                return symbol, True
        # A private module can keep a name that its public package has lost.
        found = self.resolve(path)[0] & self.removed
        return (min(found), False) if found else None


@dataclass(frozen=True)
class Argument:
    """What is known about a value. Only a literal that the vocabulary lists is kept."""

    # "known", "equal" (an equal number of another type, such as 0 for 0.0), "other" (a literal outside
    # the vocabulary) or "unknown"
    state: str
    value: Literal = None
    by_position: bool = False


@dataclass(frozen=True)
class Arguments:
    given: dict[str, Argument] = field(default_factory=dict)
    positional: int = 0
    starred: bool = False
    dynamic: bool = False
    open: bool = False  # a later call that is not visible here can add or replace arguments
    # The expressions themselves, for a comparison of two calls. They are never written to a report.
    names: dict[str, ast.expr] = field(default_factory=dict, compare=False, repr=False)
    places: tuple[ast.expr, ...] = field(default=(), compare=False, repr=False)
    expanded: tuple[ast.expr, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class Value:
    """What a name or expression may refer to. A partial object also carries its bound arguments."""

    paths: frozenset[str]
    certain: bool = True
    bound: Arguments | None = None
    origin: int = 0
    keywords: tuple[ast.keyword, ...] = ()  # given to a partial make_scorer


@dataclass(frozen=True)
class Use:
    path: str
    cell: int | None
    line: int
    column: int
    scope: str
    # "call", "subclass", "name" (a removed name), "reference" (passed on, not called here), "lookup" or,
    # only when asked for, "outside" (a scikit-learn call without an entry)
    form: str
    certain: bool
    calls: tuple[tuple[str, Arguments], ...]
    node: ast.AST | None = field(default=None, compare=False, repr=False)
    statement: ast.stmt | None = field(default=None, compare=False, repr=False)
    older: bool = False  # the code certainly does not run on the target version, only on older ones


@dataclass(frozen=True)
class Gap:
    path: str
    cell: int | None
    line: int | None
    code: str


@dataclass(frozen=True)
class Source:
    """One parsed module or notebook cell. Shifts are characters removed before the code of a line."""

    cell: int | None
    lines: list[str]
    body: list[ast.stmt]
    shifts: dict[int, int] = field(default_factory=dict)
    commands: list[tuple[int, str]] = field(default_factory=list)  # removed notebook commands, never shown
    starts: dict[str, list[int]] = field(default_factory=dict)  # see character_column


@dataclass
class UseScan:
    status: str
    coverage: Coverage
    notebooks_inspected: int = 0
    cells_inspected: int = 0
    calls_outside: int = 0
    folders_excluded: int = 0
    uses: list[Use] = field(default_factory=list)
    trees: dict[str, list[ast.stmt]] = field(default_factory=dict)  # only when asked for
    gaps: list[Gap] = field(default_factory=list)


class LocalNames(Bindings):
    """Names that belong to one function: no attribute owners, comprehension variables or global names."""

    def __init__(self):
        super().__init__()
        self.declared: set[str] = set()

    def visit_Attribute(self, node):
        self.visit(chain(node)[0])

    def visit_BinOp(self, node):
        while isinstance(node, ast.BinOp):  # a long sum nests to the left
            self.visit(node.right)
            node = node.left
        self.visit(node)

    def visit_ListComp(self, node):
        for item in ast.walk(node):
            if isinstance(item, ast.NamedExpr):
                self.visit(item.target)

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_Global(self, node):
        self.declared.update(node.names)

    visit_Nonlocal = visit_Global


def local_names(nodes: list[ast.AST]) -> set[str]:
    visitor = LocalNames()
    for node in nodes:
        visitor.visit(node)
    return visitor.names - visitor.declared


def local_nodes(nodes: list[ast.stmt]):
    """Nodes that run in the same scope."""
    pending = list(nodes)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


@dataclass
class Scope:
    kind: str
    label: str
    parent: Scope | None
    body: list[ast.stmt]
    names: set[str]
    env: dict[str, Value | None] = field(default_factory=dict)
    first: dict[str, Value | None] = field(default_factory=dict)
    sure: set[str] = field(default_factory=set)
    journal: list[tuple] = field(default_factory=list)
    branches: int = 0
    candidates: dict[str, set[str]] | None = None


def imported(node: ast.Import | ast.ImportFrom):
    """Bound name and dotted path of each import. A star import has no bound name.

    A module whose path is too long is returned without the imported name. It is refused in any case, and
    joining it with thousands of names would be slow.
    """
    for alias in node.names:
        if isinstance(node, ast.Import):
            top = alias.name.split(".")[0]
            yield alias.asname or top, alias.name if alias.asname else top
            continue
        module = node.module if node.module and not node.level else ""
        if alias.name == "*":
            yield None, module
        elif not fits(module):
            yield alias.asname or alias.name, module
        else:
            yield alias.asname or alias.name, f"{module}.{alias.name}" if module else ""


def top_level(path: str) -> str:
    end = path.find(".")
    return path if end < 0 else path[:end]


def tracked(path: str) -> bool:
    return top_level(path) in HELPERS


def fits(path: str) -> bool:
    return len(path) <= MAX_PATH_LENGTH and path.count(".") < MAX_PARTS


class UseVisitor(ast.NodeVisitor):
    """Follow names in execution order. Function bodies run last, with the final names around them."""

    def __init__(self, path: str, vocabulary: Vocabulary, max_uses: int, keep_outside: bool = False):
        self.path = path
        self.keep_outside = keep_outside
        self.vocabulary = vocabulary
        self.max_uses = max_uses
        self.uses: list[Use] = []
        self.outside = 0
        self.stars: list[str] = []
        self.shared: dict[str, set[str]] = {}
        self.uses_sklearn = False
        self.quiet = 0
        self.hidden: Counter[str] = Counter()
        self.pending: list[tuple] = []
        self.partials: list[tuple] = []
        self.consumed: set[int] = set()
        self.guarded = 0
        self.imports: dict[str, tuple] = {}
        self.statement: ast.stmt | None = None
        self.limited: tuple[int | None, int] | None = None  # where a name could no longer be followed

    def run(self, sources: list[Source]):
        body = [node for source in sources for node in source.body]
        self.prepare(body)
        self.scope = Scope("module", "<module>", None, body, local_names(body))
        for self.source in sources:
            self.visit_all(self.source.body)
        while self.pending:
            following, self.pending = self.pending, []
            for self.source, parent, label, statements, names, parameters in following:
                self.scope = Scope("function", label, parent, statements, names | parameters)
                for name in parameters:
                    self.scope.env[name] = self.scope.first[name] = None
                self.visit_all(statements)
        for value, self.source, self.scope, node in self.partials:
            if value.origin not in self.consumed:
                self.escape(value, node)
        used = {symbol for use in self.uses for symbol, _ in use.calls}
        for symbol, (self.source, self.scope, node) in self.imports.items():
            if symbol not in used:  # imported only, perhaps for another module
                self.record(node, "reference", True, [(symbol, Arguments(open=True))])

    def prepare(self, body: list[ast.stmt]):
        """Names declared global or nonlocal can change from another function, so they are never certain."""
        imports = []
        for statement in body:
            for node in ast.walk(statement):
                if isinstance(node, (ast.Global, ast.Nonlocal)):
                    for name in node.names:
                        self.shared.setdefault(name, set())
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports.extend(imported(node))
        for name, path in imports:
            self.uses_sklearn |= top_level(path) == "sklearn"
            # One path too many is kept, so that a use of the name reports the limit.
            if name in self.shared and tracked(path) and fits(path) and len(self.shared[name]) <= MAX_PATHS:
                self.shared[name].add(path)

    # Names

    def keep(self, paths) -> frozenset[str]:
        """Bound the paths of a name. What is dropped is noted, so the result names the place."""
        kept = sorted(path for path in paths if fits(path))[:MAX_PATHS]
        if len(kept) < len(paths) and self.limited is None:
            self.limited = self.source.cell, self.statement.lineno
        return frozenset(kept)

    def union(self, values: list) -> Value | None:
        """The value of a name that has one of several values."""
        present = [value for value in values if isinstance(value, Value)]
        if not present:
            return None
        if len(present) == len(values) and all(value == present[0] for value in present):
            return present[0]
        return Value(self.keep(frozenset().union(*(value.paths for value in present))), False,
                     Arguments(open=True) if any(value.bound for value in present) else None)

    def child(self, value: Value, name: str) -> Value | None:
        paths = self.keep({f"{path}.{name}" for path in value.paths})
        return Value(paths, value.certain) if paths else None

    def put(self, name: str, value: Value | None):
        scope = self.scope
        if scope.branches:
            scope.journal.append((name, scope.env.get(name, UNSET)))
        scope.env[name] = value
        if value is not None and value.certain:
            scope.sure.add(name)

    def bind(self, name: str, value: Value | None, node: ast.AST):
        """A name with one value keeps it. A second, different value makes the name uncertain."""
        scope = self.scope
        if value is not None and (self.reachable(value)[0] or value.paths & self.vocabulary.modules) and (
                scope.kind == "class" or scope.kind == "function" and name in self.shared):
            # Reached later through an attribute or from another function.
            self.escape(value, node)
        if name in self.shared:
            value = self.union([value, None, *(Value(frozenset({path})) for path in self.shared[name])])
        if name not in scope.first:
            scope.first[name] = value
        elif scope.first[name] != value:
            value = self.union([scope.first[name], scope.env.get(name), value])
        self.put(name, value)

    def lookup(self, name: str) -> Value | None:
        scope = self.scope
        while scope is not None:
            if scope.kind != "class" or scope is self.scope:
                if name in scope.env:
                    return scope.env[name]
                if name in scope.names:
                    if scope.kind != "module" or self.source.cell is None:
                        return None
                    # Cells are often run out of order, so a later cell may define the name first.
                    later = self.candidates(scope).get(name)
                    return Value(self.keep(later), False) if later else None
            scope = scope.parent
        paths = {f"{module}.{name}" for module in self.stars} | self.shared.get(name, set())
        paths = {path for path in paths if path in MAKE_SCORER or path in self.vocabulary.modules
                 or path in self.vocabulary.members or self.vocabulary.resolve(path)[0]}
        # A name that nothing here defines may come from a star import or from the notebook session.
        paths |= self.vocabulary.names.get(name, set())
        return Value(self.keep(paths), False) if paths else None

    def symbols(self, value: Value) -> tuple[list[str], bool]:
        """Symbols that the value itself may be."""
        found: set[str] = set()
        certain = value.certain
        for path in value.paths:
            symbols, exact = self.vocabulary.resolve(path)
            found |= symbols
            certain &= exact
        return sorted(found), certain and len(found) == 1

    def reachable(self, value: Value) -> tuple[list[str], bool]:
        """Symbols that the value is or owns: a class also gives access to its class methods."""
        symbols, certain = self.symbols(value)
        owned = set().union(*(self.vocabulary.members.get(path, set()) for path in value.paths))
        return sorted({*symbols, *owned}), certain and owned <= set(symbols)

    def candidates(self, scope: Scope) -> dict[str, set[str]]:
        """Every path that a name may get anywhere in the scope, whatever the order."""
        if scope.candidates is None:
            found: dict[str, set[str]] = {}
            scope.candidates = found  # set first, because the names below are looked up as well
            inner, self.scope = self.scope, scope
            nodes = [node for node in local_nodes(scope.body)
                     if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.NamedExpr))]

            def paths(node) -> set[str]:
                root, attributes = chain(node)
                if not isinstance(root, ast.Name):
                    return set()
                value = self.lookup(root.id)
                reached = set(self.keep(found.get(root.id, set()) | (value.paths if value else set())))
                for item in attributes:
                    reached = set(self.keep({f"{path}.{item.attr}" for path in reached}))
                return reached

            def add(name: str, new: set[str]):
                found[name] = set(self.keep(found.get(name, set()) | new))

            for _ in range(3):  # enough for an alias of an alias in any order
                for node in nodes:
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for name, path in imported(node):
                            if name and tracked(path) and fits(path):
                                add(name, {path})
                        continue
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Name) and (reached := paths(node.value)):
                            add(target.id, reached)
            self.scope = inner
        return scope.candidates

    # Records

    def location(self, node: ast.AST) -> tuple[int, int]:
        text = self.source.lines[node.lineno - 1] if node.lineno <= len(self.source.lines) else ""
        column = character_column(text, node.col_offset, self.source.starts)
        return node.lineno, column + self.source.shifts.get(node.lineno, 0)

    def record(self, node: ast.AST, form: str, certain: bool, calls: list[tuple[str, Arguments]]):
        if len(self.uses) >= self.max_uses:
            raise ScanLimitError("call_limit")
        self.uses.append(Use(self.path, self.source.cell, *self.location(node), self.scope.label, form, certain,
                             tuple(calls), node, self.statement))

    def escape(self, value: Value | None, node: ast.AST):
        """The object is stored or passed on, so a later call can use it out of sight."""
        if value is None or self.quiet:
            return
        if value.bound is not None and value.certain:
            self.consumed.add(value.origin)
            self.record(node, "call", True, [(self.symbols(value)[0][0], replace(value.bound, open=True))])
            return
        symbols, certain = self.reachable(value)
        if symbols:
            self.record(node, "reference", certain, [(symbol, Arguments(open=True)) for symbol in symbols])
        elif value.paths & self.vocabulary.modules:
            self.record(node, "lookup", False, [])

    def removed_name(self, paths: frozenset[str], certain: bool, node: ast.AST) -> bool:
        """Report a removed name where it is imported or read. Its later uses are not reported again."""
        found = [item for path in sorted(paths) if (item := self.vocabulary.removed_in(path))]
        if found:
            certain &= len(paths) == 1 and found[0][1]
            self.record(node, "name", certain, [(symbol, Arguments(open=True)) for symbol, _ in found])
        return bool(found)

    def argument(self, node: ast.AST, watched: Watched, by_position: bool = False) -> Argument:
        negative = False
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
                and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)):
            negative, node = isinstance(node.op, ast.USub), node.operand
        if not isinstance(node, ast.Constant):
            return Argument("other" if isinstance(node, CONTAINERS) else "unknown", None, by_position)
        value = -node.value if negative else node.value
        for known in watched.values:
            if type(value) is type(known) and value == known:
                return Argument("known", known, by_position)
        for known in watched.values:
            if {type(value), type(known)} == {int, float} and value == known:
                return Argument("equal", known, by_position)
        return Argument("other", None, by_position)

    def arguments(self, symbol: str, args: list[ast.expr], keywords: list[ast.keyword],
                  bound: Arguments | None = None) -> Arguments:
        bound = bound or Arguments()
        watched = self.vocabulary.symbols.get(symbol, {})
        slots = {item.position: name for name, item in watched.items() if item.position is not None}
        given, starred, dynamic = dict(bound.given), bound.starred, bound.dynamic
        names, unnamed = dict(bound.names), list(bound.expanded)
        for index, arg in enumerate(args, bound.positional):
            starred |= isinstance(arg, ast.Starred)
            if not starred and (name := slots.get(index)):
                given[name] = self.argument(arg, watched[name], True)
        for name, value in expanded(keywords):
            if name is None:
                dynamic = True
                unnamed.append(value)
                continue
            names[name] = value
            if name in watched:
                given[name] = self.argument(value, watched[name])
        return Arguments(given, bound.positional + len(args), starred, dynamic, bound.open,
                         names, (*bound.places, *args), tuple(unnamed))

    # Expressions. expr() visits a node once and returns what it refers to; use() also reports an escape.

    def visit(self, node):
        if isinstance(node, ast.expr):
            self.use(node)
            return
        if isinstance(node, ast.stmt):
            self.statement = node
        super().visit(node)

    def visit_all(self, nodes):
        for node in nodes:
            self.visit(node)

    def use(self, node: ast.AST | None):
        if node is not None:
            self.escape(self.expr(node), node)

    def ignore(self, node: ast.AST | None):
        """Visit a place where a reference does not lead to a call, such as an annotation or a comparison."""
        self.quiet += 1
        try:
            self.use(node)
        finally:
            self.quiet -= 1

    def expr(self, node: ast.expr) -> Value | None:
        if isinstance(node, ast.Name):
            return self.lookup(node.id) if isinstance(node.ctx, ast.Load) else None
        if isinstance(node, ast.Attribute):
            root, attributes = chain(node)
            value = self.expr(root)
            for item in attributes:
                if value is None:
                    return None
                if value.bound is not None or item.attr in DISGUISES:
                    self.escape(value, item)
                    return None
                value = self.child(value, item.attr)
                if value is not None and self.removed_name(value.paths, value.certain, item):
                    return None
            return value
        if isinstance(node, ast.Call):
            quiet, self.quiet = self.quiet, 0  # what a call receives can be used, wherever the call stands
            try:
                return self.call(node)
            finally:
                self.quiet = quiet
        if isinstance(node, ast.NamedExpr):
            value = self.expr(node.value)
            self.escape(value, node.value)
            self.bind(node.target.id, self.union([value, None]), node)
        elif isinstance(node, ast.BinOp):
            # Long sums nest to the left. A loop keeps them within the recursion limit.
            while isinstance(node, ast.BinOp):
                self.use(node.right)
                node = node.left
            self.use(node)
        elif isinstance(node, ast.Compare):
            for item in (node.left, *node.comparators):
                self.ignore(item)
        elif isinstance(node, ast.Lambda):
            self.function(node, "<lambda>", [ast.copy_location(ast.Expr(node.body), node.body)])
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.comprehension(node)
        else:
            self.generic_visit(node)
        return None

    def comprehension(self, node):
        env, saved = self.scope.env, {}
        for generator in node.generators:
            self.use(generator.iter)
            for name in local_names([generator.target]):
                saved.setdefault(name, env.get(name, UNSET))
                self.hidden[name] += 1
                env[name] = None
            self.visit_all(generator.ifs)
        self.visit_all([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt])
        for generator in node.generators:
            self.hidden.subtract(local_names([generator.target]))
        for name, value in saved.items():
            if value is UNSET:
                env.pop(name, None)
            else:
                env[name] = value

    def call(self, node: ast.Call) -> Value | None:
        name = node.func.id if isinstance(node.func, ast.Name) else None
        value = self.expr(node.func)
        if value is None:
            # type(name, bases, members) makes a subclass.
            if name in INSPECTORS and self.builtin(name) and not (name == "type" and len(node.args) > 1):
                for item in [*node.args, *(keyword.value for keyword in node.keywords)]:
                    self.ignore(item)
                return None
            if name == "getattr" and self.builtin(name) and node.args:
                self.lookup_by_name(node)
                return None
            if name == "__import__" and self.builtin(name):
                self.import_by_name(node)
            self.operands(node)
            return None
        symbols, certain = self.symbols(value)
        path = next(iter(value.paths)) if value.certain and len(value.paths) == 1 else None
        if symbols:
            if certain and value.bound is not None:
                self.consumed.add(value.origin)
            self.record(node, "call", certain,
                        [(symbol, self.arguments(symbol, node.args, node.keywords, value.bound)) for symbol in symbols])
        elif path is not None and path.startswith("sklearn."):
            self.outside += 1
            if self.keep_outside:
                self.record(node, "outside", True, [(path, self.arguments(path, node.args, node.keywords))])
        if path == PARTIAL and node.args:
            return self.partial(node)
        if path in MAKE_SCORER:
            self.scorer(node, value.keywords)
            return None
        if path == IMPORT_MODULE:
            self.import_by_name(node)
        self.operands(node)
        return None

    def builtin(self, name: str) -> bool:
        scope = self.scope
        while scope is not None:
            if name in scope.env or name in scope.names:
                return False
            scope = scope.parent
        return True

    def operands(self, node: ast.Call, skip: ast.AST | None = None):
        for item in [*node.args, *(keyword.value for keyword in node.keywords)]:
            if item is not skip:
                self.use(item)

    def partial(self, node: ast.Call) -> Value | None:
        first = node.args[0]
        value = self.expr(first)
        self.operands(node, first)
        symbols, certain = self.symbols(value) if value is not None else ([], False)
        # A partial make_scorer waits for its metric. A metric given here was reported as passed on.
        keywords = (*value.keywords, *node.keywords) if (
            value is not None and value.certain and value.paths <= MAKE_SCORER and len(node.args) == 1) else ()
        if keywords and not certain:
            return Value(value.paths, keywords=keywords)
        if not certain:
            self.escape(value, first)
            return None
        if value.bound is not None:
            self.consumed.add(value.origin)
        result = Value(value.paths, True, self.arguments(symbols[0], node.args[1:], node.keywords, value.bound),
                       len(self.partials) + 1, keywords)
        self.partials.append((result, self.source, self.scope, node))
        return result

    def scorer(self, node: ast.Call, earlier: tuple[ast.keyword, ...] = ()):
        """A scorer calls metric(y_true, y_pred, **keywords) with the keywords that are not its own."""
        metric = node.args[0] if node.args else next(
            (keyword.value for keyword in node.keywords if keyword.arg == "score_func"), None)
        self.operands(node, metric)
        if metric is None:
            return
        value = self.expr(metric)
        symbols, certain = self.symbols(value) if value is not None else ([], False)
        if not symbols:
            self.escape(value, metric)
            return
        if value.bound is not None:
            self.consumed.add(value.origin)
        data = [ast.Name("y_true", ast.Load()), ast.Name("y_pred", ast.Load())]
        keywords = [keyword for keyword in (*earlier, *node.keywords) if keyword.arg not in SCORER_KEYWORDS]
        self.record(node, "call", certain,
                    [(symbol, self.arguments(symbol, data, keywords, value.bound)) for symbol in symbols])

    def lookup_by_name(self, node: ast.Call):
        owner = self.expr(node.args[0])
        name = node.args[1] if len(node.args) > 1 else None
        text = name.value if isinstance(name, ast.Constant) and isinstance(name.value, str) else None
        for item in node.args[1:]:
            self.use(item)
        symbols: list[str] = []
        if text is not None and owner is not None:
            value = self.child(owner, text)
            symbols = self.reachable(value)[0] if value is not None else []
        elif text is not None and self.uses_sklearn and text in self.vocabulary.names:
            symbols = self.reachable(Value(frozenset(self.vocabulary.names[text])))[0]
        elif owner is not None:
            # The name is only known at run time. A class can still give access to its class methods.
            symbols = [symbol for symbol in self.reachable(owner)[0] if symbol not in self.symbols(owner)[0]]
        if symbols or text is None and owner is not None and owner.paths & self.vocabulary.modules:
            self.record(node, "lookup", False, [(symbol, Arguments(open=True)) for symbol in symbols])

    def import_by_name(self, node: ast.Call):
        texts = [item.value for argument in [*node.args, *(keyword.value for keyword in node.keywords)]
                 for item in ast.walk(argument) if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        if any(text.rstrip(".") in self.vocabulary.modules for text in texts):
            self.record(node, "lookup", False, [])

    # Statements

    def store(self, target: ast.expr, value: Value | None, node: ast.AST):
        if isinstance(target, ast.Name):
            self.bind(target.id, value, node)
        elif isinstance(target, ast.Starred):
            self.store(target.value, None, node)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self.store(item, None, node)
        elif isinstance(target, ast.Attribute):
            owner, root = self.expr(target.value), root_name(target)
            value = self.child(owner, target.attr) if owner is not None and root is not None else None
            if value is not None and self.symbols(value)[0]:
                # The library object itself is replaced.
                self.put(root, self.union([self.lookup(root), None]))
        elif isinstance(target, ast.Subscript):
            self.ignore(target.value)
            self.use(target.slice)

    def visit_Import(self, node):
        for alias, (name, path) in zip(node.names, imported(node)):
            # import a.b binds a, but it also loads a.b.
            full = alias.name if isinstance(node, ast.Import) else path
            if tracked(full) and not fits(full):
                self.keep({full})
                if name is not None:
                    self.bind(name, None, node)
            elif name is not None and not tracked(full):
                self.bind(name, None, node)
            elif name is not None:
                if self.removed_name(frozenset({full}), not self.guarded, alias):
                    self.bind(name, Value(frozenset({"sklearn"})) if path == "sklearn" else None, node)
                    continue
                if (symbol := self.vocabulary.paths.get(path)) in self.vocabulary.deprecated:
                    self.imports.setdefault(symbol, (self.source, self.scope, alias))
                self.bind(name, Value(frozenset({path})), node)
            elif top_level(path) == "sklearn":
                if path not in self.stars:
                    self.stars = sorted(self.keep([*self.stars, path]))
                for known in self.vocabulary.names:
                    if known in self.scope.env and f"{path}.{known}" in self.vocabulary.members:
                        self.bind(known, Value(frozenset({f"{path}.{known}"})), node)
            else:
                # The other module may define any of these names again.
                changed, self.scope.sure = self.scope.sure, set()
                for known in changed:
                    self.put(known, self.union([self.scope.env.get(known), None]))

    visit_ImportFrom = visit_Import

    def visit_Expr(self, node):
        if isinstance(node.value, (ast.Name, ast.Attribute)):
            self.ignore(node.value)
        else:
            self.use(node.value)

    def assign(self, node, targets: list[ast.expr]):
        value = self.expr(node.value)
        if any(not isinstance(target, ast.Name) for target in targets):
            self.escape(value, node.value)
        for target in targets:
            self.store(target, value, node)

    def visit_Assign(self, node):
        self.assign(node, node.targets)

    def visit_AnnAssign(self, node):
        self.ignore(node.annotation)
        if node.value is not None:
            self.assign(node, [node.target])

    def visit_AugAssign(self, node):
        self.use(node.value)
        self.store(node.target, None, node)

    def visit_Delete(self, node):
        for target in node.targets:
            self.store(target, None, node)

    def function(self, node, label: str, body: list[ast.stmt]):
        args = node.args
        self.visit_all([*args.defaults, *(item for item in args.kw_defaults if item is not None)])
        parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        parameters += [item for item in (args.vararg, args.kwarg) if item]
        for item in parameters:
            self.ignore(item.annotation)
        names = {item.arg for item in parameters} | {name for name, count in self.hidden.items() if count > 0}
        self.pending.append((self.source, self.scope, f"{self.scope.label}.{label}", body, local_names(body), names))

    def visit_FunctionDef(self, node):
        self.visit_all(node.decorator_list)
        self.ignore(node.returns)
        self.function(node, node.name, node.body)
        self.bind(node.name, None, node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.visit_all([*node.decorator_list, *(keyword.value for keyword in node.keywords)])
        for base in node.bases:
            value = self.expr(base)
            symbols, certain = self.symbols(value) if value is not None and value.bound is None else ([], False)
            if certain:
                self.record(base, "subclass", True, [(symbols[0], Arguments(open=True))])
            else:
                self.escape(value, base)
        outer = self.scope
        self.scope = Scope("class", f"{outer.label}.{node.name}", outer, node.body, set())
        try:
            self.visit_all(node.body)
        finally:
            self.scope = outer
        self.bind(node.name, None, node)

    # Control flow

    def branch(self, body: list[ast.stmt], start: dict | None = None) -> dict:
        """Follow one possible path, undo it, and return the names that it changed."""
        scope = self.scope
        mark = len(scope.journal)
        scope.branches += 1
        for name, value in (start or {}).items():
            self.put(name, value)
        self.visit_all(body)
        scope.branches -= 1
        changed = {name: scope.env.get(name, UNSET) for name, _ in scope.journal[mark:]}
        while len(scope.journal) > mark:
            name, value = scope.journal.pop()
            if value is UNSET:
                scope.env.pop(name, None)
            else:
                scope.env[name] = value
                if value is not None and value.certain:
                    scope.sure.add(name)
        return changed

    def merge(self, outcomes: list[dict]):
        changed: dict[str, list] = {}
        for outcome in outcomes:
            for name, value in outcome.items():
                changed.setdefault(name, []).append(value)
        for name, values in sorted(changed.items()):
            unchanged = [self.scope.env.get(name, UNSET)] if len(values) < len(outcomes) else []
            self.put(name, self.union([*values, *unchanged]))

    def visit_If(self, node):
        self.ignore(node.test)
        paths = [(body, self.branch(body)) for body in (node.body, node.orelse)]
        self.merge([changed for body, changed in paths if not leaves(body)])

    def visit_Try(self, node):
        guard = any(catches_import_error(handler.type) for handler in node.handlers)
        self.guarded += guard
        success = self.branch([*node.body, *node.orelse])
        self.guarded -= guard
        env = self.scope.env
        # A handler can start before or after any statement of the body.
        start = {name: self.union([value, env.get(name, UNSET)]) for name, value in success.items()}
        outcomes = [] if leaves(node.orelse or node.body) else [success]
        for handler in node.handlers:
            self.ignore(handler.type)
            caught = self.branch(handler.body, {**start, **({handler.name: None} if handler.name else {})})
            if not leaves(handler.body):
                outcomes.append(caught)
        self.merge(outcomes)
        self.visit_all(node.finalbody)

    visit_TryStar = visit_Try

    def loop(self, node):
        env = self.scope.env
        start = {}
        for name in sorted(local_names([node])):
            value, paths = env.get(name), self.candidates(self.scope).get(name, set())
            if value is not None and paths <= value.paths:
                start[name] = value
            elif value is not None or paths:
                start[name] = Value(self.keep(paths | (value.paths if value else frozenset())), False)
        # An earlier round may have changed the names that the body assigns.
        for name, value in start.items():
            self.put(name, value)
        if isinstance(node, ast.While):
            self.ignore(node.test)
        else:
            self.use(node.iter)
            self.store(node.target, None, node)
        self.visit_all([*node.body, *node.orelse])
        for name, value in start.items():
            self.put(name, self.union([value, env.get(name)]))

    visit_For = loop
    visit_AsyncFor = loop
    visit_While = loop

    def visit_With(self, node):
        for item in node.items:
            self.use(item.context_expr)
            if item.optional_vars is not None:
                self.store(item.optional_vars, None, node)
        self.visit_all(node.body)

    visit_AsyncWith = visit_With

    def visit_Match(self, node):
        self.use(node.subject)
        outcomes: list[dict] = [{}]
        for case in node.cases:
            self.quiet += 1
            self.visit(case.pattern)
            self.quiet -= 1
            guard = [ast.copy_location(ast.Expr(case.guard), case.guard)] if case.guard else []
            changed = self.branch([*guard, *case.body], dict.fromkeys(local_names([case.pattern])))
            if not leaves(case.body):
                outcomes.append(changed)
        self.merge(outcomes)


def expanded(keywords: list[ast.keyword]):
    """Keyword names and values. A literal dictionary behind ** is read; any other one has no name."""
    for keyword in keywords:
        value = keyword.value
        if keyword.arg is None and isinstance(value, ast.Dict) and all(
                isinstance(key, ast.Constant) and isinstance(key.value, str) for key in value.keys):
            yield from zip((key.value for key in value.keys), value.values)
        else:
            yield keyword.arg, value


def catches_import_error(node: ast.expr | None) -> bool:
    names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)} if node is not None else {"Exception"}
    return bool(names & {"ImportError", "ModuleNotFoundError", "AttributeError", "Exception", "BaseException"})


def leaves(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], JUMPS)


def advance(line: str, quote: str, depth: int) -> tuple[str, int, bool]:
    """Track open strings and brackets over one line, so that a % inside an expression is not a magic."""
    index = 0
    while index < len(line):
        character = line[index]
        if character == "\\":
            index += 2
        elif quote:
            closed = line.startswith(quote, index)
            index += len(quote) if closed else 1
            quote = "" if closed else quote
        elif character == "#":
            return "", depth, False
        elif character in "'\"":
            quote = character * 3 if line.startswith(character * 3, index) else character
            index += len(quote)
        else:
            depth = max(0, depth + (character in "([{") - (character in ")]}"))
            index += 1
    continued = index > len(line)
    return quote if len(quote) == 3 or continued else "", depth, continued


def plain_python(text: str) -> tuple[list[str], dict[int, int], list[tuple[int, str]]]:
    """Blank the notebook commands of a cell. Return its lines, column shifts and the removed text.

    Every line keeps its number. The code behind %time and %timeit stays.
    """
    lines = NEWLINE.split(text)
    result: list[str] = []
    shifts: dict[int, int] = {}
    removed: list[tuple[int, str]] = []
    start = next((index for index, line in enumerate(lines) if line.strip()), 0)
    if lines[start].startswith("%%"):
        if re.match(r"%%(\w*)", lines[start])[1] not in PYTHON_CELLS:
            return [""] * len(lines), {}, [(start + 1, text)]
        removed.append((start + 1, lines[start]))
        lines[start] = ""
    quote, depth, continued, shell = "", 0, False, False
    for number, line in enumerate(lines, 1):
        command = line.strip()
        if shell:
            removed.append((number, line))
            shell = command.endswith("\\")
            result.append("")
            continue
        if command and not (quote or depth or continued):
            indent = line[:len(line) - len(line.lstrip())]
            if timed := TIMED_LINE.match(line):
                shifts[number] = timed.end() - len(indent)
                line = indent + line[timed.end():]
            elif assigned := ASSIGNED_MAGIC.match(line):
                removed.append((number, line))
                shell = command.endswith("\\")
                line = assigned[1] + " None"
            elif command[0] in "%!?":
                removed.append((number, line))
                shell = command.endswith("\\")
                line = indent + "pass"
            elif command.rstrip("; ").endswith("?") and not set(command) & set("#'\""):
                line = indent + "pass"
        quote, depth, continued = advance(line, quote, depth)
        result.append(line)
    return result, shifts, removed


def error_line(error: Exception) -> int | None:
    line = getattr(error, "lineno", None)
    return line if type(line) is int and line > 0 else None


def notebook_cells(data: bytes) -> tuple[list, bool]:
    """The cells, and whether they hold Python."""
    try:
        notebook = json.loads(data.decode("utf-8-sig"))
        if "cells" not in notebook and "worksheets" in notebook:  # the older notebook format
            cells = [cell for sheet in notebook["worksheets"] for cell in sheet["cells"]]
        else:
            cells = notebook["cells"]
        metadata = notebook.get("metadata") or {}
        language = ((metadata.get("language_info") or {}).get("name")
                    or (metadata.get("kernelspec") or {}).get("language") or "python")
        if type(cells) is not list or type(language) is not str:
            raise TypeError
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise ScanLimitError("invalid_notebook") from None
    language = language.casefold()
    return cells, "python" in language or language in PYTHON_KERNELS


def other_names(sources: list[Source], known: set[str]) -> set[str]:
    """Names that the notebook gives to a relevant function or to a part of scikit-learn."""
    found: set[str] = set()
    for node in (node for source in sources for statement in source.body for node in ast.walk(statement)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            library = isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "sklearn"
            found |= {item.asname or item.name for item in node.names if library or item.name.split(".")[0] == "sklearn"}
        elif isinstance(node, ast.Assign) and not (known | found).isdisjoint(
                getattr(part, "id", getattr(part, "attr", None)) for part in ast.walk(node.value)):
            found |= {target.id for target in node.targets if isinstance(target, ast.Name)}
    return found


def read_notebook(data: bytes, vocabulary: Vocabulary, limits: ScanLimits
                  ) -> tuple[list[Source], list[tuple[int, int | None, str]]]:
    """Parse the code cells. Cells are numbered from 1 over all cells, text cells included."""
    sources: list[Source] = []
    gaps: list[tuple[int, int | None, str]] = []
    nodes = 0
    malformed = False
    names = set(vocabulary.names)
    commands: list[tuple[int, int | None, str]] = []
    cells, python = notebook_cells(data)
    if not python:
        names.add("sklearn")
    for number, cell in enumerate(cells, 1):
        nodes += 1
        kind = cell.get("cell_type") if isinstance(cell, dict) else None
        text = cell.get("source", cell.get("input")) if kind == "code" else ""
        if isinstance(text, list) and all(isinstance(line, str) for line in text):
            text = "".join(text)
        if type(kind) is not str or not isinstance(text, str):
            if not malformed:  # one item for the notebook is enough
                gaps.append((number, None, "malformed_cell"))
            malformed = True
        elif kind == "code" and not python:
            commands.append((number, None, text))
        elif kind == "code":
            lines, shifts, removed = NEWLINE.split(text), {}, []
            try:
                refuse_long_imports(text)
                try:
                    tree = ast.parse(text, filename="<source>")
                except SyntaxError:
                    lines, shifts, removed = plain_python(text)
                    tree = ast.parse("\n".join(lines), filename="<source>")
            except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
                code = (str(error) if isinstance(error, ScanLimitError) else
                        "nested_cell" if isinstance(error, (RecursionError, MemoryError)) else "broken_cell")
                gaps.append((number, error_line(error), code))
                continue
            nodes += sum(1 for _ in ast.walk(tree))
            sources.append(Source(number, lines, tree.body, shifts, removed))
            commands += [(number, line, command) for line, command in removed]
        if nodes > limits.max_nodes:
            raise ScanLimitError("ast_limit")
    # A shell command and a question for help cannot call a name of the notebook. A magic command can.
    given = names | other_names(sources, names) - {"sklearn"}
    gaps += [(number, line, "command_cell") for number, line, command in commands
             if not (given if command.lstrip().startswith("%") else names).isdisjoint(re.findall(r"\w+", command))]
    return sources, sorted(gaps, key=lambda gap: (gap[0], gap[1] or 0))


def with_commands(source: Source) -> list[ast.stmt]:
    """The statements of a cell, where a removed command leaves its hash and its words for a comparison.

    A command that stood in a block has a placeholder statement on its line. Any other one gets a new one.
    """
    if not source.commands:
        return source.body
    lines = {node.lineno: node for statement in source.body for node in ast.walk(statement)
             if isinstance(node, ast.stmt)}
    texts: dict[int, str] = {}
    start = previous = None
    for number, text in source.commands:
        # The next line of a continued command belongs to it.
        start = start if previous == number - 1 and number not in lines else number
        texts[start] = texts.get(start, "") + "\n" + text
        previous = number
    added = []
    for number, text in texts.items():
        node = lines.get(number)
        if node is None:
            node = ast.Pass(lineno=number, col_offset=0)
            added.append(node)
        node.command = digest(text), tuple(re.findall(r"\w+", text))
    return sorted([*source.body, *added], key=lambda node: node.lineno)


def mentions(sources: list[Source], vocabulary: Vocabulary) -> bool:
    """Whether the text can hold a relevant use at all. Most files of a large project cannot."""
    names = vocabulary.names.keys() | {"sklearn"}
    return any(not line.isascii() or not names.isdisjoint(re.findall(r"\w+", line))
               for source in sources for line in source.lines)


def source_file(path: Path) -> bool:
    return path.suffix.casefold() in SUFFIXES


def shown_name(value: str) -> str:
    """The name of a file or folder in a result. Only what looks like a key or an address is hidden."""
    stem = value[:value.rfind(".")] if source_file(Path(value)) else value
    unsafe_name = len(value) > 240 or any(not char.isprintable() or char in "/\\:" for char in value)
    return "redacted-" + digest(value)[:12] if unsafe_name or SECRET_NAME.search(stem) else value


def foreign(path: Path) -> bool:
    name = path.name.casefold()
    return name in FOREIGN or (path / "pyvenv.cfg").is_file()


def scan_uses(root: Path, vocabulary: Vocabulary, limits: ScanLimits = ScanLimits(), *,
              for_comparison: bool = False) -> UseScan:
    """Find uses of the vocabulary in a folder, a Python file or a notebook. Nothing is imported or run.

    A comparison also needs the syntax trees and the scikit-learn calls outside the vocabulary.
    """
    coverage = Coverage()
    result = UseScan("complete", coverage)
    incomplete = skipped = False
    searched = 0

    def diagnose(path: str, code: str, cell: int | None = None, line: int | None = None):
        nonlocal incomplete, skipped
        if code in ("excluded_folder", "no_source_file"):
            skipped = True
        else:
            incomplete |= code != "command_cell"
        if len(result.gaps) < limits.max_diagnostics:
            result.gaps.append(Gap(path, cell, line, code))
        else:
            coverage.diagnostics_omitted += 1

    def holds_source(folder: Path, depth: int) -> bool:
        """Whether an excluded folder has a file that would be read. A reached limit or a link counts as yes."""
        nonlocal searched
        waiting = [(folder, depth)]
        while waiting:
            directory, level = waiting.pop()
            if level > limits.max_depth:
                return True
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        path = Path(entry.path)
                        searched += 1
                        if searched > limits.max_entries or unsafe(path):
                            return True
                        if path.is_dir():
                            if not foreign(path):
                                waiting.append((path, level + 1))
                        elif source_file(path):
                            return True
            except (OSError, RuntimeError):
                return True
        return False

    def excluded(path: Path, relative: str, depth: int) -> bool:
        outside = foreign(path)
        if not outside and path.name.casefold() not in EXCLUDED and not path.name.startswith("."):
            return False
        result.folders_excluded += 1
        if not outside and holds_source(path, depth):
            diagnose(relative, "excluded_folder")
        return True

    def inspect(path: Path, relative: str):
        coverage.files_considered += 1
        try:
            allowance = min(limits.max_file_bytes, limits.max_total_bytes - coverage.bytes_inspected)
            if allowance <= 0:
                raise ScanLimitError("aggregate_byte_limit")
            data = safe_read(path, base, allowance)
            coverage.bytes_inspected += len(data)
        except (OSError, RuntimeError, ScanLimitError) as error:
            coverage.files_skipped += 1
            code = str(error) if isinstance(error, ScanLimitError) else "unreadable_file"
            # Too large for the bytes that are left, but not for the limit of one file.
            left = code == "byte_limit" and allowance < limits.max_file_bytes
            diagnose(relative, "aggregate_byte_limit" if left else code)
            return
        notebook = path.suffix.casefold() == NOTEBOOK
        visitor = UseVisitor(relative, vocabulary, limits.max_calls - len(result.uses), for_comparison)
        try:
            with warnings.catch_warnings():
                # The parser would print a warning about the scanned text.
                warnings.simplefilter("ignore")
                if notebook:
                    sources, gaps = read_notebook(data, vocabulary, limits)
                else:
                    text, tree = parse_source(data, limits)
                    sources, gaps = [Source(None, NEWLINE.split(text), tree.body)], []
            try:
                if mentions(sources, vocabulary):
                    visitor.run(sources)
            except ScanLimitError as error:
                diagnose(relative, str(error))  # the calls found before the limit stay valid
        except (SyntaxError, UnicodeError, LookupError, ValueError, RecursionError, MemoryError) as error:
            coverage.parse_failures += 1
            nested = isinstance(error, (RecursionError, MemoryError))
            diagnose(relative, str(error) if isinstance(error, ScanLimitError) else
                     "nesting_limit" if nested else "parse_failure", line=error_line(error))
            return
        if visitor.limited:
            cell, line = visitor.limited
            diagnose(relative, "name_limit", cell, line)
        coverage.files_inspected += 1
        result.notebooks_inspected += notebook
        result.cells_inspected += len(sources) if notebook else 0
        result.calls_outside += visitor.outside
        older = older_only([node for source in sources for node in source.body],
                           vocabulary.present) if visitor.uses else set()
        result.uses.extend(replace(use, older=True) if id(use.node) in older else use for use in visitor.uses)
        if for_comparison:
            # Also of files without a known name, because an edit there can change what a call receives. Two files
            # can share one shown name, and then they count as one.
            result.trees.setdefault(relative, []).extend(node for source in sources for node in with_commands(source))
        for cell, line, code in gaps:
            diagnose(relative, code, cell, line)

    try:
        if unsafe(root) or not (root.is_dir() or root.is_file()):
            raise OSError
        base = root.resolve(strict=True)
        single = None if base.is_dir() else base
    except (OSError, RuntimeError, ValueError):
        diagnose(".", "invalid_root")
        result.status = "failed"
        return result
    if single is None:
        walk_files(base, limits, coverage, source_file, diagnose, inspect, excluded, shown_name)
        if not coverage.files_considered and not result.gaps:
            diagnose(".", "no_source_file")
    else:
        base = single.parent
        if source_file(single):
            inspect(single, shown_name(single.name))
        else:
            coverage.files_skipped += 1
            diagnose(shown_name(single.name), "unsupported_file")
    if incomplete:
        result.status = "partial" if coverage.files_inspected else "failed"
    elif skipped:
        result.status = "partial"
    return result


# Which code of a file runs only on versions of scikit-learn that are older than the target.
#
# Two forms are decided: a branch behind a comparison of the installed version with a written one, and the handler of a
# failed import of names that the target version has. Everything else stays open: an unknown parser, two plain texts, a
# name with a second value anywhere in the file, or a condition that another part can make true. Nothing is run.
INSTALLED = "sklearn.__version__"
# What each parser returns. Two objects of different kinds cannot be compared.
PARSERS = {
    **dict.fromkeys(("packaging.version.parse", "packaging.version.Version", "pkg_resources.parse_version",
                     "sklearn.utils.parse_version", "sklearn.utils.fixes.parse_version"), "packaging"),
    **dict.fromkeys(("distutils.version.LooseVersion", "looseversion.LooseVersion"), "loose"),
}
NUMBERS = re.compile(r"v?([0-9]{1,9}(?:\.[0-9]{1,9})*)", re.I)
BEFORE = re.compile(r"[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview|dev)[-_.]?[0-9]*(?:\.dev[0-9]*)?", re.I)
MIRRORED = {ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE, ast.Eq: ast.Eq}
OPPOSITE = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.NotEq: ast.Eq}
# The installed version stands on the left. The other operators also hold for the target or for a newer version.
OLDER = {ast.Lt: operator.le, ast.LtE: operator.lt, ast.Eq: operator.lt}
IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError"}
# These calls can give any name of the file another value.
OPEN_CALLS = {"exec", "globals"}
MOST_NAMES = 5  # a version is followed through this many names
# GuardNames of the inventory that came after 1.3.2, or shortly before it as delayed did, and that code imports with a
# fallback. A test compares them with the inventory and the catalog.
ADDED = frozenset(f"sklearn.{name}" for name in (
    "base.is_clusterer", "datasets.fetch_file", "frozen.FrozenEstimator", "metrics.d2_brier_score",
    "metrics.d2_log_loss_score", "metrics.root_mean_squared_error", "metrics.root_mean_squared_log_error",
    "model_selection.FixedThresholdClassifier", "model_selection.TunedThresholdClassifierCV", "utils.ClassifierTags",
    "utils.InputTags", "utils.RegressorTags", "utils.Tags", "utils.TargetTags", "utils.TransformerTags",
    "utils.get_tags", "utils.parallel.delayed", "utils.validation.validate_data"))


def older_only(body: list[ast.stmt], present: frozenset[str]) -> set[int]:
    """The ids of all nodes that cannot run on the target version. Present holds import paths that it has."""
    file = GuardNames(body, present)
    found: set[int] = set()
    pending: list[tuple[ast.AST, bool]] = [(node, False) for node in body]
    while pending:
        node, older = pending.pop()
        if older:
            found.add(id(node))
        parts = set() if older else {id(part) for part in file.older_parts(node)}
        pending.extend((child, older or id(child) in parts) for child in ast.iter_child_nodes(node))
    return found


class GuardNames:
    """What each name of a file stands for. Scopes are not told apart, so a second value anywhere leaves it open."""

    def __init__(self, body: list[ast.stmt], present: frozenset[str]):
        self.present = present | ADDED
        self.paths: dict[str, set[str | None]] = defaultdict(set)  # None is a value that is no import
        self.values: dict[str, ast.expr] = {}
        self.stored: Counter[str] = Counter()
        self.answers: dict[tuple[int, bool], bool] = {}
        self.open = False
        for node in (item for statement in body for item in ast.walk(statement)):
            self.read(node)

    def read(self, node: ast.AST):
        if isinstance(node, ast.Import):
            for alias in node.names:
                self.paths[alias.asname or alias.name.split(".")[0]].add(
                    alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            self.open |= any(alias.name == "*" for alias in node.names)
            for alias in node.names:
                self.paths[alias.asname or alias.name].add(None if node.level else f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.values[target.id] = node.value
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            self.other(node.id)
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            # sklearn.__version__ = "1.2"
            while isinstance(node, ast.Attribute):
                node = node.value
            self.other(getattr(node, "id", None))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.other(node.name)
        elif isinstance(node, ast.arg):
            self.other(node.arg)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            self.other(node.name)
        elif isinstance(node, ast.MatchMapping):
            self.other(node.rest)
        elif isinstance(node, ast.Call):
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            # A test can replace the version, as in patch("sklearn.__version__", "1.2").
            replaced = called not in ("getattr", "hasattr") and any(
                isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.endswith("__version__")
                for item in node.args)
            self.open |= called in OPEN_CALLS or replaced

    def other(self, name: str | None):
        if name:
            self.paths[name].add(None)
            self.stored[name] += 1

    def value(self, node: ast.expr, seen: frozenset[str]) -> tuple[ast.expr, frozenset[str]]:
        """The expression behind a name that is assigned exactly once."""
        while (isinstance(node, ast.Name) and node.id not in seen and len(seen) < MOST_NAMES and node.id in self.values
               and self.stored[node.id] == 1 and self.paths[node.id] == {None}):
            seen |= {node.id}
            node = self.values[node.id]
        return node, seen

    def path(self, node: ast.expr) -> set[str]:
        """The import paths that an expression can stand for. Empty when it can also be anything else."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        paths = self.paths[node.id] if isinstance(node, ast.Name) else set()
        return set() if None in paths else {".".join([path, *reversed(parts)]) for path in paths}

    def side(self, node: ast.expr, seen: frozenset[str] = frozenset()) -> tuple[str, str | None] | None:
        """One side of a comparison: the kind of its object, and its written version or None for the installed one."""
        node, seen = self.value(node, seen)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return "text", node.value
        if self.path(node) == {INSTALLED}:
            return "text", None
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            kinds = {PARSERS.get(path) for path in self.path(node.func)}
            inner = self.side(node.args[0], seen)
            if len(kinds) == 1 and None not in kinds and inner is not None and inner[0] == "text":
                return kinds.pop(), inner[1]
        elif isinstance(node, ast.Attribute) and node.attr == "base_version":
            inner = self.side(node.value, seen)
            if inner is not None and inner[0] == "packaging":
                return "text", inner[1]
        return None

    def compared(self, left: ast.expr, operation: type, right: ast.expr, seen: frozenset[str]) -> bool:
        """Whether a comparison holds for older versions only, and not for the target or a newer one."""
        sides = self.side(left, seen), self.side(right, seen)
        if None in sides or (sides[0][1] is None) == (sides[1][1] is None):
            return False
        if sides[0][1] is not None:
            sides, operation = sides[::-1], MIRRORED.get(operation)
        kinds = {kind for kind, _ in sides}
        # A LooseVersion also accepts a text. A Version refuses it, and two texts compare letter by letter.
        if operation not in OLDER or kinds not in ({"packaging"}, {"loose"}, {"loose", "text"}):
            return False
        return all(OLDER[operation](*pair) for pair in version_numbers(sides[1][1], "loose" in kinds))

    def older(self, test: ast.expr, holds: bool, seen: frozenset[str] = frozenset()) -> bool:
        """Whether a condition can hold, or fail when holds is false, on older versions only."""
        test, seen = self.value(test, seen)
        key = id(test), holds
        if key not in self.answers:
            self.answers[key] = False  # a name that needs itself has no value
            self.answers[key] = self.decide(test, seen, holds)
        return self.answers[key]

    def decide(self, test: ast.expr, seen: frozenset[str], holds: bool) -> bool:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.older(test.operand, not holds, seen)
        if isinstance(test, ast.BoolOp):
            # One such part is enough where all parts are needed.
            enough = any if isinstance(test.op, ast.And) == holds else all
            return enough(self.older(item, holds, seen) for item in test.values)
        if not isinstance(test, ast.Compare):
            return False
        operations = [type(item) if holds else OPPOSITE.get(type(item)) for item in test.ops]
        return (any if holds else all)(self.compared(*item, seen) for item in zip(
            (test.left, *test.comparators), operations, test.comparators))

    def older_parts(self, node: ast.AST) -> list[ast.AST]:
        if self.open:
            return []
        if isinstance(node, (ast.If, ast.IfExp)):
            branches = [part if isinstance(part, list) else [part] for part in (node.body, node.orelse)]
            return [part for branch, holds in zip(branches, (True, False)) if branch and self.older(node.test, holds)
                    for part in branch]
        if isinstance(node, (ast.Try, ast.TryStar)) and self.imports_present(node.body):
            return [handler for handler in node.handlers if handler.type is not None and self.on_failed_import(handler)]
        return []

    def on_failed_import(self, handler: ast.ExceptHandler) -> bool:
        names = {item.id for item in ast.walk(handler.type) if isinstance(item, ast.Name)}
        return bool(names & IMPORT_ERRORS) and not any(self.paths[name] for name in names)

    def imports_present(self, body: list[ast.stmt]) -> bool:
        """Whether a try block only imports names that the target version has. It may also note its success."""
        paths = []
        for node in body:
            if isinstance(node, ast.ImportFrom) and not node.level:
                paths += [f"{node.module}.{alias.name}" for alias in node.names]
            elif not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                      and all(isinstance(target, ast.Name) for target in node.targets)):
                return False
        return bool(paths) and self.present.issuperset(paths)


def version_numbers(text: str, loose: bool) -> list[tuple[list[int], list[int]]]:
    """The written version and the target as numbers, in the order of a comparison: first the written one.

    LooseVersion takes 1.8 as less than 1.8.0, and Version takes them as equal. A loose comparison has to give the
    same answer in both ways. An early version such as 1.8.0rc1 comes before 1.8.0.
    """
    target = [int(part) for part in TARGET.split(".")]
    found = NUMBERS.match(text.strip())
    rest = text.strip()[found.end():] if found else text
    if found is None or rest and (loose or not BEFORE.fullmatch(rest)):
        return [([1], [0])]  # not decided: no operator of OLDER accepts a later version
    written = [int(part) for part in found[1].split(".")]
    size = max(len(written), len(target))
    # The last number puts an early version before the final one.
    full = [*written, *[0] * (size - len(written)), -1 if rest else 0], [*target, *[0] * (size - len(target)), 0]
    return [full, (written, target)] if loose else [full]
