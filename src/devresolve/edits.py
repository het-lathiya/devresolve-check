"""What was edited around the compared calls of one file.

The statements of both copies are written down as two sequences. Every step holds its depth, the kind of block it
stands in and its structure. A statement with a compared call is one step with the number of its pair, because its
own edit is judged elsewhere. Steps that do not line up in the same order were edited, added, removed or moved.
"""

from __future__ import annotations

import ast
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
import operator
import re
import sys
import warnings

from .uses import LONGEST_PATH, called_name, root_name

# Shapes of code. A recorded call becomes a placeholder, so that its own edit does not hide a match and an
# argument that holds another recorded call is judged there and not here.

SKIPPED_FIELDS = {"ctx", "type_comment", "kind", "type_ignores"}
BODIES = {"body", "orelse", "finalbody", "handlers", "cases"}
BLOCKS = ("body", "handlers", "orelse", "finalbody", "cases")
# These calls change how all of scikit-learn works, in every file of the program.
CONFIGURATION = {"set_config", "config_context", "_get_threadlocal_config", "_global_config"}
JUMPS = (ast.Return, ast.Raise, ast.Break, ast.Continue, ast.Assert)
EXITS = {"exit", "quit", "_exit", "abort"}
# These calls can set any name of the file.
OPEN_CALLS = {"exec", "eval", "globals", "locals"}
# Notebook commands that can set any name, and those that set a variable of the environment.
OPEN_COMMANDS = {"run", "load", "loadpy", "reset", "store", "pylab", "load_ext", "reload_ext", "rerun", "recall", "rep",
                 "edit", "ed"}
ENVIRONMENT = {"env", "set_env"}
LOOPS = (ast.For, ast.AsyncFor, ast.While)
ORDERS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
          ast.GtE: operator.ge}
# This stands for everything that depends on the installed version of scikit-learn. No name can look like it.
VERSION = "<version of scikit-learn>"
PACKAGE_NAMES = {"sklearn", "scikit-learn", "scikit_learn"}
OLD, NEW = "1.3.2", "1.8.0"
# They turn the text of a version into something that can be compared.
PARSERS = {"Version", "parse", "parse_version", "LooseVersion", "StrictVersion"}
# Every function of these modules can tell what is installed.
ASKING = ("importlib.metadata", "importlib_metadata", "importlib.util", "importlib.resources", "pkg_resources",
          "pkgutil")
# What an object of scikit-learn says about itself, or whether it has a name, can differ between two versions.
DESCRIBING = {"hasattr", "dir", "vars", "getmembers", "getsource", "getfullargspec", "signature"}
DESCRIPTIONS = {"__dict__", "__all__", "__file__", "__path__", "__doc__", "__code__", "__kwdefaults__", "__defaults__"}
# These packages were there before 1.3.2 and are there on 1.8.0.
STEADY_MODULES = frozenset({"sklearn", *(f"sklearn.{name}" for name in (
    "base calibration cluster compose covariance cross_decomposition datasets decomposition discriminant_analysis dummy "
    "ensemble exceptions experimental feature_extraction feature_selection gaussian_process impute inspection isotonic "
    "kernel_approximation kernel_ridge linear_model manifold metrics mixture model_selection multiclass multioutput "
    "naive_bayes neighbors neural_network pipeline preprocessing random_projection semi_supervised svm tree utils").split())})
# Their random numbers are not the ones that numpy and scikit-learn use.
OTHER_RANDOM = {"random", "torch", "tensorflow", "jax", "cupy"}
# Python calls the other special methods without naming them, so their callers are not visible.
NAMED_METHODS = {"__init__", "__str__", "__repr__", "__del__", "__doc__", "__main__"}
# A line that only writes something down changes nothing for another file.
TELLS = {"print", "display", "info", "debug", "warning", "warn", "error", "exception", "critical", "log"}
# With them the warnings of a call decide what happens.
WATCHES = {"warns", "assertWarns", "assertWarnsRegex", "deprecated_call", "check_warnings"}
# A generator of random numbers. All calls that get the same one draw from it one after the other.
GENERATORS = {"RandomState", "default_rng", "check_random_state", "Generator"}
# Packages that no folder of a project hides by accident. Every other import can come from another place when the
# search path was edited.
INSTALLED = sys.stdlib_module_names | {"sklearn", "numpy", "scipy", "pandas", "joblib", "matplotlib"}
# More settings in one line than this are read as "any setting", so that a long line cannot take long to compare.
MOST_SETTINGS = 50


def shape(node: ast.AST, holes: dict[int, str], header: bool = False) -> str:
    """The structure of code as text, without places. Raises RecursionError for extremely nested code."""
    parts: list[str] = []

    def add(item, top: bool = False):
        if isinstance(item, ast.AST):
            if (name := holes.get(id(item))) is not None and not top:
                parts.append(f"<{name}>")
                return
            parts.append(type(item).__name__ + "(")
            for name, value in ast.iter_fields(item):
                if name in SKIPPED_FIELDS or top and header and name in BODIES:
                    continue
                parts.append(name + "=")
                add(value)
                parts.append(",")
            parts.append(")")
        elif isinstance(item, list):
            parts.append("[")
            for value in item:
                add(value)
                parts.append(",")
            parts.append("]")
        else:
            parts.append(f"{type(item).__name__}:{item!r}")

    add(node, top=header)
    return "".join(parts)


def short(text: str) -> str:
    return sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def constant(node: ast.AST) -> tuple[bool, object]:
    """A literal value, or False when the code is anything else."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        known, value = constant(node.operand)
        if known and type(value) in (int, float):
            return True, -value if isinstance(node.op, ast.USub) else value
        return False, None
    if isinstance(node, ast.Constant):
        return type(node.value) in (bool, int, float, str, type(None)), node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [constant(item) for item in node.elts]
        values = [value for _, value in items]
        return all(known for known, _ in items), values if isinstance(node, ast.List) else tuple(values)
    return False, None


@dataclass
class Module:
    """One file of one copy, with what is needed to describe the calls in it."""

    body: list[ast.stmt]
    holes: dict[int, str]
    shapes: dict[int, str] = field(default_factory=dict)
    parents: dict[int, tuple[ast.AST, str]] = field(default_factory=dict)
    roots: set[str] = field(default_factory=set)
    steady: frozenset[str] = STEADY_MODULES  # paths of scikit-learn that exist on both versions

    def __post_init__(self):
        """Names under which numpy and math are imported, for a root around a call."""
        for node in (item for statement in self.body for item in ast.walk(statement)):
            if isinstance(node, ast.Import):
                self.roots |= {f"{alias.asname or alias.name}.sqrt" for alias in node.names
                               if alias.name in ("numpy", "math")}
            elif isinstance(node, ast.ImportFrom) and node.module in ("numpy", "math") and not node.level:
                self.roots |= {alias.asname or alias.name for alias in node.names if alias.name == "sqrt"}

    @cached_property
    def compiles(self) -> bool:
        """Whether Python accepts the file. Parsing alone lets a repeated argument pass. Nothing is run."""
        tree = ast.Module(self.body, [])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(ast.fix_missing_locations(tree), "<file>", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, True)
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            return False
        return True

    @cached_property
    def setters(self) -> Setters:
        return setters(self)

    @cached_property
    def imported(self) -> dict[str, set[str]]:
        """The names that imports bind, with their full paths."""
        found: dict[str, set[str]] = defaultdict(set)
        for node in imports_of(self):
            for path, name in import_names(node):
                found[name].add(path)
        return found

    @cached_property
    def versions(self) -> set[str]:
        """The names of the version of scikit-learn in this file, such as v after import __version__ as v."""
        return {name for name, paths in self.imported.items() if "sklearn.__version__" in paths}

    def reads(self, nodes: list[ast.AST]) -> set[str]:
        """Names that code reads, and VERSION when it asks which version is installed."""
        return names_in(nodes) | ({VERSION} if any(self.asks_version(node) for node in nodes) else set())

    def asks_version(self, node: ast.AST) -> bool:
        """Whether some code can give another answer on 1.8.0 than on 1.3.2, because it asks what is installed."""
        pending = [node]
        while pending:
            item = pending.pop()
            if isinstance(item, ast.Compare) and self.settled(item):
                continue
            if self.asks(item):
                return True
            pending.extend(ast.iter_child_nodes(item))
        return False

    def settled(self, node: ast.Compare) -> bool:
        """A question with the same answer for both versions, such as sklearn.__version__ >= "1.0"."""
        sides, parsed = [], False
        for item in (node.left, *node.comparators):
            while isinstance(item, ast.Call) and len(item.args) == 1 and called_name(item) in PARSERS:
                item, parsed = item.args[0], True
            sides.append(item)
        kinds = [isinstance(item, ast.Constant) and isinstance(item.value, str) for item in sides]
        if len(sides) != 2 or sorted(kinds) != [False, True] or not self.asks(sides[kinds.index(False)]):
            return False

        def number(text: str) -> object:
            return [int(part) for part in re.findall(r"\d+", text)] if parsed else text

        answers = set()
        for version in (OLD, NEW):
            one, two = (number(item.value if constant else version) for item, constant in zip(sides, kinds))
            operation = type(node.ops[0])
            if operation not in ORDERS:
                return False
            answers.add(ORDERS[operation](one, two))
        return len(answers) == 1

    def package(self, item: ast.AST) -> bool | None:
        """Whether an expression starts at scikit-learn. None when its origin is not visible, as for a second name."""
        while isinstance(item, (ast.Attribute, ast.Subscript, ast.Call)):
            # sys.modules["sklearn"] and import_module("sklearn")
            named = item.args if isinstance(item, ast.Call) else [item.slice] if isinstance(item, ast.Subscript) else []
            if texts_in(named) & PACKAGE_NAMES:
                return True
            item = item.func if isinstance(item, ast.Call) else item.value
        if isinstance(item, ast.Constant):
            return item.value in PACKAGE_NAMES or str(item.value).startswith("sklearn.")
        paths = self.imported.get(item.id) if isinstance(item, ast.Name) else None
        if paths:
            return any(path.split(".")[0] == "sklearn" for path in paths)
        return None

    def asks(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Attribute):
            package = self.package(node.value)
            return (node.attr == "__version__" and package is not False and getattr(node.value, "id", "") not in OWNERS
                    or node.attr in DESCRIPTIONS and package is True)
        if isinstance(node, ast.Name):
            return node.id in self.versions
        if isinstance(node, ast.Constant):
            return node.value == "__version__" and any(path.split(".")[0] == "sklearn"
                                                       for paths in self.imported.values()
                                                       for path in paths)
        if not isinstance(node, ast.Call):
            return False
        called = called_name(node)
        values = [*node.args, *(item.value for item in node.keywords)]
        if called in DESCRIBING or called == "getattr" and len(values) > 2:
            return any(self.package(item) for item in values[:1]) or called in ("signature", "getfullargspec") and any(
                self.package(item) is None and getattr(item, "id", None) not in self.defined for item in values[:1])
        paths = self.imported.get(root_name(node.func), set())
        if any(path == name or path.startswith(name + ".") for path in paths for name in ASKING) or (
                root_name(node.func) == "importlib" and names_in([node.func]) & {"metadata", "util"}):
            return not values or any(self.about_package(item) for item in values)
        # version("scikit-learn"), and any other question about the package, such as run(["pip", "show", "scikit-learn"])
        return called not in TELLS | {"getLogger", "filterwarnings"} and bool(PACKAGE_NAMES & texts_in(
            [part for item in values for part in ast.walk(item)]))

    def about_package(self, node: ast.AST) -> bool:
        """Whether an argument names scikit-learn, or is a value that is not written in the file."""
        if isinstance(node, ast.Name) and node.id in self.constants:
            return any(text in PACKAGE_NAMES or text.startswith("sklearn.") for text in self.constants[node.id])
        return self.package(node) is not False

    @cached_property
    def constants(self) -> dict[str, set[str]]:
        """Names that only ever hold a written text."""
        found: dict[str, set[str]] = defaultdict(set)
        other: set[str] = set()
        for node in self.nodes:
            if isinstance(node, ast.Assign):
                for name in names_in(node.targets):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        found[name].add(node.value.value)
                    else:
                        other.add(name)
            elif isinstance(node, ast.arg):
                other.add(node.arg)
        return {name: texts for name, texts in found.items() if name not in other}

    @cached_property
    def defined(self) -> set[str]:
        return {node.name for node in self.nodes
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}

    @cached_property
    def nodes(self) -> list[ast.AST]:
        return [item for statement in self.body for item in ast.walk(statement)]

    def tries_version(self, node: ast.AST) -> bool:
        """Whether a try block finds out what is installed: by an import, or by a call that one version refuses."""
        if not isinstance(node, (ast.Try, ast.TryStar)) or not node.handlers:
            return False
        inside = [item for statement in node.body for item in ast.walk(statement)]
        for item in inside:
            if isinstance(item, (ast.Import, ast.ImportFrom)) and any(
                    path.split(".")[0] == "sklearn" and path not in self.steady for path, _ in import_names(item)):
                return True
        caught = names_in([handler.type for handler in node.handlers if handler.type is not None])
        bare = any(handler.type is None for handler in node.handlers)
        return (bool(caught & {"TypeError", "AttributeError", "ImportError", "ModuleNotFoundError"}) or bare) and any(
            isinstance(item, (ast.Call, ast.Attribute)) and self.package(item) for item in inside)

    @cached_property
    def seeding(self) -> list[ast.Call]:
        """The calls that set the state from which numpy and scikit-learn take their numbers without a seed."""
        return [node for node in self.nodes if isinstance(node, ast.Call)
                and ("seed" in (name := called_name(node)).casefold() or name == "set_state")
                and not name[:1].isupper() and not {path.split(".")[0] for path in self.imported.get(
                    root_name(node.func), ())} & OTHER_RANDOM]

    @cached_property
    def watches_warnings(self) -> bool:
        """Whether the file reacts to a warning, so that a warning which is gone or new changes what happens."""
        for node in self.nodes:
            if isinstance(node, (ast.With, ast.AsyncWith)) and any(
                    called_name(item.context_expr) in WATCHES for item in node.items):
                return True
            if isinstance(node, ast.Call):
                name = called_name(node)
                if name == "catch_warnings" and any(item.arg == "record" for item in node.keywords):
                    return True
                if name in ("simplefilter", "filterwarnings") and texts_in(node.args[:1]) & {"error"}:
                    return True
        return False

    @cached_property
    def context(self) -> dict[int, list[ast.AST]]:
        """What decides whether and how a statement runs: the conditions and decorators around it."""
        found: dict[int, list[ast.AST]] = {}
        pending: list[tuple[ast.AST, list[ast.AST]]] = [(node, []) for node in self.body]
        while pending:
            node, around = pending.pop()
            if around:
                found[id(node)] = around
            own = [*condition(node), *getattr(node, "decorator_list", ())]
            inside = [*around, *own] if own else around
            pending.extend((item, inside) for name in BLOCKS for item in getattr(node, name, None) or ()
                           if isinstance(item, ast.AST))
        return found

    @cached_property
    def functions(self) -> dict[int, tuple[str, ...]]:
        """The names of the functions and classes around each statement."""
        found: dict[int, tuple[str, ...]] = {}
        pending: list[tuple[ast.AST, tuple[str, ...]]] = [(node, ()) for node in self.body]
        while pending:
            node, around = pending.pop()
            found[id(node)] = around
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                around = (*around, node.name)
            pending.extend((item, around) for name in BLOCKS for item in getattr(node, name, None) or ()
                           if isinstance(item, ast.AST))
        return found

    @cached_property
    def generators(self) -> set[str]:
        """Names that hold a generator of random numbers."""
        found = set()
        for node in (item for statement in self.body for item in ast.walk(statement)):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                called = node.value.func
                if (called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")) in GENERATORS:
                    found |= names_in(node.targets if isinstance(node, ast.Assign) else [node.target])
        return found

    @cached_property
    def guards(self) -> dict[int, str]:
        """The block around each statement that has a condition, as the name under which definitions() lists it."""
        found: dict[int, str] = {}
        pending = [(node, "") for node in self.body]
        while pending:
            node, guard = pending.pop()
            if guard:
                found[id(node)] = guard
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                guard = ""  # the body runs when the function is called
            elif condition(node) or self.tries_version(node):
                guard = f"<block {id(node)}>"
            pending.extend((item, guard) for name in BLOCKS for item in getattr(node, name, None) or ()
                           if isinstance(item, ast.AST))
        return found

    def shape_of(self, statement: ast.stmt) -> str:
        if id(statement) not in self.shapes:
            try:
                self.shapes[id(statement)] = short(shape(statement, self.holes, True))
            except RecursionError:
                self.shapes[id(statement)] = ""
            pending = [statement]
            while pending:
                node = pending.pop()
                for name, value in ast.iter_fields(node):
                    for index, item in enumerate(value if isinstance(value, list) else [value]):
                        if isinstance(item, ast.AST):
                            label = item.arg or "**" if isinstance(item, ast.keyword) else index
                            self.parents[id(item)] = node, f"{name}[{label}]"
                            pending.append(item)
        return self.shapes[id(statement)]

    def path_to(self, node: ast.AST, statement: ast.stmt) -> tuple[str, str | None]:
        """Where a call stands in its statement, or inside the next recorded call around it."""
        steps = []
        while node is not statement and id(node) in self.parents:
            node, step = self.parents[id(node)]
            if (name := self.holes.get(id(node))) is not None:
                return "/".join(reversed([*steps, step])), name
            steps.append(step)
        return "/".join(reversed(steps)), None

    def without_root(self, node: ast.AST, statement: ast.stmt) -> tuple[str, str] | None:
        """The statement and the place as they would be without a square root directly around the call."""
        outer = self.parents.get(id(node), (None, ""))[0]
        if isinstance(outer, ast.Call):
            called = outer.func
            name = (f"{called.value.id}.{called.attr}" if isinstance(called, ast.Attribute)
                    and isinstance(called.value, ast.Name) else called.id if isinstance(called, ast.Name) else "")
            root = name in self.roots and outer.args == [node] and not outer.keywords
        else:
            root = (isinstance(outer, ast.BinOp) and isinstance(outer.op, ast.Pow) and outer.left is node
                    and isinstance(outer.right, ast.Constant) and outer.right.value == 0.5)
        if not root:
            return None
        try:
            text = short(shape(statement, {**self.holes, id(outer): self.holes[id(node)]}, True))
        except RecursionError:
            return None
        return text, self.path_to(outer, statement)[0]


OWNERS = {"self", "cls"}
# They give an object all of its settings again.
REBUILDS = {"__init__", "__setstate__"}
# A text such as "model__init" names a setting of a part, for a pipeline or a search over settings.
NESTED = re.compile(r"[A-Za-z]\w*__\w*")


@dataclass
class Setters:
    """Code outside a call that can change the settings of the object which the call made, or its class."""

    owned: dict[str, set[str | None]] = field(default_factory=lambda: defaultdict(set))  # by the name of the object
    names: set[str | None] = field(default_factory=set)  # all of them, and None for a setting that is not visible
    texts: set[str] = field(default_factory=set)  # what can name a setting, as in a search over settings
    replaced: set[str] = field(default_factory=set)  # names of which a part is replaced, as in KMeans.fit = other
    patched: set[str] = field(default_factory=set)  # the same for an imported thing, which reaches every other file
    modules: set[str] = field(default_factory=set)  # paths of modules that are replaced in sys.modules

    def merge(self, other: Setters):
        """Add the settings of another file. What it replaces under a name of its own stays there."""
        for name, settings in other.owned.items():
            self.owned[name] |= settings
        for part in ("names", "texts", "modules"):
            getattr(self, part).update(getattr(other, part))

    def add(self, owner: ast.AST, *settings: str | None):
        if not settings or isinstance(owner, ast.Name) and owner.id in OWNERS:
            return  # its own attribute, and not one of an object that it holds
        added = set(settings) if len(settings) <= MOST_SETTINGS else {None}
        self.names |= added
        for item in names_in([owner]):
            self.owned[item] |= added


def rebuilt(node: ast.Call) -> ast.AST | None:
    """The object that a call builds again, as in m.__init__(3), or whose class it calls, as in type(m)(3)."""
    called = node.func
    if isinstance(called, ast.Attribute) and called.attr == "__class__":
        return called.value
    if isinstance(called, ast.Call) and getattr(called.func, "id", "") == "type" and len(called.args) == 1:
        return called.args[0]
    if isinstance(called, ast.Attribute) and called.attr in REBUILDS:
        parent = isinstance(called.value, ast.Call) and getattr(called.value.func, "id", "") == "super"
        own = node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in OWNERS
        return None if parent or own else called.value
    return None


def setters(module: Module) -> Setters:
    found = Setters()

    def imports_owner(node: ast.AST) -> bool:
        while isinstance(node, ast.Attribute):
            node = node.value
        return isinstance(node, ast.Name) and node.id in module.imported

    called_here: set[int] = set()
    pending: list[ast.AST] = list(module.body)
    while pending:
        node = pending.pop()
        stored = isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # a text on its own does nothing
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.texts.add(node.value)
        elif isinstance(node, ast.Attribute) and stored:
            found.add(node.value, node.attr)
            found.replaced |= {node.attr, *names_in([node.value])}
            if imports_owner(node.value):
                found.patched |= {node.attr, *names_in([node.value])}
        elif isinstance(node, ast.Attribute):
            owner = node.value
            if node.attr == "__dict__" or node.attr in ("set_params", *REBUILDS) and id(node) not in called_here:
                found.add(owner, None)  # it is handed on, and what gets it can change any setting
        elif isinstance(node, ast.Subscript) and stored:
            names = names_in([node.value])
            if "vars" in names or any(name.startswith("__") for name in names):
                found.replaced |= names | texts_in([node.slice])  # a table of the class or the object, such as __dict__
            elif "modules" in names:
                found.modules |= texts_in([node.slice])
        elif isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            names = [keyword.arg for keyword in node.keywords]
            called_here.add(id(node.func))
            if (again := rebuilt(node)) is not None:
                found.add(again, None)
            if called == "set_params" and isinstance(node.func, ast.Attribute):
                found.add(node.func.value, *names)
            elif called in ("setattr", "__setattr__", "delattr") and len(node.args) > 1:
                text = node.args[1].value if isinstance(node.args[1], ast.Constant) else None
                found.add(node.args[0], text if isinstance(text, str) else None)
                found.replaced |= names_in([node.args[0]]) | texts_in(node.args[1:2])
                if isinstance(node.func, ast.Name) and imports_owner(node.args[0]):
                    found.patched |= names_in([node.args[0]]) | texts_in(node.args[1:2])
            elif called == "object":
                found.replaced |= texts_in(node.args[1:2])  # patch.object(module, "KMeans", other)
            elif called in ("dict", "update"):
                found.texts |= {name for name in names if name}
            # sys.modules.update({...}), setitem(sys.modules, "sklearn.cluster", other), patch.dict("sys.modules", ...)
            if (any(isinstance(item, ast.Attribute) and item.attr == "modules" for item in (*node.args, getattr(
                    node.func, "value", None))) or "sys.modules" in texts_in(node.args)):
                found.modules |= texts_in([item for argument in node.args for item in ast.walk(argument)])
            if id(node) in module.holes:
                # The keys of a dictionary behind ** are arguments of the compared call itself.
                pending.append(node.func)
                pending.extend(node.args)
                pending.extend(part for keyword in node.keywords for part in (
                    keyword.value.values if keyword.arg is None and isinstance(keyword.value, ast.Dict)
                    else [keyword.value]))
                continue
        pending.extend(ast.iter_child_nodes(node))
    return found


def texts_in(nodes: list[ast.AST]) -> set[str]:
    return {node.value for node in nodes if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def names_in(nodes: list[ast.AST], skipped: set[int] | frozenset = frozenset()) -> set[str]:
    """Names and attribute names that some code reads or binds. Skipped nodes are the names of compared functions.

    self.x stands for x alone. A method call on self, or self passed on, can change any attribute, so then the
    owner itself is named as well.
    """
    found: set[str] = set()
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
            if isinstance(node.value, ast.Name) and node.value.id in OWNERS:
                continue
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                found.add(node.func.value.id)
        elif isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            found |= set(node.names)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            found.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            found.add(node.rest)
        pending.extend(ast.iter_child_nodes(node))
    return found


def read_names(nodes: list[ast.AST]) -> set[str]:
    """Names in the arguments of a call. An attribute of self can be changed through self."""
    found = names_in(nodes)
    return found | {node.id for root in nodes for node in ast.walk(root)
                    if isinstance(node, ast.Name) and node.id in OWNERS}


def head(node: ast.AST) -> list[ast.AST]:
    """The parts of a statement without the blocks in it. Those are steps of their own."""
    return [item for name, value in ast.iter_fields(node) if name not in BODIES
            for item in (value if isinstance(value, list) else [value]) if isinstance(item, ast.AST)]


def import_names(node: ast.Import | ast.ImportFrom) -> list[tuple[str, str]]:
    """The full path of every imported thing, and the name that it gets."""
    if isinstance(node, ast.Import):
        return sorted((alias.name, alias.asname or alias.name.split(".")[0]) for alias in node.names)
    source = "." * node.level + (node.module or "")
    return sorted((f"{source}.{alias.name}", alias.asname or alias.name) for alias in node.names)


def definitions(module: Module) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """How each name of a file is bound, and which other names each binding reads."""
    bound: dict[str, set[str]] = defaultdict(set)
    reads: dict[str, set[str]] = defaultdict(set)
    calls: list[ast.Call] = []
    guarded: dict[int, set[str]] = {}
    aliases: list[tuple[str, set[str]]] = []
    parts: list[tuple[set[str], set[str]]] = []
    changed: set[str] = set()

    def link(names: set[str], read: set[str], node: ast.AST):
        """All names of one statement share one entry, so that a long line has no table of names by names."""
        shared = f"<{id(node)}>"
        reads[shared] |= read
        for name in names:
            reads[name].add(shared)

    for node in (item for statement in module.body for item in ast.walk(statement)):
        guard = module.guards.get(id(node))
        guards = {guard} if guard else set()
        if condition(node):
            # Whatever a block sets depends on its condition, and on the condition around the block.
            reads[f"<block {id(node)}>"] |= module.reads(condition(node)) | guards
        if module.tries_version(node):
            reads[f"<block {id(node)}>"] |= {VERSION} | guards
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for path, name in import_names(node):
                bound[name].add(f"{type(node).__name__} {path} {name}")
                reads[name] |= guards
            continue
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                reads[name].add(f"<outer {name}>")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Whoever calls the function sets the outer names that it declares.
            for name in {name for item in ast.walk(node) if isinstance(item, (ast.Global, ast.Nonlocal))
                         for name in item.names}:
                reads[f"<outer {name}>"].add(node.name)
        elif isinstance(node, ast.ClassDef) and node.bases:
            for name in OWNERS:
                reads[name] |= names_in(node.bases)  # an attribute can come from the class above
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # A parameter is defined by its function: another default can be another value.
            text = short(shape(node.args, module.holes))
            for item in ast.walk(node.args):
                if isinstance(item, ast.arg) and item.arg not in OWNERS:
                    bound[item.arg].add(text)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names, read = {node.name}, node
        elif isinstance(node, ast.Assign):
            names, read = names_in(node.targets), node
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            names, read = names_in([node.target]), node
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            names, read = names_in([node.target]), node.iter
            parts.append((names_in([read]), names))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            names, read = names_in([node.optional_vars]), node.context_expr
        else:
            changed |= used_for_effect(node)
            if isinstance(node, ast.Expr) and isinstance(value := awaited(node.value), ast.Call):
                calls.append(value)
                guarded[id(value)] = guards
            continue
        changed |= used_for_effect(node)
        text = short(shape(read, module.holes))
        for name in names:
            bound[name].add(text)
        link(names, module.reads([read]) | guards, node)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            aliases.append((node.value.id, names))
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Attribute, ast.Subscript, ast.List, ast.Tuple,
                                                                      ast.Dict)):
            parts.append((names_in([node.value]), names))
    imported = {name for name, texts in bound.items() if any(text.startswith("Import ") for text in texts)}
    for name, names in aliases:
        if name not in imported:
            reads[name] |= names  # both names stand for one object, so a change through one reaches the other
    for call in calls:
        # A call on a line of its own can fill what it gets: fill(settings), settings.update(k=k).
        if getattr(call.func, "id", "") not in ("print", "display"):
            owner = [call.func.value] if isinstance(call.func, ast.Attribute) else []
            # A compared call inside it, as in errors.append(mean_squared_error(a, b)), does not fill its arguments.
            filled = names_in([*owner, *call.args, *(keyword.value for keyword in call.keywords)], set(module.holes))
            changed |= filled
            link(filled - imported, module.reads([call]) | guarded[id(call)], call)
    for number, (whole, names) in enumerate(parts):
        # part = settings["model"] and then part["k"] = 5 changes settings as well.
        if mutable := (names & changed) - imported:
            shared = f"<part {number}>"
            reads[shared] |= mutable
            for name in whole - imported:
                reads[name].add(shared)
    return bound, reads


def condition(node: ast.AST) -> list[ast.AST]:
    """What decides whether, or how often, the blocks of a statement run. Empty for any other statement."""
    if isinstance(node, (ast.If, ast.While)):
        return [node.test]
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return [node.iter]
    if isinstance(node, (ast.Try, ast.TryStar)):
        return [handler.type for handler in node.handlers if handler.type is not None]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in node.items]
    if isinstance(node, ast.Match):
        return [node.subject, *(case.guard for case in node.cases if case.guard is not None)]
    return []


def awaited(node: ast.AST) -> ast.AST:
    return node.value if isinstance(node, ast.Await) else node


def used_for_effect(node: ast.AST) -> set[str]:
    """The names of modules or objects that a line changes: settings.load("a"), settings.k = 3."""
    if isinstance(node, ast.Expr) and isinstance(value := awaited(node.value), ast.Call):
        owners = [value.func.value] if isinstance(value.func, ast.Attribute) else []
    elif isinstance(node, (ast.Assign, ast.Delete, ast.AugAssign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
        owners = [item.value for item in targets if isinstance(item, (ast.Attribute, ast.Subscript))]
        while any(isinstance(item, ast.Subscript) for item in owners):  # parts[0]["k"] = 3
            owners = [item.value if isinstance(item, ast.Subscript) else item for item in owners]
    else:
        return set()
    return {owner.id for owner in owners if isinstance(owner, ast.Name)}


def handed_on(node: ast.AST) -> tuple[set[str], set[str]]:
    """The objects that a line can change for other files, as conf.K = 5 and setup(conf) do, and what it sets on them."""
    if isinstance(node, ast.Expr) and isinstance(value := awaited(node.value), ast.Call):
        name = called_name(value)
        if name in TELLS:
            return set(), set()
        texts = {item.arg for item in value.keywords if item.arg}  # conf.update(K=5), run(k=5)
        if name in ("setattr", "delattr", "__setattr__"):
            texts = texts_in(value.args[1:2]) or {"*"}
        return {item.id for item in ast.walk(value) if isinstance(item, ast.Name)}, texts
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
        targets = [item for target in (node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target])
                   for item in (target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target])
                   if isinstance(item, (ast.Attribute, ast.Subscript))]
        return ({root_name(item) for item in targets} - {"", *OWNERS},
                {item.attr if isinstance(item, ast.Attribute) else "*" for item in targets})
    return set(), set()


def leaves(node: ast.AST) -> bool:
    """Whether a line can keep the code behind it from running."""
    if isinstance(node, ast.While):
        known, value = constant(node.test)
        return known and bool(value)
    if isinstance(node, ast.Expr) and isinstance(value := awaited(node.value), ast.Call):
        return (value.func.attr if isinstance(value.func, ast.Attribute) else getattr(value.func, "id", "")) in EXITS
    return isinstance(node, JUMPS)


def opens(node: ast.AST) -> bool:
    """Whether a line can set any name of the file, as exec, globals and a cell that is run as text can."""
    for item in (item for part in head(node) for item in ast.walk(part)):
        if isinstance(item, ast.Name) and item.id in OPEN_CALLS:
            return True  # also when it only gets another name
        if isinstance(item, ast.Attribute):
            if item.attr in ("f_globals", "f_locals", "__globals__") or item.attr in OPEN_CALLS and getattr(
                    item.value, "id", "") in ("builtins", "__builtins__"):
                return True
        elif isinstance(item, ast.Call):
            called = item.func
            if isinstance(called, ast.Name) and called.id == "vars" and not item.args:
                return True
            if isinstance(called, ast.Attribute) and isinstance(called.value, ast.Call) and getattr(
                    called.value.func, "id", "") == "get_ipython":
                command = item.args[0].value if item.args and isinstance(item.args[0], ast.Constant) else None
                if called.attr not in ("run_line_magic", "magic") or not isinstance(command, str) or (
                        set(re.findall(r"\w+", command)[:1]) & OPEN_COMMANDS):
                    return True
    return False


def sets_environment(node: ast.AST) -> bool:
    """Whether a line sets a variable of the environment, which every file of the program can read."""
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
        return "environ" in names_in([item.value for item in targets if isinstance(item, ast.Subscript)])
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        called = node.value.func
        name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
        return name in ("putenv", "unsetenv", "load_dotenv") or isinstance(called,
                                                                           ast.Attribute) and "environ" in names_in(
            [called.value])
    return False


def sets_search_path(node: ast.AST) -> bool:
    """Whether a line uses sys.path or its functions, so that an import can find another file."""
    return any(isinstance(item, ast.Attribute) and (item.attr == "addsitedir" or item.attr == "path" and getattr(
        item.value, "id", "") == "sys") for part in head(node) for item in ast.walk(part))


def yields(node: ast.AST) -> bool:
    """Whether a function gives a generator. A function inside it counts for itself."""
    pending = list(ast.iter_child_nodes(node))
    while pending:
        item = pending.pop()
        if isinstance(item, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(item))
    return False


def configuration(module: Module) -> tuple[set[str], list[str]]:
    """The names under which a file can configure scikit-learn, and those calls with their order."""
    nodes = [item for statement in module.body for item in ast.walk(statement)]
    names = CONFIGURATION | {name for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))
                             for path, name in import_names(node) if path.rsplit(".", 1)[-1] in CONFIGURATION}
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    called = [node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "") for node in calls]
    by_name = [shape(node, {}, True) for node in nodes if isinstance(node, ast.stmt) and any(
        isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value in CONFIGURATION
        for part in head(node) for item in ast.walk(part))]  # getattr(sklearn, "set_config")(...)
    return names, [shape(node, {}) for node, name in zip(calls, called, strict=True) if name in names] + by_name


@dataclass
class Step:
    """One statement, one imported name, or the head of an except or case block."""

    token: tuple
    names: set[str]
    around: str  # the blocks around it, as one hash
    function: int
    jump: bool = False
    pairs: bool = False  # it holds a compared call that has a counterpart
    statement: int | None = None
    changes: set[str] = field(default_factory=set)  # modules or objects that the line is there to change
    opens: bool = False  # it can set any name of the file
    loops: tuple[int, ...] = ()  # the loops around it in the same function
    stops: tuple[int, ...] = ()  # the loops that a jump ends or shortens
    last: bool = False  # it stands in a finally block, where a jump replaces the result of the function
    environment: bool = False
    search_path: bool = False
    gives: set[str] = field(default_factory=set)  # objects that the line changes or hands on, by the start of their name
    stores: set[str] = field(default_factory=set)  # names that it sets on them, and "*" for one that is not visible


def steps(module: Module, labels: dict[int, list[str]], used: set[int], left_out: set[tuple[str, str]],
          documented: bool) -> list[Step]:
    """The sequence of one file. Used are the nodes that only name a compared function.

    A text on its own does nothing, unless the code reads documentation, as docopt(__doc__) does.
    """
    found: list[Step] = []
    pending = [(node, 0, "", "", 0, (), False) for node in reversed(module.body)]
    while pending:
        node, depth, block, around, function, loops, last = pending.pop()
        command, words = getattr(node, "command", ("", ()))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            if documented:
                found.append(Step((depth, block, module.shape_of(node)), {"__doc__"}, around, function))
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # A star import can bring any name. The one of scikit-learn is read by the scan.
            found += [Step((depth, block, f"{type(node).__name__} {path} {name}"), {name}, around, function,
                           opens=name == "*" and not path.startswith("sklearn.")
                           or path.startswith("builtins.") and path.split(".")[1] in OPEN_CALLS)
                      for path, name in import_names(node) if (path, name) not in left_out]
            continue
        own = labels.get(id(node))
        try:
            if own is not None:
                text = " ".join([type(node).__name__, *own])
            elif isinstance(node, ast.stmt):
                text = module.shape_of(node) or f"nested {id(node)}"
            else:
                text = short(shape(node, module.holes, True))
        except RecursionError:
            text = f"nested {id(node)}"
        names = names_in(head(node), used) | set(words)
        if words and words[0] in ENVIRONMENT:
            names |= {"environ", "getenv"}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            text += " generator" * yields(node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names |= set(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        step = Step((depth, block, text + command), names, around, function, leaves(node),
                    own is not None and all(item.startswith("pair") for item in own), id(node), used_for_effect(node),
                    bool(words) and words[0] in OPEN_COMMANDS or opens(node), loops,
                    loops[-1:] if isinstance(node, (ast.Break, ast.Continue)) else loops, last, sets_environment(node),
                    sets_search_path(node), *handed_on(node))
        found.append(step)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function, loops, last = id(node), (), False
        elif isinstance(node, LOOPS):
            loops = (*loops, id(node))
        inside = [(item, depth + 1, name, short(f"{around} {step.token} {name}"), function, loops,
                   last or name == "finalbody")
                  for name in BLOCKS for item in getattr(node, name, None) or () if isinstance(item, ast.AST)]
        pending.extend(reversed(inside))
    return found


def lined_up(old: list[Step], new: list[Step]) -> tuple[set[int], set[int]]:
    """The longest run of equal steps in the same order, as positions in both sequences."""
    places: list[dict[tuple, int]] = []
    for side in (old, new):
        seen: Counter[tuple] = Counter()
        numbered = {}
        for index, step in enumerate(side):
            numbered[step.token, seen[step.token]] = index
            seen[step.token] += 1
        places.append(numbered)
    common = [(index, places[1][key]) for key, index in places[0].items() if key in places[1]]
    ends: list[int] = []
    last: list[int] = []
    before: list[int] = []
    for number, (_, target) in enumerate(common):
        length = bisect_left(ends, target)
        before.append(last[length - 1] if length else -1)
        if length == len(ends):
            ends.append(target)
            last.append(number)
        else:
            ends[length], last[length] = target, number
    kept, number = [], last[-1] if last else -1
    while number >= 0:
        kept.append(common[number])
        number = before[number]
    return {index for index, _ in kept}, {index for _, index in kept}


class Around:
    """Everything that was edited in one file beside the compared calls."""

    def __init__(self, old: Module | None, new: Module | None, labels: tuple[dict[int, list[str]], ...],
                 used: set[int], renamed: tuple[set[str], set[str]]):
        modules = [module for module in (old, new) if module is not None]
        self.modules = modules
        self.imported = {item for module in modules for node in imports_of(module) for item in import_names(node)}
        self.patches = [module.setters for module in modules]
        self.seeds = any(module.seeding for module in modules)
        self.patched: set[str] = set()  # of all files, and set by the comparison
        self.replaced_modules: set[str] = set()
        self.readers: dict[str, set[str]] = defaultdict(set)
        self.tainted: set[str] | None = set()
        steady: set[str] = set()
        numpy: set[str] = set()
        try:
            bound = [definitions(module) for module in modules]
        except RecursionError:
            self.tainted = None
        else:
            for _, reads in bound:
                for name, items in reads.items():
                    for item in items:
                        self.readers[item].add(name)
            if len(bound) == 2:
                first, second = bound[0][0], bound[1][0]
                self.tainted = {name for name in first.keys() | second.keys() if first.get(name) != second.get(name)}
                # A module that both copies import in the same way is no shared value. The random module is one.
                steady = {name for name in first.keys() & second.keys() if first[name] == second[name]
                          and len(first[name]) == 1 and next(iter(first[name])).startswith("Import ")
                          and not next(iter(first[name])).startswith("Import random ")}
                numpy = {name for name in steady if next(iter(first[name])).startswith("Import numpy ")}
        left_out = [set(), set()]
        if len(modules) == 2:
            # The import that belongs to a compared rename, unless the other copy uses its name for something else.
            for side, other in ((0, 1), (1, 0)):
                taken = names_in(modules[other].body)
                taken |= {name for node in imports_of(modules[other]) for _, name in import_names(node)}
                left_out[side] = {(path, name) for node in imports_of(modules[side])
                                  for path, name in import_names(node) if path in renamed[side] and name not in taken}
        documented = any("__doc__" in names_in(module.body) for module in modules)
        sides = [[] if module is None else steps(module, labels[side], used, left_out[side], documented)
                 for side, module in enumerate((old, new))]
        for step in (item for side in sides for item in side):
            step.names -= steady
        kept = lined_up(*sides)
        edited = [[step for index, step in enumerate(side) if index not in kept[number]]
                  for number, side in enumerate(sides)]
        # numpy.random is a name of its own. The other functions of numpy change nothing for later lines.
        changed = {name for side in edited for step in side for name in step.changes & steady - numpy}
        for step in (item for side in edited for item in side):
            step.names |= step.changes & changed
        self.steady = steady - changed
        self.steps = [step for side in sides for step in side]
        # Special methods run without being named, so an edited one can change what any line gets.
        special = {id(node): node.name for module in modules for node in module.nodes
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name.startswith("__") and node.name.endswith("__") and node.name not in NAMED_METHODS}
        self.implicit = any(step.function in special or step.statement in special for side in edited for step in side)
        self.opened = self.implicit or any(step.opens for side in edited for step in side)
        counts = [Counter(step.token for step in side) for side in edited]
        # A step that only moved is one edit. A file that exists in one copy is an edit even when it is empty.
        self.edits = sum((counts[0] | counts[1]).values()) + (len(modules) < 2)
        self.touched = Counter(name for side in edited for step in side for name in step.names)
        self.by_statement = {step.statement: (number, index, step) for number, side in enumerate(sides)
                             for index, step in enumerate(side) if step.statement is not None}
        self.moved = {step.statement for side in edited for step in side}
        start = next((index for index, (one, two) in enumerate(zip(*sides)) if one.token != two.token),
                     min(map(len, sides)))
        end = next((index for index, (one, two) in enumerate(zip(*map(reversed, sides))) if one.token != two.token),
                   min(map(len, sides)))
        between = [side[start:max(start, len(side) - end)] for side in sides]
        self.between = Counter(name for side in between for step in side for name in step.names)
        self.jump_between = any(step.jump for side in between for step in side)
        self.sets_environment = any(step.environment for side in edited for step in side)
        self.sets_search_path = any(step.search_path for side in edited for step in side)
        # Where an edited jump stands: the first one of each function, the loops that they end, and any in a finally.
        self.first_jump: dict[tuple[int, int], int] = {}
        self.stopped: set[int] = set()
        self.overridden: set[tuple[int, int]] = set()
        # The same jump behind another condition is an edited jump as well.
        elsewhere = [set(), set()]
        for pair in zip(*map(sorted, kept), strict=True):
            if len({sides[number][index].around for number, index in enumerate(pair)}) > 1:
                for number, index in enumerate(pair):
                    elsewhere[number].add(index)
        for number, side in enumerate(sides):
            for index, step in enumerate(side):
                if step.jump and (index not in kept[number] or index in elsewhere[number]):
                    self.first_jump.setdefault((number, step.function), index)
                    self.stopped.update(step.stops)
                    if step.last:
                        self.overridden.add((number, step.function))
        # Without a seed of its own a call takes its random numbers from the state that all calls share.
        self.reseeded = "random" in self.touched or any("seed" in name.casefold() for name in self.touched)
        try:
            found = [configuration(module) for module in modules]
        except RecursionError:
            self.configured = True
        else:
            names = {name for item, _ in found for name in item}
            calls = [item for _, item in found]
            self.configured = bool(names & self.touched.keys()) or (calls[0] != calls[1] if len(calls) == 2
                                                                    else bool(calls[0]))
        self.spread({name for side in edited for step in side if not step.pairs for name in step.names})
        # What depends on the installed version, with the names that other files give. Set by watch_versions.
        self.by_version = {VERSION}
        self.chosen: set[str] = set()  # functions that only run on one version, or get something that depends on it
        self.leaving: set[int] = set()  # functions that can end earlier on one version
        self.stops = False  # the program ends on one version

    def imports_from(self, changed: set[tuple[str, str]], special: set[tuple[str, str]] = frozenset()) -> bool:
        """Names from another file of the project that was edited count as edited. Says whether there are any."""
        names = {name for path, name in self.imported if comes_from(path, changed)}
        if special and any(comes_from(path, special) for path, _ in self.imported):
            self.implicit = self.opened = True
        self.opened |= "*" in names
        self.steady -= names
        self.spread(names)
        return bool(names)

    def spread(self, names: set[str]):
        """Names whose value may differ, with every name that is computed from them."""
        if self.tainted is not None:
            self.tainted = self.reached(names | self.tainted)

    def reached(self, names: set[str]) -> set[str]:
        """These names and all that are computed from them, directly or not."""
        found, pending = set(names), list(names)
        while pending:
            for name in self.readers.get(pending.pop(), set()) - found:
                found.add(name)
                pending.append(name)
        return found

    def changes_elsewhere(self) -> tuple[set[str], set[str]]:
        """Imported things that edited lines, or lines with edited values, change for other files."""
        found, stores = set(), set()
        for step in self.steps:
            if step.gives and (step.statement in self.moved or self.tainted is None
                               or not self.tainted.isdisjoint(step.gives | step.names)):
                found |= step.gives
                stores |= step.stores
        return {path for path, name in self.imported if name in found}, stores

    def get_changes(self, stores: set[str]):
        """Another file sets these names in this one."""
        self.opened |= "*" in stores
        self.spread(stores - {"*"})

    def depends(self, node: ast.AST) -> bool:
        """Whether a part of a line gives another value when another version is installed."""
        return not self.by_version.isdisjoint(names_in([node])) or any(module.asks_version(node)
                                                                       for module in self.modules)

    def watch_versions(self, given: set[str]) -> bool:
        """Add names that other files give. Says whether more now depends on the version."""
        before = len(self.by_version)
        self.by_version |= self.reached({VERSION} | given)
        return len(self.by_version) > before

    def choose(self):
        """Which functions, jumps and exits depend on the version."""
        if self.by_version == {VERSION} and not any(
                module.asks_version(node) for module in self.modules for node in module.body):
            return
        nodes = {id(node): (node, module) for module in self.modules for node in module.nodes
                 if isinstance(node, ast.stmt)}
        for step in self.steps:
            node, module = nodes.get(step.statement, (None, None))
            if node is None:
                continue
            parts = head(node)
            if module.guards.get(id(node)) not in self.by_version and not any(map(self.depends, parts)):
                continue
            if isinstance(node, (ast.Raise, ast.Assert)) or any(
                    isinstance(item, ast.Call) and called_name(item) in EXITS for part in parts
                    for item in ast.walk(part)):
                self.stops = True
            elif step.jump:
                self.leaving.add(step.function)
            self.chosen |= names_in(parts)

    def search_path_edited(self):
        """An import that is neither relative nor of a well-known package can now find another file."""
        names = {name for path, name in self.imported if not path.startswith(".")
                 and path.split(".")[0] not in INSTALLED}
        self.steady -= names
        self.spread(names)

    def own(self, statements: list[int], source: Counter) -> set[str]:
        """The names of edited lines, without those that only come from the statements themselves."""
        mine = Counter(name for item in statements if source is self.between or item in self.moved
                       for name in self.names_of(item))
        return {name for name, count in source.items() if count > mine[name]}

    def names_of(self, statement: int) -> set[str]:
        return self.by_statement[statement][2].names if statement in self.by_statement else set()

    def inputs_differ(self, statements: list[int], reads: set[str]) -> bool:
        reads = reads - self.steady
        if reads and self.opened:
            return True
        return self.tainted is None or bool(reads & self.tainted) or bool(reads & self.own(statements, self.touched))

    def result_differs(self, statements: list[int], bound: set[str]) -> bool:
        return bool(bound & self.own(statements, self.touched))

    def place_differs(self, statements: list[int]) -> bool:
        """Whether the calls stand in another block, behind an edited jump or across a line that shares a name."""
        found = [self.by_statement[item] for item in statements if item in self.by_statement]
        if len({step.around for _, _, step in found}) > 1:
            return True
        if any(self.first_jump.get((side, step.function), index) < index or (side, step.function) in self.overridden
               or not self.stopped.isdisjoint(step.loops) for side, index, step in found):
            return True
        if not self.moved & set(statements):
            return False
        names = {name for item in statements for name in self.names_of(item)}
        return self.jump_between or bool(names & self.own(statements, self.between))


def imports_of(module: Module) -> list[ast.Import | ast.ImportFrom]:
    return [node for statement in module.body for node in ast.walk(statement)
            if isinstance(node, (ast.Import, ast.ImportFrom))]


def comes_from(path: str, changed: set[tuple[str, str]]) -> bool:
    """Whether an import goes through one of these files, which are given as folder and name."""
    if not changed or len(path) > LONGEST_PATH:
        return False
    parts = path.lstrip(".").split(".")
    return any((parts[index - 1], part) in changed if index else part in {name for _, name in changed}
               for index, part in enumerate(parts))
