"""Where the result of a call goes in one copy of a project, and whether the code needs something of it that differs.

The search starts at a call and follows its value through names, attributes, lists, returned values and parameters,
also into other files. Every place where the value arrives is compared with a short list of harmless uses. Anything
else counts as a use, because an unknown use is not the same as no use. A result that is only returned, and whose
callers are not in the project, is no visible use.

Names count for a whole file and attributes for the whole project, so two objects with the same name are not told
apart. That can only add uses. Nothing is run.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import cached_property
from pathlib import PurePosixPath
import re

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.Lambda, ast.ClassDef)
LOOPS = (ast.For, ast.AsyncFor, ast.While)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
OWNERS = {"self", "cls"}
# More places than this are read as a use, so that no project can take long.
MOST_PLACES = 200_000
LONGEST_PATH = 1000

# These give their argument back, or a container with it.
SAME = {"list", "tuple", "sorted", "reversed", "iter", "tqdm", "deepcopy", "copy", "clone", "enumerate", "zip", "next",
        "dict"}
SHOWN = {"print", "display", "repr", "str", "format", "isinstance", "id", "bool", "callable", "type"}
CHAINED = {"fit", "set_params", "partial_fit"}
# Parts of a pipeline, a search or a container, through which the object itself can be reached.
PARTS = {"best_estimator_", "estimator", "estimator_", "named_steps", "steps", "base_estimator", "estimators_", "items",
         "values", "get", "pop", "regressor_", "final_estimator_", "_final_estimator", "copy"}

# Scores that compare groups and never read their numbers.
OF_GROUPS = {"silhouette_score", "silhouette_samples", "calinski_harabasz_score", "davies_bouldin_score",
             "adjusted_rand_score", "rand_score", "mutual_info_score", "adjusted_mutual_info_score",
             "normalized_mutual_info_score", "homogeneity_score", "completeness_score", "v_measure_score",
             "homogeneity_completeness_v_measure", "fowlkes_mallows_score"}
# What a clustering has beside its groups. Everything else of it can depend on the numbers of the groups.
OF_CLUSTERING = {"inertia_", "score", "n_clusters", "init", "n_init", "max_iter", "tol", "verbose", "random_state",
                 "copy_x", "algorithm", "n_features_in_", "feature_names_in_", "get_params", "best_score_",
                 "best_params_"}
SIZES = {"shape", "size", "ndim", "dtype"}
# With them a loop that prints each group in turn does nothing else.
SUMMARIES = {"mean", "sum", "std", "var", "min", "max", "median", "round", "len", "abs", "float", "int", "str",
             "unique",
             "set", "range", "describe", "any", "all"}

# What a Python number has as well.
OF_FLOAT = {"real", "imag", "conjugate", "is_integer", "hex", "as_integer_ratio"}
# Functions that give the same for numpy.float64 and float, and those that give their argument back in some form.
ENDS = {"float", "int", "str", "bool", "print", "display", "format", "repr", "id", "callable", "len", "info", "debug",
        "warning", "error", "critical", "exception", "log", "write", "writerow", "dumps", "dump"}
GIVES_NUMBER = {"round", "abs", "min", "max", "sum", "next"}
SAFE_PACKAGES = {"math", "numpy", "pandas", "json", "matplotlib", "scipy", "csv", "logging"}
# Functions that take the name of an attribute as text.
LOOKUPS = {"getattr", "hasattr", "setattr", "delattr", "attrgetter", "methodcaller", "object", "patch", "multiple"}
GROWS = {"append", "extend", "insert", "add", "setdefault", "update", "put"}


# These metrics give numpy.float64 on 1.3.2 and float on 1.8.0, and so does the score of an estimator. The number is
# the same, but a float has no round, item or astype, and it cannot be divided by zero. The catalog has no condition
# for what happens to a result, so this is no entry.
FLOATS = frozenset(f"sklearn.metrics.{name}" for name in (
    "brier_score_loss", "cluster.entropy", "fowlkes_mallows_score", "log_loss", "mean_squared_error",
    "mean_squared_log_error", "root_mean_squared_error", "root_mean_squared_log_error"))
FLOAT_SCORE = ("ensemble", "linear_model", "svm", "calibration", "covariance", "multioutput", "neural_network",
               "semi_supervised")


def called_name(node: ast.AST) -> str:
    """The last part of the name of the called function."""
    function = node.func if isinstance(node, ast.Call) else node
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")


def root_name(node: ast.AST) -> str:
    """The name at the start of a chain such as a.b[0].c(). Empty when it starts with anything else."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return getattr(node, "id", "")


def text_of(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def gives_weights(call: ast.Call) -> bool:
    """predict(X, sample_weight) of a clustering, also with names that are not visible."""
    return len(call.args) > 1 or any(item.arg in ("sample_weight", None) for item in call.keywords)


def module_parts(file: str) -> tuple[str, ...]:
    parts = PurePosixPath(file).with_suffix("").parts
    return parts[:-1] if parts and parts[-1] == "__init__" else parts


class Project:
    """All files of one copy, with the places where each name, attribute and function occurs."""

    def __init__(self, trees: dict[str, list[ast.stmt]]):
        self.trees = trees
        self.parents: dict[int, ast.AST] = {}
        self.files: dict[int, str] = {}
        self.loads: dict[tuple[str, str], list[ast.Name]] = defaultdict(list)
        self.attributes: dict[str, list[ast.Attribute]] = defaultdict(list)
        # None is a value that is not visible.
        self.values: dict[tuple[str, str], list[ast.AST | None]] = defaultdict(list)
        self.stored: dict[str, list[ast.AST | None]] = defaultdict(list)  # the same for attributes
        self.definitions: dict[str, list[ast.AST]] = defaultdict(list)
        self.imported: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.calls: list[ast.Call] = []
        self.texts: dict[str, list[ast.Constant]] = defaultdict(list)
        self.imports: list[tuple[str, str, str]] = []
        self.by_tail: dict[str, list[str]] = defaultdict(list)
        for file in trees:
            if parts := module_parts(file):
                self.by_tail[parts[-1]].append(file)
        for file, body in trees.items():
            for statement in body:
                for node in ast.walk(statement):
                    self.read(node, file)
        # The same thing under its name in another file.
        self.links: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        self.stars: dict[str, list[str]] = defaultdict(list)
        self.modules: dict[tuple[str, str], set[str]] = defaultdict(set)
        for file, path, name in self.imports:
            before, _, last = path.rpartition(".")
            for source in self.sources(before):
                if last == "*":
                    self.stars[source].append(file)
                elif source != file:
                    self.links[source, last].append((file, name))
            self.modules[file, name] |= self.sources(path)

    def read(self, node: ast.AST, file: str):
        self.files[id(node)] = file
        for item in ast.iter_child_nodes(node):
            self.parents[id(item)] = node
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self.loads[file, node.id].append(node)
            elif not isinstance(self.parents.get(id(node)), (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                self.values[file, node.id].append(None)
        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, ast.Load):
                self.attributes[node.attr].append(node)
            elif not isinstance(self.parents.get(id(node)), (ast.Assign, ast.AnnAssign)):
                self.stored[node.attr].append(None)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and node.value is not None:
                    self.values[file, target.id].append(node.value)
                elif isinstance(target, ast.Attribute) and node.value is not None:
                    self.stored[target.attr].append(node.value)
        elif isinstance(node, ast.arg):
            self.values[file, node.arg].append(None)
        elif isinstance(node, ast.Call):
            self.calls.append(node)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            self.texts[node.value].append(node)
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            self.definitions[node.name].append(node)
            self.values[file, node.name].append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            source = "." * node.level + (node.module or "") if isinstance(node, ast.ImportFrom) else None
            if source is not None and len(source) > LONGEST_PATH:
                source = ""  # no file can have this path, and many names would each hold a copy of it
            for alias in node.names:
                name = alias.asname or (alias.name if source is not None else alias.name.split(".")[0])
                path = alias.name if source is None else f"{source}.{alias.name}"
                self.imported[file, name].add(path)
                self.imports.append((file, path, name))

    def sources(self, path: str) -> set[str]:
        """The files of the project that an import can mean. The folder in front has to fit when both sides have one."""
        if len(path) > 2 * LONGEST_PATH:
            return set()
        parts = path.strip(".").split(".")
        found = set()
        for file in self.by_tail.get(parts[-1], ()) if parts[-1] else ():
            own = module_parts(file)
            if len(parts) < 2 or len(own) < 2 or parts[-2] == own[-2]:
                found.add(file)
        return found

    def outside(self, file: str, name: str) -> set[str]:
        """The paths of an imported name, unless the project itself holds a file for one of them."""
        paths = self.imported.get((file, name), set())
        if any(path.startswith(".") or self.sources(path) or self.sources(path.rpartition(".")[0]) for path in paths):
            return set()
        return paths

    def around(self, node: ast.AST) -> Iterator[ast.AST]:
        while (outer := self.parents.get(id(node))) is not None:
            yield outer
            node = outer

    def function_of(self, node: ast.AST) -> ast.AST | None:
        return next((item for item in self.around(node) if isinstance(item, (*FUNCTIONS, ast.Lambda))), None)

    def class_of(self, function: ast.AST) -> ast.ClassDef | None:
        outer = self.parents.get(id(function))
        return outer if isinstance(outer, ast.ClassDef) else None

    def places_of(self, file: str, name: str) -> list[ast.AST]:
        """All reads of a name of a file, also where another file imported it."""
        found: list[ast.AST] = []
        pending, seen = [(file, name)], set()
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            found += self.loads.get(key, ())
            pending += self.links.get(key, ())
            pending += [(other, key[1]) for other in self.stars.get(key[0], ())]
        files = {key[0] for key in seen}
        # module.name
        for node in self.attributes.get(name, ()):
            owner = node.value
            local = (self.files[id(node)], owner.id if isinstance(owner, ast.Name) else getattr(owner, "attr", ""))
            if self.modules.get(local, set()) & files or not isinstance(owner,
                                                                        ast.Name) and self.sources(local[1]) & files:
                found.append(node)
        return found

    def targets(self, call: ast.Call) -> list[ast.AST]:
        """The functions and classes of the project that a call can mean."""
        name, file = called_name(call), self.files[id(call)]
        if isinstance(call.func, ast.Name):
            paths = self.imported.get((file, name))
            if not paths:
                return [item for item in self.definitions.get(name, ()) if self.files[id(item)] == file]
            return [item for path in paths for item in self.definitions.get(path.rpartition(".")[2], ())
                    if self.files[id(item)] in self.sources(path.rpartition(".")[0])]
        if isinstance(call.func, ast.Attribute) and (root := root_name(call.func)) and self.outside(file, root):
            return []
        return list(self.definitions.get(name, ())) if isinstance(call.func, ast.Attribute) else []

    def other_object(self, owner: ast.AST, classes: Iterable[str]) -> bool:
        """Whether an expression certainly is something else than an object of these classes, or one that holds it."""
        while isinstance(owner, ast.Call) and isinstance(owner.func, ast.Attribute) and owner.func.attr in CHAINED:
            owner = owner.func.value
        file = self.files.get(id(owner), "")
        if isinstance(owner, ast.Call):
            name = called_name(owner)
            plain = all(isinstance(part, ast.Constant)
                        for part in (*owner.args, *(item.value for item in owner.keywords)))
            paths = self.imported.get((file, name), {name})
            real = {path.rpartition(".")[2] for path in paths}
            # An argument can be the object itself, as in a search or a pipeline.
            return name == "parse_args" or (
                name[:1].isupper() and plain and not real & set(classes) and not self.targets(owner))
        if isinstance(owner, ast.Name):
            if owner.id in OWNERS:
                outer = next((item for item in self.around(owner) if isinstance(item, ast.ClassDef)), None)
                return outer is None or not outer.bases
            if self.outside(file, owner.id) and not self.values.get((file, owner.id)):
                return True
            values = self.values.get((file, owner.id), ())
        elif isinstance(owner, ast.Attribute):
            if self.outside(file, root_name(owner)):
                return True
            values = self.stored.get(owner.attr, ())
        else:
            return False
        return bool(values) and all(isinstance(value, ast.Call) and self.other_object(value, classes)
                                    for value in values)

    def reads_member(self, names: set[str], methods: Iterable[str], classes: set[str]) -> bool:
        """Whether some object, which can be one of these classes, is asked for a member with one of these names."""
        for name in names:
            for node in self.attributes.get(name, ()):
                outer = self.parents.get(id(node))
                called = isinstance(outer, ast.Call) and outer.func is node
                if (name in methods or not called) and not self.other_object(node.value, classes):
                    return True
            for node in self.texts.get(name, ()):
                outer = self.parents.get(id(node))
                if self.open_lookups and not isinstance(outer, ast.Expr):
                    return True
                if (isinstance(outer, ast.Call) and called_name(outer) in LOOKUPS
                        or isinstance(outer, ast.Subscript)
                        and called_name(outer.value) in ("get_params", "vars", "__dict__")):
                    return True
        if "predict(sample_weight)" in names:
            for node in self.attributes.get("predict", ()):
                outer = self.parents.get(id(node))
                if isinstance(outer,
                              ast.Call) and outer.func is node and gives_weights(outer) and not self.other_object(
                        node.value, classes):
                    return True
        return False

    def still_named(self, file: str, name: str) -> set[str]:
        """The files that still ask a file for a name which it no longer has."""
        found = {self.files[id(node)] for node in self.places_of(file, name)
                 if not self.values.get((self.files[id(node)], name)) and (
                     self.files[id(node)] == file or isinstance(node, ast.Attribute)
                     or (self.files[id(node)], name) not in self.imported)}
        found |= {other for other, _ in self.links.get((file, name), ())}
        # getattr(module, any_name) and vars(module)[any_name]
        found |= {self.files[id(node)] for node in self.open_lookups for item in ast.walk(node)
                  if isinstance(item, ast.Name) and file in self.modules.get((self.files[id(node)], item.id), ())}
        # import_module("m").name
        found |= {self.files[id(node)] for node in self.attributes.get(name, ())
                  if not self.outside(self.files[id(node)], root_name(node)) and root_name(node) not in OWNERS
                  or any(called_name(item) in ("import_module", "__import__", "reload") for item in ast.walk(node.value)
                         if isinstance(item, ast.Call))}
        for text, nodes in self.texts.items():
            if name not in text:
                continue
            whole = text == name
            # patch("m.name"), "m:name" as an entry point, and code in a text for eval or exec
            other = text.endswith(("." + name, ":" + name)) or re.search(
                rf"(?<!\w){re.escape(name)}\s*\(|\bimport\b.*\b{re.escape(name)}\b", text) is not None
            for node in nodes:
                outer = self.parents.get(id(node))
                if isinstance(outer, ast.Expr):
                    continue  # documentation
                if other or whole and self.is_name(node):
                    found.add(self.files[id(node)])
        return found

    @cached_property
    def open_lookups(self) -> list[ast.AST]:
        """The lines that ask for an attribute whose name is not written there, such as getattr(module, name)."""
        found = [call for call in self.calls if called_name(call) in LOOKUPS - {"object", "multiple", "patch"}
                 and any(text_of(item) is None for item in call.args[int(called_name(call).endswith("attr")):][:1])]
        return found + [node for file in self.trees.values() for line in file for node in ast.walk(line)
                        if isinstance(node, ast.Subscript) and text_of(node.slice) is None
                        and called_name(node.value) in ("globals", "vars", "locals", "__dict__")]

    def is_name(self, node: ast.Constant) -> bool:
        """Whether a text is used as a name: in __all__, in a table of names, or in a lookup."""
        for outer in self.around(node):
            if isinstance(outer, ast.Call) and called_name(outer) in LOOKUPS or isinstance(outer, ast.Subscript) and (
                    called_name(outer.value) in ("globals", "vars", "locals", "__dict__")):
                return True
            if isinstance(outer, ast.stmt):
                if self.open_lookups:
                    return True  # one of them can use this text
                return any(isinstance(item, ast.Name) and item.id == "__all__" for item in ast.walk(outer))
        return False

    def constants(self, node: ast.AST) -> list[object] | None:
        """The written values that an expression can have, or None when one of them is not visible."""
        if isinstance(node, ast.Constant):
            return [node.value]
        if not isinstance(node, ast.Name):
            return None
        file, name = self.files.get(id(node), ""), node.id
        found, pending, seen = [], [(file, name)], set()
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            for value in self.values.get(key, ()):
                if not isinstance(value, ast.Constant):
                    return None
                found.append(value.value)
            for path in self.imported.get(key, ()):
                before, _, last = path.rpartition(".")
                if not (sources := self.sources(before)):
                    return None
                pending += [(source, last) for source in sources]
        return found or None


class Flow:
    """Follow one value. A kind says what it is, and ("returns", kind) is a function that gives it."""

    # Whatever happens to a value of these kinds in a way that is not listed counts as a use.
    strict = {"labels", "centers", "result", "number", "numbers", "truth", "scorer"}

    def __init__(self, project: Project, starts: list[tuple[ast.AST, object]]):
        self.project = project
        self.used = False
        self.passed_on = False  # an unknown object can be the followed one
        self.seen: set[tuple[int, object]] = set()
        self.pending: list[tuple[ast.AST, object]] = []
        for node, kind in starts:
            self.add(node, kind)
        try:
            while self.pending and not self.used:
                if len(self.seen) > MOST_PLACES:
                    self.used = True
                self.follow(*self.pending.pop())
            self.finish()
            if self.passed_on and not self.used:
                self.unknown_objects()
        except RecursionError:
            self.used = True

    def finish(self):
        """Checks that need every place which the value reaches."""

    def unknown_objects(self):
        """What to do with objects of the project that can be the followed one. Nothing by default."""

    def add(self, node: ast.AST, kind: object):
        if (id(node), kind) not in self.seen:
            self.seen.add((id(node), kind))
            self.pending.append((node, kind))

    def lost(self, kind: object):
        """The value goes to a place that is not visible."""
        inner = kind[1] if isinstance(kind, tuple) else kind
        if inner in self.strict:
            self.used = True
        else:
            self.passed_on = True

    # Ways that every kind of value can take

    def follow(self, node: ast.AST, kind: object):
        parent = self.project.parents.get(id(node))
        if parent is None or isinstance(parent, (ast.Expr, ast.Delete)):
            return
        if isinstance(parent, ast.Await):
            self.add(parent, kind)
        elif isinstance(parent, ast.NamedExpr):
            self.bind(parent.target, kind)
            self.add(parent, kind)
        elif isinstance(parent, ast.IfExp) and node is not parent.test:
            self.add(parent, kind)
        elif isinstance(parent, ast.Assign):
            for target in parent.targets:
                self.bind(target, kind)
        elif isinstance(parent, ast.AnnAssign):
            self.bind(parent.target, kind)
        elif isinstance(parent, (ast.Return, ast.Yield, ast.YieldFrom)):
            function = self.project.function_of(parent)
            if isinstance(parent, ast.Return):
                self.returned(function, kind)
            elif (whole := self.container(kind)) is None:
                self.lost(kind)
            else:
                self.returned(function, whole)
        elif isinstance(parent, ast.Lambda):
            self.add(parent, ("returns", kind))
        elif isinstance(parent, ast.arguments):
            self.default(parent, node, kind)
        elif isinstance(parent, ast.Call) and node is not parent.func:
            self.argument(parent, node, None, kind)
        elif isinstance(parent, ast.keyword):
            outer = self.project.parents[id(parent)]
            if isinstance(outer, ast.Call):
                self.argument(outer, node, parent.arg, kind)
            else:
                self.lost(kind)
        elif isinstance(kind, tuple):
            self.function(node, parent, kind)
        else:
            getattr(self, kind)(node, parent)

    def container(self, kind: object) -> object | None:
        """The kind of a list, a tuple or a dictionary that holds such a value. None when it is not followed."""
        return {"model": "model", "number": "numbers", "numbers": "numbers", "truth": "numbers",
                "scorer": "scorer"}.get(kind)

    def element(self, kind: object) -> object | None:
        """The kind of one part of such a value."""
        return {"model": "model", "numbers": "number", "scorer": "scorer"}.get(kind)

    def bind(self, target: ast.AST, kind: object):
        file = self.project.files.get(id(target), "")
        if isinstance(target, ast.Name):
            for place in self.project.places_of(file, target.id):
                self.add(place, kind)
            scope = next((item for item in self.project.around(target) if isinstance(item, SCOPES)), None)
            if isinstance(scope, ast.ClassDef):
                self.attribute(target.id, kind)  # a name in the body of a class
        elif isinstance(target, ast.Attribute):
            self.attribute(target.attr, kind)
        elif isinstance(target, (ast.Tuple, ast.List)):
            self.unpack(target, kind)
        elif isinstance(target, ast.Subscript):
            if (whole := self.container(kind)) is None:
                self.lost(kind)
            else:
                self.bind_base(target.value, whole)
        else:
            self.lost(kind)

    def bind_base(self, node: ast.AST, kind: object):
        """The object that got a new part. All its later uses can give the part back."""
        while isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, (ast.Name, ast.Attribute)):
            self.bind(node, kind)
        else:
            self.lost(kind)

    def attribute(self, name: str, kind: object):
        for place in self.project.attributes.get(name, ()):
            if not self.project.outside(self.project.files[id(place)], root_name(place)):
                self.add(place, kind)

    def unpack(self, target: ast.Tuple | ast.List, kind: object):
        part = self.element(kind)
        for item in target.elts:
            if part is None:
                self.lost(kind)
            else:
                self.bind(item.value if isinstance(item, ast.Starred) else item, kind
                          if isinstance(item, ast.Starred) else part)

    def returned(self, function: ast.AST | None, kind: object):
        """Every read of the function can give the value to its caller."""
        if function is None:
            return
        if isinstance(function, ast.Lambda):
            self.add(function, ("returns", kind))
            return
        name, file = function.name, self.project.files[id(function)]
        decorators = {called_name(item) for item in function.decorator_list}
        owner = self.project.class_of(function)
        if any("fixture" in item for item in decorators):
            # The test framework gives the result to every parameter with this name.
            for (other, parameter), places in list(self.project.loads.items()):
                if parameter == name:
                    for place in places:
                        self.add(place, kind)
        if owner is None:
            for place in self.project.places_of(file, name):
                self.add(place, ("returns", kind))
        elif name.startswith("__") and name.endswith("__"):
            self.lost(kind)  # it is called by a sign or a statement and not by its name
        else:
            whole = any("property" in item for item in decorators)
            for place in self.project.attributes.get(name, ()):
                if not self.project.outside(self.project.files[id(place)], root_name(place)):
                    self.add(place, kind if whole else ("returns", kind))

    def default(self, arguments: ast.arguments, node: ast.AST, kind: object):
        """The default value of a parameter."""
        positional = [*arguments.posonlyargs, *arguments.args]
        pairs = [*zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults),
                 *zip(arguments.kwonlyargs, arguments.kw_defaults)]
        for parameter, value in pairs:
            if value is node:
                self.parameter(arguments, parameter.arg, kind)

    def parameter(self, inside: ast.AST, name: str, kind: object):
        for place in self.project.loads.get((self.project.files[id(inside)], name), ()):
            self.add(place, kind)

    def argument(self, call: ast.Call, node: ast.AST, keyword: str | None, kind: object):
        """A value that is given to a function of the project becomes its parameter."""
        starred = isinstance(node, ast.Starred)
        targets = self.project.targets(call)
        if not targets:
            self.external(call, node, keyword, kind)
            return
        place = next((index for index, item in enumerate(call.args) if item is node), None)
        spread = starred or any(isinstance(item, ast.Starred) for item in call.args[:place or 0])
        for target in targets:
            if spread or keyword is None and place is None:
                self.lost(kind)
            elif isinstance(target, ast.ClassDef):
                self.constructed(target, call, place, keyword, kind)
            else:
                method = self.project.class_of(target) is not None and isinstance(call.func, ast.Attribute)
                static = any(called_name(item) == "staticmethod" for item in target.decorator_list)
                self.given(target, place, keyword, kind, method and not static)

    def given(self, function: ast.AST, place: int | None, keyword: str | None, kind: object, skip: bool):
        arguments = function.args
        positional = [*arguments.posonlyargs, *arguments.args][int(skip):]
        if keyword is not None:
            known = keyword in {item.arg for item in [*positional, *arguments.kwonlyargs]}
        else:
            known = place < len(positional)
            keyword = positional[place].arg if known else None
        if known:
            self.parameter(function, keyword, kind)
        else:
            self.lost(kind)

    def constructed(self, target: ast.ClassDef, call: ast.Call, place: int | None, keyword: str | None, kind: object):
        """The parameters of __init__, or the fields of a data class."""
        for item in target.body:
            if isinstance(item, FUNCTIONS) and item.name == "__init__":
                self.given(item, place, keyword, kind, True)
                return
        fields = [item.target.id for item in target.body if isinstance(item, ast.AnnAssign)
                  and isinstance(item.target, ast.Name)]
        if keyword is None and place is not None and place < len(fields):
            keyword = fields[place]
        if keyword in fields:
            self.attribute(keyword, kind)
        else:
            self.lost(kind)

    def function(self, node: ast.AST, parent: ast.AST, kind: tuple):
        """A function that gives the value. Calling it gives the value itself."""
        if isinstance(parent, ast.Call):
            self.add(parent, kind[1])
        elif isinstance(parent, ast.Attribute):
            if parent.attr == "__call__":
                self.add(parent, kind)
        elif not isinstance(parent, (ast.Compare, *SCOPES)):
            self.lost(kind)

    def external(self, call: ast.Call, node: ast.AST, keyword: str | None, kind: object):
        """A value that is given to a function outside the project."""
        if isinstance(kind, tuple):
            if called_name(call) == "make_scorer" and kind[1] in ("number", "numbers"):
                self.add(call, "scorer")
            elif called_name(call) in ("partial", "wraps", "cache", "lru_cache", "staticmethod"):
                self.add(call, kind)
            elif called_name(call) not in SHOWN:
                self.lost(kind)
        else:
            getattr(self, "give_" + kind)(call, node, keyword)

    def items_of(self, node: ast.AST, parent: ast.AST, kind: object) -> bool:
        """Lists, loops and parts, for the kinds that can be held by a container."""
        whole = self.container(kind)
        if isinstance(parent, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Starred)) or (
                isinstance(parent, COMPREHENSIONS)):
            if whole is None:
                self.lost(kind)
            else:
                self.add(parent, whole)
        elif isinstance(parent, ast.BoolOp):
            self.add(parent, kind)
        elif isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
            if (part := self.element(kind)) is None:
                self.lost(kind)
            elif isinstance(parent.target, (ast.Tuple, ast.List)):
                for item in parent.target.elts:  # for name, model in models.items()
                    self.bind(item, part)
            else:
                self.bind(parent.target, part)
        else:
            return False
        return True

    # An object with settings and methods

    def model(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, ast.Attribute):
            outer = self.project.parents.get(id(parent))
            called = outer if isinstance(outer, ast.Call) and outer.func is parent else None
            if parent.attr in CHAINED and called is not None:
                self.add(called, "model")
            elif parent.attr in PARTS:
                self.add(called if called is not None else parent, "model")
            elif parent.attr in GROWS and called is not None:
                pass  # models.append(other)
            else:
                self.member(node, parent.attr, called, parent)
        elif isinstance(parent, ast.Subscript) and node is parent.value:
            self.add(parent, "model")
        elif isinstance(parent, ast.Compare):
            if not all(isinstance(item, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for item in parent.ops):
                self.lost("model")
        elif not self.items_of(node, parent, "model") and not isinstance(
                parent, (ast.If, ast.While, ast.Assert, ast.IfExp, ast.UnaryOp, ast.FormattedValue)):
            self.lost("model")

    def member(self, node: ast.AST, name: str, call: ast.Call | None, place: ast.AST):
        raise NotImplementedError

    def give_model(self, call: ast.Call, node: ast.AST, keyword: str | None):
        name = called_name(call)
        if name in ("getattr", "hasattr") and call.args and call.args[0] is node:
            text = text_of(call.args[1]) if len(call.args) > 1 else None
            if text is None:
                self.used = True
            elif name == "getattr":
                outer = self.project.parents.get(id(call))
                self.member(node, text, outer if isinstance(outer, ast.Call) and outer.func is call else None, call)
            return
        if name in GROWS and isinstance(call.func, ast.Attribute):
            self.bind_base(call.func.value, "model")
        elif name in SHOWN or name == "len":
            return
        else:
            if name not in SAME:
                self.passed_on = True
            self.add(call, "model")

    # The number of a metric: numpy.float64 on 1.3.2 and float on 1.8.0

    def number(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, ast.Attribute):
            outer = self.project.parents.get(id(parent))
            if parent.attr not in OF_FLOAT and not self.other_owner(node):
                self.used = True
            elif isinstance(outer, ast.Call) and outer.func is parent:
                self.add(outer, "number")
        elif isinstance(parent, ast.Call):
            return  # the function of a call: another object with this name
        elif isinstance(parent, ast.BinOp):
            self.computed(node, parent)
        elif isinstance(parent, ast.UnaryOp):
            if isinstance(parent.op, ast.Not):
                return
            self.add(parent, "number")
        elif isinstance(parent, ast.AugAssign):
            self.computed(node, ast.BinOp(parent.target, parent.op, parent.value))
            self.bind(parent.target, "number")
        elif isinstance(parent, ast.Compare):
            if not all(isinstance(item, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for item in parent.ops):
                self.add(parent, "truth")
        elif not self.items_of(node, parent, "number") and not isinstance(
                parent, (ast.If, ast.While, ast.Assert, ast.IfExp, ast.FormattedValue)):
            self.used = True

    def other_owner(self, node: ast.AST) -> bool:
        """A method call on a name that is an imported module in this place."""
        return isinstance(node,
                          ast.Name) and bool(self.project.imported.get((self.project.files.get(id(node), ""), node.id)))

    def computed(self, node: ast.AST, parent: ast.BinOp):
        """A sum of a number stays a number. A division by zero gives inf in numpy and an error in Python."""
        other = parent.right if node is parent.left else parent.left
        if isinstance(parent.op, ast.Mod) and node is parent.right and text_of(parent.left) is not None:
            return  # "%.3f" % error
        by = other.value if isinstance(other, ast.Constant) and type(other.value) in (int, float) else None
        if isinstance(parent.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            harmless = node is parent.left and bool(by)
        elif isinstance(parent.op, ast.Pow):
            harmless = node is parent.left and by is not None and 0 <= by <= 10
        else:
            harmless = isinstance(parent.op, (ast.Add, ast.Sub, ast.Mult)) and not self.is_list(other)
        if not harmless:
            self.used = True
        elif id(parent) in self.project.parents:
            self.add(parent, "number")

    def is_list(self, node: ast.AST) -> bool:
        """numpy.float64 multiplies the items of a list, and float refuses it."""
        lists = (ast.List, ast.Tuple, ast.ListComp)
        if isinstance(node, ast.Name):
            return any(isinstance(item, lists)
                       for item in self.project.values.get((self.project.files[id(node)], node.id), ()))
        return isinstance(node, lists)

    def give_number(self, call: ast.Call, node: ast.AST, keyword: str | None):
        name, root = called_name(call), root_name(call.func)
        paths = self.project.imported.get((self.project.files[id(call)], root), {""})
        if name in GROWS and isinstance(call.func, ast.Attribute):
            self.bind_base(call.func.value, "numbers")
        elif name in SAME:
            self.add(call, "numbers")
        elif isinstance(call.func, ast.Name) and name in GIVES_NUMBER:
            self.add(call, "number")
        elif name == "isinstance":
            wanted = call.args[1] if len(call.args) > 1 else None
            names = [item.id for item in ast.walk(wanted) if isinstance(item, ast.Name)] if wanted is not None else [""]
            self.used |= not set(names) <= {"float", "int", "str", "list", "tuple", "dict"}
        elif name not in ENDS and not all(path.split(".")[0] in SAFE_PACKAGES for path in paths):
            self.used = True

    def numbers(self, node: ast.AST, parent: ast.AST):
        """A list or a table with such a number. Only a part of it is the number again."""
        if isinstance(parent, ast.Subscript) and node is parent.value:
            self.add(parent, "number")
            self.add(parent, "numbers")
        elif isinstance(parent, ast.Attribute):
            outer = self.project.parents.get(id(parent))
            if isinstance(outer, ast.Call) and outer.func is parent:
                if parent.attr in ("pop", "get", "__getitem__"):
                    self.add(outer, "number")
                elif parent.attr in ("values", "items", "copy"):
                    self.add(outer, "numbers")
        else:
            self.items_of(node, parent, "numbers")

    def give_numbers(self, call: ast.Call, node: ast.AST, keyword: str | None):
        if (name := called_name(call)) in SAME and name != "next":
            self.add(call, "numbers")
        else:
            self.give_number(call, node, keyword)

    def truth(self, node: ast.AST, parent: ast.AST):
        """numpy.bool_ or bool, from a comparison."""
        if isinstance(parent, ast.BoolOp) or isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            self.add(parent, "truth")
        elif isinstance(parent, (ast.Attribute, ast.UnaryOp, ast.BinOp, ast.Compare, ast.Subscript, ast.AugAssign)):
            self.used = True
        else:
            self.items_of(node, parent, "truth")

    def give_truth(self, call: ast.Call, node: ast.AST, keyword: str | None):
        if called_name(call) not in ENDS - {"dumps", "dump"} | {"all", "any", "isinstance"}:
            self.used = True

    def scorer(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, ast.Call):
            self.add(parent, "number")
        elif isinstance(parent, ast.Subscript) and node is parent.value:
            self.add(parent, "scorer")
        elif not isinstance(parent, (ast.Attribute, ast.Compare)):
            self.items_of(node, parent, "scorer")

    def give_scorer(self, call: ast.Call, node: ast.AST, keyword: str | None):
        """A search or a validation puts the scores into arrays on both versions."""


class ObjectUses(Flow):
    """Whether the code reads an edited setting of an object back, or uses the type of a score."""

    def __init__(self, project: Project, starts: list[tuple[ast.AST, object]], settings: set[str] = frozenset(),
                 scored: bool = False):
        self.settings, self.scored = settings, scored
        self.reads_setting = False
        super().__init__(project, starts)

    def member(self, node: ast.AST, name: str, call: ast.Call | None, place: ast.AST):
        if name in self.settings or self.settings and name in ("get_params", "__dict__", "__getstate__"):
            self.used = self.reads_setting = True
        elif name == "score" and self.scored:
            if call is not None:
                self.add(call, "number")
            else:
                self.lost(("returns", "number"))

    def give_model(self, call: ast.Call, node: ast.AST, keyword: str | None):
        if self.settings and called_name(call) in ("vars", "asdict"):
            self.used = self.reads_setting = True
        super().give_model(call, node, keyword)


def start_of(project: Project, call: ast.AST, kind: str) -> list[tuple[ast.AST, object]]:
    """Where to begin to follow a result. A partial object and a scorer give it when they are called themselves."""
    if not isinstance(call, ast.Call):
        return []
    name = called_name(call)
    if name in ("partial", "partialmethod"):
        return [(call, ("returns", kind))]
    paths = project.imported.get((project.files[id(call)], name), {name})
    return [(call, "scorer" if kind == "number"
             and any(path.rpartition(".")[2] == "make_scorer" for path in paths) else kind)]


def type_used(project: Project, symbol: str, call: ast.AST, several: bool = False) -> bool:
    """Whether the code does something with a metric or a score that a float refuses or does differently.

    Several says that the call gives one number for each output, which is an array on both versions.
    """
    _, package, *_, name = symbol.split(".")
    if symbol in FLOATS or symbol == "sklearn.metrics.make_scorer":
        return not several and ObjectUses(project, start_of(project, call, "number")).used
    if package not in FLOAT_SCORE or not name[:1].isupper():
        return False
    return ObjectUses(project, start_of(project, call, "model"), scored=True).used


class GroupUses(Flow):
    """Whether the code uses the number of a group, the place of a centre, the columns of transform or n_iter_."""

    OURS = {"KMeans", "k_means"}

    def __init__(self, project: Project, starts: list[tuple[ast.AST, object]]):
        self.sizes: set[str] = set()  # how the code writes the number of groups
        self.loops: list[tuple[ast.AST, ast.AST]] = []  # the name of each loop over the groups, and its values
        for node, _ in starts:
            given = next((item.value for item in node.keywords if item.arg == "n_clusters"), None)
            place = {"KMeans": 0, "k_means": 1, "partial": 1}.get(called_name(node), 0)
            if given is None and len(node.args) > place:
                given = node.args[place]
            self.sizes.add(ast.dump(given) if given is not None else ast.dump(ast.Constant(8)))
        # An object of unknown origin that has labels or centres can be this one.
        found = [(node, kind) for name, kind in (("labels_", "labels"), ("cluster_centers_", "centers"))
                 for node in project.attributes.get(name, ()) if not project.other_object(node.value, self.OURS)]
        super().__init__(project, [*starts, *found])
        names = [project.parents.get(id(node)) for name in ("labels_", "cluster_centers_", "fit_predict", "n_iter_",
                                                            "transform") for node in project.texts.get(name, ())]
        self.used |= any(isinstance(outer, ast.Call) and called_name(outer) in LOOKUPS - {"getattr"}
                         or project.open_lookups and not isinstance(outer, (ast.Expr, ast.Call)) for outer in names)

    def finish(self):
        """The number of such a loop may only be compared with labels, so that no name or list is read with it."""
        for target, values in self.loops:
            if called_name(values) != "range" and (id(values.args[0]), "labels") not in self.seen:
                self.used = True
            for place in self.project.loads.get((self.project.files[id(target)], target.id), ()):
                outer = self.project.parents.get(id(place))
                if not isinstance(outer, ast.Compare) or not any((id(item), "labels") in self.seen
                                                                 for item in (outer.left, *outer.comparators)):
                    self.used = True

    def unknown_objects(self):
        """The object went to a function that is not visible, so an object of unknown origin can be the same one."""
        for name in ("fit_predict", "n_iter_", "transform", "fit_transform", "predict"):
            for place in self.project.attributes.get(name, ()):
                if not self.project.other_object(place.value, self.OURS):
                    self.used = True

    def model(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, (ast.List, ast.Tuple)) and any(item is not node and isinstance(item, ast.AST)
                                                             for item in parent.elts):
            # A step in a list of steps gives its columns to the next one.
            outer = self.project.parents.get(id(parent))
            if isinstance(parent, ast.Tuple) and isinstance(outer, ast.List) and outer.elts[-1] is not parent:
                self.used |= self.is_pipeline(outer)
        super().model(node, parent)

    def is_pipeline(self, steps: ast.List) -> bool:
        """Whether a list holds the steps of a pipeline. A list that has a name can become one later."""
        outer = self.project.parents.get(id(steps))
        if isinstance(outer, ast.keyword):
            outer = self.project.parents.get(id(outer))
        return not isinstance(outer, (ast.For, ast.AsyncFor, ast.comprehension))

    def member(self, node: ast.AST, name: str, call: ast.Call | None, place: ast.AST):
        if name == "labels_":
            self.add(place, "labels")
        elif name == "fit_predict" and call is not None:
            self.add(call, "labels")
        elif name == "cluster_centers_":
            self.add(place, "centers")
        elif name not in OF_CLUSTERING:
            outer = self.project.parents.get(id(call)) if call is not None else None
            self.used |= not isinstance(outer, ast.Expr)

    def give_model(self, call: ast.Call, node: ast.AST, keyword: str | None):
        name = called_name(call)
        if name in ("make_pipeline", "Pipeline"):
            last = call.args[-1] if call.args else None
            if name == "make_pipeline" and last is not node:
                self.used = True
            steps = call.args[0] if call.args else next((item.value for item in call.keywords if item.arg == "steps"),
                                                        None)
            if name == "Pipeline" and not isinstance(steps, ast.List):
                self.used = True
            self.add(call, "model")
        elif name in ("ColumnTransformer", "FeatureUnion", "make_union", "make_column_transformer"):
            self.used = True
        else:
            super().give_model(call, node, keyword)

    def result(self, node: ast.AST, parent: ast.AST):
        """The tuple of k_means: the centres, the labels, the inertia and the number of steps."""
        index = parent.slice.value if isinstance(parent, ast.Subscript) and isinstance(parent.slice,
                                                                                       ast.Constant) else None
        if index in (0, 1, 3) and type(index) is int:
            self.add(parent, "labels" if index == 1 else "centers")
        elif index != 2 or type(index) is not int:
            self.used = True

    def unpack(self, target: ast.Tuple | ast.List, kind: object):
        if kind != "result" or any(isinstance(item, ast.Starred) for item in target.elts):
            super().unpack(target, kind)
            return
        for item, part in zip(target.elts, ("centers", "labels", None, "centers")):
            if part is not None:
                self.bind(item, part)

    def give_result(self, call: ast.Call, node: ast.AST, keyword: str | None):
        self.used = True

    def centers(self, node: ast.AST, parent: ast.AST):
        self.used |= not (isinstance(parent, ast.Attribute) and parent.attr in SIZES or self.compares_none(parent))

    def give_centers(self, call: ast.Call, node: ast.AST, keyword: str | None):
        self.used |= called_name(call) != "len"

    @staticmethod
    def compares_none(node: ast.AST) -> bool:
        return isinstance(node, ast.Compare) and all(isinstance(item, (ast.Is, ast.IsNot)) for item in node.ops)

    def labels(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, ast.Compare) and len(parent.ops) == 1 and isinstance(parent.ops[0], ast.Eq):
            other = parent.comparators[0] if parent.left is node else parent.left
            self.used |= not (isinstance(other, ast.Name) and self.shows_all_groups(parent, other.id))
        else:
            self.centers(node, parent)

    def give_labels(self, call: ast.Call, node: ast.AST, keyword: str | None):
        name = called_name(call)
        if name in ("set", "unique") and len(call.args) == 1 and not call.keywords:
            outer = self.project.parents.get(id(call))
            counted = isinstance(outer, ast.Call) and called_name(outer) == "len"
            loop = isinstance(outer, (ast.For, ast.comprehension)) and isinstance(outer.target, ast.Name)
            sized = isinstance(outer, ast.Attribute) and outer.attr in ("size", "shape")
            if loop:
                self.loops.append((outer.target, call))
            self.used |= not (counted or sized or loop)
        elif name not in OF_GROUPS and name != "len":
            self.used = True

    def shows_all_groups(self, comparison: ast.Compare, name: str) -> bool:
        """labels == k, where k takes the number of every group once, and the loop only prints what it finds."""
        around = list(self.project.around(comparison))
        line = next((item for item in around if isinstance(item, ast.stmt)), None)
        if not self.prints(line):
            return False
        for outer in around:
            if isinstance(outer, ast.ListComp) and len(outer.generators) == 1 and not outer.generators[0].ifs and (
                    isinstance(self.project.parents.get(id(outer)), ast.Call)):
                loop = outer.generators[0]
            elif isinstance(outer, ast.For) and outer.body == [line] and not outer.orelse:
                loop = outer
            elif isinstance(outer, (*LOOPS, *SCOPES)):
                return False
            else:
                continue
            if isinstance(loop.target, ast.Name) and loop.target.id == name:
                if self.all_groups(loop.iter):
                    self.loops.append((loop.target, loop.iter))
                    return True
                return False
        return False

    def all_groups(self, values: ast.AST) -> bool:
        if not isinstance(values, ast.Call) or len(values.args) != 1 or values.keywords:
            return False
        name, given = called_name(values), values.args[0]
        if name == "range":
            return self.sizes == {ast.dump(given)} and len(set(self.project.constants(given) or ())) == 1
        return name in ("unique", "set")

    @staticmethod
    def prints(line: ast.AST | None) -> bool:
        """Whether a line only prints, and asks nothing that counts along, such as next(names)."""
        if not isinstance(line, ast.Expr) or not isinstance(line.value, ast.Call) or called_name(line.value) != "print":
            return False
        return all(called_name(item) in SUMMARIES or item is line.value for item in ast.walk(line)
                   if isinstance(item, ast.Call))
