"""Read the one scikit-learn call of a code: its name, its arguments and what stands in the way of a comparison.

The code is read as text and never runs. Nothing is guessed: a value that does not stand in the code stays open.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import cache
from typing import Any

PLAIN = (bool, int, float, str, type(None))
FITS = ("fit", "fit_predict", "fit_transform")
# Ways to change an object after the call that made it.
CHANGERS = ("set_params", "partial_fit", "setattr", "__setattr__", "__dict__", "vars", "exec", "eval")


@dataclass(frozen=True)
class Call:
    # None when the code holds no scikit-learn call, more than one, or cannot be read.
    name: str | None = None
    # The arguments whose plain value stands in the code.
    values: dict[str, Any] = field(default_factory=dict)
    # The other named arguments. True for a single variable whose value the code never sets, False for all else.
    open: dict[str, bool] = field(default_factory=dict)
    # Arguments without a name.
    places: int = 0
    # Why no program can repeat this call, whatever its arguments are.
    problem: str | None = None


def plain_value(node: ast.expr) -> tuple[bool, Any]:
    """Whether a plain value stands here, and the value. A list, a call and a calculation are not plain."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None
    return type(value) in PLAIN, value


def sklearn_names(tree: ast.AST) -> dict[str, str]:
    """Every name that an import of scikit-learn gives, with its full name."""
    known: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == "sklearn":
                    known[item.asname or "sklearn"] = item.name if item.asname else "sklearn"
        elif isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "sklearn":
            known |= {item.asname or item.name: f"{node.module}.{item.name}" for item in node.names}
    return known


def given_again(tree: ast.AST) -> set[str]:
    """Names that the code itself sets, so an import no longer says what they are."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            found.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, ast.Import):
            found |= {(item.asname or item.name).split(".")[0] for item in node.names if item.name.split(".")[0] != "sklearn"}
        elif isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] != "sklearn"):
            found |= {item.asname or item.name for item in node.names}
    return found


def with_a_value(tree: ast.AST) -> set[str]:
    """Names that hold a value of the code, so they do not stand for any seed. The name of a loop does."""
    loops = {id(name) for node in ast.walk(tree) if isinstance(node, (ast.For, ast.comprehension))
             for name in ast.walk(node.target)}
    found = {node.id for node in ast.walk(tree)
             if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in loops}
    for node in ast.walk(tree):
        if isinstance(node, ast.arguments):
            every = [*node.posonlyargs, *node.args]
            found |= {item.arg for item in every[len(every) - len(node.defaults):]}
            found |= {item.arg for item, value in zip(node.kwonlyargs, node.kw_defaults) if value}
    return found


def changed_later(tree: ast.AST, call: ast.Call) -> bool:
    """Whether the code sets something on an object apart from the statement that keeps the result of the call."""
    kept = {id(target) for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value
            and any(item is call for item in ast.walk(node.value))
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (node.attr in CHANGERS or isinstance(node.ctx, ast.Store) and not (
                id(node) in kept or isinstance(node.value, ast.Name) and node.value.id == "self")):
            return True
        if isinstance(node, ast.Name) and node.id in CHANGERS:
            return True
    return False


@cache
def read_call(code: str) -> Call:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return Call()
    known = {name: full for name, full in sklearn_names(tree).items() if name not in given_again(tree)}

    def full_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return known.get(node.id)
        if isinstance(node, ast.Attribute) and (start := full_name(node.value)):
            return f"{start}.{node.attr}"
        return None

    every = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    calls = [node for node in every if full_name(node.func)]
    if len(calls) != 1:
        return Call()
    found, problem = calls[0], None
    if any(isinstance(item, ast.Starred) for item in found.args) or any(not item.arg for item in found.keywords):
        problem = "The code passes arguments with * or **, so they do not stand in it."
    elif len({item.arg for item in found.keywords}) != len(found.keywords):
        problem = "The code gives one argument twice."
    elif changed_later(tree, found):
        problem = "The code changes an object after the call, and no program repeats that."
    # A method can take arguments too, such as fit(X, sample_weight=w). No program repeats them.
    elif any(isinstance(node.func, ast.Attribute) and node.func.attr in FITS and (
            node.keywords or len(node.args) > 2 or any(isinstance(item, ast.Starred) for item in node.args))
             for node in every):
        problem = "The code gives more arguments to a method of the object, and no program repeats that."
    values, still_open, given = {}, {}, with_a_value(tree)
    for item in found.keywords:
        if item.arg:
            plain, value = plain_value(item.value)
            if plain:
                values[item.arg] = value
            else:
                still_open[item.arg] = isinstance(item.value, ast.Name) and item.value.id not in given
    return Call(full_name(found.func).rpartition(".")[2], values, still_open, len(found.args), problem)
