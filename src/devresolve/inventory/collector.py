"""List the public scikit-learn names of the interpreter that runs this file, as JSON.

This file runs alone inside each comparison environment, so it uses only the standard
library and the installed scikit-learn. It is started as a script and is never imported
by the product.

A module is public when no part of its path starts with an underscore and it is not a
test, a bundled external package or the test configuration. A name is public when a
public module lists it in ``__all__`` or defines it without a leading underscore. Every
other scikit-learn callable that a public module merely imports is recorded separately
as importable, so that a name which moved to a private file is not reported as removed.
"""

import importlib
import inspect
import io
import json
import math
import pkgutil
import re
import sys
import types
import warnings
from contextlib import redirect_stdout

PACKAGE = "sklearn"
INVENTORY_VERSION = 1
SKIPPED_MODULES = {"tests", "externals", "conftest"}
CLASS_LEVEL = (classmethod, staticmethod, types.ClassMethodDescriptorType)
KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "positional_only",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional_or_keyword",
    inspect.Parameter.VAR_POSITIONAL: "var_positional",
    inspect.Parameter.KEYWORD_ONLY: "keyword_only",
    inspect.Parameter.VAR_KEYWORD: "var_keyword",
}
POSITIONAL = {"positional_only", "positional_or_keyword"}
PARAMETER_LINE = re.compile(r"(\*{0,2}\w+(?:, *\*{0,2}\w+)*) *(?::|$)")


def failure(name, error):
    """Name the error type only: messages can hold paths of this machine."""
    return {"name": name, "error": type(error).__name__}


def public_modules():
    modules, errors, queue = {}, [], [PACKAGE]
    while queue:
        name = queue.pop(0)
        try:
            module = importlib.import_module(name)
        except Exception as error:  # an optional dependency may be missing
            errors.append(failure(name, error))
            continue
        modules[name] = module
        for item in pkgutil.iter_modules(getattr(module, "__path__", [])):
            if not item.name.startswith("_") and item.name not in SKIPPED_MODULES:
                queue.append(f"{name}.{item.name}")
    return modules, errors


def from_package(value):
    return str(getattr(value, "__module__", None) or "").split(".")[0] == PACKAGE


def names_of(module, errors):
    """Return the listed names, the public values and the merely importable callables of one module."""
    public, importable = {}, {}
    listed = {name for name in getattr(module, "__all__", ()) if not name.startswith("_")}
    for name in sorted(listed | {name for name in vars(module) if not name.startswith("_")}):
        try:
            value = getattr(module, name)
        except Exception as error:
            errors.append(failure(f"{module.__name__}.{name}", error))
            continue
        if inspect.ismodule(value):
            continue
        if name in listed:
            public[name] = value
        elif callable(value) and getattr(value, "__module__", None) == module.__name__:
            public[name] = value
        elif callable(value) and from_package(value):
            importable[name] = value
    return listed, public, importable


def type_name(kind):
    return kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"


def describe(value, labels):
    """Describe a default by value for literals and by a stable label for anything else."""
    if value is None:
        return {"type": "none"}
    kind = type(value)
    if kind in (bool, int, str):
        return {"type": kind.__name__, "value": value}
    if kind is float:
        # JSON has no spelling for these three values.
        return {"type": "float", "value": value if math.isfinite(value) else str(value)}
    if kind in (tuple, list):
        return {"type": kind.__name__, "items": [describe(item, labels) for item in value]}
    if kind in (set, frozenset):
        items = [describe(item, labels) for item in value]
        return {"type": kind.__name__, "items": sorted(items, key=lambda item: json.dumps(item, sort_keys=True))}
    if kind is dict:
        items = [[describe(key, labels), describe(item, labels)] for key, item in value.items()]
        return {"type": "dict", "items": sorted(items, key=lambda item: json.dumps(item, sort_keys=True))}
    if inspect.isclass(value) or inspect.isroutine(value):
        # A public label stays the same when the private file behind it moves.
        name = labels.get(id(value)) or f"{getattr(value, '__module__', None)}.{value.__qualname__}"
        return {"type": "class" if inspect.isclass(value) else "function", "name": name}
    if type_name(kind) == "numpy.ndarray":
        # Large arrays are described by shape only: no public default needs more.
        shown = value.tolist() if value.size <= 50 and value.dtype.kind in "biuf" else None
        return {"type": "array", "dtype": str(value.dtype), "shape": list(value.shape),
                "items": describe(shown, labels)}
    if kind is slice:
        return {"type": "slice", "items": [describe(item, labels) for item in (value.start, value.stop, value.step)]}
    if kind.__module__ == "numpy" and hasattr(value, "item"):
        return {"type": type_name(kind), "value": str(value)}
    return {"type": "object", "class": labels.get(id(kind)) or type_name(kind)}


def parameters_of(signature, labels):
    result, position = [], 0
    for item in signature.parameters.values():
        kind = KINDS[item.kind]
        required = item.default is item.empty
        result.append({
            "name": item.name, "kind": kind, "position": position if kind in POSITIONAL else None,
            "required": required and not kind.startswith("var_"),
            "default": None if required else describe(item.default, labels),
        })
        position += kind in POSITIONAL
    return result


def signature_of(value):
    if inspect.isclass(value) and hasattr(value.__new__, "deprecated_original") \
            and "__signature__" not in vars(value):
        # The deprecation wrapper of the older version hides the constructor.
        signature = inspect.signature(value.__init__)
        return signature.replace(parameters=list(signature.parameters.values())[1:])
    return inspect.signature(value)


def is_deprecated(value):
    """Recognise the library's own deprecation wrapper around a class or a function."""
    if inspect.isclass(value):
        return hasattr(value.__new__, "deprecated_original")
    if not hasattr(value, "__wrapped__"):
        return False
    texts = []
    for cell in getattr(value, "__closure__", None) or ():
        try:
            texts.append(cell.cell_contents)
        except ValueError:  # the cell is still empty
            continue
    return any(isinstance(text, str) and text.startswith("Function ") and "is deprecated" in text for text in texts)


def sections_of(value):
    """Name the parts of the object's own docstring, so that a citation of one can be checked."""
    text = getattr(value, "__doc__", None)
    lines = inspect.cleandoc(text).splitlines() if isinstance(text, str) else []
    result, section = {"Summary"} if any(lines) else set(), None
    for line, following in zip(lines, [*lines[1:], ""]):
        if line and not line.startswith(" ") and re.fullmatch(r"-{3,}", following):
            section = line.strip()
            result.add(section)
        elif section in ("Parameters", "Other Parameters"):
            match = PARAMETER_LINE.match(line)
            if match and not line.startswith("-"):
                result.update(f"Parameters: {name.strip(' *')}" for name in match[1].split(","))
    return sorted(result)


def entry(value, kind, labels):
    result = {"kind": kind, "deprecated": is_deprecated(value) if kind != "value" else False,
              "sections": sections_of(value) if kind != "value" else [], "parameters": None, "problem": None}
    if kind == "value":
        return {**result, "value_type": type_name(type(value))}
    try:
        result["parameters"] = parameters_of(signature_of(value), labels)
    except (TypeError, ValueError) as error:  # compiled code may publish no signature
        result["problem"] = type(error).__name__
    return result


def kind_of(value):
    if inspect.isclass(value):
        return "class"
    return "function" if callable(value) else "value"


def class_functions(value):
    """Yield functions that code can call on the class itself, without an instance."""
    for name in sorted(dir(value)):
        if name.startswith("_"):
            continue
        held = inspect.getattr_static(value, name, None)
        if isinstance(held, CLASS_LEVEL):
            owner = next((base for base in value.__mro__ if name in vars(base)), value)
            if owner.__module__.split(".")[0] == PACKAGE:
                yield name, getattr(value, name)


def preferred(path):
    """The shortest public path is the one that the documentation uses."""
    return path.count("."), path


def collect():
    errors = []
    modules, problems = public_modules()
    errors += problems
    listed, public, importable = set(), {}, {}
    # Every module is loaded first, so names enabled by an experimental module are present.
    for module_name, module in modules.items():
        exported, defined, others = names_of(module, errors)
        listed.update(f"{module_name}.{name}" for name in exported)
        public.update({f"{module_name}.{name}": value for name, value in defined.items()})
        importable.update({f"{module_name}.{name}": value for name, value in others.items()})
    groups = {}
    for path, value in public.items():
        groups.setdefault(id(value), []).append(path)
    groups = {key: sorted(paths, key=preferred) for key, paths in groups.items()}
    labels = {key: paths[0] for key, paths in groups.items()}

    names = {}
    for paths in groups.values():
        symbol, value = paths[0], public[paths[0]]
        kind = kind_of(value)
        names[symbol] = {**entry(value, kind, labels), "aliases": paths[1:],
                         "listed": any(path in listed for path in paths)}
        if kind == "class":
            for name, function in class_functions(value):
                names[f"{symbol}.{name}"] = {
                    **entry(function, "class_function", labels),
                    "aliases": [f"{path}.{name}" for path in paths[1:]], "listed": False,
                }
    return {
        "inventory_version": INVENTORY_VERSION,
        "scikit_learn": modules[PACKAGE].__version__ if PACKAGE in modules else None,
        "modules": sorted(modules),
        "names": names,
        "importable": {path: entry(value, kind_of(value), labels) for path, value in importable.items()},
        "errors": sorted(errors, key=lambda item: item["name"]),
    }


def main():
    warnings.simplefilter("ignore")
    # An import may print. Only the inventory may reach the standard output.
    with redirect_stdout(io.StringIO()):
        inventory = collect()
    json.dump(inventory, sys.stdout, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
