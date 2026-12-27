"""Print the documented parameters of the scikit-learn that belongs to the running interpreter, as JSON.

This file runs alone inside one comparison environment, like the inventory collector, whose list of public names
it uses. It is started as a script and is never imported by the study. It reads docstrings and runs no example.
"""

import importlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings
from contextlib import redirect_stdout

COLLECTOR = Path(__file__).resolve().parents[2] / "src" / "devresolve" / "inventory" / "collector.py"
# One docstring of a dependency is put together from a set, so its word order follows the seed of the hashes.
# Any fixed seed gives a repeatable text. This one gives the order of the frozen passages.
HASH_SEED = "5"
SECTIONS = ("Parameters", "Other Parameters")
NAMES = re.compile(r"(\*{0,2}\w+(?:, *\*{0,2}\w+)*) *(?::(.*))?$")


def load_collector():
    spec = importlib.util.spec_from_file_location("collector", COLLECTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve(symbol):
    """Follow a public path. The longest part that is a loaded module comes first."""
    parts = symbol.split(".")
    for length in range(len(parts) - 1, 0, -1):
        module = sys.modules.get(".".join(parts[:length]))
        if module is not None:
            value = module
            for part in parts[length:]:
                value = getattr(value, part)
            return value
    raise LookupError(symbol)


def summary(lines):
    """The first paragraph of a docstring."""
    result = []
    for line in lines:
        if line.strip():
            result.append(line.strip())
        elif result:
            break
    return " ".join(result)


def parameters(lines):
    """Yield name and text of every entry in the parameter sections. The text starts with the type line."""
    section, names, block = None, [], []
    for line, following in zip(lines, [*lines[1:], ""]):
        heading = bool(line) and not line.startswith(" ") and re.fullmatch(r"-{3,}", following)
        underline = re.fullmatch(r"-{3,}", line)
        match = NAMES.match(line) if section in SECTIONS and not heading and not underline else None
        # Two docstrings hold a remark that starts at the margin like a parameter. It belongs to the one before.
        match = None if match and match[1] == "Note" else match
        if heading or match:
            yield from ((name, "\n".join(block)) for name in names)
            names, block = [], []
        if heading:
            section = line.strip()
        elif match:
            names = [name.strip(" *") for name in match[1].split(",")]
            block = [(match[2] or "").strip()]
        elif names and not underline:
            block.append(line.strip())
    yield from ((name, "\n".join(block)) for name in names)


def collect():
    collector = load_collector()
    inventory = collector.collect()
    objects, missing = {}, []
    for symbol, entry in sorted(inventory["names"].items()):
        if entry["kind"] == "value":
            continue
        try:
            text = getattr(resolve(symbol), "__doc__", None)
        except Exception as error:  # a listed name that cannot be reached is reported
            missing.append(collector.failure(symbol, error))
            continue
        lines = inspect.cleandoc(text).splitlines() if isinstance(text, str) else []
        documented, repeated = {}, []
        for name, block in parameters(lines):
            if name in documented:
                repeated.append(name)
            else:
                documented[name] = block
        accepted = entry["parameters"]
        objects[symbol] = {"kind": entry["kind"], "aliases": entry["aliases"], "summary": summary(lines),
                           "documented": documented, "repeated": repeated,
                           "accepted": None if accepted is None else [item["name"] for item in accepted]}
    return {"scikit_learn": inventory["scikit_learn"], "objects": objects, "missing": missing}


def with_fixed_seed():
    """Start this file again with the seed. -s and -P keep user packages and the folder of the script out, like -I."""
    return subprocess.run([sys.executable, "-s", "-P", "-B", __file__], stdin=subprocess.DEVNULL, check=False,
                          env={**os.environ, "PYTHONHASHSEED": HASH_SEED}).returncode


def main():
    # With -I the interpreter ignores the variable, even when it is set.
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        return with_fixed_seed()
    warnings.simplefilter("ignore")
    # An import may print. Only the result may reach the standard output.
    with redirect_stdout(io.StringIO()):
        result = collect()
    json.dump(result, sys.stdout, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
