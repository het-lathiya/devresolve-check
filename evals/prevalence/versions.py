"""What a project says about its scikit-learn version, and whether it imports the library. Text only, nothing is run.

This reads the common forms of a version statement and not every form that a packaging tool accepts. A statement that it
cannot read makes the answer unclear, never a guess.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
import configparser
import json
from pathlib import Path, PurePosixPath
import re
import tomllib
from typing import Any
import warnings

from devresolve.scanner import EXCLUDED, source_file

NAME = r"(?:scikit[-_.]learn|sklearn)"
REQUIREMENT = re.compile(rf"^\s*(?:-\s+)?[\"']?(?:[\w.-]+::)?{NAME}(?![\w.-])\s*(?:\[[^\]]*\])?\s*(.*)$", re.I)
CLAUSE = re.compile(r"(===|==|~=|!=|<=|>=|<|>|=|\^|~)?\s*v?(\d+(?:\.\d+)*)(?:\.?(\*)|(?:a|b|rc|\.?dev|\.?post)\d+)?")
# A description such as "scikit-learn compatible models" is no requirement.
VERSION_OR_END = re.compile(r"$|[<>=!~;@(\d]")
IMPORT = re.compile(r"^\s*(?:from\s+sklearn(?:\.[\w.]+)?\s+import\b|import\s+[\w., \t]*(?<![\w.])sklearn\b)", re.M)
REQUIREMENTS = re.compile(r"(?:.*[-_.])?(?:requirement|constraint)s?\.(?:txt|in)$"
                          r"|(?:requirement|constraint)s?.*\.(?:txt|in)$", re.I)
CONDA = re.compile(r"(?:conda|env|environment)[\w.-]*\.ya?ml$|.*(?:conda|environment)\.ya?ml$", re.I)
FIXED_NAMES = {"pyproject.toml", "setup.py", "setup.cfg", "pipfile"}
# Every version that a statement could mean, a few that never existed included.
RELEASES = [(0, minor, patch) for minor in range(10, 25) for patch in range(6)] + [
    (1, minor, patch) for minor in range(10) for patch in range(6)]
FIRST_NEW = (1, 4, 0)
WIDTH = 3


def states_versions(path: PurePosixPath) -> bool:
    if len(path.parts) > 2:
        return False
    name = path.name.casefold()
    in_folder = len(path.parts) == 2 and path.parts[0].casefold() in ("requirements", "constraints", "reqs")
    return (name in FIXED_NAMES or bool(REQUIREMENTS.match(name) or CONDA.match(name))
            or in_folder and name.endswith((".txt", ".in")))


def allowed(statement: str) -> set[tuple[int, ...]] | None:
    """The versions that one statement allows. None when it names no version. ValueError when it cannot be read."""
    statement = re.split(r"\s+#|;|\s+--|\s+@|\s+\\", " " + statement.strip().strip("\"',"))[0].strip().strip("()\"',")
    if statement in ("", "*", "latest"):
        return None
    if "||" in statement:
        # Two ranges side by side: one of them is enough.
        parts = [allowed(part) for part in statement.split("||")]
        return None if None in parts else set().union(*parts)
    result = set(RELEASES)
    for clause in re.split(r"\s*,\s*|(?<=[\d*])\s+(?=[<>=!~^])", statement):
        # A conda pin can end with the name of a build.
        clause = re.sub(r"^(={1,2}\s*[\d.]+\*?)=[\w*.-]+$", r"\1", clause.strip())
        found = CLAUSE.fullmatch(clause)
        if not found:
            raise ValueError("unreadable statement")
        sign, digits, star = found.groups()
        given = tuple(map(int, digits.split(".")))
        full = (given + (0,) * WIDTH)[:WIDTH]
        start = given[:WIDTH]
        same = {item for item in RELEASES if item[:len(start)] == start}
        if sign in (None, "==", "===", "="):
            # A single = is the form of conda and means every version that begins like this.
            result &= same if star or sign == "=" else {item for item in RELEASES if item == full}
        elif sign == "!=":
            result -= same if star else {full}
        elif sign in ("^", "~", "~="):
            if sign == "^":
                kept = next((place for place, part in enumerate(full) if part), 0) + 1
            else:
                kept = max(1, len(start) - 1) if sign == "~=" else min(2, len(start))
            result &= {item for item in RELEASES if item >= full and item[:kept] == full[:kept]}
        else:
            result &= {item for item in RELEASES if {"<": item < full, "<=": item <= full, ">": item > full,
                                                     ">=": item >= full}[sign]}
    return result


def from_lines(text: str) -> Iterator[str]:
    for line in text.splitlines():
        if found := REQUIREMENT.match(line):
            yield found.group(1)


def from_toml(content: Any) -> Iterator[str]:
    """Requirements as texts in lists, and tables that have the name of the library as a key."""
    if isinstance(content, dict):
        for key, value in content.items():
            if re.fullmatch(NAME, key, re.I) and isinstance(value, (str, dict)):
                given = value if isinstance(value, str) else value.get("version", "*")
                yield given if isinstance(given, str) else "?"
            else:
                yield from from_toml(value)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                yield from from_lines(item)
            else:
                yield from from_toml(item)


def parts_of_pyproject(content: dict[str, Any]) -> list[Any]:
    """Only the tables that state dependencies. A table of a linter can name the library too."""
    project, tool = content.get("project", {}), content.get("tool", {})
    poetry = tool.get("poetry", {})
    return [project.get("dependencies", []), project.get("optional-dependencies", {}),
            content.get("dependency-groups", {}), content.get("build-system", {}).get("requires", []),
            *(poetry.get(name, {}) for name in ("dependencies", "dev-dependencies", "group")),
            tool.get("pdm", {}).get("dev-dependencies", {}), tool.get("uv", {}).get("dev-dependencies", []),
            *(tool.get("pixi", {}).get(name, {}) for name in ("dependencies", "pypi-dependencies"))]


def statements(name: str, text: str) -> list[str]:
    """What one file says after the name of the library. An unreadable file gives a statement that nobody can read."""
    name = name.casefold()
    try:
        if name == "pyproject.toml":
            return list(from_toml(parts_of_pyproject(tomllib.loads(text))))
        if name == "pipfile":
            content = tomllib.loads(text)
            return list(from_toml([content.get("packages", {}), content.get("dev-packages", {})]))
        if name == "setup.cfg":
            file = configparser.RawConfigParser(strict=False)
            file.read_string(text)
            return [item for section in file.sections() if section.startswith("options")
                    for _, value in file.items(section) for item in from_lines(value or "")]
        if name == "setup.py":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
            return [item for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and len(node.value) < 200 for item in from_lines(node.value) if VERSION_OR_END.match(item)]
        return list(from_lines(text))
    except (ValueError, SyntaxError, RecursionError, MemoryError, configparser.Error, AttributeError):
        # It only matters when the file names the library at all.
        return ["?"] if re.search(NAME, text, re.I) else []


def version_answer(found: list[str]) -> str:
    """One of the four answers of the rules, from every statement of a project."""
    answers = set()
    for statement in found:
        try:
            versions = allowed(statement)
        except ValueError:
            return "unclear"
        if versions is None:
            continue
        if not versions:
            return "unclear"
        answers.add("allows_1_4" if any(item >= FIRST_NEW for item in versions) else "below_1_4")
    return "says_nothing" if not answers else answers.pop() if len(answers) == 1 else "unclear"


def imports_library(text: str, notebook: bool) -> bool:
    if notebook:
        try:
            content = json.loads(text)
            cells = content.get("cells") or [cell for sheet in content["worksheets"] for cell in sheet["cells"]]
            code = [cell.get("source", cell.get("input", "")) for cell in cells if cell.get("cell_type") == "code"]
            return any(IMPORT.search(item if isinstance(item, str) else "".join(item)) for item in code)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return False
    if "sklearn" not in text:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nodes = list(ast.walk(ast.parse(text)))
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        # Old Python, for example. The lines still show an import.
        return bool(IMPORT.search(text))
    names = [alias.name for node in nodes if isinstance(node, ast.Import) for alias in node.names] + [
        node.module or "" for node in nodes if isinstance(node, ast.ImportFrom) and not node.level]
    return any(name.split(".")[0] == "sklearn" for name in names)


def read_project(root: Path) -> dict[str, Any]:
    """Whether any file imports the library, and what the project says about its version."""
    imported, found = False, []
    for folder, folders, files in root.walk():
        # The same folders that the check leaves out: they hold code of others or generated code.
        folders[:] = sorted(name for name in folders if name.casefold() not in EXCLUDED and not name.startswith("."))
        for name in sorted(files):
            path = folder / name
            place = PurePosixPath(path.relative_to(root).as_posix())
            versions = states_versions(place)
            if not versions and (imported or not source_file(path)):
                continue
            text = path.read_bytes().decode("utf-8-sig", "replace")
            if versions:
                found += statements(name, text)
            if not imported and source_file(path):
                imported = imports_library(text, path.suffix.casefold() == ".ipynb")
    return {"imports_scikit_learn": imported, "version": version_answer(found),
            "names_the_package": bool(found)}
