"""Every quoted fact is really in the installed package. The packages are read as text, never imported."""

import ast
from pathlib import Path
import unittest

from evals.benchmark.schema import Fact, load_cases

ENVIRONMENTS = Path(__file__).resolve().parents[1] / ".local" / "envs"
PACKAGES = {version: ENVIRONMENTS / name / "Lib" / "site-packages" / "sklearn"
            for version, name in (("1.3.2", "sk132"), ("1.8.0", "sk180"))}


def flat(text: str) -> str:
    return " ".join(text.split())


class Package:
    """Read each public module folder once."""

    def __init__(self, root: Path):
        self.root, self.modules = root, {}

    def module(self, name: str) -> tuple[str, dict[str, ast.AST]]:
        if name not in self.modules:
            sources = [path.read_text(encoding="utf-8") for path in sorted((self.root / name).glob("*.py"))]
            objects = {node.name: node for source in sources for node in ast.parse(source).body
                       if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
            self.modules[name] = " ".join(map(flat, sources)), objects
        return self.modules[name]


def holds(fact: Fact, package: Package) -> bool:
    module, name = fact.object.split(".")[1:]
    source, objects = package.module(module)
    if fact.source == "source":
        return flat(fact.quote) in source
    node = objects[name]
    if fact.source == "docstring":
        return flat(fact.quote) in flat(ast.get_docstring(node))
    if isinstance(node, ast.ClassDef):
        node = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__")
    arguments = node.args
    names = {item.arg for item in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    if fact.quote is None:
        return fact.section not in names
    return fact.section in names and fact.quote in ast.unparse(arguments)


@unittest.skipUnless(all(path.is_dir() for path in PACKAGES.values()),
                     "needs the two local scikit-learn environments, 1.3.2 and 1.8.0")
class EvidenceTests(unittest.TestCase):
    def test_installed_versions(self):
        for version, path in PACKAGES.items():
            self.assertTrue((path.parent / f"scikit_learn-{version}.dist-info").is_dir(), version)

    def test_every_fact(self):
        packages = {version: Package(path) for version, path in PACKAGES.items()}
        for key, fact in load_cases().facts.items():
            with self.subTest(fact=key):
                self.assertTrue(holds(fact, packages[fact.version]))

    def test_a_false_fact_is_noticed(self):
        package = Package(PACKAGES["1.8.0"])
        base = {"version": "1.8.0", "object": "sklearn.cluster.KMeans", "section": "n_init", "summary": "x"}
        self.assertFalse(holds(Fact(**base, source="signature", quote="n_init=10"), package))
        self.assertFalse(holds(Fact(**base, source="signature", quote=None), package))
        self.assertFalse(holds(Fact(**base, source="docstring", quote="default=10"), package))


if __name__ == "__main__":
    unittest.main()
