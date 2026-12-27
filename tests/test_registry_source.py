"""The hash over the code of a run counts code only, with Git and in a copy without it."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from devresolve.registry import source


class SourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        for name, content in (("evals/a.py", b"a\nb\n"), ("evals/results.md", b"1"), ("evals/x/results.json", b"1"),
                              ("evals/results.py", b"1"), (".gitignore", b"*.log\n"), ("evals/run.log", b"1")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(content)

    def test_only_code_counts_and_line_endings_do_not(self):
        self.assertEqual(source.source_files("evals", root=self.root), ["evals/a.py", "evals/results.py"])
        before = source.source_digest("evals", root=self.root)
        (self.root / "evals/a.py").write_bytes(b"a\r\nb\r\n")
        self.assertEqual(source.source_digest("evals", root=self.root), before)
        (self.root / "evals/a.py").write_bytes(b"a\nc\n")
        self.assertNotEqual(source.source_digest("evals", root=self.root), before)

    def test_a_copy_without_git_gives_the_same_digest(self):
        """A download as a ZIP file has no Git. An ignored file is not in it, and Python adds caches later."""
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "copy"
            shutil.copytree(self.root, copy, ignore=shutil.ignore_patterns(".git", "*.log"))
            for name in ("evals/__pycache__/a.cpython-312.pyc", "evals/x/.pytest_cache/README", "evals/x/old.pyc"):
                (copy / name).parent.mkdir(parents=True, exist_ok=True)
                (copy / name).write_bytes(b"1")
            (copy / "evals/.gitattributes").write_bytes(b"a.py text\n")
            (self.root / "evals/.gitattributes").write_bytes(b"a.py text\n")
            self.assertEqual(source.source_files("evals", root=copy),
                             ["evals/.gitattributes", "evals/a.py", "evals/results.py"])
            self.assertEqual(source.source_files("evals/a.py", root=copy), ["evals/a.py"])
            self.assertEqual(source.source_digest("evals", root=copy), source.source_digest("evals", root=self.root))
            with self.assertRaises(source.SourceError):
                source.source_files("evals/../..", root=copy)
            # A folder with Git never falls back to the files of the folder.
            with patch("devresolve.registry.source.subprocess.run", side_effect=OSError), \
                    self.assertRaisesRegex(source.SourceError, "Git could not list"):
                source.source_files("evals", root=self.root)

    def test_a_scope_stays_inside_the_repository(self):
        for scope in ("../x", "/etc", "C:/x", "evals/../..", "missing", "", "--others"):
            with self.subTest(scope=scope), self.assertRaises(source.SourceError):
                source.source_files(scope, root=self.root)

    def test_state_of_this_checkout(self):
        settings = source.source_settings("src/devresolve/registry")
        self.assertEqual(source.source_state(settings), "same")
        self.assertEqual(source.source_state({**settings, "source_digest": "0" * 64}), "different")
        self.assertEqual(source.source_state({**settings, "source_scope": "missing"}), "different")
        self.assertEqual(source.source_state({}), "not_recorded")


if __name__ == "__main__":
    unittest.main()
