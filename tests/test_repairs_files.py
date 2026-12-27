"""Files beside the code of two copies: which ones count, what is said about them, and what is never shown."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from devresolve.catalog.loader import load_catalog
from devresolve.checker import check_path
from devresolve.evidence import Evidence
from devresolve.repair_report import PAIR_FORMATS
from devresolve.repairs import PairResult, compare_paths
from devresolve.scanner import ScanLimits
from tests.test_repairs import KMEANS
from evals.benchmark.systems import judge_pairs

OLD, NEW = KMEANS + "m = KMeans(3)\n", KMEANS + "m = KMeans(3, n_init=10)\n"
CHANGED = KMEANS + "m = KMeans(3, n_init='auto')\n"
# Invented values. None of them may appear in a report.
FIRST, SECOND = "planted-first-value-1", "planted-other-value-2"


class FilesCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.evidence = Evidence.load(cls.catalog)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.number = 0

    def write(self, side: str, files: dict[str, str | bytes]) -> Path:
        folder = self.root / str(self.number) / side
        folder.mkdir(parents=True)
        for name, content in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return folder

    def folders(self, old: dict, new: dict, code: str = NEW) -> tuple[Path, Path]:
        self.number += 1
        return self.write("old", {"model.py": OLD} | old), self.write("new", {"model.py": code} | new)

    def run_pair(self, before: Path, after: Path, limits: ScanLimits = ScanLimits()) -> PairResult:
        result = compare_paths(before, after, self.catalog, "1.3.2", "1.8.0", limits, evidence=self.evidence)
        self.assertEqual(PairResult.model_validate_json(result.model_dump_json()), result)
        return result

    def compare(self, old: dict, new: dict, limits: ScanLimits = ScanLimits(), code: str = NEW) -> PairResult:
        return self.run_pair(*self.folders(old, new, code), limits)

    def named(self, result: PairResult) -> list[tuple[str, str]]:
        return [(item.path, item.change) for item in result.other_files]

    def expect(self, result: PairResult, code: int, *files: tuple[str, str]):
        """The answer about the call stays, whatever else changed."""
        self.assertEqual([pair.status for pair in result.pairs], ["preserved"])
        self.assertEqual(result.exit_code, code)
        self.assertEqual(self.named(result), list(files))

    def reports(self, result: PairResult) -> dict[str, str]:
        found = {name: render(result) for name, render in PAIR_FORMATS.items()}
        for name, text in found.items():
            with self.subTest(format=name):
                for private in (FIRST, SECOND, self.root.name, str(self.root), self.root.as_posix()):
                    self.assertNotIn(private, text)
        return found

    def junction(self, link: Path, target: Path):
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if done.returncode:
            self.skipTest("Junction creation unavailable")
        self.addCleanup(lambda: link.is_junction() and link.rmdir())


class KindTests(FilesCase):
    def test_a_changed_file_is_named(self):
        for name in ("c.json", "c.yaml", "c.yml", "pyproject.toml", "setup.cfg", "app.ini", "conf/deep/c.json",
                     ".env", ".env.local", "prod.env", ".streamlit/config.toml", "requirements.txt",
                     "requirements-dev.txt", "Requirements.TXT", "requirements/base.txt", "constraints.txt",
                     "src/CMakeLists.txt", "model.pyi", "run.sh", "Makefile", "Dockerfile", "data.csv", "fast.so",
                     "readme.json", "build/c.json", "dist/c.json", "vendor/c.json", "env/c.json", "build/made.pyi"):
            with self.subTest(name=name):
                result = self.compare({name: f"n = {FIRST}\n"}, {name: f"n = {SECOND}\n"})
                self.expect(result, 3, (name, "changed"))
                self.assertEqual((result.coverage.other_files_changed, result.coverage.other_edits), (1, 0))

    def test_a_binary_file(self):
        self.expect(self.compare({"model.pkl": b"\x80\x04\x00\xff"}, {"model.pkl": b"\x80\x04\x00\xfe"}), 3,
                    ("model.pkl", "changed"))

    def test_documentation_does_not_count(self):
        names = ("README.md", "a.markdown", "docs/index.rst", "notes.txt", "guide.ADOC", "LICENSE", "LICENCE",
                 "COPYING", "NOTICE", "AUTHORS", "CHANGELOG", "README", "docs/requirements.md", "build/notes.txt")
        for name in names:
            with self.subTest(name=name):
                for old, new in (({name: FIRST}, {name: SECOND}), ({name: FIRST}, {}), ({}, {name: FIRST})):
                    result = self.compare(old, new)
                    self.expect(result, 0)
                    self.assertEqual(result.coverage.other_files_changed, 0)

    def test_environments_caches_and_version_control_stay_out(self):
        # The .git of a second worktree is a file that holds an absolute path.
        for name in (".git", ".git/config", "node_modules/a/package.json", "__pycache__/a.pyc", ".mypy_cache/a.json"):
            with self.subTest(name=name):
                self.expect(self.compare({name: FIRST}, {name: SECOND}), 0)
        old, new = ({"own/pyvenv.cfg": "home", "own/share/a.json": value} for value in (FIRST, SECOND))
        self.expect(self.compare(old, new), 0)

    def test_code_in_a_folder_that_the_scan_leaves_out(self):
        result = self.compare({"build/lib/a.py": "n = 1\n"}, {"build/lib/a.py": "n = 2\n"})
        self.expect(result, 3, ("build/lib/a.py", "changed"))
        # Code that the scan reads is compared there, and is not named a second time.
        result = self.compare({"src/a.py": "n = 1\n"}, {"src/a.py": "n = 2\n"})
        self.expect(result, 3)
        self.assertEqual((result.coverage.other_edits, result.coverage.other_files_changed), (2, 0))

    def test_added_removed_and_renamed(self):
        self.expect(self.compare({}, {"c.json": "1"}), 3, ("c.json", "added"))
        self.expect(self.compare({"c.json": "1"}, {}), 3, ("c.json", "removed"))
        self.expect(self.compare({"b.json": "1"}, {"a.json": "1"}), 3, ("a.json", "added"), ("b.json", "removed"))
        self.expect(self.compare({"c": "1"}, {"c/d": "1"}), 3, ("c", "removed"), ("c/d", "added"))

    def test_equal_files_give_no_output(self):
        same = {"c.json": FIRST, ".env": SECOND, "build/x.so": b"\0\1", "requirements.txt": "a==1\n", "empty.cfg": ""}
        result = self.compare(same, same)
        self.expect(result, 0)
        self.assertEqual(result.coverage.other_files_equal, 5)
        self.assertNotIn("c.json", PAIR_FORMATS["text"](result))

    def test_a_changed_call_stays_the_first_answer(self):
        result = self.compare({"c.json": "1"}, {"c.json": "2"}, code=CHANGED)
        self.assertEqual(([pair.status for pair in result.pairs], result.exit_code), (["changed"], 1))
        self.assertEqual(self.named(result), [("c.json", "changed")])

    def test_the_benchmark_accepts_no_such_pair(self):
        for value, decision in (("1", "accept"), ("2", "undecided")):
            with self.subTest(value=value):
                self.assertEqual(judge_pairs(self.compare({"c.json": "1"}, {"c.json": value})).decision, decision)

    def test_a_failed_check_stays_failed(self):
        result = self.compare({"c.json": "1"}, {"c.json": "2"}, code="def broken(:\n")
        self.assertEqual((result.status, result.exit_code), ("failed", 2))


class LimitTests(FilesCase):
    def test_a_file_over_the_size_limit(self):
        large = b"a" * (ScanLimits().max_file_bytes + 1)
        # Another size is a difference, and nothing has to be read for it.
        with patch("devresolve.other_files.safe_read", side_effect=AssertionError("The file was read.")):
            self.expect(self.compare({"d.csv": large}, {"d.csv": large + b"a"}), 3, ("d.csv", "changed"))
            result = self.compare({"d.csv": large}, {"d.csv": large[:-1] + b"b"})
        self.expect(result, 3, ("d.csv", "not_compared"))
        self.assertEqual((result.coverage.other_files_changed, result.coverage.other_files_not_compared), (0, 1))
        self.assertIn("larger than the size limit", result.other_files[0].detail)

    def test_the_limit_for_all_files_together(self):
        files = {f"{name}.bin": name * 40 for name in "abc"}
        limits = ScanLimits(max_total_bytes=100)
        self.expect(self.compare(files, files, limits), 3, ("c.bin", "not_compared"))

    def test_the_file_limit_is_the_same_for_both_copies(self):
        """An added file must not move the limit in one copy only and make other files look removed."""
        files = {f"f{number}.json": "1" for number in range(6)}
        result = self.compare(files, {"a.json": "1"} | files, ScanLimits(max_files=4))
        self.expect(result, 3, ("a.json", "added"), ("f4.json", "not_compared"), ("f5.json", "not_compared"))

    def test_many_files(self):
        old, new = ({f"f{number:03}.json": value for number in range(520)} for value in ("1", "2"))
        result = self.compare(old, new)
        self.assertEqual(result.exit_code, 3)
        counted = result.coverage.other_files_changed + result.coverage.other_files_not_compared
        self.assertEqual((counted, result.coverage.other_files_changed), (520, 500))
        self.assertEqual(len(result.other_files), ScanLimits().max_diagnostics + 1)
        self.assertEqual(self.named(result)[-1], (".", "not_listed"))
        for text in self.reports(result).values():
            self.assertIn("420 more files", text)

    def test_the_scan_of_the_code_keeps_its_limits(self):
        files = {f"f{number}.json": "1" * 90 for number in range(5)}
        result = self.compare(files, files, ScanLimits(max_files=1, max_total_bytes=100))
        self.assertEqual(([pair.status for pair in result.pairs], result.status, result.unread),
                         (["preserved"], "complete", ()))

    def test_a_folder_that_was_not_listed_has_no_added_or_removed_files(self):
        deep = {"a/b/c/d.json": "1"}
        result = self.compare(deep, {}, ScanLimits(max_depth=2))
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(self.named(result), [])  # the scan of the code lists that folder already
        self.assertEqual([item.item.path for item in result.unread], ["a/b/c"])
        files = {f"{name}/{number}.json": "1" for name in "xy" for number in range(4)}
        result = self.compare(files, {"y/0.json": "1"}, ScanLimits(max_entries=8))
        self.assertNotIn("added", [change for _, change in self.named(result)])
        self.assertNotIn(("y/1.json", "removed"), self.named(result))
        self.assertNotEqual(result.exit_code, 0)

    def test_an_unreadable_file(self):
        from devresolve import other_files
        real = other_files.safe_read

        def refuse(path, *rest):
            if path.name == "c.json":
                raise PermissionError(FIRST)
            return real(path, *rest)
        with patch.object(other_files, "safe_read", refuse):
            result = self.compare({"c.json": "1", "d.json": "1"}, {"c.json": "2", "d.json": "2"})
        self.expect(result, 3, ("d.json", "changed"), ("c.json", "not_compared"))
        self.reports(result)


class LinkTests(FilesCase):
    def linked(self, make):
        """A link in each copy, in a visible folder and in a hidden one. The target differs between the copies."""
        old, new = self.folders({"c.json": "1", ".hidden/a.json": "1"}, {"c.json": "1", ".hidden/a.json": "1"})
        for folder, value in ((old, FIRST), (new, SECOND)):
            target = self.root / "outside" / folder.name
            target.mkdir(parents=True)
            (target / "d.json").write_text(value)
            make(folder / "link", target)
            make(folder / ".hidden" / "link", target)
        result = self.run_pair(old, new)
        self.assertEqual(([pair.status for pair in result.pairs], result.exit_code), (["preserved"], 3))
        # The scan of the code lists the first link and the hidden folder.
        self.assertEqual({item.item.path for item in result.unread}, {"link", ".hidden"})
        self.assertEqual(self.named(result), [(".hidden/link", "not_compared")])
        self.assertIn("Links are not followed", result.other_files[0].detail)
        self.assertNotIn("d.json", "".join(self.reports(result).values()))

    @unittest.skipUnless(os.name == "nt", "Windows junction test")
    def test_a_junction_is_not_followed(self):
        self.linked(self.junction)

    def symlink(self, link: Path, target: Path):
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError:
            self.skipTest("Symlink creation unavailable on this host")

    def test_a_symbolic_link_to_a_folder_is_not_followed(self):
        self.linked(self.symlink)

    def test_a_file_that_became_a_symbolic_link(self):
        old, new = self.folders({"c.json": "1"}, {})
        target = self.root / "outside.json"
        target.write_text(SECOND)
        self.symlink(new / "c.json", target)
        result = self.run_pair(old, new)
        self.expect(result, 3)  # not removed: the link is listed by the scan of the code
        self.assertEqual([(item.side, item.item.path) for item in result.unread], [("after", "c.json")])
        self.reports(result)


class OutputTests(FilesCase):
    def test_no_content_and_no_local_path(self):
        names = (".env", ".env.local", "prod.env", "c.json", "requirements.txt")
        old = {name: f"KEY={FIRST}\n" for name in names} | {"gone.ini": FIRST}
        new = {name: f"KEY={SECOND}\n" for name in names} | {"made.cfg": SECOND}
        reports = self.reports(self.compare(old, new))
        for text in reports.values():
            for name in (*names, "gone.ini", "made.cfg"):
                self.assertIn(name, text)
            self.assertIn("effect is not judged", text)
        self.assertIn("Other files that differ or were not compared: 7", reports["text"])
        self.assertIn("## Other files that differ or were not compared: 7", reports["markdown"])

    def test_sarif_shows_notifications_and_no_results(self):
        result = self.compare({"a b.json": "1", "gone.ini": "1"}, {"a b.json": "2", "made.cfg": "1"})
        run, = json.loads(PAIR_FORMATS["sarif"](result))["runs"]
        self.assertEqual((run["results"], run["invocations"][0]["exitCode"]), ([], 3))
        described = [item["id"] for item in run["tool"]["driver"]["notifications"]]
        shown = [(described[item["descriptor"]["index"]], item["descriptor"]["id"], item["level"],
                  item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"])
                 for item in run["invocations"][0]["toolExecutionNotifications"]]
        self.assertEqual(shown, [(name, name, "warning", uri) for name, uri in (
            ("file_changed", "a%20b.json"), ("file_removed", "gone.ini"), ("file_added", "made.cfg"))])

    def test_strange_names(self):
        self.assertEqual(self.named(self.compare({}, {"B.json": "1", "a.json": "1", "[x](y).json": "1"})),
                         [("[x](y).json", "added"), ("a.json", "added"), ("B.json", "added")])
        key = "ghp_" + "a1" * 10
        result = self.compare({f"{key}.json": "1", f"{'n' * 150}.json": "1"}, {})
        self.assertEqual([change for _, change in self.named(result)], ["removed", "removed"])
        for text in self.reports(result).values():
            self.assertNotIn(key, text)
        self.assertNotIn("[x](y)", PAIR_FORMATS["markdown"](self.compare({}, {"[x](y).json": "1"})))

    @unittest.skipIf(os.name == "nt", "Windows has no such names")
    def test_control_characters_in_a_name(self):
        for text in self.reports(self.compare({}, {"a\n::error::b.json": "1", "\x1b[31m.json": "1"})).values():
            self.assertNotIn("::error::", text)
            self.assertNotIn("\x1b", text)

    def test_two_single_files_have_no_other_files(self):
        old, new = self.folders({"c.json": "1"}, {"c.json": "2"})
        self.expect(self.run_pair(old / "model.py", new / "model.py"), 0)

    def test_the_check_of_one_project_does_not_look_at_them(self):
        old, new = self.folders({}, {"c.json": "1", ".env": "2"})
        (new / "model.py").write_bytes(OLD.encode())
        with patch("devresolve.other_files.compare_others", side_effect=AssertionError):
            first, second = (check_path(folder, self.catalog, "1.3.2", "1.8.0") for folder in (old, new))
        self.assertEqual(first, second)

    def test_an_older_saved_result_is_still_read(self):
        data = self.compare({}, {}).model_dump(mode="json")
        del data["other_files"]
        for name in [name for name in data["coverage"] if name.startswith("other_files")]:
            del data["coverage"][name]
        self.assertEqual(PairResult.model_validate_json(json.dumps(data)).exit_code, 0)

    def test_a_count_without_its_files_is_refused(self):
        data = self.compare({}, {"c.json": "1"}).model_dump(mode="json")
        with self.assertRaises(ValueError):
            PairResult.model_validate_json(json.dumps({**data, "other_files": []}))


if __name__ == "__main__":
    unittest.main()
