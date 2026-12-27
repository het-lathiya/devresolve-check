"""The Action script on temporary Git repositories. No project code runs, and nothing leaves the computer."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote

from devresolve.other_files import documentation

ROOT = Path(__file__).resolve().parents[1]
ACTION = ROOT / "integrations" / "github-action"
KMEANS = "from sklearn.cluster import KMeans\n"
OLD = KMEANS + "model = KMeans(n_clusters=15)\n"
STATED = KMEANS + "model = KMeans(n_clusters=15, n_init=10)\n"
CHANGED = KMEANS + "model = KMeans(n_clusters=15, n_init='auto')\n"
OPEN = KMEANS + "model = KMeans(n_clusters=15, n_init=runs)\n"
PLAIN = "print('nothing to see')\n"
PACKAGE = documentation.__module__.split(".")[0]
SPEC = importlib.util.spec_from_file_location("devresolve_action_run", ACTION / "run.py")
run_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_script  # a dataclass looks its own module up
SPEC.loader.exec_module(run_script)
WHO = "Test <test@example.invalid> 1700000000 +0000"


class ActionCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.repository = self.folder / "project"
        self.output = self.folder / "report"
        self.git("init", "--quiet", str(self.repository), where=self.folder)

    def git(self, *arguments, data: bytes = b"", where: Path | None = None) -> str:
        environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        environment |= {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
        for role in ("AUTHOR", "COMMITTER"):
            environment |= {f"GIT_{role}_NAME": "Test", f"GIT_{role}_EMAIL": "test@example.invalid"}
        done = subprocess.run(["git", "-C", str(where or self.repository), *arguments], input=data, env=environment,
                              capture_output=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.decode().strip()

    def commit(self, files: dict, parent: str | None = None) -> str:
        """A commit whose files never touch the disk, so any name is possible. A tuple is a mode and its text."""
        lines = [b"commit refs/heads/made", b"committer " + WHO.encode(), b"data 0", b""]
        lines += [b"from " + parent.encode()] if parent else []
        lines += [b"deleteall"]
        for name, value in files.items():
            mode, text = value if isinstance(value, tuple) else ("100644", value)
            data = text if isinstance(text, bytes) else text.encode()
            raw = name if isinstance(name, bytes) else name.encode()
            quoted = raw.replace(b"\\", b"\\\\").replace(b'"', b'\\"').replace(b"\n", b"\\n")
            lines += [b"M " + mode.encode() + b' inline "' + quoted + b'"', b"data " + str(len(data)).encode(), data]
        self.git("-c", "core.protectNTFS=false", "fast-import", "--quiet", "--force",
                 data=b"\n".join(lines) + b"\n")
        return self.git("rev-parse", "refs/heads/made")

    def change(self, old: dict, new: dict) -> tuple[str, str]:
        base = self.commit(old)
        return base, self.commit(new, base)

    def run_action(self, base: str, head: str, expected: int, *, cwd: Path | None = None, **setting) -> str:
        """Check the exit code and return what was printed.

        With a folder the script runs as a process of its own, as in the Action. Without one it runs here, which
        saves its start. The checker is a real process both times.
        """
        for path in (self.folder / "step.md", self.folder / "step.txt"):
            path.unlink(missing_ok=True)
        values = {"REPOSITORY": self.repository, "BASE": base, "HEAD": head, "PRIOR": "1.3.2", "TARGET": "1.8.0",
                  "FAIL_ON": "changed", "OUTPUT": self.output} | setting
        setting = {f"DEVRESOLVE_{name}": str(value) for name, value in values.items()} | {
            "GITHUB_STEP_SUMMARY": str(self.folder / "step.md"), "GITHUB_OUTPUT": str(self.folder / "step.txt")}
        if cwd:
            done = subprocess.run([sys.executable, "-I", str(ACTION / "run.py")], env=os.environ | setting, cwd=cwd,
                                  capture_output=True, encoding="utf-8", timeout=120)
            code, printed = done.returncode, done.stdout + done.stderr
        else:
            stream = io.StringIO()
            with (patch.dict(os.environ, setting), contextlib.redirect_stdout(stream),
                  contextlib.redirect_stderr(stream)):
                code = run_script.main()
            printed = stream.getvalue()
        self.assertEqual(code, expected, printed)
        self.assertNotIn(str(self.folder), printed)
        return printed

    def report(self) -> tuple[dict, str, dict]:
        """The run of the SARIF file, the Markdown summary and the outputs of the step."""
        log = json.loads((self.output / "devresolve.sarif").read_text(encoding="utf-8"))
        text = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertEqual((self.folder / "step.md").read_text(encoding="utf-8"), text)
        lines = (self.folder / "step.txt").read_text(encoding="utf-8").splitlines()
        return log["runs"][0], text, dict(line.split("=", 1) for line in lines)

    def places(self, items: list[dict]) -> list[str]:
        return [unquote(item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]) for item in items]


class AnswerTests(ActionCase):
    def test_a_changed_call(self):
        base, head = self.change({"src/model.py": OLD}, {"src/model.py": CHANGED})
        printed = self.run_action(base, head, 1, cwd=self.folder)
        self.assertIn("1 changed", printed)
        run, text, outputs = self.report()
        self.assertEqual(self.places(run["results"]), ["src/model.py"])
        self.assertIn("**Failed**", text)
        self.assertIn("src/model.py, line 2", text)
        self.assertEqual((outputs["result"], outputs["changed"], outputs["undecided"]), ("1", "1", "0"))
        self.assertEqual(Path(outputs["sarif-file"]), self.output / "devresolve.sarif")

    def test_a_preserved_edit(self):
        base, head = self.change({"model.py": OLD}, {"model.py": STATED})
        self.run_action(base, head, 0, FAIL_ON="unproved")
        run, text, outputs = self.report()
        self.assertEqual((run["results"], outputs["result"], outputs["preserved"]), ([], "0", "1"))
        self.assertIn("1 preserved", text)
        self.assertIn("**Passed**", text)

    def test_an_undecided_edit_passes_only_the_first_policy(self):
        base, head = self.change({"model.py": OLD}, {"model.py": OPEN})
        self.run_action(base, head, 0)
        # Passed would read like an answer about the code.
        self.assertNotIn("Passed", self.report()[1])
        self.assertIn("**Not blocked**", self.report()[1])
        self.run_action(base, head, 1, FAIL_ON="unproved")
        self.assertIn("### Not proved: 1", self.report()[1])
        self.assertEqual(self.report()[2]["result"], "3")

    def test_deleted_and_renamed_files_are_not_silent(self):
        other = {"other.py": PLAIN}
        for new in (other, {"renamed.py": STATED, **other}):
            with self.subTest(files=sorted(new)):
                base, head = self.change({"model.py": OLD, **other}, new)
                self.run_action(base, head, 1, FAIL_ON="unproved")
                run = self.report()[0]
                found = [*run["results"], *run["invocations"][0]["toolExecutionNotifications"]]
                self.assertIn("model.py", self.places(found))

    def test_an_empty_change_still_checks_the_unedited_calls(self):
        same = self.commit({"model.py": OLD})
        self.run_action(same, same, 0, FAIL_ON="never")
        self.assertEqual(self.report()[2]["changed"], "1")
        self.assertIn("**Not blocked**", self.report()[1])
        same = self.commit({"model.py": PLAIN})
        self.run_action(same, same, 0, FAIL_ON="unproved")

    def test_no_python_file_is_not_a_pass(self):
        base, head = self.change({"notes.txt": "one"}, {"notes.txt": "two"})
        self.run_action(base, head, 1, FAIL_ON="unproved")

    def test_a_notebook_and_a_broken_file(self):
        def notebook(source):
            return json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
                {"cell_type": "code", "source": source, "metadata": {}, "outputs": [], "execution_count": None}]})
        base, head = self.change({"a.ipynb": notebook(OLD)}, {"a.ipynb": notebook(CHANGED)})
        self.run_action(base, head, 1)
        self.assertIn("a.ipynb, cell 1", self.report()[1])
        base, head = self.change({"a.py": OLD, "b.py": PLAIN}, {"a.py": STATED, "b.py": "("})
        self.run_action(base, head, 1, FAIL_ON="unproved")

    def test_work_on_the_base_branch_is_not_part_of_the_change(self):
        start, head = self.change({"model.py": OLD, "b.py": PLAIN}, {"model.py": STATED, "b.py": PLAIN})
        later = self.commit({"model.py": OLD, "b.py": CHANGED}, start)
        self.run_action(later, head, 0, FAIL_ON="unproved")


class OtherFileTests(ActionCase):
    """The files beside the code. Only those that differ are written for the checker."""

    def notes(self) -> list[tuple[str, str]]:
        found = self.report()[0]["invocations"][0]["toolExecutionNotifications"]
        return [(item["descriptor"]["id"], place) for item, place in zip(found, self.places(found), strict=True)]

    def test_another_changed_file_is_not_proved(self):
        same = {"same.json": "1", "big.csv": b"1" * (1024 * 1024 + 1), "notes.md": "one"}
        old = {"c.json": "planted-1", ".env": "planted-2", "requirements.txt": "a==1", "gone.ini": "1"}
        new = {"c.json": "planted-3", ".env": "planted-4", "requirements.txt": "a==2", "conf/made.toml": "1"}
        base, head = self.change({"model.py": OLD} | same | old,
                                 {"model.py": STATED} | same | new | {"notes.md": "two"})
        self.assertNotIn("Passed", self.run_action(base, head, 0))
        self.assertEqual(self.notes(), [
            ("file_changed", ".env"), ("file_changed", "c.json"), ("file_added", "conf/made.toml"),
            ("file_removed", "gone.ini"), ("file_changed", "requirements.txt")])
        text = self.report()[1]
        self.assertIn("**Not blocked**", text)
        self.assertIn("### Not proved: 5", text)
        self.assertIn("1 preserved", text)
        self.assertNotIn("planted", text + json.dumps(self.report()[0]))
        self.run_action(base, head, 1, FAIL_ON="unproved")
        self.assertEqual(self.report()[2]["result"], "3")

    def test_equal_files_and_documentation_still_pass(self):
        old = {"model.py": OLD, "c.json": "1", "link.json": ("120000", "c.json"), "notes.md": "one", "LICENSE": "one"}
        base, head = self.change(old, old | {"model.py": STATED, "notes.md": "two", "LICENSE": "two"})
        self.run_action(base, head, 0, FAIL_ON="unproved")
        self.assertIn("**Passed**", self.report()[1])
        self.assertEqual(self.notes(), [])

    def test_a_file_that_cannot_be_given_is_named_once_and_never_called_removed(self):
        large = b"1" * (1024 * 1024 + 1)
        old = {"model.py": OLD, "d.csv": "1", "l.json": "c.json", b"\xff.json": "1"}
        new = {"model.py": STATED, "d.csv": large, "l.json": ("120000", "c.json"), b"\xff.json": "2"}
        base, head = self.change(old, new)
        self.run_action(base, head, 1, FAIL_ON="unproved")
        self.assertEqual({name for name, _ in self.notes()}, {"not_extracted"})
        self.assertEqual(sorted(place for _, place in self.notes()), ["\\xff.json"] * 2 + ["d.csv", "l.json"])

    def test_a_name_of_version_control_is_never_written(self):
        commits = []
        for code, value in ((OLD, "1"), (STATED, "2")):
            model, other = (self.git("hash-object", "-w", "--stdin", data=text.encode()) for text in (code, value))
            inner = self.git("mktree", data=f"100644 blob {other}\tconfig\n".encode())
            root = self.git("mktree", data=f"040000 tree {inner}\t.git\n100644 blob {model}\tmodel.py\n".encode())
            commits.append(self.git("commit-tree", root, *[part for commit in commits for part in ("-p", commit)],
                                    "-m", "made"))
        self.run_action(*commits, 1, FAIL_ON="unproved")
        self.assertEqual(self.notes(), [("not_extracted", ".git/config")] * 2)

    def test_many_changed_files_leave_room_for_the_code(self):
        old, new = ({"model.py": code} | {f"a/{number}.json": value for number in range(6)}
                    for code, value in ((OLD, "1"), (CHANGED, "2")))
        base, head = self.change(old, new)
        with patch.object(run_script, "MAX_ENTRIES", 5):
            self.run_action(base, head, 1)
        # Three files fit beside model.py and the folder.
        self.assertEqual([place for name, place in self.notes()], ["a/0.json", "a/1.json", "a/2.json", "."])
        self.assertIn("3 more files that differ are over the limits", self.report()[1])


class RefusalTests(ActionCase):
    def refused(self, *arguments, **setting) -> str:
        printed = self.run_action(*arguments, 2, **setting)
        self.assertIn("**Not checked.**", (self.folder / "step.md").read_text(encoding="utf-8"))
        self.assertFalse((self.output / "devresolve.sarif").exists())
        return printed

    def test_revisions(self):
        base, head = self.change({"model.py": OLD}, {"model.py": STATED})
        alone = self.commit({"model.py": OLD, "alone.py": PLAIN})
        self.assertIn("fetch-depth: 0", self.refused("0" * 40, head))
        self.assertIn("fetch-depth: 0", self.refused(alone, head))
        self.assertIn("No base revision", self.refused("", head))
        for hostile in ("--output=planted", "-h", "HEAD\nHEAD", "$(touch planted)", "`touch planted`; touch planted"):
            with self.subTest(revision=hostile):
                self.assertNotIn("planted", self.refused(hostile, head))
        self.assertFalse([path for path in self.folder.rglob("*planted*")])

    def test_settings(self):
        base, head = self.change({"model.py": OLD}, {"model.py": CHANGED})
        self.assertIn("Only the exact upgrade", self.refused(base, head, TARGET="1.7.0"))
        self.assertIn("Only the exact upgrade", self.refused(base, head, PRIOR="--help"))
        self.assertIn("fail-on", self.refused(base, head, FAIL_ON="nothing"))
        self.assertIn("outside the checkout", self.refused(base, head, OUTPUT=self.repository / "report"))

    def test_a_file_that_is_missing_in_the_checkout(self):
        base, head = self.change({"model.py": OLD}, {"model.py": STATED})
        blob = self.git("rev-parse", f"{base}:model.py")
        loose = self.repository / ".git" / "objects" / blob[:2] / blob[2:]
        self.assertTrue(loose.is_file())
        loose.chmod(0o600)
        loose.unlink()
        self.refused(base, head)


class HostileTests(ActionCase):
    def test_file_names(self):
        names = ["with space.py", "it's.py", "-rf.py", "--help.py", "$(touch planted).py", "a&b;c.py", "naïve.py",
                 "[x](y).py", 'quote".py', "line\n::error::planted.py", "back\\slash.py", "<b>.py", "aux.py"]
        base, head = self.change(dict.fromkeys(names, OLD), dict.fromkeys(names, CHANGED))
        printed = self.run_action(base, head, 1)
        self.assertNotIn("planted", printed)
        run, text, outputs = self.report()
        # A name that this system cannot hold is reported. No file is left out silently.
        notes = run["invocations"][0]["toolExecutionNotifications"]
        left_out = set(self.places([item for item in notes if item["descriptor"]["id"] == "not_extracted"]))
        self.assertEqual(int(outputs["changed"]) + len(left_out), len(names))
        self.assertGreaterEqual(int(outputs["changed"]), 8)
        self.assertLessEqual(left_out, set(names))
        self.assertNotIn("<b>", text)
        self.assertNotIn("\n::error::", text)
        self.assertNotIn("[x](y)", text)
        self.assertFalse((self.repository / "planted").exists() or (self.folder / "planted").exists())

    def test_a_tree_made_by_hand_cannot_leave_the_folder(self):
        blob = self.git("hash-object", "-w", "--stdin", data=OLD.encode())
        inner = self.git("mktree", "-z", data=f"100644 blob {blob}\tplanted.py\0".encode())
        root = self.git("mktree", "-z", data=f"040000 tree {inner}\t..\x00100644 blob {blob}\tmodel.py\0".encode())
        head = self.git("commit-tree", root, "-m", "made")
        self.run_action(head, head, 1)
        self.assertEqual(list(self.folder.rglob("planted.py")), [])
        self.assertIn("../planted.py", self.places(
            self.report()[0]["invocations"][0]["toolExecutionNotifications"]))

    def test_links_modules_and_large_files_are_named(self):
        old = {"model.py": OLD, "link.py": ("120000", "/etc/passwd"), "large.py": b"#" * (1024 * 1024 + 1)}
        base, head = self.change(old, old | {"model.py": STATED})
        self.run_action(base, head, 1, FAIL_ON="unproved")
        run, text, outputs = self.report()
        self.assertEqual((outputs["result"], run["properties"]["status"]), ("3", "partial"))
        self.assertEqual(self.places(run["invocations"][0]["toolExecutionNotifications"]),
                         ["large.py", "link.py"] * 2)
        self.assertIn("link.py", text)

    def test_a_linked_package_and_a_submodule_are_named(self):
        """Both can hold Python code, so leaving them out in silence would look like a full check."""
        old = {"model.py": OLD, "src/shared": ("120000", "../../shared"), "notes.md": ("120000", "other.md")}
        base = self.commit(old)
        tree = self.git("ls-tree", base) + f"\n160000 commit {base}\tvendored"
        base = self.git("commit-tree", self.git("mktree", data=tree.encode() + b"\n"), "-m", "made")
        self.run_action(base, base, 1, FAIL_ON="unproved")
        run, text, outputs = self.report()
        self.assertEqual(self.places(run["invocations"][0]["toolExecutionNotifications"]),
                         ["src/shared", "vendored"] * 2)
        self.assertIn("it is a submodule", text)

    def test_attributes_and_modules_of_the_project_have_no_effect(self):
        planted = "import pathlib\npathlib.Path(__file__).with_name('planted.txt').write_text('ran')\n"
        shadow = {f"{name}.py": planted for name in ("json", "tempfile", "pydantic", PACKAGE, "sitecustomize")}
        attributes = {".gitattributes": "*.py export-ignore filter=planted diff=planted\nmodel.py export-subst\n"}
        base, head = self.change({"model.py": OLD, **shadow, **attributes},
                                 {"model.py": CHANGED, **shadow, **attributes})
        # The checkout is on disk here, and the script even starts inside it.
        self.git("config", "core.autocrlf", "false")
        self.git("config", "filter.planted.smudge", "touch planted.txt")
        self.git("config", "diff.planted.textconv", "touch planted.txt")
        self.git("read-tree", head)
        for name in shadow:
            (self.repository / name).write_text(planted, encoding="utf-8")
        self.run_action(base, head, 1, cwd=self.repository)
        self.assertEqual(self.places(self.report()[0]["results"]), ["model.py"])
        self.assertEqual(list(self.folder.rglob("planted.txt")), [])

    def test_names_that_are_refused(self):
        safe_parts = run_script.safe_parts
        for raw in (b"../a.py", b"/a.py", b"a//b.py", b"./a.py", b".GIT/a.py", b"\xff.py"):
            self.assertIsNone(safe_parts(raw), raw)
        for raw in (b"C:a.py", b"a\\..\\b.py", b"nul.py", b"dir./a.py", b"a\n.py", b'a".py'):
            self.assertIsNone(safe_parts(raw, windows=True), raw)
        self.assertEqual(safe_parts(b"a\n.py", windows=False), ("a\n.py",))
        self.assertEqual(safe_parts(b"src/-a b.py"), ("src", "-a b.py"))


class DefinitionTests(unittest.TestCase):
    def setUp(self):
        self.text = (ACTION / "action.yml").read_text(encoding="utf-8")

    def test_every_action_is_pinned_to_a_revision_that_the_project_already_uses(self):
        known = set(re.findall(r"uses: (\S+@[0-9a-f]{40})\b",
                               (ROOT / ".github" / "workflows" / "verify.yml").read_text(encoding="utf-8")))
        for path in (ACTION / "action.yml", ACTION / "README.md"):
            for used in re.findall(r"uses: (\S+)", path.read_text(encoding="utf-8")):
                if not used.startswith(("OWNER/", "het-lathiya/devresolve-check/", "github/codeql-action")):
                    self.assertIn(used, known)

    def test_no_expression_reaches_a_shell(self):
        steps = re.findall(r"^      run: \|\n((?:        .*\n|\n)+)", self.text, re.M)
        self.assertEqual(len(steps), self.text.count("run: |"))
        self.assertEqual(len(steps), 2)
        for step in steps:
            self.assertNotIn("${{", step)
        self.assertNotIn("secrets", self.text)
        self.assertEqual(self.text.count("working-directory: ${{ runner.temp }}"), 2)

    def test_the_repository_does_not_run_it(self):
        for path in (ROOT / ".github").rglob("*.yml"):
            self.assertNotIn("integrations/github-action", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
