"""The public code study: draw, fetch, counts and what may be published. Authored projects only, without a network."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from devresolve.catalog.loader import SOURCE, load_catalog, read_json
from devresolve.catalog.schema import digest
from evals.prevalence import counts, fetch, sample, scan, versions
from evals.prevalence.sample import StudyError

RULES = sample.rules()
CATALOG = load_catalog()
SILENT = counts.silent_entries(CATALOG)
WORDS = Path(__file__).resolve().parents[1] / "frontend" / "src" / "site" / "words.ts"
KMEANS = "kmeans-n-init-init-default"
CODE = "from sklearn.cluster import KMeans\nKMeans(n_clusters=3)\n"


def candidate(number: int, **change) -> dict:
    return {"id": number, "topics": ["sklearn"], "language": "Python", "fork": False, "archived": False,
            "private": False, "stargazers_count": 5, "size": 10, "pushed_at": "2025-01-01T00:00:00Z",
            "license": {"spdx_id": "MIT"}, **change}


def found(entry_id: str, path: str = "a.py", line: int = 1) -> dict:
    """A finding as the check writes it, for a change of the real list."""
    entry = next(entry for entry in CATALOG.entries if entry.id == entry_id).model_dump(mode="json")
    return {**{name: entry[name] for name in ("family", "symbol", "parameter", "kind", "verdict", "old_behaviour",
                                              "new_behaviour", "action", "evidence", "run_ids")},
            "id": digest([entry_id, path, line])[:24], "entry_id": entry_id, "path": path, "cell": None, "line": line,
            "column": 1, "condition": "stated", "condition_met": True,
            "basis": "verified" if entry["status"] == "verified" else "documented_only"}


def undecided(entry_id: str) -> dict:
    return {"path": "a.py", "cell": None, "line": 9, "column": 1, "reason": "dynamic_value", "symbol": None,
            "detail": "The value is not known.", "entry_ids": [entry_id]}


def record(number: int, findings=(), items=(), state="read", reason=None, **change) -> dict:
    result = {"result_version": 1, "status": "partial" if items else "complete", "prior": "1.3.2", "target": "1.8.0",
              "catalog_digest": CATALOG.digest, "findings": list(findings), "not_analysed": list(items),
              "coverage": dict.fromkeys(("files_inspected", "files_skipped", "notebooks_inspected", "cells_inspected",
                                         "calls_checked", "calls_without_known_change", "calls_outside_catalog"), 1)}
    read = {"result": result, "imports_scikit_learn": True, "version": "says_nothing"} if state == "read" else {}
    return {"number": number, "id": number, "state": state, "reason": reason, "left_out": {}, **read, **change}


def git(source: Path, *arguments: str, given: bytes = b"") -> str:
    return subprocess.run(
        ["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "core.autocrlf=false", *arguments], input=given, check=True, capture_output=True,
    ).stdout.decode().strip()


def authored(source: Path, files: dict[str, str]) -> None:
    """A new project with staged files, from which one commit can be fetched."""
    source.mkdir()
    git(source, "init", "--quiet")
    git(source, "config", "uploadpack.allowFilter", "true")
    git(source, "config", "uploadpack.allowAnySHA1InWant", "true")
    for name, text in files.items():
        (source / name).write_text(text, encoding="utf-8", newline="\n")
    git(source, "add", ".")


class SampleTests(unittest.TestCase):
    def test_the_draw_depends_only_on_the_list_and_the_seed(self):
        items = [{"id": number} for number in range(1000)]
        first = sample.draw(items, 7, 200)
        self.assertEqual(first, sample.draw(items[::-1], 7, 200))
        self.assertNotEqual(first, sample.draw(items, 8, 200))
        self.assertEqual(len({item["id"] for item in first}), 200)

    def test_an_answer_of_the_search_is_checked_against_every_rule(self):
        rule = RULES["selection"]
        self.assertIsNone(sample.refusal(candidate(1), rule))
        for change in ({"fork": True}, {"archived": True}, {"stargazers_count": 4}, {"license": None}, {"topics": []},
                       {"license": {"spdx_id": "NOASSERTION"}}, {"size": 204801}, {"language": "Jupyter Notebook"},
                       {"pushed_at": "2024-12-25T23:59:59Z"}, {"private": True}):
            self.assertIsNotNone(sample.refusal(candidate(1, **change), rule), change)

    def test_a_changed_list_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            drawn, summary = Path(folder) / "drawn.json", Path(folder) / "sample.json"
            sample.save(drawn, [{"id": 1}])
            sample.save(summary, {"drawn_hash": digest([{"id": 1}]), "selection_hash": digest(RULES["selection"])})
            with patch.object(sample, "DRAWN", drawn), patch.object(sample, "SAMPLE", summary):
                self.assertEqual(sample.load_drawn(), [{"id": 1}])
                sample.save(drawn, [{"id": 2}])
                with self.assertRaises(StudyError):
                    sample.load_drawn()


class FetchTests(unittest.TestCase):
    def test_git_fetches_one_commit_without_hooks_logins_or_submodules(self):
        home = Path("home")
        command = " ".join(fetch.fetch_command(home, home / "store", "a" * 40, 5242880))
        for part in ("--depth=1", "--no-tags", "--no-recurse-submodules", "--filter=blob:limit=5242880", "a" * 40,
                     f"core.hooksPath={home / 'hooks'}", "credential.helper= ", "core.symlinks=false",
                     "submodule.recurse=false"):
            self.assertIn(part, command)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "planted", "GIT_DIR": "planted", "GH_TOKEN": "planted"}):
            settings = fetch.settings(home)
        self.assertNotIn("planted", settings.values())
        self.assertEqual([settings[name] for name in ("GIT_CONFIG_NOSYSTEM", "GIT_TERMINAL_PROMPT", "GIT_NO_LAZY_FETCH",
                                                      "GIT_LFS_SKIP_SMUDGE", "GIT_ALLOW_PROTOCOL")],
                         ["1", "0", "1", "1", "https"])

    def test_an_authored_project_is_fetched_checked_and_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            # json.py would stop the check if Python ever imported from the project.
            authored(source, {"train.py": CODE, "json.py": "raise SystemExit(5)\n", "big.py": "#" * 3000 + "\n",
                              "requirements.txt": "scikit-learn==1.2.2\n", "picture.svg": "<svg/>",
                              ".gitattributes": "*.py filter=planted\n"})
            link = git(source, "hash-object", "-w", "--stdin", given=b"../outside.py")
            git(source, "update-index", "--add", "--cacheinfo", f"120000,{link},link.py")
            git(source, "commit", "--quiet", "-m", "authored")
            commit = git(source, "rev-parse", "HEAD")
            seen = []

            def fetcher(address, wanted, home, **limits):
                project, left = fetch.fetch(address, wanted, home, **{**limits, "largest": 2000})
                seen.append((home, sorted(path.name for path in project.iterdir())))
                return project, left

            item = {"number": 1, "id": 1, "commit": commit, "clone_url": source.as_uri()}
            with patch.object(fetch, "PROTOCOLS", "file"), patch.object(scan, "SOURCES", Path(folder) / "sources"):
                done = scan.examine(item, RULES, fetcher)
                gone = scan.examine({**item, "commit": "b" * 40}, RULES, fetcher)
                kept = (Path(folder) / "sources" / "001.txt").read_text(encoding="utf-8")
        home, names = seen[0]
        self.assertFalse(home.exists())
        self.assertEqual(names, ["json.py", "requirements.txt", "train.py"])
        self.assertEqual(done["left_out"], {"too_large": 1, "no_plain_name": 0, "link": 1})
        self.assertEqual((done["state"], done["version"], done["imports_scikit_learn"]), ("read", "below_1_4", True))
        self.assertEqual([item["entry_id"] for item in done["result"]["findings"]], [KMEANS])
        self.assertEqual((done["chosen_finding"], kept), (0, CODE))
        self.assertEqual((gone["state"], gone["reason"]), ("not_fetched", "fetch_refused"))

    def test_a_file_that_was_left_out_is_never_asked_for_again(self):
        settings, write_out, remotes = fetch.settings, fetch.write_out, []

        def older_git(home):
            """An older Git does not know this setting, so it asks the remote for a missing file."""
            return {name: value for name, value in settings(home).items() if name != "GIT_NO_LAZY_FETCH"}

        def observed(home, store, commit, target):
            remotes.append(git(store, "config", "--local", "--name-only", "--list"))
            return write_out(home, store, commit, target)

        with tempfile.TemporaryDirectory() as folder, fetch.workplace() as home:
            source = Path(folder) / "source"
            authored(source, {"train.py": CODE, "big.py": "#" * 3000 + "\n"})
            git(source, "commit", "--quiet", "-m", "authored")
            with (patch.object(fetch, "PROTOCOLS", "file"), patch.object(fetch, "settings", older_git),
                  patch.object(fetch, "write_out", observed)):
                project, left = fetch.fetch(source.as_uri(), git(source, "rev-parse", "HEAD"), home,
                                            largest=2000, seconds=60, attempts=1)
            names = [path.name for path in project.iterdir()]
        self.assertEqual((names, left["too_large"]), (["train.py"], 1))
        self.assertEqual(len(remotes), 1)
        self.assertNotIn("remote.", remotes[0])

    def test_a_check_that_takes_too_long_is_counted(self):
        with patch.object(scan, "child", side_effect=subprocess.TimeoutExpired("check", 1)):
            answer = scan.check_project(Path("project"), RULES)
        self.assertEqual(answer, {"state": "not_read", "reason": "check_time"})
        totals = counts.count([record(1, state="not_read", reason="check_time")], CATALOG, SILENT, RULES)
        self.assertEqual((totals["projects"]["not_read"], totals["projects"]["reasons"]), (1, {"check_time": 1}))


class CountTests(unittest.TestCase):
    def test_silent_means_what_the_changes_page_means(self):
        if not (WORDS.is_file() and (SOURCE / "public.json").is_file()):
            self.skipTest("The page of the changes is not in this copy.")
        node = shutil.which("node")
        if not node or int(subprocess.run([node, "--version"], capture_output=True, check=True).stdout[1:3]) < 22:
            self.skipTest("Node 22 is needed to ask the code of the page.")
        script = (f"import {{isSilent}} from {json.dumps(WORDS.as_uri())}; import {{readFileSync}} from 'node:fs';"
                  "const {entries} = JSON.parse(readFileSync(process.argv[1], 'utf8'));"
                  "console.log(JSON.stringify(entries.filter(e => isSilent(e, entries)).map(e => e.id)))")
        done = subprocess.run([node, "--no-warnings", "--experimental-strip-types", "--input-type=module", "-e", script,
                               str(SOURCE / "public.json")], capture_output=True, check=True, timeout=60)
        self.assertEqual(set(json.loads(done.stdout)), SILENT)
        self.assertIn(KMEANS, SILENT)

    def test_nobody_is_replaced_and_the_five_counts_stay_apart(self):
        documented = next(entry.id for entry in CATALOG.entries
                          if entry.status == "documented_only" and entry.disposition == "finding")
        loud = next(entry.id for entry in CATALOG.entries if entry.verdict == "breaks")
        records = [
            record(1, [found(KMEANS, "tests/test_a.py", 1), found(KMEANS, "tests/test_a.py", 5)]),
            record(2, [found(loud), found(documented)]), record(3, [found(documented)]),
            # The setting is not visible, so this is no finding of any kind.
            record(4, items=[undecided(KMEANS)]),
            record(5, imports_scikit_learn=False), record(6, state="not_fetched", reason="no_commit"),
            record(7, [found(KMEANS)], version="below_1_4")]
        totals = counts.count(records, CATALOG, SILENT, RULES)
        self.assertEqual({name: (row["projects"], row["calls"], row["calls_in_tests_or_examples"],
                                 row["projects_in_other_code"]) for name, row in totals["shares"].items()},
                         {"any_finding": (4, 5, 2, 3), "condition_met": (3, 4, 2, 2), "silent": (2, 3, 2, 1),
                          "fails": (1, 1, 0, 1), "documentation_only": (2, 2, 0, 2)})
        self.assertEqual((totals["drawn"], totals["shares"]["silent"]["of_drawn"]["of"],
                          totals["shares"]["silent"]["of_scikit_learn"]["of"]), (7, 7, 5))
        self.assertEqual(totals["undecided"], {"projects": 1, "calls": 1, "projects_without_a_finding": 1})
        self.assertEqual(totals["not_analysed"], {"dynamic_value": {"projects": 1, "calls_or_files": 1}})
        self.assertEqual((totals["projects"]["no_scikit_learn"], totals["projects"]["not_fetched"]), (1, 1))
        self.assertEqual((totals["versions"]["below_1_4"], sum(totals["versions"].values())), (1, 5))
        self.assertEqual(totals["top_changes"][0]["id"], KMEANS)
        self.assertEqual(totals["only_documentation"], 1)

    def test_the_interval_is_the_one_of_wilson(self):
        z = RULES["shares"]["z"]
        # 10 of 100: the known 95 % interval is 0.0552 to 0.1744.
        self.assertEqual(counts.wilson(10, 100, z), {"of": 100, "share": 0.1, "low": 0.0552, "high": 0.1744})
        self.assertEqual((counts.wilson(0, 200, z)["low"], counts.wilson(200, 200, z)["high"]), (0.0, 1.0))
        self.assertIsNone(counts.wilson(0, 0, z)["share"])

    def test_tests_and_examples_are_known_by_their_names(self):
        rule = RULES["tests_and_examples"]
        for path in ("tests/a.py", "pkg/Examples/b.ipynb", "test_a.py", "a_test.py", "demo_1.py", "docs/conf.py"):
            self.assertTrue(counts.in_tests_or_examples(path, rule), path)
        for path in ("a.py", "latest/a.py", "contest.py", "pkg/sampler.py", "notebooks/a.ipynb"):
            self.assertFalse(counts.in_tests_or_examples(path, rule), path)

    def test_the_results_refuse_names_and_addresses(self):
        counts.refuse_names({"id": KMEANS, "text": "One change is reported twice."}, ["someone/projectname"])
        for text in ("someone/projectname", "https:example", "a@b", "C:\\work", "See projectname for this.",
                     "found on github"):
            with self.assertRaises(StudyError, msg=text):
                counts.refuse_names({"text": text}, ["someone/projectname"])

    def test_a_reader_judges_every_drawn_finding_once(self):
        numbers = [record(number, chosen_finding=0) for number in range(1, 61)] + [record(61, chosen_finding=None)]
        drawn = counts.draw_findings(numbers, 40, 40)
        self.assertEqual((len(set(drawn)), 61 in drawn, drawn), (40, False, counts.draw_findings(numbers, 40, 40)))
        with tempfile.TemporaryDirectory() as folder:
            reading, verdicts = Path(folder) / "reading.json", Path(folder) / "verdicts.json"
            sample.save(reading, [{"item": 1}, {"item": 2}])
            right = {"item": 1, "verdict": "right", "cause": None, "reason": "As stated."}
            with patch.object(counts, "READING", reading), patch.object(counts, "VERDICTS", verdicts):
                self.assertIsNone(counts.merge_reading(RULES))
                for second in ([], [{**right, "item": 2, "verdict": "wrong"}], [{**right, "item": 2, "reason": " "}]):
                    sample.save(verdicts, [right, *second])
                    with self.assertRaises(StudyError):
                        counts.merge_reading(RULES)
                sample.save(verdicts, [right, {**right, "item": 2, "verdict": "wrong", "cause": "other-object"}])
                self.assertEqual(counts.merge_reading(RULES), {"drawn": 2, "right": 1, "wrong": 1, "unclear": 0,
                                                               "causes": {"other-object": 1}})


class VersionTests(unittest.TestCase):
    def test_the_four_answers(self):
        for said, answer in {
                ("==1.3.2",): "below_1_4", (">=1.0",): "allows_1_4", ("",): "says_nothing", (): "says_nothing",
                (">=1.0,<1.4", "==1.2.2"): "below_1_4", ("=1.2.2=py39_0",): "below_1_4", ("^1.2",): "allows_1_4",
                ("~=1.3.0",): "below_1_4", ("==1.2.2", ">=1.0"): "unclear", ("from somewhere",): "unclear",
                ("<1.4 ; python_version < '3.9'", ""): "below_1_4"}.items():
            self.assertEqual(versions.version_answer(list(said)), answer, said)

    def test_only_statements_about_the_library_count(self):
        self.assertEqual(versions.statements("requirements.txt", "scikit-learn-extra==0.3\n# scikit-learn==1.0\n"), [])
        self.assertEqual(versions.statements("pyproject.toml", '[project]\ndependencies = ["scikit-learn>=1.2"]\n'
                                             '[tool.lint.sklearn]\nversion = "9"\n'), [">=1.2"])
        self.assertEqual(versions.statements("setup.py", 'setup(description="scikit-learn tools", '
                                             'install_requires=["scikit-learn<1.4"])\n'), ["<1.4"])

    def test_an_import_in_a_text_is_no_import(self):
        self.assertTrue(versions.imports_library("import numpy, sklearn.svm\n", False))
        self.assertTrue(versions.imports_library("print 'old'\nfrom sklearn import svm\n", False))
        self.assertFalse(versions.imports_library('"""\nfrom sklearn import svm\n"""\n', False))
        cells = [{"cell_type": kind, "source": ["%matplotlib inline\n", "from sklearn.svm import SVC\n"]}
                 for kind in ("markdown", "code")]
        self.assertFalse(versions.imports_library(json.dumps({"cells": cells[:1]}), True))
        self.assertTrue(versions.imports_library(json.dumps({"cells": cells}), True))


class TrackedFilesTests(unittest.TestCase):
    def test_the_tracked_sample_belongs_to_the_rules_and_holds_no_name(self):
        summary = read_json(sample.SAMPLE)
        self.assertEqual(summary["selection_hash"], digest(RULES["selection"]))
        self.assertEqual((summary["drawn"], summary["seed"]), (RULES["selection"]["drawn"], RULES["selection"]["seed"]))
        counts.refuse_names(summary, [])


if __name__ == "__main__":
    unittest.main()
