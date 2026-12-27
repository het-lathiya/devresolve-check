"""A tracked file is replaced in one step, so a check that runs at the same time can read it."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from devresolve.catalog import __main__ as command
from devresolve.catalog import files
from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import SOURCE, CatalogError, load_run, read_json
from devresolve.verifier.runner import save


class Watch:
    """Read a file again and again while something else writes it, and keep every incomplete reading."""

    def __init__(self, path: Path):
        self.path, self.stop, self.bad, self.good = path, Event(), [], 0
        self.thread = Thread(target=self.read)

    def read(self):
        while not self.stop.is_set():
            try:
                read_json(self.path)
                self.good += 1
            except ValueError as error:
                self.bad.append(str(error))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


class ReplaceFileTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_reader_never_sees_a_part_of_the_file(self):
        path = self.folder / "changes.json"
        content = json.dumps([{"number": number} for number in range(40_000)]).encode("ascii")
        path.write_bytes(content)
        with Watch(path) as watch:
            for _ in range(40):
                replace_file(path, content)
        self.assertGreater(watch.good, 0)
        self.assertEqual(watch.bad, [])

    def test_failed_write_keeps_the_old_file_and_leaves_no_other(self):
        path = self.folder / "changes.json"
        path.write_bytes(b"old")
        with patch.object(files.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            replace_file(path, b"new")
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual([item.name for item in self.folder.iterdir()], ["changes.json"])

    def test_refused_rename_is_repeated_and_then_reported(self):
        path = self.folder / "changes.json"
        with patch.object(files, "PAUSE_SECONDS", 0), patch.object(files.os, "replace", side_effect=PermissionError) as move:
            with self.assertRaises(PermissionError):
                replace_file(path, b"new")
        self.assertEqual(move.call_count, files.ATTEMPTS)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_reader_waits_for_a_replacement_but_not_for_ever(self):
        """Windows refuses a file for some milliseconds while it is being replaced."""
        path = self.folder / "changes.json"
        path.write_bytes(b"[1]")
        real, refusals = Path.read_bytes, [PermissionError(), PermissionError()]

        def refused_twice(this):
            if refusals:
                raise refusals.pop()
            return real(this)

        with patch.object(Path, "read_bytes", refused_twice):
            self.assertEqual(read_json(path), [1])
        self.assertEqual(refusals, [])
        with patch.object(files, "PAUSE_SECONDS", 0), \
                patch.object(Path, "read_bytes", side_effect=PermissionError) as read, self.assertRaises(CatalogError):
            read_json(path)
        self.assertEqual(read.call_count, files.READ_ATTEMPTS)

    def test_every_writer_of_catalog_data_replaces_the_file(self):
        """The catalog and the run files can be read while they are written."""
        run = min((SOURCE / "runs").glob("*.json"))
        shutil.copy(SOURCE / "changes.json", self.folder)
        shutil.copy(SOURCE / "candidates.json", self.folder)
        shutil.copytree(SOURCE / "runs", self.folder / "runs")
        with patch.object(command, "SOURCE", self.folder), redirect_stdout(io.StringIO()), \
                patch.object(Path, "write_bytes", side_effect=AssertionError("written in place")):
            self.assertEqual(command.main(["build"]), 0)
            save(load_run(SOURCE / "runs", run.stem), self.folder / "runs")
        for name in ("changes.json", f"runs/{run.name}"):
            self.assertEqual(read_json(self.folder / name), read_json(SOURCE / name))


if __name__ == "__main__":
    unittest.main()
