"""The MCP server as a real process, with a small client. Hostile snippets are data and must have no effect."""

from datetime import date
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest

from devresolve.repairs import PairResult

SERVER = Path(__file__).resolve().parents[1] / "integrations" / "mcp" / "server.py"
RECORD = SERVER.with_name("client-check.json")
AGAIN = "The record is old. Run integrations/mcp/check_client.py with --write again."
KMEANS = "from sklearn.cluster import KMeans\n"
OLD = KMEANS + "model = KMeans(n_clusters=15)\n"
STATED = KMEANS + "model = KMeans(n_clusters=15, n_init=10)\n"
AUTO = KMEANS + "model = KMeans(n_clusters=15, n_init='auto')\n"
OPEN = KMEANS + "model = KMeans(n_clusters=15, n_init=runs)\n"
SECRET = "sk-planted0secret"
META = "io.modelcontextprotocol/"
MODERN = {META + "protocolVersion": "2026-07-28", META + "clientInfo": {"name": "test", "version": "1"},
          META + "clientCapabilities": {}}


class Client:
    """One server process. Every line that it prints must be one JSON-RPC message."""

    def __init__(self, folder: Path):
        self.process = subprocess.Popen([sys.executable, str(SERVER)], cwd=folder, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.errors: list[bytes] = []
        self.reader = threading.Thread(target=lambda: self.errors.append(self.process.stderr.read()), daemon=True)
        self.reader.start()
        # A server that hangs is ended, so a failure does not block the test run.
        self.guard = threading.Timer(120, self.process.kill)
        self.guard.start()
        self.number = 0

    def write(self, data: bytes) -> None:
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def read(self) -> dict:
        line = self.process.stdout.readline()
        message = json.loads(line)
        assert message["jsonrpc"] == "2.0" and line.endswith(b"\n") and line.isascii()
        assert ("result" in message) != ("error" in message)
        return message

    def raw(self, data: bytes) -> dict:
        self.write(data + b"\n")
        return self.read()

    def ask(self, method: str, params: dict | None = None) -> dict:
        self.number += 1
        answer = self.raw(json.dumps({"jsonrpc": "2.0", "id": self.number, "method": method,
                                      **({"params": params} if params is not None else {})}).encode())
        assert answer["id"] == self.number
        return answer

    def tell(self, method: str) -> None:
        self.write(json.dumps({"jsonrpc": "2.0", "method": method}).encode() + b"\n")

    def initialize(self, version: str = "2025-11-25") -> dict:
        return self.ask("initialize", {"protocolVersion": version, "capabilities": {},
                                       "clientInfo": {"name": "test", "version": "1"}})

    def check(self, before, after, **changes) -> dict:
        arguments = {"before": before, "after": after, "prior": "1.3.2", "target": "1.8.0"} | changes
        return self.ask("tools/call", {"name": "check_migration", "arguments": arguments})

    def close(self) -> tuple[int, bytes, bytes]:
        """The exit code, and what came on both streams after the last answer."""
        self.process.stdin.close()
        rest = self.process.stdout.read()
        code = self.process.wait(30)
        self.guard.cancel()
        self.reader.join(30)
        self.process.stdout.close()
        self.process.stderr.close()
        return code, rest, b"".join(self.errors)


class McpCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.client = Client(self.folder)
        self.addCleanup(self.finish)

    def finish(self):
        """Every test ends with a server that is still well, printed nothing else and left no file."""
        code, rest, errors = self.client.close()
        self.assertEqual((code, rest, errors), (0, b"", b""))
        self.assertEqual(list(self.folder.iterdir()), [])

    def answer(self, message: dict) -> dict:
        result = message["result"]
        self.assertFalse(result["isError"], result)
        report = result["structuredContent"]
        self.assertEqual(json.loads(result["content"][0]["text"]), report)
        PairResult.model_validate_json(json.dumps(report["result"]))
        return report

    def assert_code(self, message: dict, code: int):
        self.assertEqual(message["error"]["code"], code, message)

    def assert_tool_error(self, message: dict, part: str):
        self.assertTrue(message["result"]["isError"], message)
        self.assertNotIn("structuredContent", message["result"])
        self.assertIn(part, message["result"]["content"][0]["text"])


class ProtocolTests(McpCase):
    def test_a_client_with_handshake(self):
        self.assertEqual(self.client.ask("ping")["result"], {})
        self.assert_code(self.client.ask("tools/list"), -32602)
        self.assert_code(self.client.ask("initialize", {"protocolVersion": "2025-11-25"}), -32602)
        result = self.client.initialize()["result"]
        self.assertEqual((result["protocolVersion"], result["capabilities"]), ("2025-11-25", {"tools": {}}))
        self.assertEqual(result["serverInfo"]["name"], "devresolve")
        self.client.tell("notifications/initialized")
        self.assertEqual(self.client.ask("ping")["result"], {})
        listed = self.client.ask("tools/list")["result"]
        self.assertEqual(set(listed), {"tools"})
        tool, = listed["tools"]
        self.assertEqual(tool["name"], "check_migration")
        self.assertEqual(tool["inputSchema"]["required"], ["before", "after", "prior", "target"])
        self.assertEqual(tool["outputSchema"]["type"], "object")
        # A second initialize is refused, and the session goes on.
        self.assert_code(self.client.initialize(), -32600)
        self.assertEqual(self.answer(self.client.check(OLD, STATED))["exit_code"], 0)

    def test_the_version_of_the_handshake(self):
        for asked, given in (("2025-06-18", "2025-06-18"), ("2024-11-05", "2025-11-25"), ("1.0", "2025-11-25")):
            client = Client(self.folder)
            self.assertEqual(client.initialize(asked)["result"]["protocolVersion"], given)
            self.assertEqual(client.close()[0], 0)

    def test_a_client_without_handshake(self):
        found = self.client.ask("server/discover", {"_meta": MODERN})["result"]
        self.assertEqual((found["supportedVersions"], found["capabilities"]), (["2026-07-28"], {"tools": {}}))
        listed = self.client.ask("tools/list", {"_meta": MODERN})["result"]
        called = self.client.ask("tools/call", {"_meta": MODERN, "name": "check_migration", "arguments": {
            "before": OLD, "after": OLD, "prior": "1.3.2", "target": "1.8.0"}})
        self.assertEqual(self.answer(called)["exit_code"], 1)
        for result in (found, listed, called["result"]):
            self.assertEqual(result["resultType"], "complete")
            self.assertEqual(result["_meta"][META + "serverInfo"]["name"], "devresolve")
        for result in (found, listed):
            self.assertEqual((result["cacheScope"], result["ttlMs"] > 0), ("public", True))
        refused = self.client.ask("tools/list", {"_meta": MODERN | {META + "protocolVersion": "1900-01-01"}})
        self.assert_code(refused, -32022)
        self.assertEqual(refused["error"]["data"], {"supported": ["2026-07-28"], "requested": "1900-01-01"})
        self.assert_code(self.client.ask("server/discover"), -32602)
        self.assert_code(self.client.ask("tools/list", {"_meta": {META + "protocolVersion": "2026-07-28"}}), -32602)
        # This revision has no ping and no handshake.
        for method in ("ping", "initialize", "resources/list"):
            self.assert_code(self.client.ask(method, {"_meta": MODERN}), -32601)

    def test_messages_that_are_wrong(self):
        self.client.initialize()
        for data, code in (
                (b"{", -32700), (b"\xff\xfe{}", -32700), (b'{"a": NaN}', -32700), (b"[" * 100_000, -32700),
                (b'{"id": ' + b"9" * 5000 + b"}", -32700), (b"[]", -32600), (b"1", -32600), (b"{}", -32600),
                (b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]', -32600), (b'{"id":7,"method":"ping"}', -32600),
                (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', -32600),
                (b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}', -32600),
                (b'{"jsonrpc":"2.0","id":true,"method":"ping"}', -32600),
                (b'{"jsonrpc":"2.0","id":7,"method":3}', -32600),
                (b'{"jsonrpc":"2.0","id":7,"method":"ping","params":[]}', -32602),
                (b'{"jsonrpc":"2.0","id":7,"method":"ping","params":{"_meta":1}}', -32602),
                (b'{"jsonrpc":"2.0","id":7,"method":"exec"}', -32601)):
            with self.subTest(data=data[:60]):
                answer = self.client.raw(data)
                self.assert_code(answer, code)
                self.assertEqual(answer.get("id"), 7 if b'"id":7' in data else None)
        # Neither a notification, nor an answer, nor an empty line gets an answer. The next request does.
        self.client.write(b'{"jsonrpc":"2.0","method":"nothing"}\n{"jsonrpc":"2.0","id":3,"result":{}}\n\n\r\n'
                          b'{"jsonrpc":"2.0","method":"tools/call","params":7}\n')
        self.client.tell("notifications/cancelled")
        self.assertEqual(self.client.ask("ping")["result"], {})

    def test_a_message_that_is_too_large(self):
        self.client.initialize()
        self.assert_code(self.client.raw(b" " * (3 * 1024 * 1024) + b"{}"), -32600)
        self.assert_code(self.client.raw(b"x" * (1024 * 1024)), -32600)
        self.assert_code(self.client.raw(b"x" * (1024 * 1024 - 1)), -32700)
        self.assertEqual(self.client.ask("ping")["result"], {})


class ToolTests(McpCase):
    def setUp(self):
        super().setUp()
        self.client.initialize()

    def test_answers(self):
        for new, code, status in ((STATED, 0, "preserved"), (OLD, 1, "changed"), (OPEN, 3, "undecided")):
            with self.subTest(status=status):
                report = self.answer(self.client.check(OLD, new))
                self.assertEqual(report["exit_code"], code)
                self.assertEqual([pair["status"] for pair in report["result"]["pairs"]], [status])
        self.assertEqual(self.answer(self.client.check("", ""))["result"]["pairs"], [])

    def test_versions_are_never_guessed(self):
        for change in ({"prior": "1.3.1"}, {"target": "1.8"}, {"target": "1.8.1"}, {"prior": ""},
                       {"prior": "1.8.0", "target": "1.3.2"}, {"target": " 1.8.0"}):
            with self.subTest(change=change):
                self.assert_tool_error(self.client.check(OLD, STATED, **change),
                                       "Only the exact upgrade from 1.3.2 to 1.8.0 is supported.")

    def test_wrong_arguments(self):
        self.assert_code(self.client.ask("tools/call", {"name": "run_code", "arguments": {}}), -32602)
        self.assert_code(self.client.ask("tools/call", {}), -32602)
        self.assert_code(self.client.ask("tools/call", {"name": "check_migration", "arguments": []}), -32602)
        self.assert_code(self.client.ask("tools/list", {"cursor": "next"}), -32602)
        self.assert_tool_error(self.client.ask("tools/call", {"name": "check_migration"}), "Missing argument: before")
        self.assert_tool_error(self.client.check(OLD, None), "must be a string")
        self.assert_tool_error(self.client.check(OLD, OLD, path=SECRET), "Unknown argument")
        self.assert_tool_error(self.client.check("\ud800", OLD), "not valid Unicode")

    def test_sizes(self):
        limit = 64 * 1024
        full = OLD + "#" * (limit - len(OLD))
        self.assertEqual(self.answer(self.client.check(full, full))["exit_code"], 1)
        self.assert_tool_error(self.client.check(full + "#", OLD), "before is larger than 65536 bytes")
        # The limit counts bytes. Two full snippets of the longest escapes still fit in one message.
        self.assert_tool_error(self.client.check(OLD, "é" * (limit // 2 + 1)), "after is larger")
        self.assert_tool_error(self.client.check("\x01" * limit, "\x01" * limit), "could not be compared")

    def test_hostile_snippets(self):
        planted = self.folder / "planted.txt"
        run = f"open({str(planted)!r}, 'w').write('ran')\n"
        for code in (run, f"import os\nos.system('echo ran> {planted.name}')\n", "import sys\nsys.stdout.close()\n",
                     "import os\nos._exit(3)\n", "raise SystemExit(3)\n", "print('{}')\n", "while True: pass\n",
                     f"import pathlib\nclass A(metaclass=pathlib.Path({planted.name!r}).touch()): pass\n"):
            with self.subTest(code=code[:40]):
                report = self.answer(self.client.check(OLD + code, STATED + code))
                self.assertEqual([pair["status"] for pair in report["result"]["pairs"]], ["preserved"])
                self.assertFalse(planted.exists())

    def test_snippets_that_do_not_parse(self):
        for code in ("(", "x = 1\0", "(" * 5000, "x = " + "-" * 60_000 + "1", "x = " + "a." * 30_000 + "a",
                     "x = " + "1 + " * 16_000 + "1", f"'{SECRET}", "# coding: nothing\n", "\x1b[2J"):
            with self.subTest(code=code[:20]):
                answer = self.client.check(OLD, code)
                if not answer["result"]["isError"]:
                    self.assertNotEqual(self.answer(answer)["exit_code"], 0)
                self.assertNotIn(SECRET, json.dumps(answer))
                self.assertNotIn("devresolve-", json.dumps(answer))  # the temporary folder
        self.assertEqual(self.answer(self.client.check(OLD, STATED))["exit_code"], 0)

    def test_a_warning_of_the_parser_is_not_printed(self):
        self.assertEqual(self.answer(self.client.check(OLD + "x = '\\d'\n", STATED + "x = '\\d'\n"))["exit_code"], 0)

    def test_answers_do_not_depend_on_earlier_calls(self):
        first = self.answer(self.client.check(OLD, OLD))
        self.client.check(AUTO, OPEN)
        self.assertEqual(self.answer(self.client.check(OLD, OLD)), first)


class RecordTests(McpCase):
    """The saved run of the official client must belong to the server, the cases and the pinned client of today."""

    def setUp(self):
        super().setUp()
        spec = importlib.util.spec_from_file_location("check_client", SERVER.with_name("check_client.py"))
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.record = json.loads(RECORD.read_text(encoding="utf-8"))

    def test_the_record_belongs_to_this_server_and_client(self):
        self.assertEqual(set(self.record), {"date", "system", "client", "server", "sessions"})
        date.fromisoformat(self.record["date"])
        self.assertEqual(self.record["server"]["sha256"], self.script.server_digest(), AGAIN)
        pinned = re.search(r"^mcp==(\S+)", SERVER.with_name("requirements-check.txt").read_text(encoding="utf-8"), re.M)
        self.assertEqual((self.record["client"]["package"], self.record["client"]["version"]), ("mcp", pinned[1]), AGAIN)

    def test_the_protocols_and_the_tool_are_those_of_the_server(self):
        self.assertEqual([session["mode"] for session in self.record["sessions"]], list(self.script.MODES), AGAIN)
        handshake = self.client.initialize("newest")["result"]["protocolVersion"]
        tools = [tool["name"] for tool in self.client.ask("tools/list")["result"]["tools"]]
        fresh = Client(self.folder)
        newest = fresh.ask("server/discover", {"_meta": MODERN})["result"]["supportedVersions"]
        self.assertEqual(fresh.close()[0], 0)
        self.assertEqual({session["protocol"] for session in self.record["sessions"]}, {handshake, *newest}, AGAIN)
        for session in self.record["sessions"]:
            self.assertEqual(session["tools"], tools, AGAIN)

    def test_every_recorded_answer_is_the_answer_of_today(self):
        self.client.initialize()
        today = []
        for name, arguments, expected in self.script.CASES:
            result = self.client.ask("tools/call", {"name": "check_migration", "arguments": arguments})["result"]
            actual = "refused" if result["isError"] else result["structuredContent"]["exit_code"]
            self.assertEqual(actual, expected, name)
            today.append({"case": name, "expected": expected, "actual": actual})
        for session in self.record["sessions"]:
            with self.subTest(mode=session["mode"]):
                self.assertEqual(session["cases"], today, AGAIN)

    def test_the_page_says_what_the_record_says(self):
        page = " ".join((SERVER.with_name("README.md")).read_text(encoding="utf-8").split())
        day = date.fromisoformat(self.record["date"])
        self.assertIn(f"the Python package `mcp` {self.record['client']['version']}, on {self.record['system']} on "
                      f"{day.day} {day:%B %Y}.", page)
        for case in self.record["sessions"][0]["cases"]:
            wanted = case["expected"] if case["expected"] == "refused" else f"`exit_code` {case['expected']}"
            self.assertIn(f"| {case['case']} | {wanted} | {case['actual']} |", page)

    def test_the_record_names_no_path_and_no_person(self):
        text = RECORD.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"[A-Za-z]:[\\/]|\\\\|/home/|/Users/|@")
        self.assertIn(self.record["system"], ("Windows", "Linux", "Darwin"))


if __name__ == "__main__":
    unittest.main()
