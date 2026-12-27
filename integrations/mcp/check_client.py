"""Ask the server with the official MCP client, which also checks each answer against the output schema.

Run it in an environment with requirements-check.txt. The server runs in the environment of the product:

  python integrations/mcp/check_client.py PYTHON_OF_THE_PRODUCT [--write]

--write replaces client-check.json, the record of the last run. It names no path, user or computer.
"""

import argparse
import asyncio
from datetime import date
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2] / "src"
SERVER = Path(__file__).resolve().with_name("server.py")
RECORD = SERVER.with_name("client-check.json")
# Two ways to connect with the handshake or the newest revision, chosen by the client, and one fixed revision.
MODES = ("legacy", "auto", "2026-07-28")
VERSIONS = {"prior": "1.3.2", "target": "1.8.0"}
KMEANS = "from sklearn.cluster import KMeans\nmodel = KMeans(n_clusters=15{})\n"
OLD, STATED, OPEN = (KMEANS.format(text) for text in ("", ", n_init=10", ", n_init=runs"))
# Name, arguments and expected answer: the exit code of the report, or "refused" for a tool error.
CASES = (
    ("the edit states the old default", {"before": OLD, "after": STATED, **VERSIONS}, 0),
    ("the call is not edited", {"before": OLD, "after": OLD, **VERSIONS}, 1),
    ("the new value is not visible", {"before": OLD, "after": OPEN, **VERSIONS}, 3),
    ("another target version", {"before": OLD, "after": STATED, **VERSIONS, "target": "1.7.0"}, "refused"),
)


def server_digest() -> str:
    """The hash of the server's text, so that a record of an earlier server is noticed. Line ends do not count."""
    # The record was made when the package had its first name and its first place.
    text = SERVER.read_text(encoding="utf-8").replace("from devresolve.", "from backend" ".local.")
    return hashlib.sha256(text.replace('parents[2] / "src"', "parents[2]").encode("utf-8")).hexdigest()


async def ask(python: str, mode: str) -> dict:
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    async with Client(StdioServerParameters(command=python, args=[str(SERVER)]), mode=mode) as client:
        tools = [tool.name for tool in (await client.list_tools()).tools]
        cases = []
        for name, arguments, expected in CASES:
            answer = await client.call_tool("check_migration", arguments)
            actual = "refused" if answer.is_error else answer.structured_content["exit_code"]
            cases.append({"case": name, "expected": expected, "actual": actual})
        return {"mode": mode, "protocol": client.protocol_version, "tools": tools, "cases": cases}


async def check(python: str) -> dict:
    shown = subprocess.run([python, "-I", "-c", "import platform; print(platform.python_version())"],
                           capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    return {
        "date": date.today().isoformat(),
        "system": platform.system(),
        "client": {"package": "mcp", "version": version("mcp"), "python": platform.python_version()},
        "server": {"sha256": server_digest(), "python": shown},
        "sessions": [await ask(python, mode) for mode in MODES],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the MCP server with the official client.")
    parser.add_argument("python", help="the Python of the product, which runs the server")
    parser.add_argument("--write", action="store_true", help=f"replace {RECORD.name}")
    options = parser.parse_args()
    # Windows does not start a relative path with forward slashes. A link of an environment is not followed.
    record = asyncio.run(check(str(Path(options.python).absolute())))
    wrong = 0
    for session in record["sessions"]:
        print(f"{session['mode']}: protocol {session['protocol']}, tools {', '.join(session['tools'])}")
        for case in session["cases"]:
            wrong += case["actual"] != case["expected"]
            print(f"  {case['case']}: expected {case['expected']}, got {case['actual']}")
    if options.write:
        # A failed run is recorded too, and then the test of the record fails.
        sys.path.insert(0, str(ROOT))
        from devresolve.catalog.files import replace_file
        replace_file(RECORD, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
        print(f"Wrote {RECORD.name}")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
