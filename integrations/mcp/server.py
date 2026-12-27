"""An MCP server over standard input and output with one tool: check_migration.

The tool compares two snippets with the same function as `devresolve check --before --after`. A snippet is
parsed as data. It is never imported or run. The server opens no network connection and no file of the caller.

It answers both kinds of client that the specification describes. A client of 2026-07-28 names its protocol
version in every request. An older client opens with initialize.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(ROOT))

from devresolve.catalog.loader import (  # noqa: E402
    CatalogError, UnsupportedVersion, load_catalog, require_versions)
from devresolve.catalog.schema import PRIOR, TARGET, Catalog  # noqa: E402
from devresolve.evidence import Evidence  # noqa: E402
from devresolve.repair_report import PAIR_FORMATS  # noqa: E402
from devresolve.repairs import PairResult, compare_paths  # noqa: E402
from devresolve.sarif import VERSION  # noqa: E402

STATELESS = ("2026-07-28",)
WITH_HANDSHAKE = ("2025-11-25", "2025-06-18")  # newest first. Earlier ones need batches or have no typed result.
MAX_SNIPPET = 64 * 1024
# JSON can write one byte as six characters, so two full snippets still fit.
MAX_MESSAGE = 1024 * 1024
DAY = 24 * 60 * 60 * 1000

PARSE_ERROR, INVALID_REQUEST, UNKNOWN_METHOD, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
UNSUPPORTED_PROTOCOL = -32022
META = "io.modelcontextprotocol/"

SERVER = {"name": "devresolve", "title": "DevResolve", "version": VERSION}
INSTRUCTIONS = (
    f"check_migration compares a Python snippet for scikit-learn {PRIOR} with its edited form for {TARGET}. "
    "Report an undecided or documented call as such, never as preserved. No finding does not mean that code is safe.")
ARGUMENTS = {
    "before": "The Python code in use now, as text.",
    "after": "The Python code after the edit, as text. It may be equal to the first.",
    "prior": f"The scikit-learn version in use now. Only {PRIOR} is supported.",
    "target": f"The scikit-learn version to upgrade to. Only {TARGET} is supported.",
}
TOOL = {
    "name": "check_migration",
    "title": "Check a scikit-learn migration edit",
    "description": (
        f"Says for each scikit-learn call whether the edited code does on {TARGET} what the old code did on {PRIOR}: "
        "preserved, changed, documented or undecided, with the catalog entries and saved runs behind the answer. "
        "The code is read as text and never run. exit_code is 0 when every listed call is preserved, 1 when a call "
        f"changes and 3 when something is not proved. Each snippet may have {MAX_SNIPPET} bytes."),
    "inputSchema": {
        "type": "object",
        "properties": {name: {"type": "string", "description": text} for name, text in ARGUMENTS.items()},
        "required": list(ARGUMENTS),
        "additionalProperties": False,
    },
    # The same report as `devresolve check --format json`.
    "outputSchema": {
        "type": "object",
        "properties": {
            "tool": {"type": "string"},
            "exit_code": {"type": "integer", "enum": [0, 1, 3]},
            "notes": {"type": "array", "items": {"type": "string"}},
            "reasons": {"type": "object", "additionalProperties": {"type": "string"}},
            "result": {"$ref": "#/$defs/PairResult"},
        },
        "required": ["tool", "exit_code", "notes", "reasons", "result"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}
schema = PairResult.model_json_schema(mode="serialization")
TOOL["outputSchema"]["$defs"] = {**schema.pop("$defs"), "PairResult": schema}


class ProtocolError(Exception):
    """A request that is wrong as a message. The text never repeats what the client sent."""

    def __init__(self, code: int, message: str, data: dict | None = None):
        super().__init__(message)
        self.error = {"code": code, "message": message} | ({"data": data} if data else {})


class ToolError(Exception):
    """A call that cannot be answered, with a text that says what to change."""


@cache
def knowledge() -> tuple[Catalog, Evidence]:
    """The packaged catalog, read once. A restart reads it again."""
    catalog = load_catalog()
    return catalog, Evidence.load(catalog)


def migration_report(arguments: dict) -> dict:
    if missing := [name for name in ARGUMENTS if name not in arguments]:
        raise ToolError(f"Missing argument: {', '.join(missing)}.")
    if len(arguments) > len(ARGUMENTS):
        raise ToolError(f"Unknown argument. The tool takes only {', '.join(ARGUMENTS)}.")
    if not all(isinstance(value, str) for value in arguments.values()):
        raise ToolError("Every argument must be a string.")
    require_versions(arguments["prior"], arguments["target"])
    snippets = {}
    for name in ("before", "after"):
        try:
            snippets[name] = arguments[name].encode("utf-8")
        except UnicodeEncodeError:
            raise ToolError(f"The snippet {name} is not valid Unicode text.") from None
        if len(snippets[name]) > MAX_SNIPPET:
            raise ToolError(f"The snippet {name} is larger than {MAX_SNIPPET} bytes.")
    catalog, evidence = knowledge()
    with tempfile.TemporaryDirectory(prefix="devresolve-") as temporary:
        paths = [Path(temporary) / f"{name}.py" for name in snippets]
        for path, data in zip(paths, snippets.values(), strict=True):
            path.write_bytes(data)
        result = compare_paths(*paths, catalog, arguments["prior"], arguments["target"], evidence=evidence)
    if result.status == "failed":
        problems = dict.fromkeys(f"{unread.side}: {unread.item.detail}" for unread in result.unread)
        raise ToolError(" ".join(["The snippets could not be compared.", *problems]))
    return json.loads(PAIR_FORMATS["json"](result))


def call_tool(params: dict) -> dict:
    if params.get("name") != TOOL["name"]:
        raise ProtocolError(INVALID_PARAMS, f"Unknown tool. The only tool is {TOOL['name']}.")
    arguments = params.get("arguments", {})
    if not isinstance(arguments, dict):
        raise ProtocolError(INVALID_PARAMS, "arguments must be an object.")
    try:
        report = migration_report(arguments)
    except (ToolError, UnsupportedVersion, CatalogError) as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    # The specification asks for the same JSON as text, for clients that do not read the typed form.
    return {"content": [{"type": "text", "text": json.dumps(report)}], "structuredContent": report, "isError": False}


def list_tools(params: dict) -> dict:
    if params.get("cursor") is not None:
        raise ProtocolError(INVALID_PARAMS, "There is only one page of tools.")
    return {"tools": [TOOL]}


class Session:
    """The state of one process: only whether an older client has opened it with initialize."""

    def __init__(self):
        self.opened = False

    def initialize(self, params: dict) -> dict:
        wanted = params.get("protocolVersion")
        if not (isinstance(wanted, str) and isinstance(params.get("capabilities"), dict)
                and isinstance(params.get("clientInfo"), dict)):
            raise ProtocolError(INVALID_PARAMS, "initialize needs protocolVersion, capabilities and clientInfo.")
        if self.opened:
            raise ProtocolError(INVALID_REQUEST, "The session is already initialized.")
        self.opened = True
        return {"protocolVersion": wanted if wanted in WITH_HANDSHAKE else WITH_HANDSHAKE[0],
                "capabilities": {"tools": {}}, "serverInfo": SERVER, "instructions": INSTRUCTIONS}

    def with_handshake(self, method: str, params: dict) -> dict:
        if method == "initialize":
            return self.initialize(params)
        if method == "ping":
            return {}
        handler = {"tools/list": list_tools, "tools/call": call_tool}.get(method)
        if handler is None:
            raise ProtocolError(UNKNOWN_METHOD, "Unknown method.")
        if not self.opened:
            raise ProtocolError(INVALID_PARAMS, f"Send initialize first, or name the protocol version {STATELESS[0]} "
                                                "and the client capabilities in _meta.")
        return handler(params)

    def answer(self, method: str, params: dict) -> dict:
        meta = params.get("_meta", {})
        if not isinstance(meta, dict):
            raise ProtocolError(INVALID_PARAMS, "_meta must be an object.")
        if method == "server/discover" or META + "protocolVersion" in meta:
            return stateless(method, params, meta)
        return self.with_handshake(method, params)


def discover(params: dict) -> dict:
    return {"supportedVersions": list(STATELESS), "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS}


def stateless(method: str, params: dict, meta: dict) -> dict:
    """A request of 2026-07-28 and later, which brings its own version and needs nothing from before."""
    version = meta.get(META + "protocolVersion")
    if not isinstance(version, str) or not isinstance(meta.get(META + "clientCapabilities"), dict):
        raise ProtocolError(INVALID_PARAMS, "_meta needs the protocol version and the client capabilities.")
    if version not in STATELESS:
        raise ProtocolError(UNSUPPORTED_PROTOCOL, "Unsupported protocol version",
                            {"supported": list(STATELESS), "requested": version[:100]})
    handlers: dict[str, Callable[[dict], dict]] = {
        "server/discover": discover, "tools/list": list_tools, "tools/call": call_tool}
    if method not in handlers:
        raise ProtocolError(UNKNOWN_METHOD, "Unknown method.")
    result = handlers[method](params)
    if method != "tools/call":
        result |= {"ttlMs": DAY, "cacheScope": "public"}
    return {"resultType": "complete", **result, "_meta": {META + "serverInfo": SERVER}}


def refuse_constant(name: str):
    raise ValueError(name)


def reply(line: bytes, session: Session) -> dict | None:
    """The answer to one line, or None for a message that must not be answered."""
    try:
        # A deeply nested message ends in a RecursionError.
        message = json.loads(line.decode("utf-8"), parse_constant=refuse_constant)
    except (ValueError, RecursionError):
        return problem(PARSE_ERROR, "The message is not valid JSON in UTF-8.")
    if not isinstance(message, dict):
        return problem(INVALID_REQUEST, "Send one JSON-RPC object per line. Batches are not supported.")
    identifier = message.get("id")
    known = isinstance(identifier, str) or type(identifier) is int
    head: dict[str, Any] = {"jsonrpc": "2.0"} | ({"id": identifier} if known else {})
    if "method" not in message and ("result" in message or "error" in message):
        return None  # This server asks nothing, so an answer belongs to nothing.
    method, params = message.get("method"), message.get("params", {})
    if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or ("id" in message and not known):
        return head | problem(INVALID_REQUEST, "The message is not a JSON-RPC 2.0 request.")
    if "id" not in message:
        return None  # A notification. Calls run one after the other, so there is nothing left to cancel.
    try:
        if not isinstance(params, dict):
            raise ProtocolError(INVALID_PARAMS, "params must be an object.")
        return head | {"result": session.answer(method, params)}
    except ProtocolError as error:
        return head | {"error": error.error}
    except Exception as error:
        # The text of an unexpected error could hold a local path.
        return head | problem(INTERNAL_ERROR, f"The check failed unexpectedly ({type(error).__name__}).")


def problem(code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}}


def serve(source: BinaryIO, sink: BinaryIO) -> None:
    session = Session()
    while line := source.readline(MAX_MESSAGE + 1):
        if len(line) > MAX_MESSAGE:
            while line and not line.endswith(b"\n"):
                line = source.readline(MAX_MESSAGE)
            answer = problem(INVALID_REQUEST, f"The message is larger than {MAX_MESSAGE} bytes.")
        elif not line.strip():
            continue
        else:
            answer = reply(line, session)
        if answer is not None:
            # ASCII output holds no raw line break and no half of a surrogate pair.
            sink.write(json.dumps(answer, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n")
            sink.flush()


def main() -> int:
    # Only protocol messages may reach standard output, so everything else that prints goes to standard error.
    sink = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        serve(sys.stdin.buffer, sink)
        sink.close()
    except (KeyboardInterrupt, OSError):
        # The client is gone, so nobody reads an answer. Closing would write the rest again.
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
