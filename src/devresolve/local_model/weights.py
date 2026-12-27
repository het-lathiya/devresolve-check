"""The pinned model: download once, check every file, and stay offline afterwards."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from typing import Any
from urllib.request import urlopen

from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT

PINNED = Path(__file__).resolve().parent / "model.json"
FOLDER = ROOT / ".local" / "models" / "writer"
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TOKENIZERS_PARALLELISM": "false"}
PART = 1 << 20


class ModelError(ValueError):
    """The model is missing or is not the pinned one. The message holds no local path."""


def pinned() -> dict[str, Any]:
    return json.loads(PINNED.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    """In parts, because the weights are larger than the memory that is free."""
    found = sha256()
    with path.open("rb") as stream:
        while part := stream.read(PART):
            found.update(part)
    return found.hexdigest()


def present(folder: Path = FOLDER) -> bool:
    return all((folder / name).is_file() for name in pinned()["files"])


def verified(folder: Path = FOLDER) -> Path:
    """The folder, after the hash of every file was compared. Nothing is loaded before that."""
    for name, expected in pinned()["files"].items():
        try:
            found = file_hash(folder / name)
        except OSError:
            raise ModelError("The model is not downloaded. See the README.") from None
        if found != expected:
            raise ModelError(f"The file {name} is not the pinned one.")
    return folder


def fetch(folder: Path = FOLDER) -> None:
    """Download only the pinned files at the pinned revision. No account and no token is used."""
    model = pinned()
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in model["files"].items():
        if (folder / name).is_file() and file_hash(folder / name) == expected:
            continue
        address = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{name}"
        staged = folder / f"{name}.part"
        with urlopen(address, timeout=300) as answer, staged.open("wb") as stream:
            while part := answer.read(PART):
                stream.write(part)
        if file_hash(staged) != expected:
            staged.unlink()
            raise ModelError(f"The download of {name} is not the pinned file.")
        os.replace(staged, folder / name)


def settings() -> dict[str, str]:
    """What a run record says about the model."""
    model = pinned()
    return {"model_id": model["id"], "model_revision": model["revision"], "model_hash": digest(model["files"]),
            "model_licence": model["licence"]}


class NetworkBlocked(OSError):
    """The process with the model may not reach any other computer."""


def stay_offline() -> None:
    """Tell the libraries to stay offline, and refuse every connection of this process in case one does not listen."""
    os.environ.update(OFFLINE)

    def refuse(*_: object, **__: object) -> None:
        raise NetworkBlocked("The network is blocked in this process.")

    for name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, name, refuse)
    socket.getaddrinfo = refuse
