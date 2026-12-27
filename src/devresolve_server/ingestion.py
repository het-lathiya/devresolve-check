"""Acquire approved documentation into a private cache and verify it offline."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from bs4 import BeautifulSoup

from .acquisition import fetch
from .sources import SOURCES, Source


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "raw" / "docs"
CORPUS = ROOT / "data" / "corpus.json"


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def normalized(node) -> str:
    return " ".join(node.get_text(" ", strip=True).split())


def parse_page(html: bytes, source: Source) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    title = normalized(soup.title) if soup.title else ""
    patch = re.search(r"scikit-learn\s+(\d+\.\d+\.\d+)\s+documentation", title)
    if not patch or patch.group(1) != source.version:
        raise ValueError(f"Wrong displayed patch version for {source.id}.")
    canonical = soup.find("link", rel="canonical")
    if canonical and canonical.get("href"):
        # Sphinx's canonical tag often points to the same page in the moving stable alias.
        stable_url = source.url.replace(f"/{source.version.rsplit('.', 1)[0]}/", "/stable/", 1)
        if canonical["href"] not in {source.url, stable_url, stable_url.replace("https://", "http://", 1)}:
            raise ValueError(f"Unexpected canonical page for {source.id}.")
    for node in soup.select(".headerlink, .viewcode-link, .viewcode-back"):
        node.decompose()
    sections = {}
    if source.historical_version:
        if not re.search(rf"\bVersion\s+{re.escape(source.historical_version)}(?:\.\d+)?\b", title):
            raise ValueError(f"Unexpected historical release page for {source.id}.")
        matches = [node for node in soup.find_all("li")
                   if source.symbol in normalized(node) and source.note_term in normalized(node)
                   and "deprecated" in normalized(node).lower()]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous change note for {source.id}.")
        node = matches[0]
        section = node.find_parent("section")
        if section is None or not section.get("id"):
            raise ValueError(f"Missing change-note anchor for {source.id}.")
        sections["change"] = {"anchor": section["id"], "text": normalized(node)}
    else:
        signature = soup.find("dt", id=source.qualified)
        if signature is None or not re.search(rf"\b{re.escape(source.symbol)}\s*\(", normalized(signature)):
            raise ValueError(f"Missing required API signature for {source.id}.")
        sections["signature"] = {"anchor": source.qualified, "text": normalized(signature)}
        description = signature.find_next_sibling("dd")
        if description is None or not normalized(description):
            raise ValueError(f"Empty extraction for {source.id}.")
        introduction = description.find("p", recursive=False)
        if introduction is None or not normalized(introduction):
            raise ValueError(f"Missing API description for {source.id}.")
        sections["signature"]["text"] += " " + normalized(introduction)
        for parameter in source.parameters:
            node = next((term for term in description.find_all("dt")
                         if re.match(rf"^{re.escape(parameter)}(?:\s|:|$)", normalized(term))), None)
            value = node.find_next_sibling("dd") if node is not None else None
            if value is None or not normalized(value):
                raise ValueError(f"Missing parameter {parameter} for {source.id}.")
            sections[parameter] = {"anchor": node.get("id", source.qualified),
                                   "text": normalized(node) + " " + normalized(value)}
    return {"version": source.version, "source_id": source.id, "url": source.url,
            "sections": sections, "source_sha256": digest(json.dumps(sections, sort_keys=True, ensure_ascii=False))}


def acquire(cache: Path = CACHE) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    allowed = {source.url for source in SOURCES}
    for source in SOURCES:
        payload, _ = fetch(source.url, allowed)
        parse_page(payload, source)
        (cache / f"{source.id}.html").write_bytes(payload)
        (cache / f"{source.id}.date").write_text(datetime.now(timezone.utc).date().isoformat(), encoding="utf-8")
        print(f"Acquired {source.id} ({len(payload)} bytes)", flush=True)
        time.sleep(0.3)


def extract(cache: Path = CACHE) -> list[dict]:
    parsed = []
    for source in SOURCES:
        page = parse_page((cache / f"{source.id}.html").read_bytes(), source)
        page["acquired_on"] = (cache / f"{source.id}.date").read_text(encoding="utf-8").strip()
        parsed.append(page)
    return parsed


def verify(cache: Path = CACHE, corpus: Path = CORPUS) -> int:
    from .retrieval import load_evidence

    passages = load_evidence(corpus)
    pages = {page["source_id"]: page for page in extract(cache)}
    for passage in passages:
        page = pages[passage["source_id"]]
        section = page["sections"][passage["parameter"] or passage["section_type"]]
        if (page["source_sha256"] != passage["source_sha256"] or
                section["anchor"] != passage["anchor"] or digest(section["text"]) != passage["section_sha256"]):
            raise ValueError(f"Source drift requires review: {passage['source_id']}.")
    return len(pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acquire", "extract", "verify"))
    args = parser.parse_args()
    try:
        if args.command == "acquire":
            acquire()
        elif args.command == "extract":
            pages = extract()
            (CACHE / "extracted.json").write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Extracted {len(pages)} sources into private cache.")
        else:
            print(f"Verified {verify()} sources against reviewed corpus.")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
