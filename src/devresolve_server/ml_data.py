"""Bounded acquisition and private, chronological dataset preparation for module routing."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from .acquisition import fetch
from .issue_audit import MODULES, normalized_tokens, pages, sanitize


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data" / "private" / "ml"
LABELS = {module: f"module:{module}" for module in MODULES}
STRATA = (("open", "asc"), ("closed", "asc"), ("open", "desc"), ("closed", "desc"))
REQUEST_BUDGET = 12
EXTENDED_BUDGET = 15
RATE_RESERVE = 8
PER_PAGE = 100
QUOTA = 50
SEED = 42
NEAR_DUPLICATE = 0.85
PREPROCESSING = "problem-text-v1; maximum 4000 characters; exact and Jaccard-0.85 duplicate groups"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def problem_text(title: str, body: str = "", login: str = "") -> str:
    # Capture the problem portion before common solution, update, or resolution headings.
    body = re.split(r"(?im)^\s*(?:#{1,6}\s*)?(?:possible solution|proposed (?:fix|solution)|solution|resolution|fix|workaround|update|edit|closing notes)\b(?:\s*[:\n]|\s*$)", body, maxsplit=1)[0]
    body = re.split(r"(?im)^\s*(?:fixed by|resolved by|closed by|merged in|fixes\s+#|pull request)\b", body, maxsplit=1)[0]
    text = title + "\n" + body
    text = re.split(r"(?i)\s#{1,6}\s*(?:solution|resolution|possible solution|proposed (?:fix|solution)|fix|workaround|update|edit|closing notes)\b", text, maxsplit=1)[0]
    text = re.split(r"(?i)\b(?:fixed by|resolved by|closed by|merged in|solved by|the fix was|this is fixed|fixed in)\b", text, maxsplit=1)[0]
    text = re.sub(r"(?im)^\s*(?:author|assignee[s]?|reviewer[s]?|label[s]?|issue (?:id|number))\s*:.*$", "", text)
    if login:
        text = re.sub(rf"(?<![\w-]){re.escape(login)}(?![\w-])", " [redacted] ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?i)\b(?:PR|GH|pull request|issue)\s*[-#:]?\s*\d+\b", " [redacted] ", text)
    text = sanitize(text)
    text = re.sub(r"\[redacted\]", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())[:4000]


def relevant_labels(issue: dict) -> list[str]:
    names = {entry.get("name") for entry in issue.get("labels", []) if isinstance(entry, dict)}
    return [module for module in MODULES if LABELS[module] in names]


def collect(output: Path, request=fetch, previous: Path | None = None) -> dict:
    """One bounded page per module/state/direction stratum; never persist raw responses."""
    observations, errors, counts = [], [], Counter()
    before, selected = Counter(), Counter()
    identities, targets, features = [], [], []
    seen = set()
    strata = STRATA
    first_page = 1
    budget = REQUEST_BUDGET
    if previous is not None:
        prior_report, prior_data = read(previous / "aggregate.json"), read(previous / "candidates.json")
        if prior_report.get("extension_page") or len(prior_report["requests"]) >= EXTENDED_BUDGET:
            raise ValueError("The bounded extension already ran or its budget is exhausted.")
        observations.extend(prior_report["requests"])
        errors.extend(prior_report["errors"])
        counts.update(prior_report["counts"])
        before.update(prior_report["before_cleaning"])
        selected.update(prior_report["eligible"])
        identities.extend(prior_data["identities"])
        targets.extend(prior_data["labels"])
        features.extend(prior_data["features"])
        seen.update(row["issue_number"] for row in identities)
        strata, first_page, budget = (("closed", "asc"),), 2, EXTENDED_BUDGET

    def bounded_request(url, allowed, limit):
        # pages() appends the current observation before invoking this callback.
        prior = observations[:-1]
        if len(prior) >= budget:
            raise ValueError("Request budget reached.")
        if prior and prior[-1].get("remaining", "unknown").isdigit() and int(prior[-1]["remaining"]) <= RATE_RESERVE:
            raise ValueError("Reserved remaining GitHub requests; stop collection.")
        return request(url, allowed, limit=limit)

    stopped = False
    for state, direction in strata:
        for module in MODULES:
            retained = 0
            try:
                for batch in pages("issues", {"state": state, "sort": "created", "direction": direction,
                                               "labels": LABELS[module]}, PER_PAGE, 1, observations, bounded_request,
                                   start_page=first_page):
                    for issue in batch:
                        counts["fetched"] += 1
                        if "pull_request" in issue:
                            counts["pull_requests"] += 1
                            continue
                        number = issue.get("number")
                        if not isinstance(number, int) or not issue.get("created_at") or issue.get("state") not in {"open", "closed"}:
                            counts["invalid_identity"] += 1
                            continue
                        labels = relevant_labels(issue)
                        if len(labels) != 1:
                            counts["missing_labels" if not labels else "multiple_labels"] += 1
                            continue
                        before[labels[0]] += 1
                        if number in seen:
                            counts["duplicate_identity"] += 1
                            continue
                        seen.add(number)
                        if labels[0] != module:
                            counts["unexpected_module"] += 1
                            continue
                        title = issue.get("title") or ""
                        body = issue.get("body") or ""
                        text = problem_text(title, body, (issue.get("user") or {}).get("login") or "")
                        if len(normalized_tokens(text)[1]) < 5:
                            counts["unusable_description"] += 1
                            continue
                        if retained >= QUOTA:
                            counts["quota_excluded"] += 1
                            continue
                        identities.append({"issue_number": number, "created_at": issue["created_at"],
                                           "updated_at": issue.get("updated_at"), "state": issue["state"]})
                        targets.append({"issue_number": number, "module": module})
                        features.append({"issue_number": number, "text": text})
                        retained += 1
                        selected[module] += 1
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
                stopped = True
                break
        if stopped:
            break
    keys = ("fetched", "pull_requests", "invalid_identity", "missing_labels", "multiple_labels", "duplicate_identity",
            "unexpected_module", "unusable_description", "quota_excluded")
    report = {"acquired_at_utc": timestamp(), "requests": observations, "errors": errors,
              "counts": {key: counts[key] for key in keys}, "before_cleaning": dict(before),
              "eligible": dict(selected), "state": dict(Counter(row["state"] for row in identities)),
              "creation_year": dict(sorted(Counter(row["created_at"][:4] for row in identities).items())),
              "request_budget": budget, "rate_reserve": RATE_RESERVE, "strata": STRATA,
              "extension_page": first_page if previous is not None else None,
              "per_page": PER_PAGE, "quota_per_stratum": QUOTA}
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "candidates.json", {"identities": identities, "labels": targets, "features": features})
    dump(output / "aggregate.json", report)
    return report


def joined_candidates(data: dict, pilot: bool) -> list[dict]:
    def by_id(key: str) -> dict:
        rows = data[key]
        result = {row["issue_number"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"Duplicate identities in {key}.")
        return result

    identities, labels, features = (by_id(key) for key in ("identities", "labels", "features"))
    if set(features) != set(labels) or not set(features).issubset(identities):
        raise ValueError("Candidate identities, labels and features disagree.")
    rows = []
    for number, feature in features.items():
        identity, label = identities[number], labels[number]["module"]
        if label not in MODULES or not isinstance(number, int):
            raise ValueError("Candidate contains an invalid target or identity.")
        created = datetime.fromisoformat(identity["created_at"])
        if created.tzinfo is None:
            raise ValueError("Issue creation time must be timezone-aware.")
        state = "open" if pilot else identity["state"]
        if state not in {"open", "closed"}:
            raise ValueError("Candidate contains invalid state.")
        rows.append({"issue_number": number, "created_at": created.astimezone(timezone.utc).isoformat(),
                     "updated_at": identity.get("updated_at"), "state": state,
                     "module": label, "text": problem_text(feature["text"]), "origin": "pilot" if pilot else "expanded"})
    return rows


def duplicate_groups(rows: list[dict]) -> tuple[dict[int, str], dict]:
    """Union connected exact/near-duplicate pairs; groups cannot leak transitively."""
    tokens = [normalized_tokens(row["text"]) for row in rows]
    parent = list(range(len(rows)))

    def root(index: int) -> int:
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    exact_pairs = near_pairs = 0
    for i, (text, words) in enumerate(tokens):
        for j in range(i):
            other, other_words = tokens[j]
            if text == other:
                exact_pairs += 1
            elif (min(len(words), len(other_words)) >= 5 and
                  min(len(words), len(other_words)) / max(len(words), len(other_words)) >= NEAR_DUPLICATE and
                  len(words & other_words) / len(words | other_words) >= NEAR_DUPLICATE):
                near_pairs += 1
            else:
                continue
            a, b = root(i), root(j)
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row["issue_number"])
    mapping = {number: canonical_digest(sorted(members)) for members in groups.values() for number in members}
    return mapping, {"exact_pairs": exact_pairs, "near_pairs": near_pairs,
                     "multi_member_groups": sum(len(members) > 1 for members in groups.values()),
                     "group_count": len(groups)}


def prepare(pilot: dict, expanded: dict, collection_date: str) -> dict:
    # Prefer the newer, stricter sanitization when the same pilot identity was reacquired.
    incoming = joined_candidates(expanded, False) + joined_candidates(pilot, True)
    before = Counter(row["module"] for row in incoming)
    unique = {}
    duplicate_ids = conflicting_ids = unusable = 0
    for row in incoming:
        number = row["issue_number"]
        if number in unique:
            duplicate_ids += 1
            if unique[number]["module"] != row["module"]:
                unique[number]["conflicting_label"] = True
            continue
        if len(normalized_tokens(row["text"])[1]) < 5:
            unusable += 1
            continue
        unique[number] = row
    rows = []
    for row in unique.values():
        if row.pop("conflicting_label", False):
            conflicting_ids += 1
        else:
            rows.append(row)
    rows.sort(key=lambda row: (row["created_at"], row["issue_number"]))
    groups, duplicate_stats = duplicate_groups(rows)
    members = defaultdict(list)
    for row in rows:
        members[groups[row["issue_number"]]].append(row)
    retained, group_records = [], []
    conflicting_groups = 0
    for group, family in members.items():
        conflict = len({row["module"] for row in family}) > 1
        conflicting_groups += int(conflict)
        for index, row in enumerate(family):
            eligible = index == 0 and not conflict
            group_records.append({"issue_number": row["issue_number"], "group": group, "eligible": eligible,
                                  "created_at": row["created_at"], "module": row["module"],
                                  "reason": "conflicting_group" if conflict else "representative" if eligible else "later_duplicate"})
            if eligible:
                retained.append({**row, "group": group})
    retained.sort(key=lambda row: (row["created_at"], row["issue_number"]))
    identities = [{key: row[key] for key in ("issue_number", "created_at", "updated_at", "state", "origin", "group")} for row in retained]
    snapshot = {"collection_date": collection_date, "preprocessing": PREPROCESSING, "seed": SEED,
                "identities": identities, "features": [{"issue_number": row["issue_number"], "text": row["text"]} for row in retained],
                "labels": [{"issue_number": row["issue_number"], "module": row["module"]} for row in retained],
                "groups": group_records,
                "summary": {"before": dict(before), "after": dict(Counter(row["module"] for row in retained)),
                            "duplicate_identities": duplicate_ids, "conflicting_identities": conflicting_ids, "unusable": unusable,
                            **duplicate_stats, "conflicting_groups": conflicting_groups, "duplicates_or_conflicting_group_members_removed": len(rows)-len(retained),
                            "state": dict(Counter(row["state"] for row in retained)),
                            "creation_year": dict(sorted(Counter(row["created_at"][:4] for row in retained).items())),
                            "origins": dict(Counter(row["origin"] for row in retained)), "privacy_sample": privacy_audit(retained)}}
    snapshot["digest"] = canonical_digest(snapshot)
    return snapshot


def privacy_audit(rows: list[dict]) -> dict:
    """Sample old, middle and recent records in each module/state without exposing issue text."""
    summary = {}
    for module in MODULES:
        sample = []
        for state in ("open", "closed"):
            group = sorted((row for row in rows if row["module"] == module and row["state"] == state), key=lambda row: row["created_at"])
            if group:
                sample.extend(group[index] for index in sorted({0, len(group)//2, len(group)-1}))
        texts = [row["text"] for row in sample]
        summary[module] = {"sampled": len(sample), "state": dict(Counter(row["state"] for row in sample)),
                           "identifier_markers": sum(bool(re.search(r"(?i)https?://|\b[\w.+-]+@[\w.-]+\.\w+|(?<!\w)@[\w-]+|\bghp_|github_pat_|\bAKIA[A-Z0-9]{16}|[A-Z]:[\\/]Users[\\/]", text)) for text in texts),
                           "resolution_markers": sum(bool(re.search(r"(?i)\b(?:fixed by|resolved by|closed by|merged in|solved by|the fix was|this is fixed|fixed in)\b", text)) for text in texts),
                           "reclean_changes": sum(problem_text(text) != text for text in texts),
                           "min_length": min(map(len, texts), default=0), "max_length": max(map(len, texts), default=0)}
    return summary


def validate_snapshot(snapshot: dict) -> None:
    if snapshot.get("digest") != canonical_digest({key: value for key, value in snapshot.items() if key != "digest"}):
        raise ValueError("Dataset digest mismatch.")
    keys = [{row["issue_number"] for row in snapshot[key]} for key in ("identities", "features", "labels")]
    if not keys[0] or any(key != keys[0] for key in keys) or any(len(snapshot[key]) != len(keys[0]) for key in ("identities", "features", "labels")):
        raise ValueError("Dataset requires unique matching identities, features and labels.")
    if any(row["module"] not in MODULES for row in snapshot["labels"]):
        raise ValueError("Dataset contains unsupported labels.")
    if any(set(row) != {"issue_number", "text"} or not isinstance(row["text"], str) or
           len(normalized_tokens(row["text"])[1]) < 5 or problem_text(row["text"]) != row["text"] for row in snapshot["features"]):
        raise ValueError("Dataset contains invalid or insufficiently cleaned feature text.")
    if len({row["group"] for row in snapshot["identities"]}) != len(keys[0]):
        raise ValueError("Duplicate families remain in eligible data.")
    group_rows = {row["issue_number"]: row for row in snapshot["groups"] if row["eligible"]}
    if set(group_rows) != keys[0] or any(group_rows[row["issue_number"]]["group"] != row["group"] for row in snapshot["identities"]):
        raise ValueError("Duplicate-group eligibility does not match retained identities.")


def split_dataset(snapshot: dict) -> dict:
    validate_snapshot(snapshot)
    ordered = sorted(snapshot["identities"], key=lambda row: (row["created_at"], row["issue_number"]))
    total = len(ordered)
    train_end, validation_end = round(total * 0.70), round(total * 0.85)
    partitions = {"train": ordered[:train_end], "validation": ordered[train_end:validation_end], "test": ordered[validation_end:]}
    labels = {row["issue_number"]: row["module"] for row in snapshot["labels"]}
    result = {"dataset_digest": snapshot["digest"], "seed": SEED,
              "partitions": {key: [row["issue_number"] for row in rows] for key, rows in partitions.items()},
              "class_counts": {key: {module: sum(labels[row["issue_number"]] == module for row in rows) for module in MODULES} for key, rows in partitions.items()},
              "cutoffs": {key: {"first": rows[0]["created_at"] if rows else None, "last": rows[-1]["created_at"] if rows else None} for key, rows in partitions.items()}}
    result["digest"] = canonical_digest(result)
    return result


def validate_split(snapshot: dict, split: dict) -> None:
    if split != split_dataset(snapshot):
        raise ValueError("Split differs from the frozen chronological protocol or dataset.")
    if any(not ids for ids in split["partitions"].values()) or any(count == 0 for count in split["class_counts"]["train"].values()):
        raise ValueError("Insufficient data: nonempty partitions and all classes in training are required.")


def private_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to((ROOT / "data" / "private").resolve()):
        raise ValueError("ML datasets must stay within data/private/.")
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    acquisition = commands.add_parser("collect")
    acquisition.add_argument("--output", type=Path, required=True)
    acquisition.add_argument("--previous", type=Path, help="Extend the initial collection with a single second closed-oldest page per module")
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--pilot", type=Path, required=True)
    preparation.add_argument("--collection", type=Path, required=True)
    preparation.add_argument("--output", type=Path, required=True)
    for name in ("validate", "split"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "collect":
            output = private_path(args.output)
            if output.exists():
                raise ValueError("Choose a new acquisition directory.")
            report = collect(output, previous=private_path(args.previous) if args.previous else None)
            print(json.dumps(report, indent=2, default=list))
            return int(bool(report["errors"]))
        if args.command == "prepare":
            pilot = private_path(args.pilot)
            collection = private_path(args.collection)
            snapshot = prepare(read(pilot), read(collection / "candidates.json"), read(collection / "aggregate.json")["acquired_at_utc"])
            validate_snapshot(snapshot)
            output = private_path(args.output)
            output.mkdir(parents=True, exist_ok=False)
            dump(output / "snapshot.json", snapshot)
            print(json.dumps({"digest": snapshot["digest"], **snapshot["summary"]}, indent=2))
        else:
            dataset = private_path(args.dataset)
            snapshot = read(dataset / "snapshot.json")
            validate_snapshot(snapshot)
            if args.command == "split":
                split = split_dataset(snapshot)
                with (dataset / "split.json").open("x", encoding="utf-8") as file:
                    json.dump(split, file, indent=2)
                print(json.dumps({key: split[key] for key in ("digest", "class_counts", "cutoffs")}, indent=2))
                validate_split(snapshot, split)
            else:
                split_file = dataset / "split.json"
                if split_file.exists():
                    validate_split(snapshot, read(split_file))
                print(f"Validated {len(snapshot['features'])} eligible issues; digest {snapshot['digest']}.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
