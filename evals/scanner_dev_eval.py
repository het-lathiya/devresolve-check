"""Score explicitly authored scanner development calls, without running fixtures."""

from pathlib import Path
import json

from devresolve.scanner import scan

ROOT = Path(__file__).resolve().parent / "fixtures" / "scanner_dev"
EXPECTED = {
    ("positive.py", 9, "sklearn.metrics.mean_squared_error"),
    ("positive.py", 10, "sklearn.metrics.mean_squared_error"),
    ("positive.py", 11, "sklearn.metrics.root_mean_squared_error"),
    ("positive.py", 12, "sklearn.preprocessing.OneHotEncoder"),
    ("positive.py", 13, "sklearn.cluster.AgglomerativeClustering"),
    ("uncertain.py", 3, "sklearn.metrics.mean_squared_error"),
    ("side_effect.py", 5, "sklearn.preprocessing.OneHotEncoder"),
}


def evaluate() -> dict:
    result = scan(ROOT)
    found = {(call.path, call.line, call.symbol) for call in result.calls if call.resolution == "resolved"}
    tp, fp, missed = len(found & EXPECTED), len(found - EXPECTED), len(EXPECTED - found)
    return {
        "population": "authored_scanner_development", "families": 3, "reviewed_repositories": 1,
        "annotated_positive_calls": len(EXPECTED), "true_positives": tp, "false_positives": fp,
        "missed": missed, "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / len(EXPECTED), "unresolved": result.coverage.calls_unresolved,
        "unresolved_share": result.coverage.calls_unresolved / len(result.calls) if result.calls else None,
        "negative_files": 1, "negative_file_matches": sum(call.path == "negative.py" for call in result.calls),
        "false_positives_per_repository": fp, "files_inspected": result.coverage.files_inspected,
        "status": result.status, "snapshot_digest": result.snapshot_digest,
        "independent_cases": 0,
    }


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["status"] != "complete" or result["false_positives"] or result["missed"]
                         or result["negative_file_matches"]))
