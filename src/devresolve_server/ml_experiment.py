"""Freeze validation-based module-routing choices, then evaluate the fixed test comparisons."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .issue_audit import MODULES
from .ml_data import SEED, canonical_digest, dump, private_path, read, validate_split
from .module_routing import ARTIFACT, METADATA, SYMBOL_MODULES, package_versions, recognized_modules, rule_module


FEATURES = ("word", "char", "combined")
FAMILIES = ("logistic", "svm")
CONFIGS = tuple({"name": f"{family}-{feature}-C{c:g}", "family": family, "feature": feature, "C": c}
                for family in FAMILIES for feature in FEATURES for c in (0.5, 2.0))
BASELINES = ("majority", "exact_symbol", "exact_symbol_majority")
ABSTAIN = "abstain"
TOLERANCE = 0.02
MIN_EVAL_SUPPORT = 5


def make_model(config: dict) -> Pipeline:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, token_pattern=r"(?u)\b\w+\b")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30000)
    vectorizer = {"word": word, "char": char, "combined": FeatureUnion([("word", word), ("char", char)])}[config["feature"]]
    classifier = (LogisticRegression(C=config["C"], solver="lbfgs", max_iter=1000, random_state=SEED)
                  if config["family"] == "logistic" else LinearSVC(C=config["C"], dual="auto", max_iter=5000, random_state=SEED))
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def partition_data(snapshot: dict, split: dict, key: str) -> tuple[list[str], list[str]]:
    texts = {row["issue_number"]: row["text"] for row in snapshot["features"]}
    labels = {row["issue_number"]: row["module"] for row in snapshot["labels"]}
    return [texts[number] for number in split["partitions"][key]], [labels[number] for number in split["partitions"][key]]


def majority_predictions(train_labels: list[str], size: int) -> list[str]:
    model = DummyClassifier(strategy="most_frequent", random_state=SEED)
    model.fit([[0]] * len(train_labels), train_labels)
    return model.predict([[0]] * size).tolist() if size else []


def no_symbol_indices(texts: list[str]) -> list[int]:
    return [index for index, text in enumerate(texts) if not recognized_modules(text)]


def metrics(actual: list[str], predicted: list[str]) -> dict:
    if len(actual) != len(predicted):
        raise ValueError("Prediction count does not match actual labels.")
    columns = [*MODULES, ABSTAIN] if ABSTAIN in predicted else list(MODULES)
    matrix = [[sum(a == label and p == column for a, p in zip(actual, predicted)) for column in columns] for label in MODULES]
    support = {module: actual.count(module) for module in MODULES}
    if not actual:
        return {"count": 0, "support": support, "per_class": {module: {"precision": None, "recall": None, "f1": None, "support": 0} for module in MODULES},
                "macro_f1": None, "weighted_f1": None, "accuracy": None, "coverage": None, "abstention_rate": None,
                "matrix": matrix, "rows": list(MODULES), "columns": columns}
    precision, recall, f1, counts = precision_recall_fscore_support(actual, predicted, labels=MODULES, zero_division=0)
    abstention = predicted.count(ABSTAIN) / len(actual)
    accuracy = float(accuracy_score(actual, predicted))
    n, z = len(actual), 1.96
    centre = (accuracy + z*z/(2*n)) / (1+z*z/n)
    half = z * math.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / (1+z*z/n)
    return {"count": n, "support": support, "per_class": {module: {"precision": float(precision[i]), "recall": float(recall[i]),
              "f1": float(f1[i]), "support": int(counts[i])} for i, module in enumerate(MODULES)},
            "macro_f1": float(f1_score(actual, predicted, labels=MODULES, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(actual, predicted, labels=MODULES, average="weighted", zero_division=0)),
            "accuracy": accuracy, "accuracy_wilson_95": [max(0.0, centre-half), min(1.0, centre+half)],
            "coverage": 1-abstention, "abstention_rate": abstention, "matrix": matrix,
            "rows": list(MODULES), "columns": columns}


def evaluate_predictions(texts: list[str], actual: list[str], predicted: list[str]) -> dict:
    indices = no_symbol_indices(texts)
    full = metrics(actual, predicted)
    return {"all": full, "no_symbol": metrics([actual[i] for i in indices], [predicted[i] for i in indices])}


def baseline_predictions(train_labels: list[str], texts: list[str]) -> dict[str, list[str]]:
    majority = majority_predictions(train_labels, len(texts))
    rules = [rule_module(text) or ABSTAIN for text in texts]
    return {"majority": majority, "exact_symbol": rules,
            "exact_symbol_majority": [rule if rule != ABSTAIN else fallback for rule, fallback in zip(rules, majority)]}


def select_config(candidates: list[dict], validation: dict) -> dict:
    best = max(validation[config["name"]]["all"]["macro_f1"] for config in candidates)
    nearby = [config for config in candidates if validation[config["name"]]["all"]["macro_f1"] >= best - TOLERANCE]
    # Within the predefined tolerance prefer a smaller feature representation, then logistic, then lower C.
    return min(nearby, key=lambda config: (FEATURES.index(config["feature"]), FAMILIES.index(config["family"]), config["C"]))


def load_frozen(dataset: Path) -> tuple[dict, dict]:
    snapshot, split = read(dataset / "snapshot.json"), read(dataset / "split.json")
    validate_split(snapshot, split)
    return snapshot, split


def train(snapshot: dict, split: dict) -> dict:
    validate_split(snapshot, split)
    train_text, train_labels = partition_data(snapshot, split, "train")
    validation_text, validation_labels = partition_data(snapshot, split, "validation")
    results = {name: evaluate_predictions(validation_text, validation_labels, prediction)
               for name, prediction in baseline_predictions(train_labels, validation_text).items()}
    for config in CONFIGS:
        model = make_model(config).fit(train_text, train_labels)
        results[config["name"]] = evaluate_predictions(validation_text, validation_labels, model.predict(validation_text).tolist())
    finalists = [select_config([config for config in CONFIGS if config["family"] == family], results) for family in FAMILIES]
    chosen = select_config(finalists, results)
    sufficient = all(count >= MIN_EVAL_SUPPORT for partition in ("validation", "test") for count in split["class_counts"][partition].values())
    protocol = {"dataset_digest": snapshot["digest"], "split_digest": split["digest"], "versions": package_versions(),
                "classes": list(MODULES), "seed": SEED, "symbol_dictionary": SYMBOL_MODULES,
                "feature_configurations": list(CONFIGS), "validation": results, "finalists": finalists, "candidate": chosen,
                "comparison_baselines": list(BASELINES), "selection_tolerance": TOLERANCE,
                "min_evaluation_support": MIN_EVAL_SUPPORT, "evaluation_support_sufficient": sufficient,
                "candidate_validation_advantage": results[chosen["name"]]["all"]["macro_f1"] - max(results[name]["all"]["macro_f1"] for name in BASELINES)}
    protocol["digest"] = canonical_digest(protocol)
    return protocol


def validate_selection(snapshot: dict, split: dict, selection: dict) -> None:
    if selection.get("digest") != canonical_digest({key: value for key, value in selection.items() if key != "digest"}):
        raise ValueError("Selection digest mismatch.")
    if (selection["dataset_digest"] != snapshot["digest"] or selection["split_digest"] != split["digest"] or
            selection["versions"] != package_versions() or selection["symbol_dictionary"] != SYMBOL_MODULES or
            selection["feature_configurations"] != list(CONFIGS) or selection["comparison_baselines"] != list(BASELINES) or
            selection["classes"] != list(MODULES) or selection["seed"] != SEED):
        raise ValueError("Selection no longer matches the frozen dataset or protocol.")
    finalists = [select_config([config for config in CONFIGS if config["family"] == family], selection["validation"]) for family in FAMILIES]
    if selection["finalists"] != finalists or selection["candidate"] != select_config(finalists, selection["validation"]):
        raise ValueError("Frozen candidate differs from validation selection rule.")


def misclassification_categories(texts: list[str], actual: list[str], predictions: list[str]) -> dict:
    counts = Counter()
    pairs = Counter()
    for text, label, predicted in zip(texts, actual, predictions):
        if label == predicted:
            continue
        pairs[f"{label} -> {predicted}"] += 1
        symbols = recognized_modules(text)
        category = "no_symbol" if not symbols else "conflicting_symbols" if len(symbols) > 1 else "matching_symbol" if label in symbols else "other_module_symbol"
        counts[category] += 1
    return {"categories": dict(counts), "confusions": dict(pairs), "total": sum(counts.values())}


def evaluate(snapshot: dict, split: dict, selection: dict) -> tuple[dict, Pipeline]:
    validate_split(snapshot, split)
    validate_selection(snapshot, split, selection)
    train_text, train_labels = partition_data(snapshot, split, "train")
    test_text, test_labels = partition_data(snapshot, split, "test")
    results = {name: evaluate_predictions(test_text, test_labels, predictions)
               for name, predictions in baseline_predictions(train_labels, test_text).items()}
    chosen_model = None
    errors = {}
    for config in selection["finalists"]:
        model = make_model(config).fit(train_text, train_labels)
        predictions = model.predict(test_text).tolist()
        results[config["name"]] = evaluate_predictions(test_text, test_labels, predictions)
        if config == selection["candidate"]:
            chosen_model = model
            errors = misclassification_categories(test_text, test_labels, predictions)
    if chosen_model is None:
        raise ValueError("Frozen candidate was not evaluated.")
    return {"dataset_digest": snapshot["digest"], "split_digest": split["digest"], "selection_digest": selection["digest"],
            "class_counts": split["class_counts"], "test": results, "candidate": selection["candidate"],
            "error_analysis": errors, "support_sufficient": selection["evaluation_support_sufficient"], "enabled_by_default": False}, chosen_model


def save_model(model: Pipeline, selection: dict) -> dict:
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ARTIFACT.parent, suffix=".joblib", delete=False) as file:
        temporary = Path(file.name)
    try:
        joblib.dump(model, temporary)
        digest = sha256(temporary.read_bytes()).hexdigest()
        metadata = {"format": "devresolve-local-routing-v1", "identity": selection["digest"],
                    "dataset_digest": selection["dataset_digest"], "split_digest": selection["split_digest"],
                    "versions": selection["versions"], "classes": list(model.classes_),
                    "family": selection["candidate"]["family"], "configuration": selection["candidate"],
                    "sha256": digest, "enabled_by_default": False}
        temporary.replace(ARTIFACT)
        dump(METADATA, metadata)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        dataset, run = private_path(args.dataset), private_path(args.run)
        snapshot, split = load_frozen(dataset)
        if args.command == "train":
            run.mkdir(parents=True, exist_ok=False)
            selection = train(snapshot, split)
            dump(run / "selection.json", selection)
            print(json.dumps({"selection_digest": selection["digest"], "candidate": selection["candidate"],
                              "validation_macro_f1": {name: result["all"]["macro_f1"] for name, result in selection["validation"].items()},
                              "evaluation_support_sufficient": selection["evaluation_support_sufficient"]}, indent=2))
        else:
            selection = read(run / "selection.json")
            if (run / "evaluation.json").exists():
                raise ValueError("Test evaluation already frozen; use a separate reproduction run.")
            report, model = evaluate(snapshot, split, selection)
            dump(run / "evaluation.json", report)
            if selection["evaluation_support_sufficient"]:
                metadata = save_model(model, selection)
                print("Generated local diagnostic model:", metadata["identity"])
            else:
                print("Insufficient evaluation support; local classifier artifact not produced.")
            print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
