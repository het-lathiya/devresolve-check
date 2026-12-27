"""Deterministic routing and explicit local-only optional model predictions."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
from pathlib import Path
import pickle
import platform
import re

from .issue_audit import MODULES
from .ml_data import problem_text
from .sources import SYMBOL_MODULES


SYMBOL_PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(symbol) for symbol in sorted(SYMBOL_MODULES, key=lambda x: (-len(x), x))) + r")\b")
ARTIFACT = Path(__file__).resolve().parents[2] / "data" / "generated" / "module_router.joblib"
METADATA = ARTIFACT.with_suffix(".json")
ML_PACKAGES = ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl", "cloudpickle")


def recognized_modules(text: str) -> set[str]:
    return {SYMBOL_MODULES[symbol] for symbol in SYMBOL_PATTERN.findall(text.casefold())}


def rule_module(text: str) -> str | None:
    modules = recognized_modules(text)
    return next(iter(modules)) if len(modules) == 1 else None


def package_versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(name) for name in ML_PACKAGES}}


def trusted_metadata() -> dict | None:
    """Only the fixed, locally generated artifact with matching metadata is eligible."""
    try:
        if ARTIFACT.is_symlink() or METADATA.is_symlink() or not ARTIFACT.is_file() or not METADATA.is_file():
            return None
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        if (metadata["format"] != "devresolve-local-routing-v1" or metadata["versions"] != package_versions() or
                metadata["classes"] != sorted(MODULES) or metadata["family"] not in {"logistic", "svm"} or
                not re.fullmatch(r"[0-9a-f]{64}", metadata["identity"]) or
                metadata["sha256"] != sha256(ARTIFACT.read_bytes()).hexdigest()):
            return None
        return metadata
    except (OSError, ValueError, KeyError, TypeError, PackageNotFoundError):
        return None


def route(text: str, use_model: bool = False) -> dict:
    text = problem_text(text)
    modules = recognized_modules(text)
    metadata = trusted_metadata()
    result = {"module": None, "method": "abstain", "score": None, "score_type": None,
              "model_available": metadata is not None, "model_identity": metadata["identity"] if metadata else None,
              "model_enabled": use_model}
    if len(modules) == 1:
        return {**result, "module": next(iter(modules)), "method": "exact_symbol"}
    if len(modules) > 1:
        return {**result, "reason": "Conflicting supported API symbols."}
    if not use_model or metadata is None:
        return {**result, "reason": "No supported API symbol and optional model disabled or unavailable."}
    try:
        # Joblib artifacts are trusted local training outputs only. Never accept a model path from a report.
        import joblib
        payload = ARTIFACT.read_bytes()
        if sha256(payload).hexdigest() != metadata["sha256"]:
            raise ValueError("Artifact changed during verification.")
        model = joblib.load(BytesIO(payload))
        if list(model.classes_) != metadata["classes"]:
            raise ValueError("Model classes differ from verified metadata.")
        module = str(model.predict([text])[0])
        position = list(model.classes_).index(module)
        if metadata["family"] == "logistic":
            score = float(model.predict_proba([text])[0][position])
            score_type = "uncalibrated_probability"
        else:
            score = float(model.decision_function([text])[0][position])
            score_type = "decision_function_margin"
        return {**result, "module": module, "method": metadata["family"], "score": score, "score_type": score_type}
    except (OSError, ValueError, TypeError, AttributeError, ImportError, EOFError, KeyError, IndexError, pickle.UnpicklingError):
        return {**result, "model_available": False, "model_identity": None, "reason": "Local model unavailable or incompatible."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--use-model", action="store_true", help="Explicit local diagnostic model prediction")
    args = parser.parse_args()
    print(json.dumps(route(args.report, args.use_model), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
