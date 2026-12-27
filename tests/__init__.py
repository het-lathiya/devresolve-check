"""The tests and studies measure the package of this folder, and never another copy that happens to be installed."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "src"

try:
    import devresolve
    FOUND = Path(devresolve.__file__).resolve().parents[1]
except ModuleNotFoundError:
    FOUND = None
if FOUND != HERE:
    raise ImportError("The package of this folder is not the installed one. Run here: python -m pip install -e .")
