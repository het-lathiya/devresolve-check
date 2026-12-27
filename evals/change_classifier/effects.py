"""The class names of the labelling guide, and what the training code needs to know about private labels.

The labels of a person and the tool that writes them are private. A function that reads labels imports that part when
it is called, so everything else works without it.
"""

from __future__ import annotations

from devresolve.contracts import ROOT

EFFECTS = ("breaks", "silent", "warns", "adds", "none")
UNSURE = "unsure"
FOLDER = ROOT / "data" / "private" / "labels"


class LabelError(ValueError):
    """Labels are missing, wrong or too few. The message holds no label and no local path."""
