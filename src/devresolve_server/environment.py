"""Read local server settings from the fixed application root."""

import os
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values


ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"

LOAD_VALUES = {"true", "1", "yes", "on"}
SKIP_VALUES = {"false", "0", "no", "off", ""}


def load_enabled() -> bool:
    """Shells spell Booleans differently. An unknown value stops before the file is read."""
    value = os.environ.get("DEVRESOLVE_LOAD_ENV", "true").strip().casefold()
    if value not in LOAD_VALUES | SKIP_VALUES:
        raise ValueError("DEVRESOLVE_LOAD_ENV must be true or false.")
    return value in LOAD_VALUES


def root_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Process settings take precedence, including explicitly empty values."""
    if env is not None:
        return dict(env)
    values = {}
    if load_enabled() and ROOT_ENV.is_file() and not ROOT_ENV.is_symlink():
        values = {key: value for key, value in dotenv_values(ROOT_ENV, interpolate=False).items()
                  if value is not None}
    return {**values, **os.environ}
