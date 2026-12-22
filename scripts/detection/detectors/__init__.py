"""
detectors package — detector factory / registry.

Importing this package auto-imports every non-underscore submodule so their
``@register`` decorators run. Public API:

    from detectors import build_for_weights, all_names
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import (  # noqa: F401  (re-exported)
    Detector,
    register,
    all_names,
    all_extensions,
    build_for_weights,
)


def _autoload() -> None:
    pkg_path = Path(__file__).resolve().parent
    for mod in pkgutil.iter_modules([str(pkg_path)]):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        importlib.import_module(f"{__name__}.{mod.name}")


_autoload()
