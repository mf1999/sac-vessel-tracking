"""
base.py (detectors)
-------------------
Detector abstract base class + registry + factory.

Adding a new detector
~~~~~~~~~~~~~~~~~~~~~
1. Create a new file in this package (``scripts/detection/detectors/``).
2. Subclass ``Detector``.
3. Set class attributes ``name`` and ``extensions`` (tuple of file
   extensions it handles, e.g. ``(".pth",)``).
4. Decorate with ``@register``.

Detectors are dispatched by the file extension of the weights path: given a
``weights/foo.pth`` file, ``build_for_weights(path, conf)`` finds a registered
detector that claims the ``.pth`` extension and instantiates it.

Concrete detectors must implement ``detect(img_path)`` returning a list of
``(x, y, w, h, conf)`` tuples in xywh pixel format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar


class Detector(ABC):
    name:       ClassVar[str] = ""
    extensions: ClassVar[tuple[str, ...]] = ()

    def __init__(self, weights_path: Path, conf_threshold: float):
        self.weights_path   = Path(weights_path)
        self.conf_threshold = float(conf_threshold)

    @abstractmethod
    def detect(self, img_path: Path) -> list[tuple[float, float, float, float, float]]:
        """Run detection on a single image; return list of (x, y, w, h, conf) in pixel xywh."""
        ...


# ── Registry ──────────────────────────────────────────────────────────────────
_REGISTRY: dict[str, type[Detector]] = {}


def register(cls: type[Detector]) -> type[Detector]:
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} must define class attribute `name`")
    if not getattr(cls, "extensions", ()):
        raise ValueError(f"{cls.__name__} must define class attribute `extensions`")
    if cls.name in _REGISTRY:
        raise ValueError(f"Duplicate detector name: {cls.name}")
    _REGISTRY[cls.name] = cls
    return cls


def all_names() -> list[str]:
    return sorted(_REGISTRY)


def all_extensions() -> tuple[str, ...]:
    """Every file extension claimed by a registered detector, e.g. (".pth",)."""
    exts: set[str] = set()
    for cls in _REGISTRY.values():
        exts.update(cls.extensions)
    return tuple(sorted(exts))


def build_for_weights(
    weights_path: Path,
    conf_threshold: float,
) -> Detector:
    """Instantiate the detector whose ``extensions`` matches the weights file."""
    ext = weights_path.suffix.lower()
    for cls in _REGISTRY.values():
        if ext in cls.extensions:
            return cls(weights_path, conf_threshold)
    raise KeyError(
        f"No registered detector handles extension {ext!r}. "
        f"Registered: {', '.join(f'{n}:{list(c.extensions)}' for n, c in _REGISTRY.items())}"
    )
