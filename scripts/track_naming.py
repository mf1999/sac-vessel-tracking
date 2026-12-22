"""
track_naming.py
---------------
Single source of truth for track-output filename encoding.

Filename grammar
~~~~~~~~~~~~~~~~
    <tracker>__<detector>[__<reid>][__<mods>]<ext>

- ``tracker``  — "botsort", "bytetrack", "deepocsort", "tracktrack",
  "boosttrack", "hybridsort", "ocsort", "sfsort", "strongsort" or "occluboost" (the
  BoxMOT 26 trackers use the BoxMOT name).
- ``detector`` — weights stem (e.g. "RFDETRLargeVesselMega")
- ``reid``     — "none" or a ``<trainer codebase>_<training dataset>`` key
  (e.g. "clipreid_sibenikreid418"); omitted for trackers that have no ReID
  axis (bytetrack, ocsort, sfsort). See ``REID_CHOICES`` below: the key names
  the codebase of the checkpoint and its training dataset.
- ``mods``     — sorted, hyphen-joined subset of {"uncert", "edge",
  "unlocked"}, for TrackTrack only. "uncert" and "edge" name the two
  modifications of the paper; "unlocked" means that the parameter search could
  change every parameter.

Examples
~~~~~~~~
    bytetrack__RFDETRLargeVesselMega.txt
    deepocsort__RFDETRLargeVesselMega__clipreid_sibenikreid418.txt
    tracktrack__RFDETRLargeVesselMega__clipreid_sibenikreid418__edge-uncert-unlocked.txt
"""

from __future__ import annotations

from typing import Iterable

TRACKER_CHOICES: tuple[str, ...] = (
    "botsort", "bytetrack", "deepocsort", "tracktrack",
    "boosttrack", "hybridsort", "ocsort", "sfsort", "strongsort", "occluboost",
)
# A ReID key is "<codebase>_<training dataset>". "sibenikreid418" is the Saint
# Anthony's Channel ReID dataset, "clipreid" the CLIP-ReID code, "shipreid2400" the code
# of ShipReID-2400 (D2InterNet). No model here is trained on the ShipReID-2400 dataset.
REID_CHOICES:    tuple[str, ...] = (
    "none",
    "clipreid_sibenikreid418",    # the appearance model: CLIP-ReID, ViT-B/16, 192 x 384
    "shipreid2400_sibenikreid418",  # the second model of uncert: D2InterNet, ViT-B/16, 256 x 256
    "oracle",                     # one fixed random vector for each GT identity
)
# TrackTrack runs. "unlocked" alone is TrackTrack, "edge-uncert-unlocked" TrackTrack with both modifications
# (detector_uncertainty_lib.py, edge_reuse_lib.py), "uncert-unlocked" and "edge-unlocked" TrackTrack with one of them.
# The label names the search space: a selected configuration can have a modification switched off.
MOD_CHOICES:     tuple[str, ...] = ("uncert", "edge", "unlocked")

# Trackers that don't take a ReID axis (they use no appearance embedding).
_TRACKERS_WITHOUT_REID: frozenset[str] = frozenset({
    "bytetrack", "ocsort", "sfsort",
})


def _normalize_mods(mods: Iterable[str] | None) -> tuple[str, ...]:
    if not mods:
        return ()
    seen = []
    for m in mods:
        if m not in MOD_CHOICES:
            raise ValueError(f"Unknown mod {m!r}; choices: {MOD_CHOICES}")
        if m not in seen:
            seen.append(m)
    return tuple(sorted(seen))


def encode_track_stem(
    tracker: str,
    detector: str,
    reid: str | None = None,
    mods: Iterable[str] | None = None,
) -> str:
    """Return the filename stem (no extension) for a tracker configuration."""
    if tracker not in TRACKER_CHOICES:
        raise ValueError(f"Unknown tracker {tracker!r}; choices: {TRACKER_CHOICES}")
    parts: list[str] = [tracker, detector]
    if tracker not in _TRACKERS_WITHOUT_REID:
        reid = reid or "none"
        if reid not in REID_CHOICES:
            raise ValueError(f"Unknown reid {reid!r}; choices: {REID_CHOICES}")
        parts.append(reid)
    mods_norm = _normalize_mods(mods)
    if mods_norm:
        parts.append("-".join(mods_norm))
    return "__".join(parts)


def encode_track_filename(
    tracker: str,
    detector: str,
    reid: str | None = None,
    mods: Iterable[str] | None = None,
    *,
    ext: str = ".txt",
) -> str:
    """Return the full filename for a tracker configuration."""
    return encode_track_stem(tracker, detector, reid, mods) + ext


def parse_track_stem(stem: str) -> dict:
    """
    Parse a stem (no extension) into ``{"tracker", "detector", "reid", "mods"}``.

    ``reid`` is ``None`` for trackers without a ReID axis (bytetrack).
    ``mods`` is a sorted tuple (possibly empty).

    Raises ``ValueError`` if the stem does not match the grammar.
    """
    parts = stem.split("__")
    if len(parts) < 2:
        raise ValueError(f"Bad track stem {stem!r}: at least 2 fields required")
    tracker = parts[0]
    if tracker not in TRACKER_CHOICES:
        raise ValueError(f"Bad track stem {stem!r}: unknown tracker {tracker!r}")
    detector = parts[1]
    rest = parts[2:]

    if tracker in _TRACKERS_WITHOUT_REID:
        reid = None
        if len(rest) > 1:
            raise ValueError(f"Bad track stem {stem!r}: {tracker} has no reid axis")
        mods_field = rest[0] if rest else ""
    else:
        if not rest:
            raise ValueError(f"Bad track stem {stem!r}: missing reid field")
        reid = rest[0]
        if reid not in REID_CHOICES:
            raise ValueError(f"Bad track stem {stem!r}: unknown reid {reid!r}")
        if len(rest) > 2:
            raise ValueError(f"Bad track stem {stem!r}: too many fields")
        mods_field = rest[1] if len(rest) == 2 else ""

    mods: tuple[str, ...] = ()
    if mods_field:
        raw = mods_field.split("-")
        for m in raw:
            if m not in MOD_CHOICES:
                raise ValueError(f"Bad track stem {stem!r}: unknown mod {m!r}")
        mods = tuple(sorted(dict.fromkeys(raw)))

    return {"tracker": tracker, "detector": detector, "reid": reid, "mods": mods}


def parse_track_filename(name: str) -> dict:
    """Like ``parse_track_stem`` but accepts a filename with extension."""
    if "." in name:
        name = name.rsplit(".", 1)[0]
    return parse_track_stem(name)


def config_label(
    tracker: str,
    detector: str,
    reid: str | None = None,
    mods: Iterable[str] | None = None,
) -> str:
    """Short human-readable label used in printouts and pickers."""
    return encode_track_stem(tracker, detector, reid, mods)
