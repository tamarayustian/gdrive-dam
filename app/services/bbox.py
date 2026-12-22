"""API serialization helpers shared by entity and search payload builders."""

from __future__ import annotations

import math
from typing import Any


def serialize_bbox(value: Any) -> list[float] | None:
    """Return a public API bbox as ``[x, y, w, h]``.

    Stored ``face_observations.bbox_json`` rows are normally objects with
    ``x``/``y``/``w``/``h`` (and optionally ``bbox``); malformed or incomplete
    legacy values serialize as ``None`` rather than leaking internal shapes.
    """

    coordinates: list[Any] | None = None
    if isinstance(value, dict):
        if all(key in value for key in ("x", "y", "w", "h")):
            coordinates = [value[key] for key in ("x", "y", "w", "h")]
        else:
            raw = value.get("bbox")
            if isinstance(raw, (list, tuple)):
                coordinates = list(raw)
    elif isinstance(value, (list, tuple)):
        coordinates = list(value)

    if coordinates is None or len(coordinates) != 4:
        return None
    normalized: list[float] = []
    for coordinate in coordinates:
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            return None
        number = float(coordinate)
        if not math.isfinite(number):
            return None
        normalized.append(number)
    return normalized
