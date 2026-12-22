from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _scale_named_vectors(value: Any, scale: float) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in ("translation", "size", "ellipsoid_radii") and isinstance(item, list):
                result[key] = [float(element) * scale for element in item]
            elif key in ("shaft_length", "arm_radius", "frame_clearance", "abdomen_clearance") and isinstance(item, (int, float)):
                result[key] = float(item) * scale
            else:
                result[key] = _scale_named_vectors(item, scale)
        return result
    if isinstance(value, list):
        return [_scale_named_vectors(item, scale) for item in value]
    return value


def _scale_dh_lengths(config: dict[str, Any], scale: float) -> None:
    dh = config.get("arm_common", {}).get("dh", {})
    params = dh.get("parameters")
    if not isinstance(params, list):
        return
    scaled = []
    for row in params:
        if len(row) != 4:
            scaled.append(row)
            continue
        a, alpha, d, theta_offset = row
        scaled.append([float(a) * scale, float(alpha), float(d) * scale, float(theta_offset)])
    dh["parameters"] = scaled


def normalize_config_units(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with lengths in meters.

    Old Jaka-sim configs store lengths in millimeters. WebXR and most modern
    simulation tooling use meters, so the current project normalizes at load.
    """

    normalized = _scale_named_vectors(config, 1.0)
    unit = str(normalized.get("units", {}).get("length", "m")).lower()
    if unit in ("mm", "millimeter", "millimeters"):
        normalized = _scale_named_vectors(normalized, 0.001)
        _scale_dh_lengths(normalized, 0.001)
        normalized.setdefault("units", {})["source_length"] = "mm"
        normalized["units"]["length"] = "m"
    return normalized


def load_sim_config(path: str | Path, normalize_units: bool = True) -> dict[str, Any]:
    config = load_yaml(path)
    return normalize_config_units(config) if normalize_units else config
