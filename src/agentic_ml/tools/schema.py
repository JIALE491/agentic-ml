"""A checker for the small part of JSON Schema that the tools' arguments use."""

from __future__ import annotations

import math
from typing import Any


def check(schema: dict[str, Any], value: Any, path: str = "arguments") -> None:
    """Raise ValueError naming the first part of `value` that doesn't match `schema`."""
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise ValueError(f"{path} needs {name!r}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(properties))
            if extra:
                raise ValueError(f"{path} has no field {extra[0]!r}")
        for name, sub in properties.items():
            if name in value:
                check(sub, value[name], f"{path}.{name}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be a list")
        for i, item in enumerate(value):
            check(schema["items"], item, f"{path}[{i}]")
    elif kind == "string" and not isinstance(value, str):
        raise ValueError(f"{path} must be a string")
    elif kind in ("integer", "number"):
        whole = isinstance(value, int) and not isinstance(value, bool)
        number = whole or (isinstance(value, float) and math.isfinite(value))
        if not (whole if kind == "integer" else number):
            raise ValueError(
                f"{path} must be {'a whole number' if kind == 'integer' else 'a number'}"
            )
        low, high = schema.get("minimum", -math.inf), schema.get("maximum", math.inf)
        if not low <= value <= high:
            raise ValueError(f"{path} must be from {low} to {high}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']}")
