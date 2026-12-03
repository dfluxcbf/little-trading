"""Settings a lab service lets the user change from its project tab (REQ-000000050).

A catalog entry may carry `settings`: a schema of the config keys the web app shows as a form, each one
`{"type": "int" | "number" | "bool" | "choice", "default", "label", "help", "min", "max", "choices"}`. The supervisor
merges only keys of that schema into the service's registered config (`service.configure`), after `validate`; the service
reads them with `apply`, so a value the user set and a default the catalog set look the same to it. Standard library only:
the supervisor and the web app import it.
"""
from __future__ import annotations

TYPES = ("int", "number", "bool", "choice")


class SettingsError(ValueError):
    """A value the schema refuses: shown to the user as it is."""


def _one(key: str, spec: dict, value):
    kind = spec.get("type")
    label = spec.get("label") or key
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            return value.lower() in ("true", "1", "yes", "on")
        if value in (0, 1):
            return bool(value)
        raise SettingsError(f"{label}: on or off")
    if kind == "choice":
        if value not in spec.get("choices", ()):
            raise SettingsError(f"{label}: one of {', '.join(map(str, spec.get('choices', ())))}")
        return value
    if kind in ("int", "number"):
        if isinstance(value, bool):
            raise SettingsError(f"{label}: a number")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise SettingsError(f"{label}: a number") from None
        if num != num or num in (float("inf"), float("-inf")):
            raise SettingsError(f"{label}: a number")
        if kind == "int":
            if num != int(num):
                raise SettingsError(f"{label}: a whole number")
            num = int(num)
        lo, hi = spec.get("min"), spec.get("max")
        if (lo is not None and num < lo) or (hi is not None and num > hi):
            raise SettingsError(f"{label}: from {lo} to {hi}")
        return num
    raise SettingsError(f"{label}: the schema has no type {kind!r}")


def validate(schema: dict, values: dict, current: dict | None = None) -> dict:
    """The values cleaned to their types. Refuses a key the schema does not name and any value out of its range. A
    `max_of` names another key whose value (the new one, else `current`, else its default) caps this one."""
    if not isinstance(values, dict):
        raise SettingsError("settings are a JSON object")
    unknown = sorted(set(values) - set(schema))
    if unknown:
        raise SettingsError(f"not a setting of this service: {', '.join(unknown)}")
    out = {k: _one(k, schema[k], v) for k, v in values.items()}
    merged = {**apply(schema, current or {}), **out}
    for k, spec in schema.items():
        cap = spec.get("max_of")
        if cap and k in merged and merged[k] > merged.get(cap, merged[k]):
            raise SettingsError(f"{spec.get('label') or k}: at most {schema[cap].get('label') or cap} ({merged[cap]})")
    return out


def apply(schema: dict, config: dict) -> dict:
    """The config with every schema default filled in (keys outside the schema are kept as they are)."""
    return {**{k: spec.get("default") for k, spec in schema.items()}, **(config or {})}


def form(schema: dict, config: dict) -> list[dict]:
    """The schema as the web app's form: one field per setting with its current value."""
    current = apply(schema, config)
    return [{"key": k, **spec, "value": current.get(k)} for k, spec in schema.items()]
