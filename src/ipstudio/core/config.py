"""Typed experiment configuration.

Configurations live in YAML files under ``configs/`` and are loaded into frozen dataclasses.
Loading is strict: unknown keys, missing required keys and wrongly typed values raise a
``ConfigError`` that names the full key path (for example ``filters.butterworth.order``). The
resolved configuration can be written back to YAML next to experiment results, which is what
makes a run reproducible.

Supported field types: ``bool``, ``int``, ``float``, ``str``, ``Literal[...]``, optional
(``X | None``), ``list[X]``, ``tuple[X, ...]``, ``dict[str, X]`` and nested dataclasses.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

__all__ = ["ConfigError", "from_dict", "load_config", "load_yaml", "save_config", "to_dict"]

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when a configuration does not match its schema."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(content).__name__}.")
    return content


def load_config(path: str | Path, schema: type[T], *, section: str | None = None) -> T:
    """Load a YAML file (optionally one top-level ``section`` of it) into ``schema``.

    Parameters
    ----------
    path : str or Path
        YAML file.
    schema : type
        Dataclass type describing the expected structure.
    section : str, optional
        Top-level key to read instead of the whole document.

    Returns
    -------
    schema
        Validated, frozen configuration instance.
    """
    content = load_yaml(path)
    if section is not None:
        if section not in content:
            raise ConfigError(f"{path}: missing section '{section}'.")
        content = content[section]
    return from_dict(schema, content, path=section or "")


def from_dict(schema: type[T], data: Any, *, path: str = "") -> T:
    """Build a dataclass instance from a plain mapping, validating every field."""
    if not dataclasses.is_dataclass(schema):
        raise TypeError(f"{schema!r} is not a dataclass type.")
    if not isinstance(data, dict):
        raise ConfigError(f"{_label(path)}: expected a mapping, got {type(data).__name__}.")

    hints = get_type_hints(schema)
    fields = {f.name: f for f in dataclasses.fields(schema) if f.init}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(
            f"{_label(path)}: unknown key(s) {unknown}; allowed keys are {sorted(fields)}."
        )

    values: dict[str, Any] = {}
    for name, fld in fields.items():
        key_path = f"{path}.{name}" if path else name
        if name in data:
            values[name] = _coerce(hints[name], data[name], key_path)
        elif fld.default is dataclasses.MISSING and fld.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{key_path}: required key is missing.")
    return schema(**values)


def to_dict(config: Any) -> Any:
    """Convert a configuration dataclass (recursively) to YAML-friendly builtins."""
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return {f.name: to_dict(getattr(config, f.name)) for f in dataclasses.fields(config)}
    if isinstance(config, (list, tuple)):
        return [to_dict(v) for v in config]
    if isinstance(config, dict):
        return {str(k): to_dict(v) for k, v in config.items()}
    return config


def save_config(config: Any, path: str | Path) -> Path:
    """Write a configuration dataclass to YAML and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_dict(config), handle, sort_keys=False)
    return path


def _label(path: str) -> str:
    return path or "<root>"


def _coerce(hint: Any, value: Any, path: str) -> Any:
    """Validate ``value`` against the type ``hint`` and convert containers."""
    origin = get_origin(hint)
    args = get_args(hint)

    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for option in (a for a in args if a is not type(None)):
            try:
                return _coerce(option, value, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{path}: value {value!r} matches none of {args}. ({'; '.join(errors)})")

    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{path}: must be one of {list(args)}; got {value!r}.")
        return value

    if dataclasses.is_dataclass(hint):
        return from_dict(hint, value, path=path)

    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}.")
        if origin is tuple and args and args[-1] is not Ellipsis:
            if len(value) != len(args):
                raise ConfigError(f"{path}: expected {len(args)} items, got {len(value)}.")
            return tuple(
                _coerce(a, v, f"{path}[{i}]")
                for i, (a, v) in enumerate(zip(args, value, strict=False))
            )
        item_hint = args[0] if args else Any
        items = [_coerce(item_hint, v, f"{path}[{i}]") for i, v in enumerate(value)]
        return tuple(items) if origin is tuple else items

    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}.")
        value_hint = args[1] if args else Any
        return {str(k): _coerce(value_hint, v, f"{path}.{k}") for k, v in value.items()}

    return _coerce_scalar(hint, value, path)


def _coerce_scalar(hint: Any, value: Any, path: str) -> Any:
    if hint is Any or hint is typing.Any:
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected true/false, got {value!r}.")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}.")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}.")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}.")
        return value
    raise ConfigError(f"{path}: unsupported field type {hint!r}.")
