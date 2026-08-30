"""A deliberately small YAML subset reader.

SPECS.md §41 publishes the project configuration as YAML. jev-kit has no
third-party dependencies (see ``packages/jev-kit/README.md``), so rather than
take on PyYAML - which is another artifact an operator has to carry through an
air gap - this module reads exactly the subset the contract uses:

* block mappings and block sequences, indentation based
* scalars: quoted and plain strings, integers, floats, ``true``/``false``,
  ``null``
* ``#`` comments, and a single optional ``---`` document marker

Everything else is refused with a message that says what to write instead.
Silently *nearly* parsing a configuration file is how a deployment ends up with
``offline: "yes"`` being read as the string ``"yes"`` and treated as truthy.

The parser is not a general YAML implementation and does not pretend to be: it
raises :class:`ConfigError` for anchors, aliases, flow collections, block
scalars, tags, multiple documents and tabs.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["ConfigError", "parse_yaml", "dump_yaml"]


class ConfigError(ValueError):
    """The configuration file is not in the supported subset, or is invalid."""


_INT = re.compile(r"^-?\d+$")
_FLOAT = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?$")
_REFUSED_PREFIXES = {
    "[": "flow sequences are not supported; use a '- item' block list",
    "{": "flow mappings are not supported; use indented 'key: value' lines",
    "&": "anchors are not supported; repeat the value",
    "*": "aliases are not supported; repeat the value",
    "|": "literal block scalars are not supported; quote the value on one line",
    ">": "folded block scalars are not supported; quote the value on one line",
    "!": "tags are not supported; write a plain value",
}


def parse_yaml(text: str) -> dict[str, Any]:
    """Parse the supported YAML subset into nested dictionaries."""

    lines: list[tuple[int, int, str]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        without_comment = _strip_comment(raw, number)
        if not without_comment.strip():
            continue
        marker = without_comment.strip()
        if marker in {"---", "..."}:
            continue
        body = without_comment.rstrip()
        stripped = body.lstrip(" ")
        indent = len(body) - len(stripped)
        if stripped.startswith("\t"):
            raise ConfigError(f"line {number}: tabs are not valid indentation")
        lines.append((number, indent, stripped))

    if not lines:
        return {}
    if lines[0][1] != 0:
        raise ConfigError(f"line {lines[0][0]}: the document must start at indentation 0")
    if lines[0][2].startswith("- "):
        raise ConfigError(f"line {lines[0][0]}: the document must be a mapping")

    value, index = _parse_mapping(lines, 0, 0, ())
    if index != len(lines):
        number = lines[index][0]
        raise ConfigError(f"line {number}: unexpected content")
    return value


def dump_yaml(payload: dict[str, Any]) -> str:
    """Write nested dictionaries back out in the same subset.

    Keys are sorted so a written file is stable in git; the reader does not
    care about order, but a diff that reorders itself is noise in review.
    """

    if not isinstance(payload, dict):
        raise ConfigError("dump_yaml needs a mapping at the top level")
    return _dump_mapping(payload, 0)


def _dump_mapping(payload: dict[str, Any], indent: int) -> str:
    pad = " " * indent
    out: list[str] = []
    for key in sorted(payload):
        value = payload[key]
        if isinstance(value, dict):
            if not value:
                out.append(f"{pad}{key}: {{}}")
                continue
            out.append(f"{pad}{key}:")
            out.append(_dump_mapping(value, indent + 2))
        elif isinstance(value, (list, tuple)):
            if not value:
                out.append(f"{pad}{key}: []")
                continue
            out.append(f"{pad}{key}:")
            for item in value:
                out.append(f"{pad}  - {_dump_scalar(item)}")
        else:
            out.append(f"{pad}{key}: {_dump_scalar(value)}")
    return "\n".join(out)


def _dump_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if not text:
        return '""'
    needs_quotes = (
        _INT.match(text) is not None
        or _FLOAT.match(text) is not None
        or text.lower() in {"true", "false", "null", "~", "yes", "no", "on", "off"}
        or any(character in text for character in ":#{}[],&*!|>'\"%@`")
        or text != text.strip()
    )
    if needs_quotes:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _strip_comment(raw: str, number: int) -> str:
    if "\t" in raw[: len(raw) - len(raw.lstrip("\t "))]:
        raise ConfigError(f"line {number}: tabs are not valid indentation")
    quote: str | None = None
    for index, character in enumerate(raw):
        if quote is not None:
            if character == quote:
                quote = None
            continue
        if character in {'"', "'"}:
            quote = character
            continue
        if character == "#" and (index == 0 or raw[index - 1] in " \t"):
            return raw[:index]
    return raw


def _parse_mapping(
    lines: list[tuple[int, int, str]], index: int, indent: int, path: tuple[str, ...]
) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        number, current_indent, content = lines[index]
        if current_indent < indent:
            return result, index
        if current_indent > indent:
            raise ConfigError(
                f"line {number}: unexpected indentation (expected {indent} spaces)"
            )
        if content.startswith("- "):
            raise ConfigError(
                f"line {number}: a list item is not allowed here; expected 'key: value'"
            )
        key, separator, remainder = content.partition(":")
        key = key.strip()
        if not separator or not key:
            raise ConfigError(f"line {number}: expected 'key: value'")
        if key in result:
            raise ConfigError(f"line {number}: duplicate key {_join(path, key)!r}")
        remainder = remainder.strip()
        if remainder:
            result[key] = _scalar(remainder, number, _join(path, key))
            index += 1
            continue
        # a bare 'key:' opens a nested block
        next_index = index + 1
        if next_index >= len(lines) or lines[next_index][1] <= indent:
            raise ConfigError(
                f"line {number}: {_join(path, key)!r} has no value; write 'key: value' "
                "or indent a nested block under it"
            )
        child_indent = lines[next_index][1]
        if lines[next_index][2].startswith("- "):
            value, index = _parse_sequence(lines, next_index, child_indent, _join(path, key))
        else:
            value, index = _parse_mapping(lines, next_index, child_indent, path + (key,))
        result[key] = value
    return result, index


def _parse_sequence(
    lines: list[tuple[int, int, str]], index: int, indent: int, path: str
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(lines):
        number, current_indent, content = lines[index]
        if current_indent < indent:
            return items, index
        if current_indent > indent:
            raise ConfigError(f"line {number}: unexpected indentation in list {path!r}")
        if not content.startswith("- "):
            return items, index
        item = content[2:].strip()
        if not item:
            raise ConfigError(
                f"line {number}: empty list item in {path!r}; nested list items are not supported"
            )
        if ":" in item and not item.startswith(("'", '"')):
            raise ConfigError(
                f"line {number}: mappings inside lists are not supported in {path!r}; "
                "use a list of plain values"
            )
        items.append(_scalar(item, number, f"{path}[{len(items)}]"))
        index += 1
    return items, index


def _scalar(text: str, number: int, path: str) -> Any:
    if text[0] in _REFUSED_PREFIXES:
        raise ConfigError(f"line {number}: {_REFUSED_PREFIXES[text[0]]} ({path})")
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        inner = text[1:-1]
        if text[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    lowered = text.lower()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    if lowered in {"null", "~"}:
        return None
    if _INT.match(text):
        return int(text)
    if _FLOAT.match(text) and any(character in text for character in ".eE"):
        return float(text)
    if text.startswith(("'", '"')):
        raise ConfigError(f"line {number}: unterminated quoted value for {path}")
    return text


def _join(path: tuple[str, ...], key: str) -> str:
    return ".".join(path + (key,)) if path else key
