"""Minimal YAML-subset parser for SKILL.md frontmatter (no dependencies)."""

from __future__ import annotations

import ast
from typing import Any


class FrontmatterError(ValueError):
    """Raised when SKILL.md frontmatter cannot be parsed."""


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Return (frontmatter_text, body). Returns (None, text) when absent."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx]), "\n".join(lines[idx + 1 :])
    raise FrontmatterError("unterminated frontmatter: missing closing '---'")


def _strip_comment(value: str) -> str:
    quote: str | None = None
    for i, ch in enumerate(value):
        if ch in ("'", '"'):
            if quote is None:
                quote = ch
            elif quote == ch and (i == 0 or value[i - 1] != "\\"):
                quote = None
        elif ch == "#" and quote is None and (i == 0 or value[i - 1].isspace()):
            return value[:i].rstrip()
    return value.rstrip()


def _parse_scalar(raw: str) -> Any:
    value = _strip_comment(raw.strip())
    if value == "":
        return ""
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if value.startswith("{") and value.endswith("}"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            pass
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        if value[0] == '"':
            try:
                return ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return value[1:-1]
        return value[1:-1].replace("''", "'")
    lowered = value.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("null", "~"):
        return None
    try:
        if any(c in value for c in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_yaml_subset(text: str) -> dict[str, Any]:
    """Parse nested mappings and simple lists from an indentation-based YAML subset."""
    tokens: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise FrontmatterError(f"line {lineno}: tabs are not supported for indentation")
        indent = len(line) - len(line.lstrip(" "))
        tokens.append((indent, line.strip()))

    if not tokens:
        return {}

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        # A block is either a mapping ("key: ...") or a list ("- ...").
        is_list = tokens[index][1].startswith("- ")
        if is_list:
            items: list[Any] = []
            while index < len(tokens) and tokens[index][0] == indent and tokens[index][1].startswith("- "):
                raw = tokens[index][1][2:].strip()
                index += 1
                if raw:
                    items.append(_parse_scalar(raw))
                elif index < len(tokens) and tokens[index][0] > indent:
                    child, index = parse_block(index, tokens[index][0])
                    items.append(child)
                else:
                    items.append(None)
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(tokens):
            tok_indent, content = tokens[index]
            if tok_indent < indent:
                break
            if tok_indent > indent:
                raise FrontmatterError(f"unexpected indentation near: {content!r}")
            if content.startswith("- "):
                break
            if ":" not in content:
                raise FrontmatterError(f"expected 'key: value', got: {content!r}")
            key, _, rest = content.partition(":")
            key = key.strip()
            if not key:
                raise FrontmatterError(f"empty key near: {content!r}")
            rest = rest.strip()
            index += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif index < len(tokens) and tokens[index][0] > indent:
                child, index = parse_block(index, tokens[index][0])
                mapping[key] = child
            else:
                mapping[key] = None
        return mapping, index

    result, next_index = parse_block(0, tokens[0][0])
    if next_index != len(tokens):
        raise FrontmatterError(f"could not parse frontmatter near: {tokens[next_index][1]!r}")
    if not isinstance(result, dict):
        raise FrontmatterError("frontmatter root must be a mapping")
    return result
