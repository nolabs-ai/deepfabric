"""Small, lossless helpers for this repository's release-note format.

This handles ATX headings, HTML comments, fenced code and Markdown reference
definitions with indented continuations. It is not a general Markdown renderer.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import tempfile

from dataclasses import dataclass
from pathlib import Path

VERSION = re.compile(
    r"[0-9]+\.[0-9]+\.[0-9]+"
    r"(?:[A-Za-z][A-Za-z0-9]*|-[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)?"
    r"(?:\+[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)?"
)
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*(?:[ \t]+#+[ \t]*)?$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
REFERENCE = re.compile(r"^ {0,3}\[([^\]]+)\]:[ \t]*(.*)$")
RELEASE_LEVEL = 2
MAX_TAG_LENGTH = 128
RELEASE_HEADING = re.compile(r"\[([^\]]+)\] - ([0-9]{4}-[0-9]{2}-[0-9]{2})")


@dataclass
class Heading:
    line: int
    level: int
    text: str


@dataclass
class Document:
    lines: list[str]
    headings: list[Heading]
    references: dict[str, str]
    unclosed_fence: int | None
    reference_lines: set[int]
    content_lines: set[int]


def normalize_tag(tag: str) -> str:
    """Accept a bounded version tag, never a ref/path or option."""
    version = tag[1:] if tag.startswith("v") else tag
    if len(tag) > MAX_TAG_LENGTH or not VERSION.fullmatch(version):
        raise ValueError(f"Invalid release tag: {tag!r}")
    return version


def label_key(label: str) -> str:
    return " ".join(label.split()).casefold()


def parse_document(text: str) -> Document:
    lines = text.splitlines(keepends=True)
    headings: list[Heading] = []
    references: dict[str, str] = {}
    fence: tuple[str, int, int] | None = None
    in_comment = False
    reference_until = 0
    reference_lines: set[int] = set()
    content_lines: set[int] = set()
    for index, line in enumerate(lines):
        if index < reference_until:
            continue
        raw = line.rstrip("\r\n")
        if fence:
            char, length, _ = fence
            if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", raw):
                fence = None
            elif raw.strip():
                content_lines.add(index)
            continue
        # Ignore headings inside comments, including multiline comments.
        visible = ""
        remaining = raw
        while remaining:
            if in_comment:
                _, end, remaining = remaining.partition("-->")
                if not end:
                    break
                in_comment = False
            else:
                before, start, remaining = remaining.partition("<!--")
                visible += before
                if not start:
                    break
                in_comment = True
        match = FENCE.match(visible)
        if match:
            marker, info = match.groups()
            if marker[0] != "`" or "`" not in info:
                fence = (marker[0], len(marker), index)
                continue
        match = HEADING.match(visible)
        if match:
            headings.append(Heading(index, len(match[1]), match[2]))
            continue
        match = REFERENCE.match(visible)
        if match:
            # Markdown resolves duplicate definitions to the first definition.
            reference_until = index + 1
            while reference_until < len(lines) and re.match(r"^[ \t]+\S", lines[reference_until]):
                reference_until += 1
            reference_lines.update(range(index, reference_until))
            references.setdefault(label_key(match[1]), "".join(lines[index:reference_until]))
        elif visible.strip():
            content_lines.add(index)
    return Document(
        lines, headings, references, fence[2] if fence else None, reference_lines, content_lines
    )


def heading_version(heading: Heading) -> str | None:
    """Recognize a version even when its heading/date is malformed."""
    token = re.match(r"\[?([^\]\s]+)", heading.text)
    if not token:
        return None
    value = token[1]
    return value[1:] if value.startswith("v") else value


def section_end(document: Document, heading: Heading) -> int:
    return next(
        (h.line for h in document.headings if h.line > heading.line and h.level <= RELEASE_LEVEL),
        len(document.lines),
    )


def has_content(body: str) -> bool:
    return bool(parse_document(body).content_lines)


def validate_release_heading(heading: Heading, version: str) -> dt.date:
    match = RELEASE_HEADING.fullmatch(heading.text)
    if heading.level != RELEASE_LEVEL or not match or match[1] != version:
        raise ValueError(f"Malformed section for {version}: expected ## [{version}] - YYYY-MM-DD")
    try:
        return dt.date.fromisoformat(match[2])
    except ValueError as exc:
        raise ValueError(f"Invalid release date for {version}: {match[2]}") from exc


def append_references(body: str, references: dict[str, str]) -> str:
    """Carry definitions used by full, collapsed, shortcut, or nested references."""
    existing = parse_document(body).references
    pending = body
    additions = []
    # Include transitive references without duplicating definitions.
    while pending:
        next_pending = []
        for key, definition in references.items():
            if key in existing:
                continue
            labels = re.findall(r"\[([^\]\n]+)\]", pending)
            if any(label_key(label) == key for label in labels):
                additions.append(definition.rstrip("\r\n"))
                existing[key] = definition
                next_pending.append(definition)
        pending = "\n".join(next_pending)
    if additions:
        body = body.rstrip("\r\n") + "\n\n" + "\n".join(additions) + "\n"
    return body


def atomic_write(path: Path, text: str) -> None:
    """Replace a file only after the complete output has been written."""
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        temporary.replace(path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
