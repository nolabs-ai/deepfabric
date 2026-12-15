"""Backfill a published release's missing changelog section."""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import sys

from pathlib import Path

from changelog_utils import (
    HEADING,
    RELEASE_LEVEL,
    atomic_write,
    has_content,
    heading_version,
    normalize_tag,
    parse_document,
    section_end,
    validate_release_heading,
)
from packaging.version import InvalidVersion, Version
from release_github import ReleaseError, release_details, validate_repository


def release_body(body: str) -> str:
    """Nest release headings beneath the changelog's version heading."""
    document = parse_document(body)
    if document.unclosed_fence is not None:
        raise ValueError("Release body has an unclosed code fence; correct the release notes first")
    if not has_content(body):
        raise ValueError("Release body contains no notes")
    minimum = min((h.level for h in document.headings), default=3)
    shift = max(0, 3 - minimum)
    lines = document.lines.copy()
    if shift:
        for heading in document.headings:
            match = HEADING.match(lines[heading.line].rstrip("\r\n"))
            level = min(6, heading.level + shift)
            lines[heading.line] = f"{'#' * level} {match[2]}\n"
    return "".join(lines).strip("\r\n")


def backfill(text: str, tag: str, published_at: str, body: str, url: str) -> str:
    version = normalize_tag(tag)
    timestamp = dt.datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Release publication timestamp must include a timezone")
    date = timestamp.astimezone(dt.timezone.utc).date()
    document = parse_document(text)
    if document.unclosed_fence is not None:
        raise ValueError("Changelog has an unclosed code fence")
    if any(heading_version(h) == version for h in document.headings):
        raise ValueError(f"Section for {version} already exists; existing notes were preserved")
    unreleased = [
        h
        for h in document.headings
        if h.level == RELEASE_LEVEL and h.text.casefold() in {"unreleased", "[unreleased]"}
    ]
    if len(unreleased) > 1:
        raise ValueError("Duplicate Unreleased sections")
    releases = []
    for heading in document.headings:
        candidate = heading_version(heading)
        if candidate:
            try:
                normalize_tag(candidate)
            except ValueError:
                continue
            releases.append((heading, validate_release_heading(heading, candidate)))
    dates = [date for _, date in releases]
    if dates != sorted(dates, reverse=True):
        raise ValueError("Existing release dates are not in reverse chronological order")
    same_day_versions = {}
    if date in dates:
        print("Warning: releases share a publication date; review their order.", file=sys.stderr)
        try:
            new_version = Version(version)
            same_day_versions = {
                heading.line: Version(heading_version(heading))
                for heading, existing_date in releases
                if existing_date == date
            }
        except InvalidVersion:
            print(
                "Warning: versions cannot be compared; placing the release after same-day entries.",
                file=sys.stderr,
            )
            same_day_versions = {}
    if unreleased and releases and unreleased[0].line > releases[0][0].line:
        raise ValueError("Unreleased must precede released versions")
    if not text.strip():
        text = "# Changelog\n\n## [Unreleased]\n\n"
        document = parse_document(text)
    insertion = None
    for heading, existing_date in releases:
        if existing_date < date:
            insertion = heading.line
            break
        if (
            existing_date == date
            and same_day_versions
            and new_version > same_day_versions[heading.line]
        ):
            insertion = heading.line
            break
    if insertion is None:
        if releases:
            insertion = section_end(document, releases[-1][0])
        elif unreleased:
            insertion = section_end(document, unreleased[0])
        else:
            insertion = len(document.lines)
        # Leave a trailing block of reference definitions at the end of the file.
        footer = insertion
        while footer and (
            not document.lines[footer - 1].strip() or footer - 1 in document.reference_lines
        ):
            footer -= 1
        insertion = footer
    entry = f"## [{version}] - {date.isoformat()}\n\n{release_body(body)}\n\n"
    before = "".join(document.lines[:insertion])
    after = "".join(document.lines[insertion:])
    updated = before.rstrip("\r\n") + "\n\n" + entry + after.lstrip("\r\n")
    if version.casefold() not in document.references:
        updated = updated.rstrip() + f"\n\n[{version}]: {url}\n"
    newline = "\r\n" if "\r\n" in text else "\n"
    return updated.replace("\r\n", "\n").replace("\n", newline)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--repo", required=True, help="Explicit OWNER/REPO, including for forks")
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without changing the changelog"
    )
    args = parser.parse_args()
    try:
        validate_repository(args.repo)
        normalize_tag(args.tag)
        release = release_details(args.repo, args.tag)
        if release.get("isDraft") is not False or not release.get("publishedAt"):
            raise ValueError("Backfill requires a published release")
        try:
            with args.changelog.open(encoding="utf-8", newline="") as stream:
                original = stream.read()
        except FileNotFoundError:
            original = ""
        updated = backfill(
            original, args.tag, release["publishedAt"], release["body"], release["url"]
        )
        print(
            "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=str(args.changelog),
                    tofile=str(args.changelog),
                )
            ),
            end="",
        )
        if args.dry_run:
            print("Dry run; changelog unchanged.")
        else:
            atomic_write(args.changelog, updated)
            print("Changelog updated locally. Review the diff before committing.")
    except (ReleaseError, OSError, ValueError, TypeError) as exc:
        print(f"Backfill failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
